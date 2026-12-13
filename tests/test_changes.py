from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from harness.backend import create_app
from harness.backend.__main__ import main as worker_main
from harness.backend.knowledge import ChangeService
from harness.backend.regression import RegressionService
from harness.backend.store import StoreError
from harness.backend.tasks import TaskService, WorkbenchNotifier
from test_qa import PREFIX, QA_TIMINGS, TestEmbeddings, TestModel


class EvidenceModel(TestModel):
    def complete(self, task, data):
        reply = super().complete(task, data)
        if task == "respond" and data["evidence"]:
            reply["answer"] = data["evidence"][0]["text"]
        return reply


class ChangeTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.model = EvidenceModel()
        self.root = Path(temp.name)
        self.app = create_app(self.root, qa_model=self.model, embedder=TestEmbeddings())
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)
        self.store = self.app.state.store
        self.qa = self.app.state.qa
        self.owner = self.store.bootstrap_admin("owner@example.com", "testing-password")
        self.member = self.store.create_user("member@example.com", "testing-password")
        self.outsider = self.store.create_user("outsider@example.com", "testing-password")
        self.project = self.store.create_project(self.owner, "大促")["id"]
        self.store.set_membership(self.owner, self.project, self.member["id"], "member")
        self.model.target = [self.project]

    def request(self, method, path, *, user=None, body=None):
        account = user or self.owner
        token = self.store.login(account["email"], "testing-password")
        return self.client.request(method, PREFIX + path, json=body,
                                   headers={"Authorization": f"Bearer {token}"})

    def stage(self, value, *, project=None, **options):
        project = project or self.project
        response = self.request("POST", f"/projects/{project}/sources", body={
            "filename": "促销.md", "content": f"促销需要 {value} 分。", "governed": True, **options,
        })
        self.assertEqual(response.status_code, 202, response.text)
        self.assertTrue(self.store.process_next())
        self.assertTrue(self.qa.retriever.index_next())
        return response.json()["id"]

    def propose(self, source, *, base=None, feedback=None, project=None, user=None, **options):
        response = self.request("POST", "/changes", user=user, body={
            "project_id": project or self.project, "rule_key": "promotion-score",
            "source_id": source, "base_version_id": base, "feedback_id": feedback, **options,
        })
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def publish(self, change, *, user=None, effective_at=None, **options):
        return self.request("POST", f"/changes/{change['id']}/publish", user=user, body={
            "confirmed": True, "effective_at": effective_at, **options,
        })

    def ask(self, **options):
        response = self.request("POST", "/answers", user=self.member, body={
            "question": "现在促销需要几分？",
            "scope": {"kind": "projects", "project_ids": [self.project]},
            **options,
        })
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def assert_sources(self, answer, *sources):
        self.assertEqual({item["source_id"] for item in answer["citations"]}, set(sources))
        self.assertEqual({item["source_id"] for item in self.model.inputs[-1][1]["evidence"]}, set(sources))

    def worker_once(self):
        argv = ["harness.backend", "--data-dir", str(self.root), "worker", "--qa-index", "--once"]
        with (patch("sys.argv", argv), patch("harness.backend.__main__.configured_model", return_value=self.model),
              patch("harness.backend.__main__.configured_embedder", return_value=self.qa.retriever.embedder)):
            self.assertIsNone(worker_main())

    def test_feedback_publish_and_regression_use_old_then_new_evidence(self):
        old = self.stage(90)
        first = self.propose(old)
        self.assert_sources(self.ask())
        initial = self.publish(first)
        self.assertEqual(initial.status_code, 200, initial.text)
        base = initial.json()["version_id"]
        before = self.ask()
        self.assert_sources(before, old)
        self.assertIn("90 分", before["answer"])

        feedback = self.request("POST", "/feedback", user=self.member, body={
            "run_id": before["run_id"], "project_id": self.project, "message": "核对最新促销门槛",
        })
        self.assertEqual(feedback.status_code, 201, feedback.text)
        new = self.stage(95)
        pending = self.propose(new, base=base, feedback=feedback.json()["id"], user=self.member)
        self.assertEqual(self.publish(pending, user=self.member).status_code, 403)
        self.assertEqual(self.publish(pending, user=self.outsider).status_code, 404)
        self.assert_sources(self.ask(), old)
        search = self.request("GET", f"/projects/{self.project}/search?q=95", user=self.member)
        self.assertEqual(search.json(), [])
        published = self.publish(pending)
        self.assertEqual(published.status_code, 200, published.text)
        self.assertEqual(self.publish(pending).json(), published.json())
        after = self.ask(conversation_id=before["conversation_id"])
        self.assert_sources(after, new)
        self.assertIn("95 分", after["answer"])
        self.assertEqual(after["citations"][0]["knowledge_version_id"], published.json()["version_id"])
        self.assertEqual(self.model.inputs[-1][1]["history"], [])
        self.assertEqual(self.request("GET", f"/runs/{before['run_id']}", user=self.member).status_code, 200)

        queued = self.request("POST", f"/changes/{pending['id']}/regressions")
        self.assertEqual(queued.status_code, 202, queued.text)
        self.assertEqual(self.request("POST", f"/changes/{pending['id']}/regressions").json(), queued.json())
        self.worker_once()
        report = self.request("GET", f"/changes/{pending['id']}/regressions").json()
        self.assertEqual(report["status"], "succeeded")
        self.assertTrue(report["result"]["passed"], report)

    def test_worker_records_regression_and_replayed_answer_timings(self):
        first = self.publish(self.propose(self.stage(90))).json()
        before = self.ask()
        feedback = self.request("POST", "/feedback", user=self.member, body={
            "run_id": before["run_id"], "project_id": self.project, "message": "验证耗时",
        }).json()
        change = self.propose(self.stage(95), base=first["version_id"], feedback=feedback["id"])
        self.assertEqual(self.publish(change).status_code, 200)
        path = f"/changes/{change['id']}/regressions"
        queued = self.request("POST", path).json()
        self.assertIsNone(queued["queue_ms"])
        self.assertIsNone(queued["duration_ms"])
        self.worker_once()
        completed = self.request("GET", path).json()
        self.assertEqual(completed["status"], "succeeded")
        self.assertGreaterEqual(completed["queue_ms"], 0)
        self.assertGreater(completed["duration_ms"], 0)
        for phase in completed["result"]["phases"].values():
            run = self.request("GET", f"/runs/{phase['run_id']}", user=self.member).json()
            self.assertTrue(QA_TIMINGS <= run["timings_ms"].keys())
            self.assertTrue(all(run["timings_ms"][key] > 0 for key in QA_TIMINGS))
            self.assertEqual(run["llm_calls"], 2)
            self.assertEqual(run["usage"], {})

    def test_rollback_publishes_new_version_and_preserves_v2_history(self):
        original = self.stage(90)
        updated = self.stage(95)
        first = self.publish(self.propose(original)).json()
        second = self.publish(self.propose(updated, base=first["version_id"])).json()
        rollback = self.propose(original, base=second["version_id"], summary="回退促销门槛")
        self.assertEqual(self.publish(rollback, user=self.member).status_code, 403)
        self.assert_sources(self.ask(), updated)
        result = self.publish(rollback)
        self.assertEqual(result.status_code, 200, result.text)
        third = result.json()
        self.assertEqual(len({first["version_id"], second["version_id"], third["version_id"]}), 3)
        for version, status in ((first, "Deprecated"), (second, "Deprecated"), (third, "Published")):
            change = self.request("GET", f"/changes/{version['version_id']}").json()
            self.assertEqual(change["status"], status)
        current = self.ask()
        self.assert_sources(current, original)
        self.assertIn("90 分", current["answer"])
        self.assertEqual({item["knowledge_version_id"] for item in current["citations"]}, {third["version_id"]})
        historical = self.ask(knowledge_at=second["effective_at"])
        self.assert_sources(historical, updated)
        self.assertIn("95 分", historical["answer"])
        self.assertEqual({item["knowledge_version_id"] for item in historical["citations"]}, {second["version_id"]})

    def test_scheduled_version_and_stale_candidate(self):
        old, planned, stale = (self.stage(value) for value in (90, 95, 98))
        initial = self.publish(self.propose(old)).json()
        base = initial["version_id"]
        candidate = self.propose(planned, base=base)
        concurrent = self.propose(stale, base=base)
        future = (datetime.now(timezone.utc) + timedelta(days=2)).isoformat()
        self.assert_sources(self.ask(knowledge_at=future), old)
        release = self.publish(candidate, effective_at=future)
        self.assertEqual(release.status_code, 200, release.text)
        self.assert_sources(self.ask(), old)
        self.assert_sources(self.ask(knowledge_at=future), planned)
        self.assert_sources(self.ask(knowledge_at=initial["effective_at"]), old)
        self.assertEqual(self.publish(concurrent).status_code, 409)
        self.assertEqual(self.publish(candidate).status_code, 409)
        history = self.request("GET", f"/changes/{candidate['id']}").json()
        self.assertEqual(history["base"]["status"], "Deprecated")

    def test_concurrent_publication_commits_only_one_successor(self):
        initial = self.publish(self.propose(self.stage(90))).json()
        candidates = [self.propose(self.stage(score), base=initial["version_id"]) for score in (95, 98)]
        other_owner = self.store.create_user("other-owner@example.com", "testing-password")
        self.store.set_membership(self.owner, self.project, other_owner["id"], "owner")
        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(self.publish, candidates[0])
            second = executor.submit(self.publish, candidates[1], user=other_owner)
            results = [first.result(), second.result()]
        self.assertEqual(sorted(result.status_code for result in results), [200, 409])
        winner = next(result.json() for result in results if result.status_code == 200)
        self.assert_sources(self.ask(), winner["source_id"])

    def test_explicitly_overridable_shared_rule_uses_local_version_for_that_project(self):
        shared = self.stage(90, project="shared", applies_to=["shared"])
        common = self.propose(shared, project="shared", allow_project_override=True)
        self.assertEqual(self.publish(common).status_code, 200)
        self.assert_sources(self.ask(), shared)
        local = self.stage(95)
        self.assertEqual(self.publish(self.propose(local)).status_code, 200)
        self.assert_sources(self.ask(), local)

    def test_group_dispatch_rechecks_membership_and_supports_downstream_tasks(self):
        first = self.publish(self.propose(self.stage(90))).json()
        change = self.propose(self.stage(95), base=first["version_id"])
        extra = self.store.create_user("teammate@example.com", "testing-password")
        self.store.set_membership(self.owner, self.project, extra["id"], "member")
        path = f"/changes/{change['id']}/dispatches"
        payload = {
            "operation_id": "promotion-release-1",
            "title": "核对促销配置",
            "groups": [{"name": "运营", "assignee_ids": [self.member["id"], extra["id"]]}],
        }
        unpublished = self.request("POST", path, body=payload)
        self.assertEqual(unpublished.status_code, 409)
        self.assertEqual(self.publish(change).status_code, 200)
        before = self.request("POST", path + "/preview", body=payload)
        self.assertEqual(before.status_code, 200, before.text)
        self.assertEqual(before.json()["recipient_count"], 2)
        self.assertEqual(self.request("GET", "/tasks", user=self.member).json(), [])
        dispatched = self.request("POST", path, body=payload)
        self.assertEqual(dispatched.status_code, 202, dispatched.text)
        self.assertEqual(self.request("POST", path, body=payload).json(), dispatched.json())
        self.store.set_membership(self.owner, self.project, extra["id"], None)
        self.worker_once()
        mine = self.request("GET", "/tasks", user=self.member).json()
        self.assertEqual(len(mine), 1)
        self.assertEqual(mine[0]["status"], "pending")
        self.assertEqual(self.request("GET", "/notifications", user=self.member).json()[0]["task_id"], mine[0]["id"])
        self.assertEqual(self.request("GET", "/tasks", user=extra).json(), [])
        self.assert_sources(self.ask(), change["source_id"])
        task_path = f"/tasks/{mine[0]['id']}"
        forbidden = self.request("POST", task_path + "/confirm", user=self.outsider, body={"confirmed": True})
        self.assertEqual(forbidden.status_code, 404)
        confirmed = self.request("POST", task_path + "/confirm", user=self.member, body={"confirmed": True})
        self.assertEqual(confirmed.json()["status"], "confirmed")
        child = self.request("POST", path, user=self.member, body={
            **payload, "operation_id": "promotion-downstream-1", "parent_task_id": mine[0]["id"],
            "groups": [{"name": "审批复核", "assignee_ids": [self.owner["id"]]}],
        })
        self.assertEqual(child.status_code, 202, child.text)
        self.worker_once()
        owner = self.request("GET", "/tasks").json()
        self.assertEqual(owner[0]["parent_task_id"], mine[0]["id"])

    def test_assisted_review_checks_impact_scope_without_releasing_candidate(self):
        old = self.stage(90)
        base = self.publish(self.propose(old)).json()
        change = self.propose(self.stage(95), base=base["version_id"])
        path = f"/changes/{change['id']}/analysis"
        seen = []
        original = self.model.complete

        def analyze(task, data):
            if task != "review_change":
                return original(task, data)
            seen.append(data)
            return {"potential_conflicts": ["现行和候选门槛不同"], "suggestions": ["核对报名表"],
                    "affected_project_ids": [self.project]}

        self.model.complete = analyze
        self.assertEqual(self.request("POST", path, user=self.outsider).status_code, 404)
        response = self.request("POST", path, user=self.member)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["affected_project_ids"], [self.project])
        self.assertIn("95 分", seen[0]["diff"])
        self.assert_sources(self.ask(), old)

    def test_poison_dispatches_rollback_deliveries_and_queue_keeps_advancing(self):
        change = self.propose(self.stage(90))
        self.assertEqual(self.publish(change).status_code, 200)
        path = f"/changes/{change['id']}/dispatches"
        dispatches = []
        for operation in ("bad-json", "notifier-error", "healthy"):
            response = self.request("POST", path, body={
                "title": operation, "operation_id": operation,
                "groups": [{"name": "运营", "assignee_ids": [self.member["id"]]}],
            })
            self.assertEqual(response.status_code, 202)
            dispatches.append(response.json()["id"])
        with self.store.database.connect(write=True) as connection:
            connection.execute("UPDATE task_dispatches SET payload = '?' WHERE id = ?", (dispatches[0],))

        delegate = WorkbenchNotifier()

        def deliver(connection, dispatch, payload, group, recipient):
            delegate.deliver(connection, dispatch, payload, group, recipient)
            if payload["title"] == "notifier-error":
                raise RuntimeError("private path")

        tasks = TaskService(ChangeService(self.store, self.qa))
        with patch.object(tasks.notifier, "deliver", side_effect=deliver):
            for _ in dispatches:
                self.assertTrue(tasks.process_next())
            self.assertFalse(tasks.process_next())
        for dispatch_id, status, error in zip(dispatches, ("failed", "failed", "succeeded"),
                                              ("invalid_dispatch_payload", "dispatch_failed", None)):
            response = self.request("GET", f"/dispatches/{dispatch_id}")
            self.assertEqual(response.status_code, 200, response.text)
            job = response.json()
            self.assertEqual((job["status"], job["error"]), (status, error))
            self.assertGreaterEqual(job["queue_ms"], 0)
            self.assertGreater(job["duration_ms"], 0)
        self.assertEqual([item["title"] for item in self.request("GET", "/tasks", user=self.member).json()],
                         ["healthy"])

    def test_regression_retries_once_on_model_unavailable_and_records_first_failure(self):
        first = self.publish(self.propose(self.stage(90))).json()
        before = self.ask()
        feedback = self.request("POST", "/feedback", user=self.member, body={
            "run_id": before["run_id"], "project_id": self.project, "message": "验证503重试",
        }).json()
        change = self.propose(self.stage(95), base=first["version_id"], feedback=feedback["id"])
        self.assertEqual(self.publish(change).status_code, 200)
        path = f"/changes/{change['id']}/regressions"
        self.assertEqual(self.request("POST", path).status_code, 202)
        regressions = RegressionService(ChangeService(self.store, self.qa))
        original = regressions._replay
        calls = {"count": 0}

        def flaky(job, qa):
            calls["count"] += 1
            if calls["count"] == 1:
                raise StoreError(503, "model_unavailable")
            return original(job, qa)

        with patch.object(regressions, "_replay", side_effect=flaky):
            self.assertTrue(regressions.process_next(self.qa))
            mid = self.request("GET", path).json()
            self.assertEqual((mid["status"], mid["attempts"], mid["error"]), ("queued", 1, "model_unavailable"))
            self.assertTrue(regressions.process_next(self.qa))
            done = self.request("GET", path).json()
            self.assertEqual((done["status"], done["attempts"], done["error"]), ("succeeded", 2, None))
            self.assertTrue(done["result"]["passed"])
            self.assertEqual(done["result"]["recovered_from_error"], "model_unavailable")

        # Exhausting the bounded single retry marks the job failed and preserves the first error.
        second = self.propose(self.stage(98), base=change["id"], feedback=feedback["id"])
        self.assertEqual(self.publish(second).status_code, 200)
        path2 = f"/changes/{second['id']}/regressions"
        self.assertEqual(self.request("POST", path2).status_code, 202)
        with patch.object(regressions, "_replay", side_effect=StoreError(503, "model_unavailable")):
            self.assertTrue(regressions.process_next(self.qa))
            self.assertEqual(self.request("GET", path2).json()["status"], "queued")
            self.assertTrue(regressions.process_next(self.qa))
            failed = self.request("GET", path2).json()
            self.assertEqual((failed["status"], failed["attempts"], failed["error"]), ("failed", 2, "model_unavailable"))
            self.assertFalse(regressions.process_next(self.qa))
