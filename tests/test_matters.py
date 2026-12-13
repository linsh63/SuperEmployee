"""Exercise the native event, matter, publication and ACL boundaries with SQLite."""

from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from evaluation.m5_mixed.collaboration_acceptance import AFTER, CollaborationRun, DECISION, PROJECTS, PROPOSALS, cited
from harness.backend import create_app
from harness.backend.__main__ import main as worker_main
from test_step2a import Embeddings, Model


class MatterModel(Model):
    def __init__(self):
        super().__init__()
        self.assignments = {}
        self.links = []
        self.match = lambda data: {"action": "new"}

    def complete(self, task, data):
        if task == "route":
            return {"action": "search", "project_ids": data["selected_project_ids"], "query": data["question"]}
        return super().complete(task, data)

    def complete_json(self, task, instructions, data, *, max_tokens):
        if task == "link_matter":
            self.links.append(data)
            return self.match(data), {}
        return {"results": [
            {"id": row["id"], "parts": [{"quote": row["text"], "kind": kind, "project_ids": [project]}]}
            for row in data["units"] for project, kind in [self.assignments[row["text"]]]
        ]}, {}


class ScenarioModel(MatterModel):
    def complete_json(self, task, instructions, data, *, max_tokens):
        if task == "link_matter":
            return {"action": "link", "matter_id": data["candidates"][0]["id"]}, {}
        projects = {row["name"]: row["id"] for row in data["projects"]}
        kinds = {PROPOSALS[0]: ("proposal", PROJECTS[0]), PROPOSALS[1]: ("proposal", PROJECTS[1]),
                 DECISION: ("decision", PROJECTS[0])}
        results = []
        for row in data["units"]:
            text = row["text"]
            if text in kinds:
                kind, name = kinds[text]
                part = {"quote": text, "kind": kind, "project_ids": [projects[name]]}
            else:
                part = {"quote": text, "kind": "noise", "project_ids": []}
            results.append({"id": row["id"], "parts": [part]})
        return {"results": results}, {}

    def complete(self, task, data):
        if task == "interpret":
            return {"intent": "decision" if "拍板" in data["question"] else "formal_rule"}
        if task == "respond" and data["evidence"]:
            self.calls.append((task, data))
            # Cite every visible item to exercise the server's evidence boundary.
            evidence = data["evidence"]
            return {"status": data["required_status"] or "answered",
                    "answer": "；".join(item["text"] for item in evidence),
                    "citation_ids": [item["id"] for item in evidence]}
        return super().complete(task, data)


class CollaborationAcceptanceTests(unittest.TestCase):
    def test_citation_allows_companion_source_only_when_primary_evidence_is_also_cited(self):
        def answer(*sources):
            return {"status": "answered", "answer": "三天", "citations": [{"source_id": id_} for id_ in sources]}

        allowed = {"decision", "same-record-fact"}
        required = {"decision"}
        self.assertTrue(cited(answer("decision", "same-record-fact"), allowed, AFTER, required=required))
        self.assertFalse(cited(answer("same-record-fact"), allowed, AFTER, required=required))
        self.assertFalse(cited(answer("decision", "irrelevant"), allowed, AFTER, required=required))

    def test_workbench_acceptance_uses_real_http_and_worker_with_deterministic_model(self):
        with TemporaryDirectory() as directory:
            app = create_app(Path(directory), qa_model=ScenarioModel(), embedder=Embeddings())
            with TestClient(app) as client:
                self.assertEqual(client.get("/workbench/").status_code, 200)
                self.assertEqual(client.get("/workbench/workbench.js").status_code, 200)
                self.assertEqual(client.get("/workbench/workbench.css").status_code, 200)
                session = CollaborationRun(app, client)
                session.run(session.seed("testing-password"))
                comparison = session.ask("滨海项目 Owner 在群里怎么拍板，现在正式按哪版执行？")
                self.assertEqual(comparison["status"], "answered")
                self.assertTrue(any(cite["knowledge_version_id"] for cite in comparison["citations"]))
                self.assertTrue(any(cite.get("change_evidence", {}).get("kind") == "owner_decision"
                                    for cite in comparison["citations"]))
            self.assertEqual(len(session.checks), 9, session.checks)
            self.assertTrue(all(check["passed"] for check in session.checks.values()), session.checks)


class MatterTests(unittest.TestCase):
    proposal = "滨海项目提议把工单复核期限设为三天。"
    other_proposal = "港口项目提议把工单复核期限设为五天。"
    conclusion = "滨海项目工单复核期限正式拍板定为三天。"

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.model = MatterModel()
        self.embedder = Embeddings()
        self.app = create_app(self.root, qa_model=self.model, embedder=self.embedder)
        self.store = self.app.state.store
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)
        self.owner = self.store.bootstrap_admin("owner@example.com", "testing-password")
        self.member = self.store.create_user("member@example.com", "testing-password")
        self.other = self.store.create_user("other@example.com", "testing-password")
        self.a = self.store.create_project(self.owner, "滨海项目")["id"]
        self.b = self.store.create_project(self.owner, "港口项目")["id"]
        self.store.set_membership(self.owner, self.a, self.member["id"], "member")
        self.store.set_membership(self.owner, self.b, self.other["id"], "member")
        self.headers = {actor["id"]: {"Authorization": "Bearer " + self.store.login(actor["email"], "testing-password")}
                        for actor in (self.owner, self.member, self.other)}
        self.model.assignments = {self.proposal: (self.a, "proposal"), self.other_proposal: (self.b, "proposal"),
                                  self.conclusion: (self.a, "decision")}

    def request(self, method, path, body=None, *, actor=None, status=200):
        response = self.client.request(method, "/api/v1" + path, json=body,
                                       headers=self.headers[(actor or self.owner)["id"]])
        self.assertEqual(response.status_code, status, response.text)
        return response.json()

    def meeting(self, *, readers=None):
        body = {"filename": "weekly.json", "kind": "meeting", "project_ids": [self.a, self.b],
                "reader_ids": [self.member["id"], self.other["id"]] if readers is None else readers,
                "content": json.dumps({"minutes": [{"id": "a-1", "text": self.proposal},
                                                    {"id": "b-1", "text": self.other_proposal}]})}
        first = self.request("POST", "/containers", body, status=202)
        self.assertEqual(self.request("POST", "/containers", body, status=202), first)
        return first["id"]

    def room(self):
        room = self.request("POST", "/containers", {
            "filename": "room.txt", "kind": "chat", "content": "【滨海项目】同步记录。",
            "project_ids": [self.a, self.b], "reader_ids": [self.member["id"]],
        }, status=202)["id"]
        self.request("PUT", f"/containers/{room}/audience", {
            "complete": True, "member_ids": [self.owner["id"], self.member["id"]],
        })
        return room

    def message(self, room, *, actor=None, event="msg-1", text=None, status=202):
        return self.request("POST", f"/containers/{room}/messages",
                            {"event_id": event, "text": text or self.conclusion}, actor=actor, status=status)

    def work(self, rounds=10):
        argv = ["harness.backend", "--data-dir", str(self.root), "worker", "--qa-index", "--once"]
        with (patch("sys.argv", argv), patch("harness.backend.__main__.configured_model", return_value=self.model),
              patch("harness.backend.__main__.configured_embedder", return_value=self.embedder)):
            for _ in range(rounds):
                worker_main()

    def matters(self, project=None, *, actor=None):
        return self.request("GET", f"/projects/{project or self.a}/matters", actor=actor)

    def test_automatic_review_reaches_only_the_project_owner_and_opens_original_matter(self):
        self.store.set_membership(self.owner, self.b, self.other["id"], "owner")
        self.store.set_membership(self.owner, self.b, self.owner["id"], "member")
        meeting = self.meeting()
        self.work()
        coast, = self.matters()
        harbor, = self.matters(self.b)
        inbox = self.request("GET", "/inbox", actor=self.other)
        notice, = inbox
        self.assertEqual(notice["kind"], "matter_review")
        self.assertEqual((notice["project_name"], notice["matter_state"]), ("港口项目", "open"))
        self.assertEqual(notice["resource_path"], f"/api/v1/matters/{harbor['id']}")
        self.assertEqual(self.request("GET", "/inbox", actor=self.member), [])
        self.request("GET", f"/inbox/{notice['id']}", actor=self.member, status=404)
        detail = self.request("GET", f"/matters/{harbor['id']}", actor=self.other)
        self.assertEqual([entry["origin"]["container_id"] for entry in detail["entries"]], [meeting])
        self.assertTrue(self.request("GET", f"/inbox/{notice['id']}", actor=self.other)["unread"])
        read = self.request("POST", f"/inbox/{notice['id']}/read", actor=self.other)
        self.assertFalse(read["unread"])

        room = self.room()
        self.model.match = lambda data: {"action": "link", "matter_id": data["candidates"][0]["id"]}
        self.message(room, event="followup-proposal", text=self.proposal)
        self.message(room)
        self.work()
        owner_inbox = self.request("GET", "/inbox")
        self.assertEqual([item["resource_path"] for item in owner_inbox], [f"/api/v1/matters/{coast['id']}"])
        self.assertEqual(owner_inbox[0]["matter_state"], "decided")
        coast_detail = self.request("GET", f"/matters/{coast['id']}")
        self.assertEqual(coast_detail["state"], "decided")
        self.assertEqual(coast_detail["publications"], [])
        self.assertEqual([entry["kind"] for entry in coast_detail["entries"]],
                         ["proposal", "proposal", "owner_decision"])
        self.store.set_membership(self.owner, self.b, self.other["id"], "member")
        self.request("GET", f"/inbox/{notice['id']}", actor=self.other, status=404)
        self.assertEqual(self.request("GET", "/inbox", actor=self.other), [])

    def test_unresolved_recipient_and_unlinked_event_do_not_create_review(self):
        self.store.set_membership(self.owner, self.b, self.other["id"], "owner")
        self.meeting()
        self.work()
        coast, = self.matters()
        harbor, = self.matters(self.b)
        self.assertEqual(harbor["state"], "open")
        self.assertEqual(self.request("GET", "/inbox", actor=self.other), [])
        queued, = self.request("GET", "/inbox")
        self.assertEqual(queued["resource_path"], f"/api/v1/matters/{coast['id']}")
        self.request("POST", "/inbox/deliveries", {
            "operation_id": "pretend-review", "kind": "matter_review", "resource_id": harbor["id"],
            "recipient_id": self.owner["id"],
        }, status=422)
        room = self.room()
        self.model.match = lambda data: {"action": "review"}
        self.message(room, text=self.proposal)
        self.work()
        self.assertEqual(self.request("GET", "/inbox"), [queued])

    def test_queued_review_is_cancelled_if_recipient_ceases_to_be_owner(self):
        self.store.set_membership(self.owner, self.b, self.other["id"], "owner")
        self.store.set_membership(self.owner, self.b, self.owner["id"], "member")
        self.meeting()
        mixed = self.app.state.mixed
        while mixed.process_next():
            pass
        matters = self.app.state.matters
        while matters.process_next():
            pass
        with self.store.database.connect() as connection:
            notice = connection.execute("SELECT id FROM outbox_deliveries WHERE recipient_id = ? AND kind = "
                                        "'matter_review' AND status = 'queued'", (self.other["id"],)).fetchone()
        self.assertIsNotNone(notice)
        self.store.set_membership(self.owner, self.b, self.other["id"], "member")
        while self.app.state.inbox.process_next():
            pass
        self.assertEqual(self.request("GET", f"/inbox/deliveries/{notice['id']}")["status"], "cancelled")
        self.assertEqual(self.request("GET", "/inbox", actor=self.other), [])

    def test_same_meeting_conclusion_prevents_premature_owner_reminder(self):
        with self.store.database.connect() as connection:
            observed_at = connection.execute("SELECT MAX(observed_at) FROM membership_history").fetchone()[0]
        times = {"p": datetime.fromtimestamp(observed_at, timezone.utc), "d": datetime.now(timezone.utc)}
        body = {"filename": "decision-minutes.json", "kind": "meeting", "project_ids": [self.a],
                "content": json.dumps({"minutes": [{"id": "p", "text": self.proposal},
                                                   {"id": "d", "text": self.conclusion}]}),
                "record_provenance": {key: {"author_id": self.owner["id"], "occurred_at": at.isoformat()}
                                      for key, at in times.items()}}
        self.model.match = lambda data: {"action": "link", "matter_id": data["candidates"][0]["id"]}
        self.request("POST", "/containers", body, status=202)
        self.work()
        matter, = self.matters()
        self.assertEqual(matter["state"], "decided")
        self.assertEqual(self.request("GET", "/inbox"), [])
        with self.store.database.connect() as connection:
            self.assertEqual(connection.execute("SELECT status FROM outbox_deliveries WHERE resource_id = ?",
                                                (matter["id"],)).fetchone()["status"], "cancelled")

    def test_meeting_and_native_owner_message_continue_one_matter_after_worker_restart(self):
        meeting = self.meeting()
        room = self.room()
        self.work()
        prior, = self.matters(actor=self.member)
        sibling, = self.matters(self.b, actor=self.other)
        self.assertEqual(prior["state"], "open")
        self.model.match = lambda data: {"action": "link", "matter_id": data["candidates"][0]["id"]}
        submitted = self.message(room)
        self.assertEqual(self.message(room)["id"], submitted["id"])
        self.message(room, text="相同事件键的不同内容", status=409)
        self.message(room, actor=self.other, status=404)
        self.work()
        current, = self.matters(actor=self.member)
        self.assertEqual((current["id"], current["state"]), (prior["id"], "decided"))
        self.assertEqual(self.matters(self.b, actor=self.other), [sibling])
        self.assertEqual(len(self.model.links), 1)
        self.assertEqual([item["id"] for item in self.model.links[0]["candidates"]], [prior["id"]])
        entries = self.request("GET", f"/matters/{prior['id']}", actor=self.member)["entries"]
        self.assertEqual([(item["kind"], item["origin"]["container_id"], item["origin"]["record_id"])
                          for item in entries],
                         [("proposal", meeting, "a-1"), ("owner_decision", submitted["id"], "msg-1")])
        self.assertEqual(entries[1]["author_id"], self.owner["id"])
        self.model.intent = "decision"
        answer = self.request("POST", "/qa/ask", {"scope_project_ids": [self.a], "question": "Owner 怎么定的复核期限？"},
                              actor=self.member)
        self.assertEqual(answer["citations"][0]["source_id"], entries[1]["source_id"])
        self.assertIn(self.conclusion, answer["answer"])
        self.request("GET", f"/matters/{prior['id']}", actor=self.other, status=404)
        self.request("PUT", f"/containers/{room}/audience", {"complete": True, "member_ids": [self.owner["id"]]})
        self.request("GET", f"/matters/{prior['id']}", actor=self.member, status=404)
        self.request("GET", f"/sources/{entries[1]['source_id']}", actor=self.member, status=404)

    def test_workbench_room_history_checks_original_and_current_permissions(self):
        room = self.room()
        self.assertEqual([item["id"] for item in self.request("GET", "/rooms", actor=self.member)], [room])
        self.assertEqual(self.request("GET", "/rooms", actor=self.other), [])
        first = self.message(room, actor=self.member, event="one")
        self.message(room, event="restricted")
        third = self.message(room, actor=self.member, event="three", text="补充说明。")
        path = f"/containers/{room}/messages"
        latest = self.request("GET", path + "?limit=1", actor=self.member)
        self.assertEqual([item["id"] for item in latest["messages"]], [third["id"]])
        self.assertEqual(latest["messages"][0]["text"], "补充说明。")
        earlier = self.request("GET", path + "?before=" + str(latest["next_before"]), actor=self.member)
        self.assertEqual([item["id"] for item in earlier["messages"]], [first["id"]])
        self.assertIsNone(earlier["next_before"])
        self.assertEqual(len(self.request("GET", path)["messages"]), 3)
        self.request("GET", path, actor=self.other, status=404)
        self.request("PUT", f"/containers/{room}/audience", {"complete": True, "member_ids": [
            self.owner["id"], self.member["id"], self.other["id"],
        ]})
        self.assertEqual(self.request("GET", path, actor=self.other)["messages"], [])
        self.store.set_membership(self.owner, self.a, self.member["id"], None)
        self.assertEqual(self.request("GET", "/rooms", actor=self.member), [])
        self.request("GET", path, actor=self.member, status=404)
        self.request("PUT", f"/containers/{room}/audience", {"complete": False, "member_ids": [self.owner["id"]]})
        self.request("GET", path, status=404)

    def test_workbench_publish_recipient_list_only_exposes_project_members_to_owner(self):
        path = f"/projects/{self.a}/members"
        visible = self.request("GET", path)
        self.assertEqual({item["id"] for item in visible}, {self.owner["id"], self.member["id"]})
        self.assertEqual(set(visible[0]), {"id", "email", "role"})
        self.request("GET", path, actor=self.member, status=403)
        self.request("GET", path, actor=self.other, status=404)

    def test_invisible_candidates_stay_out_of_model_and_nonowner_cannot_decide(self):
        meeting = self.meeting(readers=[])
        room = self.room()
        self.work()
        prior, = self.matters()
        submitted = self.message(room, actor=self.member)
        self.work()
        self.assertEqual(self.model.links, [])
        self.assertEqual(self.matters(), [prior])
        self.assertEqual(self.matters(actor=self.member), [])
        info = self.request("GET", f"/containers/{submitted['id']}", actor=self.member)
        self.assertEqual(info["segments"][0]["evidence_kind"], "reported_decision")
        event = self.request("GET", f"/containers/{meeting}")["segments"][0]
        self.assertIsNotNone(event["change_source_id"])

    def test_recovers_expired_event_lease_and_leaves_uncertain_decision_unlinked(self):
        self.meeting()
        room = self.room()
        self.work()
        prior, = self.matters()
        sibling, = self.matters(self.b)
        self.model.match = lambda data: {"action": "link", "matter_id": sibling["id"]}
        submitted = self.message(room)
        self.assertTrue(self.app.state.mixed.process_next())
        event = self.app.state.matters._claim()
        self.assertIsNotNone(event)
        with self.store.database.connect(write=True) as connection:
            connection.execute("UPDATE matter_events SET lease_until = 0 WHERE source_id = ?", (event["source_id"],))
        self.work()
        self.assertEqual(self.matters(), [prior])
        outcomes = self.request("GET", f"/containers/{submitted['id']}")["matter_events"]
        self.assertEqual([item["status"] for item in outcomes], ["needs_review"])

    def test_followups_keep_typed_timeline_and_need_independent_topic_to_split(self):
        self.meeting()
        room = self.room()
        self.work()
        prior, = self.matters()
        self.model.match = lambda data: {"action": "link", "matter_id": data["candidates"][0]["id"]}
        self.message(room)
        self.work()

        original = "滨海项目工单复核期限仍有冲突，需要进一步审核。"
        distinct = "滨海项目提议建立设备出库登记流程。"
        self.model.assignments.update({original: (self.a, "suspected_rule_change"),
                                       distinct: (self.a, "proposal")})
        self.model.match = lambda _: {"action": "new", "new_topic_quote": "工单复核期限"}
        followup = self.message(room, event="conflict", text=original)
        self.work()
        event, = self.request("GET", f"/containers/{followup['id']}")["matter_events"]
        self.assertEqual(event["status"], "needs_review")
        self.assertEqual([row["id"] for row in self.matters()], [prior["id"]])
        timeline = self.model.links[-1]["candidates"][0]["timeline"]
        self.assertEqual([row["kind"] for row in timeline], ["proposal", "owner_decision"])
        self.assertTrue(timeline[-1]["owner_verified"])

        self.model.match = lambda _: {"action": "new", "new_topic_quote": "设备出库登记流程"}
        self.message(room, event="separate", text=distinct)
        self.work()
        self.assertEqual(len(self.matters()), 2)

    def stage(self, project, text):
        source = self.request("POST", f"/projects/{project}/sources", {
            "filename": "rules.md", "content": text, "governed": True,
        }, status=202)["id"]
        self.work(2)
        return source

    def change(self, project, source, base=None):
        return self.request("POST", "/changes", {"project_id": project, "source_id": source,
                                                 "rule_key": "review-window", "base_version_id": base}, status=201)["id"]

    def test_owner_publication_atomically_queues_replay_and_member_work(self):
        self.meeting()
        self.work()
        matter, = self.matters()
        base_source = self.stage(self.a, "滨海项目工单复核期限为两天。")
        base = self.change(self.a, base_source)
        self.request("POST", f"/changes/{base}/publish", {"confirmed": True})
        adjacent_source = self.stage(self.b, "港口项目工单复核期限为五天。")
        adjacent = self.change(self.b, adjacent_source)
        self.request("POST", f"/changes/{adjacent}/publish", {"confirmed": True})
        updated_source = self.stage(self.a, "滨海项目工单复核期限为三天。")
        update = self.change(self.a, updated_source, base)
        publish = f"/changes/{update}/publish"
        followup = {"matter_id": matter["id"], "regression_question": "工单复核需要几天？",
                    "groups": [{"name": "运营", "assignee_ids": [self.member["id"]]}]}
        self.request("POST", publish, {"confirmed": True, "followup": followup}, status=409)
        room = self.room()
        self.model.match = lambda data: {"action": "link", "matter_id": data["candidates"][0]["id"]}
        self.message(room)
        self.work()
        bad = {**followup, "groups": [{"name": "运营", "assignee_ids": [self.other["id"]]}]}
        self.request("POST", publish, {"confirmed": True, "followup": bad}, status=404)
        self.assertEqual(self.request("GET", f"/changes/{update}")["status"], "Pending")
        self.request("GET", f"/changes/{update}/regressions", status=404)
        payload = {"confirmed": True, "followup": followup}
        self.request("POST", publish, payload, actor=self.member, status=403)
        released = self.request("POST", publish, payload)
        self.assertEqual(self.request("POST", publish, payload), released)
        self.assertEqual(self.request("GET", f"/changes/{update}/regressions")["status"], "queued")
        self.work()
        replay = self.request("GET", f"/changes/{update}/regressions")["result"]
        self.assertTrue(replay["passed"], replay)
        tasks = self.request("GET", "/tasks", actor=self.member)
        self.assertEqual([task["version_id"] for task in tasks], [update])
        self.assertEqual(self.request("GET", "/tasks", actor=self.other), [])
        sibling = self.request("POST", "/qa/ask", {"scope_project_ids": [self.b], "question": "工单复核需要几天？"},
                               actor=self.other)
        self.assertEqual(sibling["citations"][0]["source_id"], adjacent_source)
        detail = self.request("GET", f"/matters/{matter['id']}")
        self.assertEqual(detail["publications"], [update])


    def test_initial_publication_replays_without_inventing_a_base_version(self):
        self.meeting()
        room = self.room()
        self.work()
        matter, = self.matters()
        self.model.match = lambda data: {"action": "link", "matter_id": data["candidates"][0]["id"]}
        self.message(room)
        self.work()
        source = self.stage(self.a, "滨海项目工单复核期限为三天。")
        change = self.change(self.a, source)
        self.request("POST", f"/changes/{change}/publish", {
            "confirmed": True,
            "followup": {"matter_id": matter["id"], "regression_question": "工单复核需要几天？",
                         "groups": [{"name": "运营", "assignee_ids": [self.member["id"]]}]},
        })
        self.work(3)
        replay = self.request("GET", f"/changes/{change}/regressions")["result"]
        self.assertTrue(replay["passed"], replay)
        self.assertIsNone(replay["phases"]["before"]["expected_source_cited"])
        self.assertFalse(replay["phases"]["before"]["excluded_source_in_context"])
        self.assertTrue(replay["phases"]["after"]["expected_source_cited"])
