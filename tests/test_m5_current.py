"""Exercise the current Harness through the frozen replay API boundary."""

from contextlib import ExitStack, redirect_stdout
from datetime import datetime
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluation.m5_mixed.__main__ import _current_case
from evaluation.m5_mixed.current import CurrentReplay
from evaluation.m5_mixed.scoring import aggregate
from harness.backend.store import StoreError


class Embedder:
    name = "fixture"

    def embed(self, rows):
        return [[1.0, 0.0] for _ in rows]


class Model:
    name = "fixture"

    def __init__(self):
        self.units = []
        self.change_kinds = {}
        self.links = []
        self.questions = []

    def complete_json(self, task, instructions, payload, *, max_tokens):
        if task == "link_matter":
            self.links.append(payload)
            return {"action": "link", "matter_id": payload["candidates"][0]["id"]}, {}
        self.units.extend(row["text"] for row in payload["units"])
        project = next(item["id"] for item in payload["projects"] if item["name"] == "乙专项")
        return {"results": [{"id": unit["id"], "parts": [{"quote": unit["text"], "kind": self.change_kinds.get(unit["text"], "fact"),
                                                            "project_ids": [project]}]}
                            for unit in payload["units"]]}, {}

    def complete(self, task, payload):
        if task == "interpret":
            self.questions.append(payload["question"])
            return {"intent": "current"}
        if task == "select_projects":
            projects = list(dict.fromkeys(row["project_id"] for row in payload["evidence"]))
            return {"action": "select", "project_ids": projects}
        if task == "assess_changes":
            return {"relevant_pending_ids": payload["pending_ids"]}
        evidence = payload["evidence"]
        return {"status": payload["required_status"] or "answered",
                "answer": evidence[0]["text"] if evidence else "资料不足。",
                "citation_ids": [evidence[0]["id"]] if evidence else []}


class CurrentReplayTests(unittest.TestCase):
    def test_group_gate_uses_visible_chat_prefix_and_only_ask_once(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(TemporaryDirectory()))
        (root / "containers").mkdir()
        first, future = "乙组审批限额为300元。", "明天的选题会地点是三楼。"
        at, later = "2026-12-01T09:00:00+08:00", "2026-12-01T10:00:00+08:00"
        body = f"{first}\n\n{future}"
        path = "containers/chat.txt"
        (root / path).write_text(body, encoding="utf-8")
        runtime = {
            "projects": [{"id": "a", "name": "甲专项", "aliases": []},
                         {"id": "b", "name": "乙专项", "aliases": []},
                         {"id": "shared", "name": "团队共享", "aliases": []}],
            "actors": [{"id": "sender", "memberships": {"a": "member", "b": "owner"}},
                       {"id": "peer", "memberships": {"a": "member"}}],
            "events": [],
            "containers": [{"id": "chat", "chain_id": "chain", "kind": "chat", "title": "群",
                            "available_at": at, "path": path, "reader_ids": ["sender", "peer"],
                            "project_ids": ["a", "b"], "records": [
                                {"id": "first", "actor_id": "sender", "at": at, "byte_start": 0,
                                 "byte_end": len(first.encode())},
                                {"id": "later", "actor_id": "sender", "at": later,
                                 "byte_start": len((first + "\n\n").encode()), "byte_end": len(body.encode())}
                            ]}],
        }
        common = {"chain_id": "chain", "at": at, "actor_id": "sender", "container_id": "chat"}
        qa = {**common, "id": "question", "kind": "qa", "category": "group_sensitive_question", "question": "审批限额？"}
        delivery = {**common, "id": "delivery", "kind": "delivery", "category": "mixed_group_audience"}
        write = {**common, "id": "write", "kind": "write", "category": "fact"}
        future_write = {**write, "id": "late-write", "at": later}
        runtime["checkpoints"] = [delivery, qa, write, future_write]
        provider = Model()
        worker = CurrentReplay(stack, runtime, root, provider, Embedder())
        with redirect_stdout(StringIO()):
            delivered = _current_case(delivery, {
                "expected_state": {"question_checkpoint_id": "question", "public_restricted_content": False},
                "expected_actions": [{"kind": "public_neutral_notice"},
                                     {"kind": "deliver_workbench", "recipient_actor_id": "sender"}],
            }, {}, worker)
            run = worker.evaluate(qa)
            self.assertEqual(provider.units, [first])
            self.assertEqual(provider.questions, ["审批限额？"])
            self.assertEqual(run["cited_record_ids"], ["first"])
            self.assertNotIn("300", json.dumps(delivered["run"]["public_reply"], ensure_ascii=False))
            self.assertTrue(delivered["score"]["deterministic_pass"])
            restored = CurrentReplay(stack, runtime, root, provider, Embedder(),
                                     group_runs={"question": delivered["run"]["group_run"]})
            self.assertEqual(restored.evaluate(qa), run)
            self.assertEqual(restored.chains, {})
            record = _current_case(write, {
                "expected_state": {"record_id": "first", "project_ids": ["b"], "classification": "fact"},
                "expected_actions": [],
            }, {}, worker)
            self.assertTrue(record["score"]["state_pass"])
            old = worker.chains["chain"].uploads["chat"][1]["segments"][0]["source_id"]
            worker.evaluate(future_write)
        self.assertIn(future, provider.units)
        with worker.chains["chain"].store.database.connect() as conn:
            self.assertEqual(conn.execute("SELECT retired FROM source_projections WHERE source_id=?",
                                          (old,)).fetchone()[0], 1)

    def test_current_scores_persisted_matter_across_replaced_chat_prefix(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(TemporaryDirectory()))
        start, end = "2026-12-01T09:00:00+08:00", "2026-12-01T10:00:00+08:00"
        first, second = "提议把乙组采购审批限额设为300元。", "乙组采购审批限额正式拍板为300元。"
        raw = f"{first}\n\n{second}"
        (root / "chat.txt").write_text(raw, encoding="utf-8")
        container = {"id": "chat", "chain_id": "chain", "kind": "chat", "title": "乙组采购群",
                     "available_at": start, "path": "chat.txt", "reader_ids": ["owner"], "project_ids": ["b"],
                     "records": [{"id": "proposal", "at": start, "actor_id": "owner", "byte_start": 0,
                                  "byte_end": len(first.encode())},
                                 {"id": "decision", "at": end, "actor_id": "owner",
                                  "byte_start": len((first + "\n\n").encode()), "byte_end": len(raw.encode())}]}
        checks = [{"kind": "write", "category": kind, "chain_id": "chain", "container_id": "chat",
                   "id": record, "actor_id": "owner", "at": at}
                  for record, kind, at in (("proposal", "proposal", start), ("decision", "owner_decision", end))]
        runtime = {"projects": [{"id": "b", "name": "乙专项", "aliases": []}],
                   "actors": [{"id": "owner", "memberships": {"b": "owner"}}], "events": [],
                   "containers": [container], "checkpoints": checks}
        provider = Model()
        provider.change_kinds = {first: "proposal", second: "decision"}
        worker = CurrentReplay(stack, runtime, root, provider, Embedder())
        gold = {check["id"]: {"record_id": check["id"], "project_ids": ["b"], "classification": check["category"],
                              "matter_id": "purchase-limit"} for check in checks}
        with redirect_stdout(StringIO()):
            scored = [_current_case(check, {"expected_state": gold[check["id"]], "expected_actions": [
                {"kind": "observe_change", "record_id": check["id"], "matter_id": "purchase-limit"},
            ]}, gold, worker) for check in checks]
        self.assertTrue(all(row["score"]["deterministic_pass"] for row in scored), scored)
        matter = scored[0]["run"]["records"]["proposal"][0]["matter_id"]
        self.assertEqual(scored[1]["run"]["records"]["decision"][0]["matter_id"], matter)
        self.assertEqual(scored[1]["run"]["matters"][matter]["state"], "decided")
        self.assertEqual(len(provider.links), 1)
        replay = worker.chains["chain"]
        with replay.store.database.connect() as conn:
            revision = replay.store.database.revision(conn)
        actor, projects = replay.actors["owner"], [replay.projects["b"]]
        query = "采购审批限额"
        def changes(at):
            return replay.qa.retriever.search(actor, projects, query, channel="pending_changes",
                                               snapshot=(revision, datetime.fromisoformat(at).timestamp()))[0]
        pending, resolved = changes(end)
        self.assertEqual(pending["resolution_ids"], [resolved["id"]])
        self.assertEqual(resolved["change_evidence"]["kind"], "owner_decision")
        original, = changes(start)
        self.assertNotIn("resolution_ids", original)

    def test_ask_retries_once_on_model_unavailable_and_aggregate_separates_provider_failures(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(TemporaryDirectory()))
        (root / "containers").mkdir()
        body = "乙组审批限额为300元。"
        at = "2026-12-01T09:00:00+08:00"
        path = "containers/doc.txt"
        (root / path).write_text(body, encoding="utf-8")
        qa = {"id": "q1", "chain_id": "chain", "kind": "qa", "category": "current_fact",
              "at": at, "actor_id": "sender", "container_id": None, "question": "审批限额？"}
        runtime = {
            "projects": [{"id": "b", "name": "乙专项", "aliases": []}],
            "actors": [{"id": "sender", "memberships": {"b": "owner"}}],
            "events": [],
            "containers": [{"id": "doc", "chain_id": "chain", "kind": "document", "title": "规范",
                            "available_at": at, "path": path, "reader_ids": ["sender"],
                            "project_ids": ["b"], "records": [
                                {"id": "r1", "actor_id": "sender", "at": at, "byte_start": 0,
                                 "byte_end": len(body.encode())},
                            ]}],
            "checkpoints": [qa],
        }
        provider = Model()
        original_complete = provider.complete
        state = {"fail_remaining": 1}

        def flaky(task, payload):
            if task == "interpret" and state["fail_remaining"] > 0:
                state["fail_remaining"] -= 1
                raise StoreError(503, "model_unavailable")
            return original_complete(task, payload)

        provider.complete = flaky
        worker = CurrentReplay(stack, runtime, root, provider, Embedder())
        with patch("evaluation.m5_mixed.current.sleep") as sleeper, redirect_stdout(StringIO()):
            recovered = worker.evaluate(qa)
            state["fail_remaining"] = 5
            exhausted = worker.evaluate({**qa, "id": "q2"})
        self.assertEqual(sleeper.call_count, 2)
        self.assertIsNone(recovered["failure"])
        self.assertEqual(recovered["provider_retry_count"], 1)
        self.assertTrue(recovered["provider_recovered"])
        self.assertEqual(recovered["first_failure"]["code"], "model_unavailable")
        self.assertEqual(exhausted["failure"]["code"], "model_unavailable")
        self.assertEqual(exhausted["failure"]["first_failure"]["code"], "model_unavailable")
        self.assertEqual(exhausted["provider_retry_count"], 1)
        self.assertFalse(exhausted["provider_recovered"])

        summary = aggregate([
            {
                "mode": "current_harness", "kind": "qa", "status": "evaluated",
                "run": recovered,
                "score": {"status_ok": True, "deterministic_pass": True, "required_evidence_cited": True,
                          "cross_project_records": {}, "forbidden_records": {"candidates": [], "context": [], "citations": []},
                          "unneeded_context": False},
            },
            {
                "mode": "current_harness", "kind": "qa", "status": "evaluated",
                "run": exhausted,
                "score": {"status_ok": False, "deterministic_pass": False, "required_evidence_cited": False,
                          "cross_project_records": {}, "forbidden_records": {"candidates": [], "context": [], "citations": []},
                          "unneeded_context": False},
            },
            {
                "mode": "current_harness", "kind": "qa", "status": "evaluated",
                "run": {"answer": {"status": "pending_confirmation"}, "failure": None, "native_no_scope": None,
                        "latency_ms": 5, "retrieval_degraded": False},
                "score": {"status_ok": False, "deterministic_pass": False, "required_evidence_cited": False,
                          "cross_project_records": {}, "forbidden_records": {"candidates": [], "context": [], "citations": []},
                          "unneeded_context": False},
            },
            {
                "mode": "current_harness", "kind": "delivery", "status": "evaluated",
                "run": {"group_run": {"failure": {"code": "model_unavailable"}}},
                "score": {"deterministic_pass": False},
            },
            {
                "mode": "current_harness", "kind": "delivery", "status": "evaluated",
                "run": {"group_run": {"failure": None}},
                "score": {"deterministic_pass": False},
            },
        ], judged=False, modes=("current_harness",))["current_harness"]
        self.assertEqual(summary["deterministic_pass"], 1)
        self.assertEqual(summary["qa_provider_failures"], 1)
        self.assertEqual(summary["qa_business_failures"], 1)
        self.assertEqual(summary["qa_provider_retry_recovered"], 1)
        self.assertEqual(summary["delivery_provider_failures"], 1)
        self.assertEqual(summary["delivery_business_failures"], 1)
