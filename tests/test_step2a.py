"""Integration coverage for evidence-first QA, change evidence, and group gating."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest

from fastapi.testclient import TestClient

from harness.backend import create_app
from harness.backend.group_answers import GROUP_PRIVATE_NOTICE
from harness.ingestion.classifier import classify, split_units
from harness.ingestion.service import MixedIngestion
from harness.qa.service import AnswerService, Resolution


class Embeddings:
    name = "step2a-test"

    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


class Model:
    name = "step2a-mock"

    def __init__(self):
        self.intent = "current"
        self.kinds = {}
        self.project = None
        self.calls = []
        self.relevant = lambda evidence: evidence
        self.conflict = False

    def complete_json(self, task, instructions, data, *, max_tokens):
        return {"results": [
            {"id": row["id"], "parts": [{"quote": row["text"], "kind": self.kinds.get(row["text"], "fact"),
                                         "project_ids": [] if self.kinds.get(row["text"]) == "noise"
                                         else [self.project or data["projects"][0]["id"]]}]}
            for row in data["units"]
        ]}, {}

    def complete(self, task, data):
        self.calls.append((task, data))
        if task == "interpret":
            return {"intent": self.intent}
        if task == "select_projects":
            projects = list(dict.fromkeys(row["project_id"] for row in self.relevant(data["evidence"])))
            return {"action": "clarify" if len(projects) > 1 else "select", "project_ids": projects}
        if task == "assess_changes":
            return {"relevant_pending_ids": [row["id"] for row in self.relevant(data["evidence"])
                                             if row["id"] in data["pending_ids"]]}
        if task == "respond":
            status = data["required_status"] or "answered"
            if status == "clarify":
                return {"status": status, "answer": "请确认目标项目。", "citation_ids": []}
            evidence = self.relevant(data["evidence"])
            if status == "pending_confirmation" and data.get("pending_ids"):
                evidence = [row for row in evidence if row["id"] in data["pending_ids"]]
            elif data.get("intent") == "formal_rule":
                evidence = [row for row in evidence if not row.get("change_evidence")]
            elif data.get("intent") == "decision":
                evidence = [row for row in evidence if row.get("change_evidence")]
                if not evidence:
                    status = "insufficient_evidence"
            decision = next((row for row in evidence if row.get("change_evidence", {}).get("kind") == "owner_decision"),
                            None)
            visible = decision or next((row for row in evidence if "公开" in row["text"]), None)
            visible = visible or (evidence[0] if evidence else None)
            return {"status": status, "answer": visible["text"] if visible else "缺少证据。",
                    "citation_ids": [visible["id"]] if visible else []}
        raise AssertionError(task)


class Step2ATests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.model = Model()
        self.app = create_app(Path(root.name), qa_model=self.model, embedder=Embeddings())
        self.store = self.app.state.store
        self.qa = self.app.state.qa
        self.mixed = MixedIngestion(self.store, self.model)
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)
        self.admin = self.store.bootstrap_admin("admin@example.com", "testing-password")
        self.member = self.store.create_user("member@example.com", "testing-password")
        self.a = self.store.create_project(self.admin, "甲项目")["id"]
        self.b = self.store.create_project(self.admin, "乙项目")["id"]
        self.store.set_membership(self.admin, self.a, self.member["id"], "member")
        self.headers = self.auth(self.admin)

    def auth(self, actor):
        return {"Authorization": "Bearer " + self.store.login(actor["email"], "testing-password")}

    def source(self, project, text, visibility="project"):
        return self.store.queue_import(self.admin, project, "policy.txt", text, [], visibility, "test")["id"]

    def drain(self):
        while self.mixed.process_next():
            pass
        while self.store.process_next():
            pass
        while self.qa.retriever.index_next():
            pass

    def ask(self, *, headers=None, **body):
        response = self.client.post("/api/v1/qa/ask", headers=headers or self.headers,
                                    json={"question": "请问审批口径？", **body})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_auto_reads_shared_and_permissions_precede_scope_focus(self):
        shared = self.source("shared", "公司公开审批都须登记。")
        self.source(self.b, "乙项目内部审批费用是800元。")
        self.drain()
        answer = self.ask(headers=self.auth(self.member))
        self.assertEqual(answer["scope"], {"kind": "team_shared"})
        self.assertEqual(answer["citations"][0]["source_id"], shared)
        self.assertEqual([key for key, _ in self.model.calls], ["interpret", "select_projects", "respond"])
        focus = self.model.calls[1][1]
        self.assertEqual({item["source_id"] for item in focus["evidence"]}, {shared})
        self.assertEqual(self.client.post("/api/v1/answers", headers=self.headers,
                                          json={"question": "审批口径？"}).json()["code"], "scope_required")

    def test_distinct_project_conflict_clarifies_after_retrieval(self):
        self.source(self.a, "现行专项审批上限为300元。")
        self.source(self.b, "现行专项审批上限为800元。")
        self.drain()
        self.model.conflict = True
        answer = self.ask()
        self.assertEqual(answer["status"], "clarify")
        self.assertEqual(answer["scope_issue"]["reason"], "evidence_conflict")
        self.assertEqual(set(answer["scope_issue"]["candidate_project_ids"]), {self.a, self.b})
        probe = self.qa.run(self.admin, answer["run_id"])["retrieval"]
        self.assertTrue(probe)
        self.assertTrue(all(trace["stage"] == "probe" and not trace["reranked"] for trace in probe))
        self.assertEqual(self.model.calls[-1][1]["evidence"], [])
        self.assertEqual(self.ask(scope_project_ids=[self.a])["status"], "answered")

    def test_project_clarification_wins_over_pending_even_if_responder_misclassifies(self):
        self.source(self.a, "试点费用额度是十万元。")
        self.source(self.b, "试点费用额度是八万元。")
        pending = "试点费用额度有冲突，待审核。"
        self.model.project = self.a
        self.model.kinds = {pending: "suspected_rule_change"}
        r = self.client.post("/api/v1/containers", headers=self.headers, json={
            "kind": "meeting", "filename": "funding.json", "project_ids": [self.a],
            "content": json.dumps({"minutes": [{"id": "conflict", "text": pending}]}),
        })
        self.assertEqual(r.status_code, 202)
        self.drain()
        original = self.model.complete

        def complete(task, data):
            if task == "respond":
                self.assertEqual(data["required_status"], "clarify")
                self.assertEqual(data["evidence"], [])
                return {"status": "pending_confirmation", "answer": "模型误判。", "citation_ids": []}
            return original(task, data)

        self.model.complete = complete
        result = self.ask(question="会上说咱们这边试点能批多少？")
        self.assertEqual(result["status"], "clarify")
        self.assertEqual(set(result["scope_issue"]["candidate_project_ids"]), {self.a, self.b})
        self.assertIn("甲项目", result["answer"])
        self.assertIn("乙项目", result["answer"])
        self.assertNotIn("assess_changes", [task for task, _ in self.model.calls])

    def test_explicit_comparison_retrieves_each_project_independently(self):
        first = self.source(self.a, "部署用蓝槽。")
        second = self.source(self.b, "部署用红槽。")
        self.drain()
        original = self.model.complete

        def complete(task, data):
            if task == "select_projects":
                return {"action": "compare", "project_ids": data["explicit_project_ids"]}
            return original(task, data)

        self.model.complete = complete
        response = self.ask(question="甲项目和乙项目分别用哪个槽部署？")
        self.assertEqual(response["status"], "answered")
        self.assertEqual({item["source_id"] for item in self.model.calls[-1][1]["evidence"]}, {first, second})
        record = self.qa.run(self.admin, response["run_id"])
        self.assertEqual({tuple(row["project_ids"]) for row in record["retrieval"] if row["stage"] == "retrieve"},
                         {(self.a,), (self.b,)})

    def test_change_channel_verifies_historical_owner_and_keeps_current_evidence_separate(self):
        self.store.set_membership(self.admin, self.a, self.member["id"], "owner")
        with self.store.database.connect() as connection:
            granted = connection.execute("SELECT MAX(observed_at) FROM membership_history").fetchone()[0]
        occurred = datetime.fromtimestamp(granted, timezone.utc)
        current = self.source(self.a, "当前生效的审批上限是500元。")
        self.model.project = self.a
        self.model.kinds = {"已确定审批调整为300元。": "decision", "有人建议设为450元。": "proposal",
                            "复核标准有冲突，仍待审核。": "suspected_rule_change",
                            "发布会议调整至上午9点。": "schedule_change", "部署安排已撤回。": "cancellation",
                            "另有消息说押金已定。": "decision"}
        rows = [{"id": str(i), "text": text} for i, text in enumerate(self.model.kinds)]
        raw = {"kind": "meeting", "content": json.dumps({"minutes": rows}, ensure_ascii=False),
               "filename": "meeting.json", "project_ids": [self.a],
               "record_provenance": {"0": {"author_id": self.member["id"], "occurred_at": occurred.isoformat()}}}
        member_headers = self.auth(self.member)
        self.assertEqual(self.client.post("/api/v1/containers", json=raw, headers=member_headers).status_code, 403)
        submitted = self.client.post("/api/v1/containers", json=raw, headers=self.headers)
        self.assertEqual(submitted.status_code, 202, submitted.text)
        self.store.set_membership(self.admin, self.a, self.member["id"], "member")
        self.drain()
        status = self.mixed.status(self.admin, submitted.json()["id"])
        self.assertEqual(status["change_index_status"], "ready")
        self.assertEqual({item["evidence_kind"] for item in status["segments"]},
                         {"owner_decision", "proposal", "suspected_rule_change", "schedule_change", "cancellation",
                          "reported_decision"})
        self.model.relevant = lambda evidence: [row for row in evidence if row["source_id"] == current]
        self.assertEqual(self.ask()["citations"][0]["source_id"], current)
        self.model.relevant = lambda evidence: evidence
        self.model.intent = "decision"
        self.model.relevant = lambda evidence: [row for row in evidence
                                                if row["source_id"] == current or "300元" in row["text"]]
        answer = self.ask(question="审批最终拍板的是哪个口径？")
        self.assertEqual(answer["status"], "answered")
        self.assertIn("300元", answer["answer"])
        self.assertEqual(answer["citations"][0]["change_evidence"]["kind"], "owner_decision")
        self.model.intent = "current"
        self.model.relevant = lambda evidence: [row for row in evidence if row["source_id"] == current]
        followup = self.ask(question="所以现行是多少？", conversation_id=answer["conversation_id"])
        self.assertEqual(followup["citations"][0]["source_id"], current)
        self.assertEqual(self.model.calls[-1][1]["history"], [])
        self.model.intent = "formal_rule"
        self.model.relevant = lambda evidence: [row for row in evidence
                                               if row["source_id"] == current or "300元" in row["text"]]
        formal = self.ask(question="现在正式生效的审批规则是多少？", conversation_id=answer["conversation_id"])
        self.assertEqual([item["source_id"] for item in formal["citations"]], [current])
        self.assertTrue(any(item.get("change_evidence", {}).get("kind") == "owner_decision"
                            for item in self.model.calls[-1][1]["evidence"]))
        trace = self.qa.run(self.admin, formal["run_id"])["retrieval"]
        self.assertTrue({"knowledge", "decisions"} <= {row["channel"] for row in trace
                                                       if row["stage"] == "retrieve"})
        self.assertEqual(self.model.calls[-1][1]["history"], [])
        self.model.intent = "decision_and_rule"
        self.model.relevant = lambda evidence: [row for row in evidence
                                                if row["source_id"] == current or "300元" in row["text"]]
        self.ask(question="Owner 拍了哪一版，现在正式按哪版执行？")
        self.assertEqual({item["source_id"] for item in self.model.calls[-1][1]["evidence"]},
                         {current, answer["citations"][0]["source_id"]})
        self.model.intent = "decision"
        earlier = (occurred - timedelta(seconds=1)).isoformat()
        for missing in (self.ask(knowledge_at=earlier), self.ask(headers=member_headers)):
            self.assertEqual(missing["status"], "insufficient_evidence")
            self.assertEqual(missing["citations"], [])
        self.model.intent = "conflict"
        self.model.relevant = lambda evidence: [row for row in evidence
                                                if row.get("change_evidence", {}).get("kind") == "suspected_rule_change"]
        conflict = self.ask(question="复核规则冲突定了吗？")
        self.assertEqual(conflict["status"], "pending_confirmation")
        self.assertEqual(conflict["citations"][0]["change_evidence"]["kind"], "suspected_rule_change")

    def test_implicit_current_ignores_invented_time_and_asks_project_without_values(self):
        self.source(self.a, "运营费率口径为2%。")
        self.source(self.b, "运营费率口径为3%。")
        self.drain()
        original = self.model.complete

        def complete(task, data):
            if task == "interpret":
                return {"intent": "current", "clarify_reason": "time_unresolved"}
            return original(task, data)

        self.model.complete = complete
        answer = self.ask(question="今天会上说的运营费率具体是多少？")
        self.assertEqual(answer["scope_issue"]["reason"], "evidence_conflict")
        self.assertEqual(set(answer["scope_issue"]["candidate_project_ids"]), {self.a, self.b})
        self.assertEqual(self.model.calls[-1][1]["evidence"], [])
        self.assertEqual(self.ask(question="历史上某天生效的运营费率是多少？")["scope_issue"]["reason"],
                         "time_unresolved")

    def test_current_keeps_multi_source_support_and_drops_resolved_proposal(self):
        self.model.project = self.a
        proposal = "拟作废现有审批上限，调整为450元。"
        decision = "决定不采纳450元的审批建议，审批上限仍为300元。"
        self.model.kinds = {proposal: "proposal", decision: "decision"}
        with self.store.database.connect() as conn:
            granted = conn.execute("SELECT MAX(observed_at) FROM membership_history").fetchone()[0]
        at = datetime.fromtimestamp(granted, timezone.utc) + timedelta(milliseconds=1)
        submitted = self.client.post("/api/v1/containers", headers=self.headers, json={
            "kind": "meeting", "filename": "meeting.json", "project_ids": [self.a],
            "content": json.dumps({"minutes": [{"id": "p", "text": proposal}, {"id": "d", "text": decision}]}),
            "record_provenance": {key: {"author_id": self.admin["id"],
                                        "occurred_at": (at + timedelta(milliseconds=offset)).isoformat()}
                                  for key, offset in (("p", 0), ("d", 1))},
        })
        self.assertEqual(submitted.status_code, 202, submitted.text)
        local = self.source(self.a, "审批需要负责人登记。")
        shared = self.store.queue_import(self.admin, "shared", "clause.txt", "审批通过后需保存完整凭证。",
                                         [], "project", "test", applies_to=[self.a])["id"]
        self.drain()
        original = self.model.complete

        def complete(task, data):
            if task != "assess_changes":
                return original(task, data)
            ids = {text: row["id"] for row in data["evidence"] for text in (proposal, decision)
                   if text in row["text"]}
            return {"relevant_pending_ids": [ids[proposal]] if proposal in ids else [],
                    "resolutions": [{"pending_id": ids[proposal], "resolver_id": ids[decision]}]
                    if proposal in ids and decision in ids else []}

        self.model.complete = complete
        answer = self.ask(question="甲项目现行审批上限、登记和留存要求是什么？")
        self.assertEqual(answer["status"], "answered")
        self.assertIn("300元", answer["answer"])
        context = self.model.calls[-1][1]["evidence"]
        changes = [row for row in context if row.get("change_evidence")]
        self.assertEqual(len(changes), 1)
        self.assertIn(decision, changes[0]["text"])
        self.assertTrue({local, shared} <= {row["source_id"] for row in context})

    def test_change_resolution_rejects_earlier_cross_project_and_unverified_candidates(self):
        def change(key, project, kind, at, owner=False):
            return {"id": key, "source_id": key, "project_id": project,
                    "change_evidence": {"kind": kind, "occurred_at": at, "owner_verified": owner}}

        pending = change("p", self.a, "suspected_rule_change", 20)
        other = change("b", self.b, "owner_decision", 21, True)
        earlier = change("old", self.a, "owner_decision", 19, True)
        unverified = change("u", self.a, "cancellation", 22)
        unrelated = change("new", self.a, "owner_decision", 23, True)
        verified = change("c", self.a, "cancellation", 20, True)
        evidence = {row["id"]: row for row in (pending, other, earlier, unverified, unrelated, verified)}
        invalid = [Resolution(pending_id="p", resolver_id=key) for key in ("b", "old", "u")]
        selected, removed = AnswerService._resolve_changes([pending], evidence, invalid)
        self.assertEqual(selected, [pending])
        self.assertEqual(removed, set())
        pending["resolution_ids"] = ["c"]  # Persisted relation to the same matter, not inferred just from project.
        selected, removed = AnswerService._resolve_changes([pending], evidence, invalid)
        self.assertEqual(selected, [verified])
        self.assertEqual(removed, {"p"})

    def test_stage_two_keeps_same_project_sources_and_does_not_probe_on_supplement(self):
        first = self.source(self.a, "上线环境使用蓝色部署槽。")
        second = self.store.queue_import(self.admin, self.a, "checklist.txt", "提交后保留产物，部署须验签。",
                                         [], "project", "tests")["id"]
        other = self.source(self.b, "上线环境使用红色部署槽。")
        self.drain()
        original = self.model.complete

        def complete(task, data):
            if task == "select_projects":
                self.model.calls.append((task, data))
                return {"action": "select", "project_ids": [self.a], "relevant_ids": []}
            value = original(task, data)
            if task == "respond" and sum(stage == "respond" for stage, _ in self.model.calls) == 1:
                value["followup_query"] = "部署前需要什么校验？"
            return value

        self.model.complete = complete
        result = self.ask(question="这边上线用哪个槽，提交后又要做什么？")
        record = self.qa.run(self.admin, result["run_id"])
        self.assertEqual(result["scope"]["project_ids"], [self.a])
        responses = [data for task, data in self.model.calls if task == "respond"]
        self.assertEqual(len(responses), 2)
        self.assertTrue(all({first, second} <= {row["source_id"] for row in data["evidence"]} for data in responses))
        self.assertFalse(any(other == row["source_id"] for data in responses for row in data["evidence"]))
        self.assertEqual(sum(task == "select_projects" for task, _ in self.model.calls), 1)
        self.assertTrue(all(row["project_ids"] == [self.a] for row in record["retrieval"] if row["stage"] == "retrieve"))

    def test_unrelated_pending_does_not_prevent_insufficient_evidence_for_missing_number(self):
        self.source(self.a, "加急申请需交会签表，批准上限尚无明确数值。")
        self.model.project = self.a
        pending = "归档编号存在冲突，仍待审核。"
        self.model.kinds = {pending: "suspected_rule_change"}
        inserted = self.client.post("/api/v1/containers", headers=self.headers, json={
            "kind": "meeting", "filename": "pending.json", "project_ids": [self.a],
            "content": json.dumps({"minutes": [{"id": "pending", "text": pending}]}),
        })
        self.assertEqual(inserted.status_code, 202)
        self.drain()
        original = self.model.complete

        def complete(task, data):
            if task == "assess_changes":
                self.assertTrue(data["pending_ids"])
                return {"relevant_pending_ids": []}
            result = original(task, data)
            if task == "respond":
                self.assertIsNone(data["required_status"])
                self.assertFalse(any(row.get("change_evidence") for row in data["evidence"]))
                result["core_answer_supported"] = False
            return result

        self.model.complete = complete
        answer = self.ask(question="甲项目加急申请的批准上限是多少？")
        self.assertEqual(answer["status"], "insufficient_evidence")
        self.assertTrue(answer["citations"])

    def test_empty_locked_scope_cannot_become_answered(self):
        original = self.model.complete

        def complete(task, data):
            if task == "respond":
                self.assertEqual(data["required_status"], "insufficient_evidence")
                self.assertEqual(data["evidence"], [])
                return {"status": "answered", "answer": "未经核实的数值。", "citation_ids": []}
            return original(task, data)

        self.model.complete = complete
        answer = self.ask(question="甲项目验收门槛是多少？")
        self.assertEqual(answer["status"], "insufficient_evidence")
        self.assertEqual(answer["citations"], [])
        self.assertNotIn("未经核实的数值", answer["answer"])

    def test_a_proposal_alone_does_not_establish_a_conflict(self):
        proposal = "甲项目建议把巡检时间放在周五上午。"
        self.model.project = self.a
        self.model.intent = "decision"
        self.model.kinds = {proposal: "proposal"}
        r = self.client.post("/api/v1/containers", headers=self.headers, json={
            "kind": "meeting", "filename": "schedule.json", "project_ids": [self.a],
            "content": json.dumps({"minutes": [{"id": "proposal", "text": proposal}]}),
        })
        self.assertEqual(r.status_code, 202)
        self.drain()
        original = self.model.complete

        def complete(task, data):
            result = original(task, data)
            if task == "respond":
                self.assertIsNone(data["required_status"])
                self.assertFalse(data["pending_ids"])
                result.update(status="pending_confirmation", answer="目前只有提议。")
            return result

        self.model.complete = complete
        answer = self.ask(question="甲项目最终拍板巡检在哪天？")
        self.assertEqual(answer["status"], "insufficient_evidence")

    def test_group_checks_uncited_context_and_routes_to_inbox(self):
        # Keep the synthetic room header out of the knowledge pool for the public rule.
        self.model.kinds["群会话。"] = "noise"
        room = self.client.post("/api/v1/containers", headers=self.headers, json={
            "filename": "room.txt", "kind": "chat", "content": "群会话。",
            "project_ids": [self.a], "reader_ids": [self.member["id"]],
        }).json()["id"]
        audience = f"/api/v1/containers/{room}/audience"
        roster = {"complete": True, "member_ids": [self.admin["id"], self.member["id"]]}
        self.assertEqual(self.client.put(audience, json=roster, headers=self.auth(self.member)).status_code, 403)
        self.assertEqual(self.client.put(audience, json=roster, headers=self.headers).status_code, 200)
        public = self.source(self.a, "公开审批门槛是300元。")
        self.drain()
        self.model.relevant = lambda evidence: [row for row in evidence if row["source_id"] == public]
        self.assertEqual(self.ask(container_id=room)["citations"][0]["source_id"], public)
        history = "/api/v1/containers/" + room + "/messages"
        visible = self.client.get(history, headers=self.auth(self.member)).json()["bot_replies"]
        self.assertEqual([item["citations"][0]["source_id"] for item in visible], [public])
        self.assertNotIn("run_id", visible[0])
        late_member = self.store.create_user("late@example.com", "testing-password")
        self.store.set_membership(self.admin, self.a, late_member["id"], "member")
        expanded = {**roster, "member_ids": [*roster["member_ids"], late_member["id"]]}
        self.assertEqual(self.client.put(audience, json=expanded, headers=self.headers).status_code, 200)
        late_headers = self.auth(late_member)
        late_history = self.client.get(history, headers=late_headers)
        self.assertEqual(late_history.status_code, 200)
        self.assertEqual(late_history.json()["bot_replies"], [])
        self.assertEqual(self.client.get(history, headers=self.auth(self.member)).json()["bot_replies"], visible)
        self.store.set_membership(self.admin, self.a, late_member["id"], None)
        self.assertEqual(self.client.get(history, headers=self.auth(self.member)).json()["bot_replies"], [])
        self.assertEqual(self.client.put(audience, json=roster, headers=self.headers).status_code, 200)
        self.model.relevant = lambda evidence: evidence
        restricted = self.source(self.a, "内部审批特批阈值为900元。", "owners")
        self.drain()
        response = self.ask(container_id=room)
        self.assertEqual(response, {"status": "private_delivery", "answer": GROUP_PRIVATE_NOTICE, "citations": []})
        self.assertEqual(self.client.get(history, headers=self.auth(self.member)).json()["bot_replies"], visible)
        self.assertTrue(self.app.state.inbox.process_next())
        message, = self.client.get("/api/v1/inbox", headers=self.headers).json()
        answer = self.client.get(message["resource_path"], headers=self.headers).json()
        self.assertEqual([item["source_id"] for item in answer["citations"]], [public])
        self.assertIn(restricted, {item["source_id"] for item in answer["context_refs"]})
        self.assertEqual(self.client.get(message["resource_path"], headers=self.auth(self.member)).status_code, 404)
        self.model.relevant = lambda evidence: [row for row in evidence if row["source_id"] == public]
        self.client.put(audience, json={**roster, "complete": False}, headers=self.headers)
        self.assertEqual(self.ask(container_id=room)["status"], "private_delivery")
        self.assertEqual(self.client.get(history, headers=self.auth(self.member)).status_code, 404)

    def test_chat_batches_overlap_without_reordering_segments(self):
        rows = [{"id": str(i), "text": f"记录第{i}条。"} for i in range(30)]
        units = split_units(json.dumps({"messages": rows}), structured=True, kind="chat")
        barrier = Barrier(3, timeout=5)
        original = self.model.complete_json

        def complete(*args, **kwargs):
            barrier.wait()
            return original(*args, **kwargs)

        self.model.complete_json = complete
        segments, calls = classify(units, [{"id": self.a, "name": "甲项目", "aliases": []}], self.model, workers=3)
        self.assertEqual(calls, 3)
        self.assertEqual([row.origin.record_id for row in segments], [row["id"] for row in rows])
