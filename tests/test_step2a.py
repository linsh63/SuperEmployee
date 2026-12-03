"""Integration coverage for evidence-first QA, change evidence, and group gating."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from harness.backend import create_app
from harness.backend.group_answers import GROUP_PRIVATE_NOTICE
from harness.backend.store import StoreError
from harness.ingestion.classifier import classify, split_units
from harness.ingestion.service import MixedIngestion
from harness.qa.providers import ModelRequestError
from harness.qa.service import AnswerService, Draft, Resolution
from harness.qa.timeline import build_timeline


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
        if task == "classify_request":
            reason = "work_followup" if data.get("followup") == "clarification" else "team_evidence"
            return {"action": "work", "work_reason": reason}
        if task == "interpret":
            return {"intent": self.intent}
        if task == "contextualize_question":
            return {"action": "new"}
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

    def test_conversational_requests_do_not_load_projects_history_or_evidence(self):
        user = self.store.create_user("new@example.com", "testing-password")
        headers = self.auth(user)
        cases = [
            ("在吗？", "你好，我在。"),
            ("这里可以帮我做什么？", "我可以帮你查团队资料并附出处。"),
            ("推荐几部电影。", "可以问我关于团队资料的问题。"),
            ("今天会真多。", "听起来今天排得挺满。"),
            ("算了，先不查了。", "好，有需要再叫我。"),
            ("把「会议延到周五」改得客气点。", "通知大家一下，会议将调整至周五，谢谢理解。"),
        ]
        with (patch.object(self.store, "list_projects", side_effect=AssertionError("project lookup")),
              patch.object(self.store, "_project_roles", side_effect=AssertionError("project role lookup")),
              patch.object(self.qa, "_history", side_effect=AssertionError("history lookup")),
              patch.object(self.qa.retriever, "search", side_effect=AssertionError("retrieval"))):
            conversation_id = None
            recent_messages = []
            for question, reply in cases:
                with self.subTest(question=question), patch.object(self.model, "complete", return_value={
                    "action": "reply", "reply": reply,
                }) as complete:
                    result = self.ask(headers=headers, question=question, evidence_mode="records",
                                      conversation_id=conversation_id, include_steps=True, include_timeline=True)
                    complete.assert_called_once_with("classify_request", {
                        "question": question, "followup": None, "recent_messages": recent_messages[-8:],
                    })
                    if conversation_id:
                        self.assertEqual(result["conversation_id"], conversation_id)
                    conversation_id = result["conversation_id"]
                    self.assertEqual(result["status"], "conversational")
                    self.assertEqual(result["answer"], reply)
                    self.assertEqual(result["scope"], {"kind": "projects", "project_ids": []})
                    self.assertEqual(result["citations"], [])
                    self.assertEqual(result["timeline"], [])
                    step = {"stage": "request_classification", "status": "completed", "request_type": "reply"}
                    if recent_messages:
                        step["history_message_count"] = len(recent_messages[-8:])
                    self.assertEqual(result["processing_steps"], [step])
                    record = self.qa.run(user, result["run_id"])
                    self.assertEqual(record["processing_steps"], result["processing_steps"])
                    self.assertEqual(record["llm_calls"], 1)
                    self.assertEqual(record["selected_projects"], [])
                    self.assertEqual(record["retrieval"], [])
                    self.assertEqual(record["context_refs"], [])
                    recent_messages.extend(({"role": "user", "content": question},
                                            {"role": "assistant", "content": reply}))

    def test_work_classification_precedes_project_lookup_and_leaves_grounded_answer(self):
        source = self.source(self.a, "设备归还有现场登记。")
        self.source(self.b, "设备归还要出示乙项目专用凭条。")
        self.drain()
        question = "你好，甲项目设备归还要做什么？"
        original = self.store.list_projects

        def list_projects(actor):
            self.assertEqual(self.model.calls, [("classify_request", {
                "question": question, "followup": None, "recent_messages": [],
            })])
            return original(actor)

        with patch.object(self.store, "list_projects", side_effect=list_projects):
            result = self.ask(headers=self.auth(self.member), question=question, evidence_mode="records",
                              include_steps=True)
        self.assertEqual([task for task, _ in self.model.calls], ["classify_request", "interpret", "respond"])
        self.assertEqual([item["source_id"] for item in result["citations"]], [source])
        self.assertEqual(result["processing_steps"][0], {
            "stage": "request_classification", "status": "completed", "request_type": "work",
            "work_reason": "team_evidence",
        })
        self.assertEqual(result["processing_steps"][1], {
            "stage": "authorization_scope", "status": "completed", "project_count": 2,
        })
        stages = [step["stage"] for step in result["processing_steps"]]
        self.assertLess(stages.index("context_selection"), stages.index("intent_recognition"))

    def test_first_turn_distinguishes_unresolved_scope_from_missing_project_evidence(self):
        unknown = self.ask(question="这边后来定的是哪个口径？", evidence_mode="records", include_steps=True)
        self.assertEqual(unknown["status"], "clarify")
        self.assertEqual(unknown["scope_issue"], {"reason": "scope_unresolved", "candidate_project_ids": []})
        self.assertEqual([task for task, _ in self.model.calls], ["classify_request", "select_projects", "respond"])
        self.assertEqual(unknown["citations"], [])
        run = self.qa.run(self.admin, unknown["run_id"])
        self.assertTrue(all(item["stage"] == "probe" for item in run["retrieval"]))

        self.model.calls.clear()
        known = self.ask(question="甲项目后来定的是哪个口径？", evidence_mode="records", include_steps=True)
        self.assertEqual(known["status"], "insufficient_evidence")
        self.assertIsNone(known["scope_issue"])
        self.assertEqual(known["scope"]["project_ids"], [self.a])
        self.assertEqual([task for task, _ in self.model.calls], ["classify_request", "interpret", "respond"])

    def test_explicit_team_scope_can_be_locked_without_probe_evidence(self):
        original = self.model.complete

        def complete(task, data):
            if task == "select_projects":
                self.assertTrue(data["scope_only"])
                self.assertNotIn("intent", data)
                self.assertEqual(data["evidence"], [])
                return {"action": "select", "project_ids": ["shared"], "scope_reference": "team_shared"}
            return original(task, data)

        self.model.complete = complete
        result = self.ask(question="公司统一执行的考勤规则是什么？", evidence_mode="records")
        self.assertEqual(result["scope"], {"kind": "team_shared"})
        self.assertEqual(result["status"], "insufficient_evidence")

    def test_first_turn_ambiguous_projects_clarify_before_intent(self):
        self.source(self.a, "本专项审批上限是300元。")
        self.source(self.b, "本专项审批上限是800元。")
        self.drain()
        result = self.ask(question="这边审批上限到底是多少？", evidence_mode="records", include_steps=True)
        self.assertEqual(result["status"], "clarify")
        self.assertEqual(set(result["scope_issue"]["candidate_project_ids"]), {self.a, self.b})
        self.assertEqual([task for task, _ in self.model.calls], ["classify_request", "select_projects", "respond"])
        self.assertEqual(self.model.calls[-1][1]["evidence"], [])

    def test_explicit_project_comparison_does_not_probe_unrelated_projects(self):
        self.source(self.a, "甲项目物资更换安排是本周五。")
        self.source(self.b, "乙项目物资更换安排是下周三。")
        self.drain()
        result = self.ask(question="甲项目和乙项目分别什么时候更换物资？", evidence_mode="records")
        run = self.qa.run(self.admin, result["run_id"])
        self.assertEqual(set(result["scope"]["project_ids"]), {self.a, self.b})
        self.assertEqual([task for task, _ in self.model.calls], ["classify_request", "interpret", "respond"])
        self.assertEqual({(row["stage"], *row["project_ids"]) for row in run["retrieval"]},
                         {("retrieve", self.a), ("retrieve", self.b)})

    def test_temporal_scope_probes_use_resolved_natural_time(self):
        self.source(self.a, "专项计划里的物资更换口径是两批发放。")
        self.source(self.b, "专项计划里的物资更换口径是三批发放。")
        self.drain()
        original = self.model.complete
        searched_at = []
        search = self.qa.retriever.search

        def complete(task, data):
            if task == "interpret":
                self.model.calls.append((task, data))
                return {"intent": "formal_rule", "time_focus": "as_of", "time_text": "2026年4月1日",
                        "knowledge_at": "2026-04-01T00:00:00+08:00"}
            return original(task, data)

        def observe(*args, **kwargs):
            if kwargs.get("probe"):
                searched_at.append(kwargs["snapshot"][1])
            return search(*args, **kwargs)

        self.model.complete = complete
        with patch.object(self.qa.retriever, "search", side_effect=observe):
            result = self.ask(question="2026年4月1日当时执行哪版物资更换口径？", evidence_mode="records")
        self.assertTrue(searched_at)
        self.assertEqual(set(searched_at), {datetime.fromisoformat("2026-04-01T00:00:00+08:00").timestamp()})
        self.assertEqual(result["knowledge_at"], "2026-03-31T16:00:00+00:00")

    def test_intent_distinguishes_record_dates_and_comparison_from_snapshot(self):
        now = datetime(2026, 12, 3, 6, tzinfo=timezone.utc)
        self.qa.knowledge_clock = lambda: now
        self.source(self.a, "两次会议都讨论了设备更换流程。")
        self.drain()
        original = self.model.complete
        cases = [
            ("甲项目12月1日会上怎么说，12月2日又怎么说？", "discussion", "record"),
            ("甲项目对比12月1日和12月2日的更换口径。", "comparison", "comparison"),
        ]
        for question, intent, focus in cases:
            def complete(task, data):
                if task == "interpret":
                    return {"intent": intent, "time_focus": focus, "time_text": "12月1日",
                            "knowledge_at": "2026-12-01T00:00:00+08:00", "clarify_reason": "time_unresolved"}
                return original(task, data)

            self.model.complete = complete
            with self.subTest(focus=focus):
                answer = self.ask(question=question, evidence_mode="records", include_steps=True)
                self.assertEqual(answer["knowledge_at"], now.isoformat())
                self.assertIsNone(answer["scope_issue"])
                step = next(row for row in answer["processing_steps"] if row["stage"] == "intent_recognition")
                self.assertEqual(step["time_focus"], focus)
                self.assertEqual(step["intent"], "formal_rule" if focus == "comparison" else intent)
                run = self.qa.run(self.admin, answer["run_id"])
                formal = [row for row in run["retrieval"] if row["stage"] == "retrieve"]
                self.assertEqual([row["query"] for row in formal], [question])

    def test_as_of_intent_requires_time_text_and_preserves_explicit_api_time(self):
        self.source(self.a, "设备保养要由当班人员登记。")
        self.drain()
        original = self.model.complete

        def complete(task, data):
            if task == "interpret":
                return {"intent": "formal_rule", "time_focus": "as_of", "time_text": "12月4日",
                        "knowledge_at": "2026-12-04T00:00:00+08:00"}
            return original(task, data)

        self.model.complete = complete
        question = "截至12月2日，甲项目设备保养适用什么规则？"
        unresolved = self.ask(question=question, evidence_mode="records")
        self.assertEqual(unresolved["status"], "clarify")
        self.assertEqual(unresolved["scope_issue"]["reason"], "time_unresolved")
        self.assertEqual(self.qa.run(self.admin, unresolved["run_id"])["retrieval"], [])

        explicit = "2026-12-02T14:00:00+00:00"
        answer = self.ask(question=question, evidence_mode="records", knowledge_at=explicit)
        self.assertEqual(answer["knowledge_at"], explicit)
        self.assertIsNone(answer["scope_issue"])

    def test_time_labels_returned_in_intent_normalize_only_with_matching_time_focus(self):
        original = self.model.complete

        def complete(task, data):
            if task == "interpret":
                return {"intent": "knowledge_at", "time_focus": "as_of", "time_text": "12月2日",
                        "knowledge_at": "日期未确认", "clarify_reason": "time_unresolved"}
            return original(task, data)

        self.model.complete = complete
        answer = self.ask(question="甲项目12月2日到底按哪个时点的保养要求？", evidence_mode="records",
                          include_steps=True)
        self.assertEqual(answer["status"], "clarify")
        self.assertEqual(answer["scope_issue"]["reason"], "time_unresolved")
        step = next(row for row in answer["processing_steps"] if row["stage"] == "intent_recognition")
        self.assertEqual(step["intent"], "formal_rule")
        self.assertEqual(self.qa.run(self.admin, answer["run_id"])["retrieval"], [])

    def test_intent_keeps_full_query_and_only_verbatim_question_parts(self):
        self.source(self.a, "设备保养需通过 BX-12 表申请，并由主管审批。")
        self.drain()
        original = self.model.complete
        question = "甲项目的 BX-12 表去哪领？设备保养由谁审批？"
        parts = ["BX-12 表去哪领", "设备保养由谁审批"]

        def complete(task, data):
            if task == "interpret":
                return {"intent": "current", "time_focus": "current", "query": "设备审批",
                        "subject_texts": ["BX-12 表", "多余主题"], "question_parts": [*parts, "额外要求", parts[0]]}
            if task == "respond":
                self.assertEqual(data["question_parts"], parts)
                self.assertEqual(data["question"], question)
            return original(task, data)

        self.model.complete = complete
        answer = self.ask(question=question, evidence_mode="records", include_steps=True)
        run = self.qa.run(self.admin, answer["run_id"])
        self.assertEqual(run["question_parts"], parts)
        self.assertEqual([row["query"] for row in run["retrieval"]], [question])
        step = next(row for row in answer["processing_steps"] if row["stage"] == "intent_recognition")
        self.assertEqual(step["question_part_count"], 2)

    def test_frozen_scope_excludes_new_project_and_owner_grants_until_next_turn(self):
        public = self.source(self.a, "甲项目设备归还有现场登记。")
        restricted = self.source(self.a, "甲项目设备归还需要内部凭证 SEC507。", "owners")
        other = self.source(self.b, "乙项目设备归还需要乙用凭条。")
        self.drain()
        original = self.model.complete
        responses = []
        upgraded = False

        def complete(task, data):
            nonlocal upgraded
            if task == "interpret" and not upgraded:
                self.store.set_membership(self.admin, self.a, self.member["id"], "owner")
                self.store.set_membership(self.admin, self.b, self.member["id"], "member")
                upgraded = True
            if task == "respond":
                responses.append({row["source_id"] for row in data["evidence"]})
                result = original(task, data)
                if len(responses) == 1:
                    result["followup_query"] = "归还设备需要哪种凭证？"
                return result
            return original(task, data)

        self.model.complete = complete
        headers = self.auth(self.member)
        result = self.ask(headers=headers, question="甲项目设备怎么归还？", evidence_mode="records", include_steps=True)
        self.assertEqual(responses, [{public}])
        runs = self.qa.run(self.member, result["run_id"])
        self.assertEqual(runs["supplemental_outcome"], "unchanged_context")
        self.assertEqual(set(runs["selected_projects"]), {self.a, "shared"})
        self.assertEqual([step["stage"] for step in result["processing_steps"]].count("supplemental_retrieval"), 1)
        candidate_sources = {ref.rsplit(":", 1)[0] for trace in runs["retrieval"]
                             for key in ("lexical_ids", "vector_ids", "evidence_ids") for ref in trace[key]}
        self.assertEqual(candidate_sources, {public})
        self.ask(headers=headers, question="甲项目设备归还要什么凭证？", evidence_mode="records")
        self.assertIn(restricted, responses[-1])
        self.assertNotIn(other, responses[-1])
        self.ask(headers=headers, question="乙项目设备怎么归还？", evidence_mode="records")
        self.assertIn(other, responses[-1])

    def test_revoked_project_stops_before_project_probes(self):
        original = self.model.complete

        def complete(task, data):
            if task == "interpret":
                self.store.set_membership(self.admin, self.a, self.member["id"], None)
            return original(task, data)

        self.model.complete = complete
        with patch.object(self.qa.retriever, "prepare_query", side_effect=AssertionError("retrieval started")):
            response = self.client.post("/api/v1/qa/ask", headers=self.auth(self.member), json={
                "question": "甲项目归还设备要做什么？", "evidence_mode": "records",
            })
        self.assertEqual(response.status_code, 404)
        self.assertEqual([task for task, _ in self.model.calls], ["classify_request", "interpret"])

    def test_role_downgrade_after_retrieval_blocks_restricted_context(self):
        self.store.set_membership(self.admin, self.a, self.member["id"], "owner")
        restricted = self.source(self.a, "甲项目设备归还有专用编号 CID376。", "owners")
        self.drain()
        original = self.qa.retriever.search

        def search(*args, **kwargs):
            evidence, trace = original(*args, **kwargs)
            self.assertIn(restricted, {row["source_id"] for row in evidence})
            self.store.set_membership(self.admin, self.a, self.member["id"], "member")
            return evidence, trace

        with patch.object(self.qa.retriever, "search", side_effect=search):
            response = self.client.post("/api/v1/qa/ask", headers=self.auth(self.member), json={
                "question": "甲项目设备归还有什么编号？", "evidence_mode": "records",
            })
        self.assertEqual(response.status_code, 404)
        self.assertNotIn("CID376", response.text)
        self.assertEqual([task for task, _ in self.model.calls], ["classify_request", "interpret"])

    def test_unclear_work_scope_prompts_without_reading_team_data(self):
        question = "帮我看一下。"
        reply = "你想查团队里的哪件事，还是想让我看你刚发的内容？"
        with (patch.object(self.model, "complete", return_value={"action": "clarify", "reply": reply}),
              patch.object(self.store, "list_projects", side_effect=AssertionError("project lookup")),
              patch.object(self.qa.retriever, "search", side_effect=AssertionError("retrieval"))):
            result = self.ask(question=question, evidence_mode="records", include_steps=True)
        self.assertEqual(result["status"], "clarify")
        self.assertEqual(result["answer"], reply)
        self.assertEqual(result["scope_issue"], {"reason": "work_scope_unresolved", "candidate_project_ids": []})
        self.assertEqual(result["citations"], [])
        self.assertEqual(result["processing_steps"], [
            {"stage": "request_classification", "status": "completed", "request_type": "clarify",
             "needs_clarification": True},
        ])
        with patch.object(self.model, "complete", return_value={"action": "reply", "reply": "好的。"}) as complete:
            self.ask(question="先不用了。", evidence_mode="records", conversation_id=result["conversation_id"])
        complete.assert_called_once_with("classify_request", {
            "question": "先不用了。", "followup": "work_scope_clarification",
            "recent_messages": [{"role": "user", "content": question}, {"role": "assistant", "content": reply}],
        })

    def test_exact_project_choice_resumes_without_intake_model_and_checks_conversation_owner(self):
        source = self.source(self.a, "设备归还由甲项目主管验收。")
        self.source(self.b, "设备归还由乙项目仓管验收。")
        self.drain()
        result = self.ask(question="设备归还由谁验收？")
        self.assertEqual(result["status"], "clarify")
        followup = {"conversation_id": result["conversation_id"], "question": "甲项目", "evidence_mode": "records",
                    "include_steps": True}

        with patch.object(self.model, "complete", side_effect=AssertionError("classifying a foreign conversation")):
            denied = self.client.post("/api/v1/qa/ask", headers=self.auth(self.member), json=followup)
        self.assertEqual(denied.status_code, 404)

        self.model.calls.clear()
        resumed = self.ask(**followup)
        self.assertEqual(resumed["conversation_id"], result["conversation_id"])
        self.assertNotIn("classify_request", [task for task, _ in self.model.calls])
        self.assertEqual(resumed["status"], "answered")
        self.assertEqual([item["source_id"] for item in resumed["citations"]], [source])
        run = self.qa.run(self.admin, resumed["run_id"])
        self.assertEqual(run["question"], "甲项目")
        self.assertEqual(run["resolved_question"], "关于甲项目，设备归还由谁验收？")
        self.assertEqual(run["continued_from_run_id"], result["run_id"])
        self.assertEqual([(trace["project_ids"], trace["query"]) for trace in run["retrieval"]], [
            ([self.a], run["resolved_question"]),
        ])
        self.assertNotIn("contextualize_question", [task for task, _ in self.model.calls])

    def test_short_followup_uses_complete_query_and_new_topic_drops_old_scope(self):
        self.source(self.a, "甲项目设备归还由现场主管验收。")
        other = self.source(self.b, "乙项目上线安排定在 12 月 11 日。")
        self.drain()
        prior = self.ask(question="甲项目的设备归还由谁验收？", evidence_mode="records")
        original = self.model.complete

        def complete(task, data):
            if task == "contextualize_question" and data["question"] == "那流程后来改过吗？":
                self.assertIn("甲项目的设备归还由谁验收？", [item["question"] for item in data["history"]])
                return {"action": "continue", "query": "甲项目的设备归还验收流程后来改过吗？"}
            if task == "interpret" and data["question"] == "甲项目的设备归还验收流程后来改过吗？":
                return {"intent": "current", "question_parts": ["甲项目的设备归还验收流程后来改过吗"]}
            if task == "contextualize_question" and data["question"] == "乙项目什么时候上线？":
                return {"action": "continue", "query": "甲项目与乙项目分别什么时候上线？"}
            if task == "respond" and any(label == "contextualize_question" and payload["question"] == "那流程后来改过吗？"
                                         for label, payload in self.model.calls):
                self.assertNotIn("question_parts", data)
                self.assertEqual(data["question"], "那流程后来改过吗？")
            return original(task, data)

        self.model.complete = complete
        followup = self.ask(question="那流程后来改过吗？", conversation_id=prior["conversation_id"],
                            evidence_mode="records", include_steps=True)
        record = self.qa.run(self.admin, followup["run_id"])
        self.assertEqual(record["retrieval"][0]["query"], "甲项目的设备归还验收流程后来改过吗？")
        step = next(item for item in followup["processing_steps"] if item["stage"] == "query_contextualization")
        self.assertTrue(step["query_rewritten"])

        self.model.calls.clear()
        question = "乙项目什么时候上线？"
        switched = self.ask(question=question, conversation_id=prior["conversation_id"], evidence_mode="records")
        self.assertEqual(switched["scope"]["project_ids"], [self.b])
        self.assertEqual([item["source_id"] for item in switched["citations"]], [other])
        self.assertEqual(self.qa.run(self.admin, switched["run_id"])["retrieval"][0]["query"], question)

    def test_clarified_alias_accepts_chinese_spacing_and_fullwidth_text(self):
        source = self.source(self.a, "甲项目设备归还由主管验收。")
        self.source(self.b, "乙项目设备归还由仓管验收。")
        mixed = self.client.post("/api/v1/containers", headers=self.headers, json={
            "kind": "meeting", "filename": "校准会.json", "project_ids": [self.a, self.b],
            "aliases": {self.a: ["K21专项"], self.b: ["K22专项"]},
            "content": json.dumps({"minutes": [{"id": "m1", "text": "例行设备维护需留痕。"}]}),
        })
        self.assertEqual(mixed.status_code, 202)
        self.drain()
        prior = self.ask(question="设备归还由谁验收？", evidence_mode="records")
        self.assertEqual(prior["status"], "clarify")
        self.model.calls.clear()
        complete = self.model.complete

        def uncertain_intake(task, data):
            if task == "classify_request":
                raise AssertionError("intake model cannot decide an exact project selection")
            return complete(task, data)

        with patch.object(self.model, "complete", side_effect=uncertain_intake):
            result = self.ask(question="Ｋ２１ 专项。", conversation_id=prior["conversation_id"], evidence_mode="records")
        run = self.qa.run(self.admin, result["run_id"])
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["scope"]["project_ids"], [self.a])
        self.assertIn(source, {item["source_id"] for item in result["citations"]})
        self.assertEqual(run["continued_from_run_id"], prior["run_id"])
        self.assertEqual(run["work_reason"], "work_followup")
        self.assertNotIn("contextualize_question", [task for task, _ in self.model.calls])

    def test_clarified_project_keeps_requested_time_and_cancellation_ends_pending(self):
        self.source(self.a, "设备归还由甲项目主管验收。")
        self.source(self.b, "设备归还由乙项目仓管验收。")
        self.drain()
        time_at = "2026-04-01T08:30:00+00:00"
        question = "设备归还由谁验收？"
        prior = self.ask(question=question, knowledge_at=time_at, evidence_mode="records")
        self.assertEqual(prior["status"], "clarify")
        self.assertEqual(self.qa.run(self.admin, prior["run_id"])["pending_project_question"], question)
        selection = {"question": "甲项目。", "conversation_id": prior["conversation_id"], "evidence_mode": "records"}
        with patch.object(self.model, "complete", side_effect=ModelRequestError("classify_request", "timeout", 1)):
            failed = self.client.post("/api/v1/qa/ask", headers=self.headers,
                                      json={**selection, "question": "我想看甲项目那个流程。"})
        self.assertEqual(failed.status_code, 503)
        resumed = self.ask(**selection)
        self.assertEqual(resumed["knowledge_at"], time_at)
        self.assertEqual(self.qa.run(self.admin, resumed["run_id"])["continued_from_run_id"], prior["run_id"])

        pending = self.ask(question=question, evidence_mode="records")
        with patch.object(self.model, "complete", return_value={"action": "reply", "reply": "好，先放一下。"}):
            self.ask(question="先不查了。", conversation_id=pending["conversation_id"], evidence_mode="records")
        new_question = "乙项目的设备归还由谁负责？"
        new_turn = self.ask(question=new_question, conversation_id=pending["conversation_id"], evidence_mode="records")
        run = self.qa.run(self.admin, new_turn["run_id"])
        self.assertNotIn("continued_from_run_id", run)
        self.assertEqual(run["retrieval"][0]["query"], new_question)

    def test_revoked_clarification_choice_cannot_fall_back_to_other_project(self):
        self.source(self.a, "设备归还由甲项目主管验收。")
        self.source(self.b, "设备归还由乙项目仓管验收。")
        self.drain()
        prior = self.ask(question="设备归还由谁验收？", evidence_mode="records")
        self.assertEqual(prior["status"], "clarify")
        self.store.set_membership(self.admin, self.b, self.admin["id"], None)
        original = self.model.complete

        def complete(task, data):
            if task == "contextualize_question":
                self.assertNotIn(self.b, {item["id"] for item in data["project_catalog"]})
                self.assertEqual(data["pending"]["candidate_project_ids"], [self.a])
                return {"action": "continue", "query": "乙项目设备归还由谁验收？", "project_id": self.b}
            return original(task, data)

        self.model.complete = complete
        followup = self.ask(question="乙项目", conversation_id=prior["conversation_id"], evidence_mode="records")
        self.assertEqual(followup["status"], "clarify")
        self.assertEqual(followup["scope_issue"], {"reason": "scope_unresolved", "candidate_project_ids": [self.a]})
        self.assertEqual(followup["citations"], [])
        self.assertEqual(self.qa.run(self.admin, followup["run_id"])["retrieval"], [])

    def test_intake_history_omits_evidence_based_answers_after_membership_revocation(self):
        self.store.set_membership(self.admin, self.b, self.member["id"], "member")
        evidence = "乙项目设备归还要出示受限凭证 PX509。"
        self.source(self.b, evidence)
        self.drain()
        headers = self.auth(self.member)
        question = "乙项目设备归还要带什么？"
        prior = self.ask(headers=headers, question=question, scope_project_ids=[self.b])
        self.assertIn(evidence, prior["answer"])
        self.store.set_membership(self.admin, self.b, self.member["id"], None)

        with patch.object(self.model, "complete", return_value={"action": "reply", "reply": "好的。"}) as complete:
            followup = self.ask(headers=headers, question="知道了。", evidence_mode="records",
                                conversation_id=prior["conversation_id"])
        self.assertEqual(followup["status"], "conversational")
        self.assertEqual(followup["citations"], [])
        complete.assert_called_once_with("classify_request", {
            "question": "知道了。", "followup": "work",
            "recent_messages": [{"role": "user", "content": question}],
        })

    def test_intake_history_bounds_long_user_text_and_preserves_its_end(self):
        question = "这是开头。" + "长" * 700 + "这是最后的问题。"
        with patch.object(self.model, "complete", return_value={"action": "reply", "reply": "好的。"}) as complete:
            prior = self.ask(question=question, evidence_mode="records")
            self.ask(question="继续。", evidence_mode="records", conversation_id=prior["conversation_id"])
        messages = complete.call_args.args[1]["recent_messages"]
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "user")
        clipped = messages[0]["content"]
        self.assertLessEqual(len(clipped), 512)
        self.assertTrue(clipped.startswith("这是开头。"))
        self.assertTrue(clipped.endswith("这是最后的问题。"))

    def test_invalid_classification_stops_before_business_tools(self):
        cases = [
            ("validation", {"return_value": {"action": "unknown"}}),
            ("work_reason", {"return_value": {"action": "work"}}),
            ("work_reason", {"return_value": {"action": "work", "work_reason": "work_followup"}}),
            ("empty_answer", {"return_value": {"action": "reply", "reply": "   "}}),
            ("validation", {"return_value": {"action": "reply", "reply": "长" * 241}}),
            ("json_parse", {"side_effect": StoreError(502, "invalid_model_output")}),
        ]
        for reason, model_output in cases:
            with (self.subTest(reason=reason),
                  patch.object(self.model, "complete", **model_output),
                  patch.object(self.store, "list_projects", side_effect=AssertionError("project lookup")),
                  patch.object(self.qa.retriever, "search", side_effect=AssertionError("retrieval"))):
                response = self.client.post("/api/v1/qa/ask", headers=self.headers, json={
                    "question": "测试分类异常", "evidence_mode": "records", "include_steps": True,
                })
            self.assertEqual(response.status_code, 502)
            self.assertEqual(response.json()["code"], "invalid_model_output")
            run = self.qa.run(self.admin, response.json()["run_id"])
            self.assertEqual(run["processing_steps"], [{"stage": "request_classification", "status": "failed"}])
            self.assertEqual(run["retrieval"], [])
            self.assertEqual(run["failure"]["reason"], reason)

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

    def test_only_a_direct_match_can_resolve_overlapping_project_topics(self):
        local = self.source(self.a, "托盘交接先验收，再由仓管登记。")
        other = self.source(self.b, "托盘采购走供应商比价与预算复核。")
        self.drain()
        original = self.model.complete

        def complete(task, data):
            if task == "select_projects":
                row = next(row for row in data["evidence"] if row["source_id"] == local)
                return {"action": action, "project_ids": candidates,
                        "direct_evidence": {self.a: [row["id"]], self.b: [row["id"]]}}
            return original(task, data)

        self.model.complete = complete
        for action, candidates in (("clarify", [self.a, self.b]), ("insufficient", [])):
            with self.subTest(action=action):
                result = self.ask(question="托盘验收和交接登记该按什么顺序？")
                self.assertEqual(result["status"], "answered")
                self.assertEqual(result["scope"]["project_ids"], [self.a])
                self.assertEqual({row["source_id"] for row in self.model.calls[-1][1]["evidence"]}, {local})
                self.assertNotIn(other, {row["source_id"] for row in result["citations"]})

    def test_two_direct_matches_require_clarification_even_if_model_picks_one(self):
        self.source(self.a, "试制物料由仓管验收。")
        self.source(self.b, "试制物料由质量员验收。")
        self.drain()
        original = self.model.complete

        def complete(task, data):
            if task == "select_projects":
                direct = {row["project_id"]: [row["id"]] for row in data["evidence"]}
                return {"action": "select", "project_ids": [self.a], "direct_evidence": direct}
            return original(task, data)

        self.model.complete = complete
        result = self.ask(question="这边的试制物料由谁验收？")
        self.assertEqual(result["status"], "clarify")
        self.assertEqual(set(result["scope_issue"]["candidate_project_ids"]), {self.a, self.b})
        self.assertEqual(self.model.calls[-1][1]["evidence"], [])

    def test_underspecified_reference_preserves_supported_alternatives_only(self):
        first = self.source(self.a, "叉车交接先试车，再由仓管登记。")
        second = self.source(self.b, "装卸设备采购走安全验收，经采购主管审批。")
        self.drain()
        original = self.model.complete

        def complete(task, data):
            if task == "select_projects":
                direct = next(row["id"] for row in data["evidence"] if row["source_id"] == first)
                related = next(row["id"] for row in data["evidence"] if row["source_id"] == second)
                return {"action": "select", "project_ids": [self.a], "scope_reference": reference,
                        "direct_evidence": {self.a: [direct]},
                        "plausible_evidence": {self.b: [related if valid else direct]}}
            return original(task, data)

        self.model.complete = complete
        cases = [
            ("刚才会上提到的验收和登记要求该怎么办？", "underspecified", True, "clarify"),
            ("叉车交接试车和登记该按什么顺序？", "specific", True, "answered"),
            ("刚才会上提到的验收和登记要求该怎么办？", "underspecified", False, "answered"),
        ]
        for question, reference, valid, expected in cases:
            with self.subTest(reference=reference, valid=valid):
                result = self.ask(question=question)
                self.assertEqual(result["status"], expected)
                if expected == "clarify":
                    self.assertEqual(set(result["scope_issue"]["candidate_project_ids"]), {self.a, self.b})
                    self.assertEqual(self.model.calls[-1][1]["evidence"], [])
                    record = self.qa.run(self.admin, result["run_id"])
                    self.assertTrue(all(stage["stage"] == "probe" for stage in record["retrieval"]))
                else:
                    self.assertEqual(result["scope"]["project_ids"], [self.a])
                    self.assertEqual([item["source_id"] for item in result["citations"]], [first])

    def test_corroborated_subject_can_resolve_scope_without_project_keywords(self):
        subject = "临时仓储设备通电核验申请单"
        first = self.source(self.a, f"{subject}交值班员初审。")
        self.source(self.a, f"{subject}经仓库主管确认后归档。")
        self.source(self.b, "采购新设备的用电验收由工程组复核。")
        self.drain()
        original = self.model.complete

        def complete(task, data):
            if task == "interpret":
                return {"intent": "current", "subject_texts": ["现场设备检查", subject]}
            if task == "select_projects":
                raise AssertionError("a corroborated subject already resolved the scope")
            return original(task, data)

        self.model.complete = complete
        result = self.ask(question=f"现场设备检查和{subject}由谁先审？")
        self.assertEqual((result["status"], result["scope"]["project_ids"]), ("answered", [self.a]))
        run = self.qa.run(self.admin, result["run_id"])
        self.assertIn(first, {ref["source_id"] for ref in run["context_refs"]})
        self.assertTrue(all(trace["project_ids"] == [self.a] for trace in run["retrieval"]
                            if trace["stage"] == "retrieve"))

    def test_citation_verification_adds_only_an_authorized_followup_supporting_the_answer(self):
        decision = "决定仍由仓库主管审批设备入库。"
        followup = "办理时，设备入库审批由仓库主管签署。"
        self.model.project = self.a
        self.model.kinds = {decision: "decision"}
        data = {"kind": "meeting", "filename": "intake.json", "project_ids": [self.a],
                "content": json.dumps({"minutes": [{"id": "decision", "text": decision},
                                                   {"id": "followup", "text": followup}]}),
                "record_provenance": {"decision": {"author_id": self.admin["id"],
                                                     "occurred_at": datetime.now(timezone.utc).isoformat()}}}
        submit = self.client.post("/api/v1/containers", headers=self.headers, json=data)
        self.assertEqual(submit.status_code, 202)
        rule = "库存管理原始手册规定，设备入库审批由仓库主管签署。"
        document = self.client.post("/api/v1/containers", headers=self.headers, json={
            "kind": "document", "filename": "rules.txt", "project_ids": [self.a], "content": rule,
        })
        self.assertEqual(document.status_code, 202)
        unrelated = self.source(self.a, "设备报废由财务审批。")
        self.drain()
        original = self.model.complete

        def complete(task, payload):
            if task == "verify_implementation_citations":
                candidates = payload["candidates"]
                self.assertEqual(len(candidates), 2)
                self.assertTrue(any(followup in row["text"] for row in candidates))
                self.assertTrue(any(rule in row["text"] for row in candidates))
                self.assertFalse(any(row["source_id"] == unrelated for row in candidates))
                return {"citation_ids": [*[row["id"] for row in candidates], "unseen-source:1"]}
            return original(task, payload)

        self.model.complete = complete
        result = self.ask(question="甲项目设备入库实际按谁审批？")
        self.assertEqual(result["status"], "answered")
        self.assertEqual(len(result["citations"]), 3)
        self.assertEqual(len([item for item in result["citations"] if item.get("change_evidence", {}).get("kind")
                              == "owner_decision"]), 1)
        self.assertTrue(any("followup" in item["locator"] for item in result["citations"]))
        self.assertFalse(any(item["source_id"] == unrelated for item in result["citations"]))

    def test_answer_parts_bind_each_claim_and_review_can_select_better_support(self):
        values = [
            ("登记", "线上申请走资产登记系统。"),
            ("转述", "群内转述：资产审批由值班经理负责。"),
            ("原文", "资产流程：线上申请由值班经理审批。"),
        ]
        sources = {key: self.source(self.a, value) for key, value in values}
        hidden = self.source(self.b, "乙项目的资产审批由采购组负责。")
        self.drain()
        original = self.model.complete
        reviewed = []

        def complete(task, payload):
            if task == "respond":
                self.assertTrue(payload["cite_per_part"])
                by_source = {row["source_id"]: row["id"] for row in payload["evidence"]}
                self.assertNotIn(hidden, by_source)
                return {"status": "answered", "answer": None, "answer_parts": [
                    {"text": "通过资产登记系统申请。", "citation_ids": [by_source[sources["登记"]]]},
                    {"text": "由值班经理审批。", "citation_ids": [by_source[sources["转述"]]]},
                ]}
            if task == "review_answer_citations":
                reviewed.append(payload)
                return {"parts": [
                    {"part_index": 0, "citation_ids": ["unseen:1"]},
                    {"part_index": 1, "citation_ids": [f'{sources["原文"]}:1']},
                ]}
            return original(task, payload)

        self.model.complete = complete
        body = {"question": "甲项目资产怎么登记？找谁审批？"}
        result = self.ask(headers=self.auth(self.member), **body)
        self.assertEqual(result["answer"], "通过资产登记系统申请。\n\n由值班经理审批。")
        self.assertEqual([row["source_id"] for row in result["citations"]], [sources["登记"], sources["原文"]])
        self.assertEqual(len(reviewed), 1)
        seen = {row["source_id"] for row in reviewed[0]["evidence"]}
        self.assertEqual(seen, set(sources.values()))
        run = self.qa.run(self.member, result["run_id"])
        self.assertEqual(run["answer_parts"], [
            {"text": "通过资产登记系统申请。", "citation_ids": [f'{sources["登记"]}:1']},
            {"text": "由值班经理审批。", "citation_ids": [f'{sources["原文"]}:1']},
        ])

        def unavailable(task, payload):
            if task == "review_answer_citations":
                raise ModelRequestError(task, "http_503", 3)
            return complete(task, payload)

        self.model.complete = unavailable
        result = self.ask(headers=self.auth(self.member), include_steps=True, **body)
        self.assertEqual(result["status"], "answered")
        self.assertEqual([row["source_id"] for row in result["citations"]], [sources["登记"], sources["转述"]])
        self.assertEqual(result["processing_steps"][-1],
                         {"stage": "citation_verification", "status": "unavailable"})

        def ungrounded(task, payload):
            if task == "respond":
                return {"status": "answered", "answer_parts": [{"text": "审批人是甲。", "citation_ids": ["unseen:1"]}]}
            return complete(task, payload)

        self.model.complete = ungrounded
        response = self.client.post("/api/v1/qa/ask", headers=self.auth(self.member), json=body)
        self.assertEqual((response.status_code, response.json()["code"]), (502, "invalid_model_output"))

    def test_insufficient_answer_accepts_text_in_parts_without_retry(self):
        self.source(self.a, "设备领用预算上限仍未记录。")
        self.drain()
        original = self.model.complete
        calls = []

        def complete(task, data):
            if task == "respond":
                calls.append(task)
                return {"status": "insufficient_evidence", "answer_parts": [
                    {"text": "可见资料未记录预算上限。", "citation_ids": []},
                ]}
            return original(task, data)

        self.model.complete = complete
        body = self.ask(question="甲项目设备领用上限是多少？")
        self.assertEqual((body["status"], body["answer"]), ("insufficient_evidence", "可见资料未记录预算上限。"))
        self.assertEqual(calls, ["respond"])

    def test_empty_draft_retries_once_and_persistent_invalid_ids_return_visible_refs(self):
        source = self.source(self.a, "设备领用由仓管登记。")
        hidden = self.source(self.b, "设备领用由财务登记。")
        self.drain()
        original = self.model.complete
        calls = []
        mode = "recover"

        def complete(task, data):
            if task != "respond":
                return original(task, data)
            calls.append(data)
            if mode == "invalid":
                return {"status": "answered", "answer": "错误片段。", "citation_ids": [f"{hidden}:1"]}
            if "repair_reason" not in data:
                return {"status": "answered", "answer": ""}
            return {"status": "answered", "answer": "设备由仓管登记。", "citation_ids": [f"{source}:1"]}

        self.model.complete = complete
        headers = self.auth(self.member)
        question = "甲项目设备领用由谁登记？"
        body = self.ask(headers=headers, question=question)
        self.assertEqual(body["answer"], "设备由仓管登记。")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["evidence"], calls[1]["evidence"])
        self.assertEqual(calls[1]["repair_reason"], "empty_answer")

        mode = "invalid"
        calls.clear()
        response = self.client.post("/api/v1/qa/ask", headers=headers, json={"question": question})
        self.assertEqual(response.status_code, 502)
        error = response.json()
        self.assertEqual(error["code"], "invalid_model_output")
        self.assertEqual([row["source_id"] for row in error["evidence"]], [source])
        self.assertEqual(self.qa.run(self.member, error["run_id"])["failure"]["attempts"], 2)
        self.assertEqual(len(calls), 2)
        self.assertNotIn(hidden, response.text)

    def test_part_review_preserves_original_project_and_pending_authority(self):
        rows = [
            {"id": "pending", "applicable_project_ids": [self.a], "knowledge_version_id": None},
            {"id": "published", "applicable_project_ids": [self.a], "knowledge_version_id": "v1"},
            {"id": "decision", "applicable_project_ids": [self.a], "knowledge_version_id": None,
             "change_evidence": {"kind": "owner_decision", "owner_verified": True}},
            {"id": "local", "applicable_project_ids": [self.a], "knowledge_version_id": None},
            {"id": "neighbor", "applicable_project_ids": [self.b], "knowledge_version_id": None},
        ]
        draft = Draft.model_validate({"status": "pending_confirmation", "answer_parts": [
            {"text": "甲项目本轮仍有冲突待确认。", "citation_ids": ["pending", "published"]},
            {"text": "甲项目此前已确认相关安排。", "citation_ids": ["decision"]},
        ]})
        draft = draft.with_parts(draft.answer_parts)
        timestamp = datetime.now(timezone.utc).timestamp()
        state = {"actor": self.admin, "projects": [self.a, self.b], "question": "规则的冲突处理进展如何？",
                 "intent": "conflict", "snapshot": (1, timestamp), "now": timestamp, "search_first": True,
                 "evidence": rows, "pending_ids": ["pending"], "model_metrics": {"calls": 0, "usage": {}}}
        self.qa.retriever.evidence_visible = lambda *_args, **_kwargs: True

        def review(task, payload):
            self.assertEqual(task, "review_answer_citations")
            self.assertEqual(payload["status"], "pending_confirmation")
            return {"parts": [
                {"part_index": 0, "citation_ids": ["local"]},
                {"part_index": 1, "citation_ids": ["decision", "neighbor"]},
            ]}

        self.model.complete = review
        reviewed = self.qa._review_answer_citations(state, draft)["draft"]
        self.assertEqual(reviewed, draft)
        self.assertEqual(state["model_metrics"]["calls"], 1)

    def test_answer_review_can_fill_requested_details_and_prune_unrelated_prose(self):
        primary = self.source(self.a, "平台迁移的自有容量是80台，对照集群容量是110台。")
        policy = self.source(self.a, "平台迁移本周起分两批执行。")
        unrelated = self.source(self.a, "平台迁移简报没有列出采购预算。")
        self.drain()
        original = self.model.complete

        def complete(task, payload):
            if task == "respond":
                by_source = {row["source_id"]: row["id"] for row in payload["evidence"]}
                return {"status": "answered", "answer_parts": [
                    {"text": "自有容量80台。", "citation_ids": [by_source[primary]]},
                    {"text": "本周起分两批执行。", "citation_ids": [by_source[policy]]},
                    {"text": "简报未列采购预算。", "citation_ids": [by_source[unrelated]]},
                ]}
            if task == "review_answer_citations":
                return {"parts": [
                    {"part_index": 0, "text": "自有容量80台，对照集群110台。", "citation_ids": [f"{primary}:1"]},
                    {"part_index": 1, "text": "未验证的执行安排。", "citation_ids": ["unseen:1"]},
                    {"part_index": 2, "omit": True},
                ]}
            return original(task, payload)

        self.model.complete = complete
        result = self.ask(question="甲项目平台迁移的容量对照值和执行批次分别是什么？")
        self.assertEqual(result["answer"], "自有容量80台，对照集群110台。\n\n本周起分两批执行。")
        self.assertEqual({row["source_id"] for row in result["citations"]}, {primary, policy})

    def test_verifier_downgrades_a_missing_required_value_without_repeating_the_search(self):
        source = self.source(self.a, "设备试运行先由安全员登记；新预算额度尚无记录。")
        self.source(self.b, "乙项目的设备试运行预算为100万元。")
        self.drain()
        original = self.model.complete
        requested = "新预算额度是多少"
        reviews = []

        def complete(task, data):
            if task == "respond":
                chunks = [row["id"] for row in data["evidence"] if row["source_id"] == source]
                self.assertEqual(len(data["evidence"]), 1)
                return {"status": "answered", "answer_parts": [
                    {"text": "先由安全员登记。", "citation_ids": chunks},
                ]}
            if task == "review_answer_citations":
                reviews.append(task)
                return {"parts": [], "requirements": [
                    {"question_span": requested, "verdict": "missing", "citation_ids": []},
                    {"question_span": "没有问过的问题", "verdict": "missing", "citation_ids": []},
                ], "followup_query": "设备试运行新版预算额度是多少？"}
            return original(task, data)

        self.model.complete = complete
        result = self.ask(question=f"甲项目设备试运行由谁登记，{requested}？")
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertIn("先由安全员登记", result["answer"])
        run = self.qa.run(self.admin, result["run_id"])
        self.assertEqual(run["unanswered_question_parts"], [requested])
        self.assertNotIn("retry_from_status", run)
        self.assertEqual(len(reviews), 1)
        queries = {row["query"] for row in run["retrieval"] if row.get("stage") == "retrieve"}
        self.assertEqual(len(queries), 1)

    def test_records_review_can_add_a_cited_fact_and_keep_dates_after_rewriting(self):
        first = self.source(self.a, "2024年1月2日，设备领取开启电子登记。")
        second = self.source(self.a, "2024年2月3日，部署了设备归还提醒。")
        self.source(self.b, "2023年1月2日，乙项目关闭了归还提醒。")
        self.drain()
        original = self.model.complete
        question = "甲项目何时开启领取电子登记，何时部署归还提醒？"

        def complete(task, data):
            if task == "respond":
                return {"status": "answered", "answer_parts": [
                    {"text": "领取开启电子登记。", "citation_ids": [f"{first}:1"]},
                ]}
            if task == "review_answer_citations":
                self.assertTrue(data["include_timeline"])
                return {"parts": [{"part_index": 0, "text": "设备领取开启电子登记。",
                                   "time_quote": "2024年1月2日", "citation_ids": [f"{first}:1"]}],
                        "additions": [
                            {"question_span": "何时部署归还提醒", "text": "部署了设备归还提醒。",
                             "time_quote": "2024年2月3日", "citation_ids": [f"{second}:1"]},
                            {"question_span": "何时部署归还提醒", "text": "这样处理另外一项。",
                             "citation_ids": ["unseen:1"]},
                            {"question_span": "何时开启领取电子登记", "text": "领取电子登记已启用。",
                             "citation_ids": [f"{first}:1"]},
                            {"question_span": "联系电话", "text": "一个无关事实。",
                             "citation_ids": [f"{first}:1"]},
                        ]}
            return original(task, data)

        self.model.complete = complete
        result = self.ask(question=question, scope_project_ids=[self.a], evidence_mode="records", include_timeline=True)
        self.assertEqual(result["answer"], "设备领取开启电子登记。\n\n部署了设备归还提醒。")
        self.assertEqual(result["timeline"], [
            {"time": "2024-01-02", "time_source": "source_text", "fact": "设备领取开启电子登记。",
             "citation_ids": [f"{first}:1"]},
            {"time": "2024-02-03", "time_source": "source_text", "fact": "部署了设备归还提醒。",
             "citation_ids": [f"{second}:1"]},
        ])

    def test_records_review_corrects_the_supported_part_of_an_insufficient_answer(self):
        source = self.source(self.a, "设备归还后由值班主管签字。")
        self.drain()
        original = self.model.complete

        def complete(task, data):
            if task == "respond":
                return {"status": "insufficient_evidence", "answer_parts": [
                    {"text": "归还后需要签字。", "citation_ids": [f"{source}:1"]},
                    {"text": "尚未找到罚款金额。", "citation_ids": []},
                ]}
            if task == "review_answer_citations":
                return {"parts": [{"part_index": 0, "text": "归还后由值班主管签字。",
                                   "citation_ids": [f"{source}:1"]}]}
            return original(task, data)

        self.model.complete = complete
        result = self.ask(question="甲项目设备归还谁签字，逾期罚款是多少？",
                          scope_project_ids=[self.a], evidence_mode="records")
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["answer"], "归还后由值班主管签字。\n\n尚未找到罚款金额。")
    def test_inherited_shared_and_unprobed_ids_cannot_establish_a_direct_project_match(self):
        self.store.queue_import(self.admin, "shared", "safety.txt", "公司每周统一做设备巡检。",
                                [], "project", "test", applies_to=[self.a, "shared"])
        self.source(self.b, "运营日报每天登记。")
        self.drain()
        original = self.model.complete

        def complete(task, data):
            if task == "select_projects":
                row = next(row for row in data["evidence"] if row["probe_project_id"] == self.a)
                self.assertEqual(row["project_id"], "shared")
                return {"action": "select", "project_ids": [self.a],
                        "direct_evidence": {self.a: [row["id"]], "unavailable": ["missing"]}}
            return original(task, data)

        self.model.complete = complete
        result = self.ask(question="具体设备检修预算是多少？")
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(self.model.calls[-1][1]["evidence"], [])

    def test_unrecognized_route_action_keeps_only_verified_direct_scope(self):
        shared = self.source("shared", "公司食堂统一使用员工卡结算。")
        self.source(self.a, "项目活动餐券须交指定人员签收。")
        self.drain()
        original = self.model.complete

        def complete(task, data):
            if task == "select_projects":
                row = next(row for row in data["evidence"] if row["source_id"] == shared)
                return {"action": "team_shared", "scope_reference": "general_policy", "project_ids": [self.a],
                        "direct_evidence": {"shared": [row["id"]]}}
            return original(task, data)

        self.model.complete = complete
        result = self.ask(question="公司食堂怎么结算？")
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["scope"], {"kind": "team_shared"})
        self.assertEqual([item["source_id"] for item in result["citations"]], [shared])

    def test_current_answer_does_not_expose_unapproved_proposals(self):
        procedure = "设备领用须先登记，再由保管员核对。"
        proposal = "建议将设备领用登记改成交回后补录。"
        self.source(self.a, procedure)
        self.model.project = self.a
        self.model.kinds = {proposal: "proposal"}
        response = self.client.post("/api/v1/containers", headers=self.headers, json={
            "kind": "meeting", "filename": "materials.json", "project_ids": [self.a],
            "content": json.dumps({"minutes": [{"id": "proposal", "text": proposal}]}),
        })
        self.assertEqual(response.status_code, 202)
        self.drain()
        result = self.ask(question="甲项目现在的设备领用流程是什么？")
        self.assertEqual(result["status"], "answered")
        self.assertFalse(any(proposal in row["text"] for row in self.model.calls[-1][1]["evidence"]))
        self.model.intent = "discussion"
        self.ask(question="甲项目对设备领用提出过哪些建议？")
        self.assertTrue(any(proposal in row["text"] for row in self.model.calls[-1][1]["evidence"]))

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

    def test_settled_restatement_requires_same_matter_and_non_owner_pending(self):
        def change(key, project, kind, at, *, owner=False, matter=None):
            entry = {"id": key, "source_id": key, "project_id": project,
                     "change_evidence": {"kind": kind, "occurred_at": at, "owner_verified": owner}}
            if matter is not None:
                entry["matter_id"] = matter
            return entry

        earlier = change("d1", self.a, "owner_decision", 10, owner=True, matter="m1")
        later_non_owner = change("p1", self.a, "suspected_rule_change", 20, owner=False, matter="m1")
        later_owner = change("p2", self.a, "suspected_rule_change", 20, owner=True, matter="m1")
        other_matter = change("p3", self.a, "suspected_rule_change", 20, owner=False, matter="m2")
        no_matter = change("p4", self.a, "suspected_rule_change", 20, owner=False)
        cross_project = change("d2", self.b, "owner_decision", 10, owner=True, matter="m1")
        unverified = change("d3", self.a, "owner_decision", 10, owner=False, matter="m1")
        evidence = {row["id"]: row for row in (earlier, later_non_owner, later_owner, other_matter,
                                               no_matter, cross_project, unverified)}

        # Valid same-matter settled restatement suppresses the stale non-Owner pending record.
        selected, removed = AnswerService._resolve_changes(
            [later_non_owner], evidence, [],
            settled_restatements=[Resolution(pending_id="p1", resolver_id="d1")],
        )
        self.assertEqual(selected, [earlier])
        self.assertEqual(removed, {"p1"})

        # Guard checks: Owner reopening, different/missing matter, cross-project, or unverified resolver are rejected.
        for pending, resolver_id in (
            (later_owner, "d1"),
            (other_matter, "d1"),
            (no_matter, "d1"),
            (later_non_owner, "d2"),
            (later_non_owner, "d3"),
        ):
            selected, removed = AnswerService._resolve_changes(
                [pending], evidence, [],
                settled_restatements=[Resolution(pending_id=pending["id"], resolver_id=resolver_id)],
            )
            self.assertEqual(selected, [pending])
            self.assertEqual(removed, set())

    def test_earlier_same_matter_decision_surfaces_for_assessment_without_auto_resolving(self):
        self.model.project = self.a
        opening = "提议把专项预算改成按季度统筹。"
        decision = "专项预算正式拍板继续单独核算，不做季度统筹。"
        restatement = "有人还在反复提议按季度统筹，和现行专项预算口径有冲突，待确认。"
        self.model.kinds = {opening: "proposal", decision: "decision", restatement: "suspected_rule_change"}
        original_json = self.model.complete_json

        def complete_json(task, instructions, data, *, max_tokens):
            if task == "link_matter":
                return {"action": "link", "matter_id": data["candidates"][0]["id"]}, {}
            return original_json(task, instructions, data, max_tokens=max_tokens)

        self.model.complete_json = complete_json
        with self.store.database.connect() as conn:
            granted = conn.execute("SELECT MAX(observed_at) FROM membership_history").fetchone()[0]
        at = datetime.fromtimestamp(granted, timezone.utc) + timedelta(milliseconds=1)
        submitted = self.client.post("/api/v1/containers", headers=self.headers, json={
            "kind": "chat", "filename": "budget-chat.json", "project_ids": [self.a],
            "reader_ids": [self.admin["id"], self.member["id"]],
            "content": json.dumps({"messages": [
                {"id": "q0", "text": opening},
                {"id": "d", "text": decision},
                {"id": "p", "text": restatement},
            ]}),
            "record_provenance": {
                "q0": {"author_id": self.member["id"], "occurred_at": at.isoformat()},
                "d": {"author_id": self.admin["id"], "occurred_at": (at + timedelta(milliseconds=2)).isoformat()},
                "p": {"author_id": self.member["id"], "occurred_at": (at + timedelta(milliseconds=5)).isoformat()},
            },
        })
        self.assertEqual(submitted.status_code, 202, submitted.text)
        self.source(self.a, "现行方案未规定季度统筹方式。")
        self.drain()
        while self.app.state.matters.process_next():
            pass

        changes, _ = self.qa.retriever.search(self.admin, [self.a], "专项预算季度统筹", channel="pending_changes")
        pending_row = next(row for row in changes if restatement in row["text"])
        decision_row = next(row for row in changes if decision in row["text"])
        self.assertEqual(pending_row["matter_id"], decision_row["matter_id"])
        self.assertNotIn("resolution_ids", pending_row)

        original_complete = self.model.complete
        suppress = {"enabled": True}

        def complete(task, data):
            if task != "assess_changes":
                return original_complete(task, data)
            self.model.calls.append((task, data))
            ids = {text: row["id"] for row in data["evidence"] for text in (decision, restatement) if text in row["text"]}
            self.assertIn(decision, ids)
            self.assertIn(restatement, ids)
            if suppress["enabled"]:
                return {
                    "relevant_pending_ids": [ids[restatement]],
                    "settled_restatements": [{"pending_id": ids[restatement], "resolver_id": ids[decision]}],
                }
            return {"relevant_pending_ids": [ids[restatement]]}

        self.model.complete = complete
        answered = self.ask(question="现行方案是否规定专项预算季度统筹？")
        self.assertEqual(answered["status"], "answered")
        self.assertIn("继续单独核算", answered["answer"])
        respond_evidence = self.model.calls[-1][1]["evidence"]
        self.assertFalse(any(restatement in row["text"] for row in respond_evidence))
        self.assertTrue(any(decision in row["text"] for row in respond_evidence))
        self.assertTrue(all("matter_id" not in row and "matter_state" not in row for row in respond_evidence))

        suppress["enabled"] = False
        pending_ans = self.ask(question="现行方案是否规定专项预算季度统筹？")
        self.assertEqual(pending_ans["status"], "pending_confirmation")

    def test_projected_fact_exposes_occurred_at_cst_in_respond_evidence(self):
        self.model.project = self.a
        fact = "专项设备巡检须由值班组在每日班前登记。"
        with self.store.database.connect() as conn:
            granted = conn.execute("SELECT MAX(observed_at) FROM membership_history").fetchone()[0]
        at = datetime.fromtimestamp(granted, timezone.utc) + timedelta(milliseconds=1)
        submitted = self.client.post("/api/v1/containers", headers=self.headers, json={
            "kind": "meeting", "filename": "ops-meeting.json", "project_ids": [self.a],
            "reader_ids": [self.admin["id"]],
            "content": json.dumps({"minutes": [{"id": "f1", "text": fact}]}),
            "record_provenance": {"f1": {"author_id": self.admin["id"], "occurred_at": at.isoformat()}},
        })
        self.assertEqual(submitted.status_code, 202, submitted.text)
        self.drain()
        answer = self.ask(question="专项设备巡检怎么登记？")
        self.assertEqual(answer["status"], "answered")
        respond_evidence = self.model.calls[-1][1]["evidence"]
        row = next(item for item in respond_evidence if fact in item["text"])
        self.assertIn("occurred_at_cst", row)
        self.assertTrue(row["occurred_at_cst"].endswith("+08:00"))
        self.assertNotIn("record_occurred_at", row)

    def test_unique_direct_shared_standard_is_not_overridden_by_underspecified_plausible_alternatives(self):
        shared = self.source("shared", "设施预订需满足可用状态且状态按待确认到已完成流转。")
        proj_a = self.source(self.a, "甲项目讨论中提到参考设施状态登记设备。")
        proj_b = self.source(self.b, "乙项目讨论中提到空调不并入设施预订系统。")
        self.drain()
        original = self.model.complete

        def complete(task, data):
            if task != "select_projects":
                return original(task, data)
            self.model.calls.append((task, data))
            by_source = {row["source_id"]: row["id"] for row in data["evidence"]
                         if row["project_id"] == row["probe_project_id"]}
            return {
                "action": "select", "project_ids": ["shared"], "scope_reference": "underspecified",
                "direct_evidence": {"shared": [by_source[shared]]},
                "plausible_evidence": {self.a: [by_source[proj_a]], self.b: [by_source[proj_b]]},
            }

        self.model.complete = complete
        answer = self.ask(question="咱们预订设施时有什么条件和状态流转？")
        self.assertEqual(answer["status"], "answered")
        self.assertEqual(answer["scope"], {"kind": "team_shared"})
        self.assertEqual({item["source_id"] for item in answer["citations"]}, {shared})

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

    def test_records_missing_requirements_can_trigger_one_same_scope_supplement(self):
        first = self.source(self.a, "甲项目设备归还要填写交接单。")
        extra = self.source(self.a, "甲项目设备归还后由值班主管签字。")
        self.source(self.b, "乙项目设备归还后由财务负责人签字。")
        self.drain()
        question = "甲项目设备归还要填什么单，归还后由谁签字？"
        missing = "归还后由谁签字"
        complete = self.model.complete
        search = self.qa.retriever.search

        def lookup(actor, projects, query, **kwargs):
            evidence, trace = search(actor, projects, query, **kwargs)
            if query == question:
                evidence = [item for item in evidence if item["source_id"] != extra]
            return evidence, trace

        def model(task, data):
            if task == "respond":
                self.model.calls.append((task, data))
                sources = {row["source_id"]: row for row in data["evidence"]}
                parts = [{"text": sources[source]["text"], "citation_ids": [sources[source]["id"]]}
                         for source in (first, extra) if source in sources]
                return {"status": "answered", "answer_parts": parts}
            if task == "review_answer_citations":
                self.model.calls.append((task, data))
                return {"parts": [], "requirements": [
                    {"question_span": missing, "verdict": "missing", "citation_ids": []},
                ] if len(data["parts"]) == 1 else []}
            return complete(task, data)

        with (patch.object(self.model, "complete", side_effect=model),
              patch.object(self.qa.retriever, "search", side_effect=lookup) as searches):
            result = self.ask(question=question, evidence_mode="records", include_steps=True)

        self.assertEqual(result["status"], "answered")
        self.assertEqual({item["source_id"] for item in result["citations"]}, {first, extra})
        self.assertEqual([task for task, _ in self.model.calls][-4:],
                         ["respond", "review_answer_citations", "respond", "review_answer_citations"])
        self.assertTrue([data for task, data in self.model.calls if task == "respond"][-1]["supplemental_search_used"])
        self.assertEqual([call.args[1:3] for call in searches.call_args_list],
                         [([self.a], question), ([self.a], missing)])
        self.assertEqual(searches.call_args_list[0].kwargs["snapshot"], searches.call_args_list[1].kwargs["snapshot"])
        run = self.qa.run(self.admin, result["run_id"])
        self.assertEqual(run["retry_from_status"], "insufficient_evidence")
        self.assertEqual(run["retry_trigger"], "citation_verification")
        self.assertEqual(run["supplemental_outcome"], "context_updated")
        self.assertNotIn("unanswered_question_parts", run)

    def test_records_supplement_keeps_verified_partial_answer_when_context_unchanged(self):
        first = self.source(self.a, "甲项目设备归还要填写交接单。")
        self.drain()
        complete = self.model.complete
        missing = "谁负责签字"

        def model(task, data):
            if task == "respond":
                self.model.calls.append((task, data))
                evidence = data["evidence"][0]
                return {"status": "answered", "answer_parts": [
                    {"text": evidence["text"], "citation_ids": [evidence["id"]]},
                ]}
            if task == "review_answer_citations":
                self.model.calls.append((task, data))
                return {"parts": [], "requirements": [
                    {"question_span": missing, "verdict": "missing", "citation_ids": []},
                ]}
            return complete(task, data)

        with patch.object(self.model, "complete", side_effect=model):
            result = self.ask(question=f"甲项目设备归还要填什么单，{missing}？", evidence_mode="records", include_steps=True)
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertIn(missing, result["answer"])
        self.assertEqual({row["source_id"] for row in result["citations"]}, {first})
        self.assertEqual([task for task, _ in self.model.calls][-2:], ["respond", "review_answer_citations"])
        run = self.qa.run(self.admin, result["run_id"])
        self.assertEqual(run["retry_trigger"], "citation_verification")
        self.assertEqual(run["supplemental_outcome"], "unchanged_context")
        self.assertEqual(run["unanswered_question_parts"], [missing])
        self.assertIn({"stage": "answer_generation", "status": "skipped"}, result["processing_steps"])

    def test_records_complete_answer_has_no_supplement_or_extra_verification(self):
        first = self.source(self.a, "甲项目使用交接单。")
        self.drain()
        complete = self.model.complete

        def model(task, data):
            if task == "review_answer_citations":
                self.model.calls.append((task, data))
                return {"parts": [], "requirements": []}
            result = complete(task, data)
            if task == "respond":
                result["answer_parts"] = [{"text": result["answer"], "citation_ids": result["citation_ids"]}]
                result["followup_query"] = "  甲项目使用什么？ ! "
            return result

        with patch.object(self.model, "complete", side_effect=model):
            result = self.ask(question="甲项目使用什么？", evidence_mode="records", include_steps=True)
        self.assertEqual(result["status"], "answered")
        self.assertEqual({row["source_id"] for row in result["citations"]}, {first})
        self.assertEqual([task for task, _ in self.model.calls][-2:], ["respond", "review_answer_citations"])
        self.assertEqual([step["stage"] for step in result["processing_steps"]].count("supplemental_retrieval"), 0)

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

    def test_confirmed_current_workflow_is_not_blocked_by_distinct_future_details(self):
        baseline = "目前设备领用仍由当班主管登记，再交仓管发放。"
        decision = "设备领用的线上签批方向已经确认，细则另定，正式通知前继续按旧流程执行。"
        proposal = "设备领用建议改为线上签批，现行登记发放口径不一致，具体切换时间待审核。"
        current = self.source(self.a, baseline)
        self.model.project = self.a
        self.model.kinds = {decision: "decision", proposal: "suspected_rule_change"}
        now = datetime.now(timezone.utc)
        submit = self.client.post("/api/v1/containers", headers=self.headers, json={
            "kind": "meeting", "filename": "transition.json", "project_ids": [self.a],
            "content": json.dumps({"minutes": [{"id": "d", "text": decision}, {"id": "p", "text": proposal}]}),
            "record_provenance": {
                "d": {"author_id": self.admin["id"], "occurred_at": (now - timedelta(milliseconds=1)).isoformat()},
                "p": {"author_id": self.member["id"], "occurred_at": now.isoformat()},
            },
        })
        self.assertEqual(submit.status_code, 202, submit.text)
        self.drain()
        original = self.model.complete
        self.model.intent = "decision_and_rule"

        def complete(task, data):
            if task == "assess_changes":
                self.assertTrue(any(row["source_id"] == current for row in data["evidence"]))
                self.assertTrue(any(row.get("change_evidence", {}).get("kind") == "owner_decision"
                                    for row in data["evidence"]))
                blocking = data["pending_ids"] if "切换时间" in data["question"] else []
                return {"relevant_pending_ids": data["pending_ids"], "blocking_pending_ids": blocking}
            if task == "respond":
                if "切换时间" in data["question"]:
                    self.assertEqual(data["required_status"], "pending_confirmation")
                    self.assertTrue(any(proposal in row["text"] for row in data["evidence"]))
                else:
                    self.assertIsNone(data["required_status"])
                    self.assertFalse(any(proposal in row["text"] for row in data["evidence"]))
                    self.assertTrue(any(decision in row["text"] for row in data["evidence"]))
            return original(task, data)

        self.model.complete = complete
        self.assertEqual(self.ask(question="甲项目现在设备怎么领用，线上审批已经生效了吗？")["status"], "answered")
        self.assertEqual(self.ask(question="甲项目设备领用有争议的切换时间确认了吗？")["status"],
                         "pending_confirmation")

    def test_timeline_keeps_the_on_topic_proposal_and_later_decision_without_a_matter(self):
        proposal = "设备年检原提议交给仓管组办理。"
        decision = "设备年检确定交由安全组办理。"
        distraction = "另有提议把库存登记更换成纸质表。"
        self.model.project = self.a
        self.model.kinds = {proposal: "proposal", decision: "decision", distraction: "proposal"}
        self.model.intent = "discussion"
        now = datetime.now(timezone.utc)
        for key, text, kind, at in (("old", proposal, "meeting", now - timedelta(milliseconds=3)),
                                     ("new", decision, "chat", now - timedelta(milliseconds=2)),
                                     ("noise", distraction, "chat", now - timedelta(milliseconds=1))):
            key_name = "minutes" if kind == "meeting" else "messages"
            response = self.client.post("/api/v1/containers", headers=self.headers, json={
                "kind": kind, "filename": key + ".json", "project_ids": [self.a],
                "content": json.dumps({key_name: [{"id": key, "text": text}]}),
                "record_provenance": {key: {"author_id": self.admin["id"], "occurred_at": at.isoformat()}},
            })
            self.assertEqual(response.status_code, 202, response.text)
        self.drain()
        original = self.model.complete

        def complete(task, data):
            if task == "assess_changes":
                self.assertFalse(any(row.get("matter_id") for row in data["evidence"]))
                entries = {text: next(row["id"] for row in data["evidence"] if text in row["text"])
                           for text in (proposal, decision)}
                return {"relevant_pending_ids": [entries[proposal]], "blocking_pending_ids": [],
                        "resolutions": [{"pending_id": entries[proposal], "resolver_id": entries[decision]}]}
            if task == "respond":
                rows = data["evidence"]
                self.assertEqual(len(rows), 2)
                self.assertIn(proposal, rows[0]["text"])
                self.assertEqual(rows[0]["event_state"], "superseded")
                self.assertIn(decision, rows[1]["text"])
                self.assertEqual(rows[1]["source_kind"], "chat")
                self.assertTrue(rows[1]["change_evidence"]["owner_verified"])
                return {"status": "answered", "answer": "会上提出由仓管办理；会后负责人改为安全组。",
                        "citation_ids": [row["id"] for row in rows]}
            return original(task, data)

        self.model.complete = complete
        response = self.ask(question="甲项目设备年检会上怎么提的，会后又怎么定的？")
        self.assertEqual(response["status"], "answered")
        self.assertEqual(len(response["citations"]), 2)

    def test_record_mode_keeps_plain_documents_and_unconfirmed_external_records(self):
        baseline = "试运行设备领用由当班主管登记，再交仓管发放。"
        suggestion = "有人建议设备领用改为线上签批，切换时间还没定。"
        foreign = "设备领用限额五十件，仅供乙项目成员查看。"
        source = self.source(self.a, baseline)
        self.source(self.b, foreign)
        self.model.project = self.a
        self.model.kinds = {suggestion: "proposal"}
        self.model.intent = "current"
        loaded = self.client.post("/api/v1/containers", headers=self.headers, json={
            "kind": "chat", "filename": "讨论.json", "project_ids": [self.a],
            "reader_ids": [self.member["id"]],
            "content": json.dumps({"messages": [{"id": "record-1", "text": suggestion}]}),
        })
        self.assertEqual(loaded.status_code, 202, loaded.text)
        self.drain()
        original = self.model.complete

        def complete(task, data):
            if task == "assess_changes":
                raise AssertionError("fact listing must not invoke the governance assessment")
            if task == "respond":
                self.assertTrue(data["records_only"])
                self.assertEqual(data["primary_evidence_ids"], [])
                self.assertIsNone(data["required_status"])
                self.assertEqual(len(data["evidence"]), 2)
                rows = {row["source_id"]: row for row in data["evidence"]}
                chat = next(row for row in data["evidence"] if suggestion in row["text"])
                self.assertEqual(chat["change_evidence"]["kind"], "proposal")
                self.assertIn("原文记录 record-1", chat["locator"])
                return {"status": "answered", "answer": "文档记载由当班主管登记，群里有人建议改成线上签批。",
                        "citation_ids": [rows[source]["id"], chat["id"]]}
            return original(task, data)

        self.model.complete = complete
        headers = self.auth(self.member)
        body = {"question": "设备领用的文档与群聊各怎么说？", "scope_project_ids": [self.a],
                "evidence_mode": "records", "include_steps": True}
        response = self.ask(headers=headers, **body)
        self.assertEqual(response["status"], "answered")
        self.assertEqual({row["project_id"] for row in response["citations"]}, {self.a})
        run = self.qa.run(self.member, response["run_id"])
        self.assertEqual(run["evidence_mode"], "records")
        self.assertEqual(response["processing_steps"], run["processing_steps"])
        self.assertEqual(response["processing_steps"], [
            {"stage": "intent_recognition", "status": "completed", "intent": "current"},
            {"stage": "context_selection", "status": "completed", "project_count": 1},
            {"stage": "evidence_retrieval", "status": "completed", "evidence_count": 2},
            {"stage": "answer_generation", "status": "completed"},
            {"stage": "citation_verification", "status": "skipped"},
        ])
        other = self.client.get(f'/api/v1/runs/{response["run_id"]}', headers=self.headers)
        self.assertEqual(other.status_code, 404)
        default_view = self.ask(headers=headers, **{**body, "include_steps": False})
        self.assertNotIn("processing_steps", default_view)
        forbidden = self.client.post("/api/v1/qa/ask", headers=headers,
                                     json={**body, "scope_project_ids": [self.b]})
        self.assertEqual(forbidden.status_code, 404)

    def test_personal_records_separates_current_facts_from_proposals_and_can_show_history(self):
        baseline = "设备领用目前由当班主管登记。"
        proposal = "有人建议设备领用改为线上签批，切换时间还没定。"
        self.source(self.a, baseline)
        self.model.project = self.a
        self.model.kinds = {proposal: "proposal"}
        container = self.client.post("/api/v1/containers", headers=self.headers, json={
            "kind": "chat", "filename": "讨论.json", "project_ids": [self.a],
            "reader_ids": [self.member["id"]],
            "content": json.dumps({"messages": [{"id": "proposal", "text": proposal}]}),
        })
        self.assertEqual(container.status_code, 202, container.text)
        self.drain()

        headers = self.auth(self.member)
        response = self.ask(headers=headers, question="甲项目设备领用现在由谁登记？",
                            evidence_mode="records", include_steps=True)
        self.assertEqual(response["status"], "answered")
        evidence = self.model.calls[-1][1]["evidence"]
        self.assertTrue(any(baseline in row["text"] for row in evidence))
        self.assertFalse(any(proposal in row["text"] for row in evidence))
        self.assertIn("change_assessment", [step["stage"] for step in response["processing_steps"]])
        self.assertNotIn("assess_changes", [task for task, _ in self.model.calls])

        self.model.intent = "discussion"
        self.model.calls.clear()
        self.ask(headers=headers, question="甲项目设备领用在讨论中有哪些提议？", evidence_mode="records")
        evidence = self.model.calls[-1][1]["evidence"]
        self.assertTrue(any(proposal in row["text"] and row["change_evidence"]["kind"] == "proposal"
                            for row in evidence))
        self.assertNotIn("assess_changes", [task for task, _ in self.model.calls])

    def test_personal_records_assesses_relevant_unresolved_conflicts(self):
        self.source(self.a, "设备领用先由库管登记。")
        dispute = "设备领用由库管还是安全组登记，会议和群里的口径对不上，仍待确认。"
        self.model.project = self.a
        self.model.kinds = {dispute: "suspected_rule_change"}
        self.model.intent = "conflict"
        container = self.client.post("/api/v1/containers", headers=self.headers, json={
            "kind": "chat", "filename": "核对.json", "project_ids": [self.a],
            "reader_ids": [self.member["id"]],
            "content": json.dumps({"messages": [{"id": "dispute", "text": dispute}]}),
        })
        self.assertEqual(container.status_code, 202, container.text)
        self.drain()
        response = self.ask(headers=self.auth(self.member), question="甲项目设备领用登记的冲突解决了吗？",
                            evidence_mode="records", include_steps=True)
        self.assertEqual(response["status"], "pending_confirmation")
        calls = [data for task, data in self.model.calls if task == "assess_changes"]
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0]["records_only"])
        self.assertTrue(self.model.calls[-1][1]["pending_ids"])

    def test_requested_timeline_uses_cited_record_time_and_verbatim_dates(self):
        documented = "2024年1月2日，设备领用开始使用电子登记表。"
        stated = "会后会上线独立的设备领用查询入口。"
        undated = "提议为设备领用增加消息提醒。"
        self.source(self.a, documented)
        self.source(self.b, "2023-01-01 乙项目已限制设备领用。")
        self.model.project = self.a
        self.model.kinds = {stated: "fact", undated: "proposal"}
        recorded_at = "2024-01-04T16:30:00+08:00"
        container = self.client.post("/api/v1/containers", headers=self.headers, json={
            "kind": "chat", "filename": "领用记录.json", "project_ids": [self.a],
            "reader_ids": [self.member["id"]],
            "content": json.dumps({"messages": [{"id": "timed", "text": stated},
                                                {"id": "undated", "text": undated}]}),
            "record_provenance": {"timed": {"author_id": self.admin["id"], "occurred_at": recorded_at}},
        })
        self.assertEqual(container.status_code, 202, container.text)
        self.drain()
        original = self.model.complete
        citation_ids = {}

        def complete(task, data):
            if task == "respond":
                self.assertEqual(len(data["evidence"]), 3)
                for text in (documented, stated, undated):
                    row = next(row for row in data["evidence"] if text in row["text"])
                    citation_ids[text] = row["id"]
                    if text == undated:
                        self.assertNotIn("occurred_at_cst", row)
                self.assertTrue(data["include_timeline"])
                return {"status": "answered", "answer_parts": [
                    {"text": "记录提及新的查询入口。", "citation_ids": [citation_ids[stated]]},
                    {"text": "记录里有人提议增加提醒。", "time_quote": "2024年1月2日",
                     "citation_ids": [citation_ids[undated]]},
                    {"text": "设备领用使用电子登记表。", "time_quote": "2024年1月2日",
                     "citation_ids": [citation_ids[documented]]},
                    {"text": "材料没有说提醒何时落地。", "citation_ids": [citation_ids[undated]]},
                ]}
            if task == "review_answer_citations":
                self.assertTrue(all("time_quote" not in part for part in data["parts"]))
                return {"parts": [{"part_index": 3, "omit": True}]}
            return original(task, data)

        self.model.complete = complete
        response = self.ask(headers=self.auth(self.member), question="设备领用有哪些变化？",
                            scope_project_ids=[self.a], evidence_mode="records", include_timeline=True)
        self.assertEqual(response["timeline"], [
            {"time": "2024-01-02", "time_source": "source_text", "fact": "设备领用使用电子登记表。",
             "citation_ids": [citation_ids[documented]]},
            {"time": "2024-01-04T08:30:00+00:00", "time_source": "record_metadata", "fact": "记录提及新的查询入口。",
             "citation_ids": [citation_ids[stated]]},
            {"time": None, "time_source": None, "fact": "记录里有人提议增加提醒。",
             "citation_ids": [citation_ids[undated]]},
        ])
        run = self.qa.run(self.member, response["run_id"])
        self.assertEqual(response["timeline"], run["timeline"])
        self.assertTrue(all("time_quote" not in part for part in run["answer_parts"]))

    def test_timeline_recovers_one_explicit_date_from_revised_fact_and_cited_text(self):
        draft = Draft.model_validate({"status": "answered", "answer_parts": [
            {"text": "按规划，2025年6月1日启动。", "citation_ids": ["plan:1"]},
            {"text": "先在2025年6月1日准备，再在2025年6月2日启动。", "citation_ids": ["plan:1"]},
            {"text": "按规划，2024年6月1日启动。", "citation_ids": ["plan:1"]},
            {"text": "按规划，2025-06-03T09:30:00+08:00开始确认。", "citation_ids": ["plan:1"]},
        ]})
        timeline = build_timeline(draft, {"plan:1": {
            "text": "2025年6月1日准备，2025年6月2日启动，2025-06-03T09:30:00+08:00开始确认。",
        }})
        self.assertEqual([(item["time"], item["time_source"]) for item in timeline],
                         [("2025-06-01", "source_text"), ("2025-06-03T01:30:00+00:00", "source_text"),
                          (None, None), (None, None)])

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
        response = self.ask(container_id=room, include_steps=True, include_timeline=True)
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

        self.assertEqual(self.client.put(audience, json=roster, headers=self.headers).status_code, 200)
        original = self.model.complete
        respond_calls = []

        def complete(task, data):
            if task == "respond":
                respond_calls.append(task)
                self.assertIn(restricted, {row["source_id"] for row in data["evidence"]})
                return {"status": "answered", "answer": ""}
            return original(task, data)

        self.model.complete = complete
        failure = self.client.post("/api/v1/qa/ask", headers=self.headers,
                                   json={"container_id": room, "question": "审批口径？"})
        self.assertEqual(failure.status_code, 502)
        self.assertEqual(failure.json()["code"], "invalid_model_output")
        self.assertEqual(set(failure.json()), {"code", "request_id"})
        self.assertEqual(respond_calls, ["respond", "respond"])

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
