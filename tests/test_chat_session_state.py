import json
import os
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from harness.backend import create_app
from harness.backend.chat import Chat
from harness.backend.storage import Database
from harness.backend.store import StoreError
from harness.qa.providers import PROMPTS
from harness.qa.session_state import (
    derive_active_scope,
    extract_named_projects,
    match_project_selection,
    validate_session_state,
)


class FakeEmbeddings:
    name = "session-state-fixture"

    def embed(self, texts):
        return [[1.0] for _ in texts]


class ScriptedModel:
    name = "session-state-fixture"

    def __init__(self):
        self.calls = []
        self.handler = None

    def complete(self, task, payload):
        self.calls.append((task, payload))
        if self.handler is not None:
            handled = self.handler(task, payload)
            if handled is not None:
                return handled
        if task == "classify_request":
            return {"action": "work", "work_reason": "team_evidence"}
        if task == "contextualize_question":
            return {"action": "new", "query": ""}
        if task == "interpret":
            return {"intent": "current"}
        if task == "select_projects":
            return {"action": "insufficient", "project_ids": [], "scope_reference": "underspecified"}
        if task == "respond":
            evidence = payload.get("evidence") or []
            if not evidence:
                return {"status": payload.get("required_status") or "insufficient_evidence",
                        "answer": "现有资料不足以确定答案。", "citation_ids": []}
            return {
                "status": payload.get("required_status") or "answered",
                "answer_parts": [
                    {"text": item["text"].splitlines()[-1], "citation_ids": [item["id"]]}
                    for item in evidence[:2]
                ],
            }
        if task == "review_answer_citations":
            return {
                "parts": [
                    {"part_index": idx, "citation_ids": part["citation_ids"]}
                    for idx, part in enumerate(payload.get("parts", []))
                ],
                "requirements": [],
                "additions": [],
            }
        raise AssertionError(f"unexpected task: {task}")


class SessionStateUnitTests(unittest.TestCase):
    def setUp(self):
        self.catalog = [
            {"id": "p618", "name": "618 大促上线", "aliases": ["618项目", "618大促"]},
            {"id": "pflag", "name": "旗舰店季度推广", "aliases": ["旗舰店"]},
            {"id": "pother", "name": "实体服务接口重构", "aliases": ["接口重构"]},
        ]

    def test_match_project_selection_single_multi_and_non_selection_sentences(self):
        self.assertEqual([p["id"] for p in match_project_selection("618 大促上线", self.catalog)], ["p618"])
        self.assertEqual([p["id"] for p in match_project_selection("查一下 618大促。", self.catalog)], ["p618"])
        self.assertEqual(
            [p["id"] for p in match_project_selection("对比 618 大促上线 和 旗舰店季度推广", self.catalog)],
            ["p618", "pflag"],
        )
        self.assertEqual(
            [p["id"] for p in match_project_selection("618项目、旗舰店", self.catalog)],
            ["p618", "pflag"],
        )
        # Full new questions mentioning a project name must NOT be misclassified as pure slot selection.
        self.assertEqual(match_project_selection("旗舰店季度推广的10月目标是多少？", self.catalog), [])
        self.assertEqual(match_project_selection("实体服务接口重构新增返回什么状态码？", self.catalog), [])
        self.assertEqual(match_project_selection("先不用了。", self.catalog), [])

        # Project names containing conjunctions ('与') or Chinese enumeration commas ('、') must NOT break.
        rich_catalog = [
            {"id": "p1", "name": "年中618促销与用户运营专项", "aliases": ["618专项"]},
            {"id": "p2", "name": "旗舰店季度推广与电商运营专项", "aliases": ["旗舰店专项"]},
            {"id": "p3", "name": "行政固资、物资采购与库存盘点专项", "aliases": ["行政固资"]},
        ]
        self.assertEqual(
            [p["id"] for p in match_project_selection(
                "对比 年中618促销与用户运营专项 和 旗舰店季度推广与电商运营专项", rich_catalog
            )],
            ["p1", "p2"],
        )
        self.assertEqual(
            [p["id"] for p in match_project_selection(
                "行政固资、物资采购与库存盘点专项、年中618促销与用户运营专项", rich_catalog
            )],
            ["p3", "p1"],
        )
        self.assertEqual(
            match_project_selection("年中618促销与用户运营专项的预算总额是多少？", rich_catalog),
            [],
        )

    def test_match_project_selection_respects_candidate_filter(self):
        self.assertEqual(
            match_project_selection("实体服务接口重构", self.catalog, candidate_project_ids=["p618", "pflag"]),
            [],
        )
        self.assertEqual(
            [p["id"] for p in match_project_selection("618 大促上线", self.catalog, candidate_project_ids=["p618", "pflag"])],
            ["p618"],
        )

    def test_match_project_selection_short_names_ordinals_and_ambiguity_guards(self):
        extended = [
            *self.catalog,
            {"id": "pbudget", "name": "大促预算与费控", "aliases": []},
        ]
        # Unique short names resolve deterministically.
        self.assertEqual([p["id"] for p in match_project_selection("618", extended)], ["p618"])
        self.assertEqual([p["id"] for p in match_project_selection("费控", extended)], ["pbudget"])
        self.assertEqual(
            [p["id"] for p in match_project_selection("对比 618 和 旗舰店", extended)],
            ["p618", "pflag"],
        )
        # Ambiguous substring ("大促" matches both 618大促上线 and 大促预算与费控) MUST NOT guess.
        self.assertEqual(match_project_selection("大促", extended), [])
        # Pure meta/confirmation words and full questions MUST NOT match.
        self.assertEqual(match_project_selection("是的", extended), [])
        self.assertEqual(match_project_selection("618的活动什么时候开始？", extended), [])
        # Ordered ordinal selection against displayed candidate_project_ids.
        self.assertEqual(
            [p["id"] for p in match_project_selection("1", extended, candidate_project_ids=["p618", "pflag"])],
            ["p618"],
        )
        self.assertEqual(
            [p["id"] for p in match_project_selection("第二个", extended, candidate_project_ids=["p618", "pflag"])],
            ["pflag"],
        )
        self.assertEqual(
            [p["id"] for p in match_project_selection("第1个和第2个", extended, candidate_project_ids=["p618", "pflag"])],
            ["p618", "pflag"],
        )
        self.assertEqual(
            match_project_selection("5", extended, candidate_project_ids=["p618", "pflag"]),
            [],
        )

    def test_extract_named_projects_anchors_unique_codes_without_date_false_positives(self):
        catalog = [
            {"id": "p618", "name": "618大促上线", "aliases": []},
            {"id": "pq2", "name": "Q2重点客户攻坚", "aliases": []},
            {"id": "p2025", "name": "2025年度平台升级", "aliases": []},
        ]
        self.assertEqual(extract_named_projects("618的满减券几点发？", catalog), {"p618"})
        self.assertEqual(extract_named_projects("Q2的签约目标是多少？", catalog), {"pq2"})
        # Calendar years and unit numbers must never trigger false project matching.
        self.assertEqual(extract_named_projects("2025年的整体计划是什么？", catalog), set())
        self.assertEqual(extract_named_projects("这个项目的活动什么时候开始？", catalog), set())
        # Duplicate anchor across two projects must stay unresolved.
        dup_catalog = [
            {"id": "p618a", "name": "618大促上线", "aliases": []},
            {"id": "p618b", "name": "618售后保障", "aliases": []},
        ]
        self.assertEqual(extract_named_projects("618的活动什么时候开始？", dup_catalog), set())

    def test_validate_session_state_resets_on_revocation_and_clears_stale_working_refs(self):
        state = {
            "version": 1,
            "phase": "grounded",
            "active_scope": derive_active_scope(["p618", "pflag"], ["shared", "p618", "pflag", "pother"]),
            "pending": {
                "kind": "project_scope",
                "run_id": "r1",
                "original_question": "预算是多少？",
                "candidate_project_ids": ["p618", "pflag"],
                "knowledge_at": None,
            },
            "working_refs": {
                "knowledge_revision": 10,
                "project_ids": ["p618", "pflag"],
                "chunk_ids": ["s1:0", "s2:0"],
                "source_ids": ["s1", "s2"],
            },
        }
        # Revision bump clears working_refs but preserves still-authorized active_scope.
        bumped, reason = validate_session_state(state, {"shared", "p618", "pflag", "pother"}, current_revision=11)
        self.assertIsNone(reason)
        self.assertIsNone(bumped["working_refs"])
        self.assertEqual(bumped["active_scope"]["project_ids"], ["p618", "pflag"])

        # Access revocation on one project in active_scope forces full rollback to idle.
        revoked, reason = validate_session_state(state, {"shared", "p618"}, current_revision=10)
        self.assertEqual(reason, "access_revoked")
        self.assertEqual(revoked["phase"], "idle")
        self.assertIsNone(revoked["active_scope"])
        self.assertIsNone(revoked["working_refs"])
        self.assertEqual(revoked["pending"]["candidate_project_ids"], ["p618"])


class ChatSessionFixture(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.model = ScriptedModel()
        app = create_app(self.root, qa_model=self.model, embedder=FakeEmbeddings())
        self.store = app.state.store
        self.qa = app.state.qa
        self.chat = Chat(self.store, self.qa)
        self.client = self.enterContext(TestClient(app))

        self.owner_token = self._account("owner")
        self.actor = self.store.authenticate(self.owner_token)
        self.team = self._call("POST", "/teams", expected=201, json={"name": "产品研发部", "description": "核心协作团队"})
        self.team_id = self.team["id"]
        self.p618 = self._create_project("618 大促上线", "grp-618")
        self.pflag = self._create_project("旗舰店季度推广", "grp-flagship")
        self.pother = self._create_project("实体服务接口重构", "grp-entity")

        self.s618 = self._ingest(self.p618, "618方案.md", "618 大促上线活动计划预算总额为 10000 元。")
        self.sflag = self._ingest(self.pflag, "旗舰店指标.md", "旗舰店季度推广预算为 5000 元，10 月目标 2 个活动。")
        self.sother = self._ingest(self.pother, "接口测试.md", "实体服务接口重构新增返回 201 Created。")

    def _account(self, name):
        email = f"{name}@example.com"
        self.store.create_user(email, "Password123!")
        return self.store.login(email, "Password123!")

    def _call(self, method, path, token=None, expected=200, **kwargs):
        response = self.client.request(
            method, "/api/v1" + path,
            headers={"Authorization": "Bearer " + (token or self.owner_token)}, **kwargs,
        )
        self.assertEqual(response.status_code, expected, response.text)
        return response.json() if response.content else None

    def _create_project(self, name, group_id):
        created = self._call("POST", f"/teams/{self.team_id}/projects", expected=201, json={
            "name": name,
            "description": name,
            "bound_group_ids": [group_id],
            "new_external_groups": [{
                "id": group_id,
                "platform": "feishu",
                "platformLabel": "飞书",
                "groupName": name + "群",
                "isMultiProject": False,
            }],
        })
        project_id = created["id"]
        with self.store.database.connect(write=True) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO memberships(user_id, project_id, role) VALUES (?, ?, 'owner')",
                (self.actor["id"], project_id),
            )
            self.store.database.bump_access_revision(conn)
        return project_id

    def _ingest(self, project_id, filename, content):
        source = self._call("POST", f"/projects/{project_id}/sources", expected=202, json={
            "filename": filename, "content": content, "visibility": "project",
        })
        while self.store.process_next():
            pass
        while self.qa.retriever.index_next():
            pass
        return source["id"]

    def _session_state(self, session_id, actor_id=None):
        with self.store.database.connect() as conn:
            row = conn.execute(
                "SELECT session_state FROM chat_sessions WHERE id = ? AND actor_id = ?",
                (session_id, actor_id or self.actor["id"]),
            ).fetchone()
        self.assertIsNotNone(row)
        return json.loads(row["session_state"]) if row["session_state"] else None

class ChatSessionStateIntegrationTests(ChatSessionFixture):
    def test_work_scope_clarification_resumes_on_single_project_without_deadlock(self):
        def handler(task, payload):
            if task == "classify_request" and payload["question"] == "这个项目的预算是多少？":
                return {"action": "clarify", "reply": "你指的是哪个项目？请告诉我项目名称。"}
            if task == "classify_request" and payload["question"] == "618 大促上线":
                raise AssertionError("deterministic project selection should bypass classify_request")
            return None

        self.model.handler = handler
        turn1 = self.chat.ask(self.actor, self.team_id, "s-single", "这个项目的预算是多少？", "req-1")
        self.assertEqual(turn1["status"], "clarify")
        state1 = self._session_state("s-single")
        self.assertEqual(state1["phase"], "awaiting_clarification")
        self.assertEqual(state1["pending"]["kind"], "work_scope")
        self.assertEqual(state1["pending"]["original_question"], "这个项目的预算是多少？")

        self.model.calls.clear()
        turn2 = self.chat.ask(self.actor, self.team_id, "s-single", "618 大促上线", "req-2")
        self.assertEqual(turn2["status"], "answered")
        self.assertEqual([c["source_id"] for c in turn2["citations"]], [self.s618])
        called_tasks = [task for task, _ in self.model.calls]
        self.assertNotIn("classify_request", called_tasks)
        self.assertNotIn("contextualize_question", called_tasks)

        state2 = self._session_state("s-single")
        self.assertEqual(state2["phase"], "grounded")
        self.assertEqual(state2["active_scope"], {"kind": "single", "project_ids": [self.p618]})
        self.assertIsNone(state2["pending"])
        self.assertEqual(state2["working_refs"]["project_ids"], [self.p618])
        self.assertEqual(state2["working_refs"]["source_ids"], [self.s618])

    def test_clarification_resumes_on_multi_project_selection_reply(self):
        def handler(task, payload):
            if task == "classify_request" and payload["question"] == "这几个项目的预算分别是多少？":
                return {"action": "clarify", "reply": "请说明你想查哪几个项目的预算。"}
            if task == "classify_request" and "对比" in payload["question"]:
                raise AssertionError("deterministic multi-project selection should bypass classify_request")
            return None

        self.model.handler = handler
        turn1 = self.chat.ask(self.actor, self.team_id, "s-multi", "这几个项目的预算分别是多少？", "req-m1")
        self.assertEqual(turn1["status"], "clarify")

        self.model.calls.clear()
        turn2 = self.chat.ask(self.actor, self.team_id, "s-multi", "对比 618 大促上线 和 旗舰店季度推广", "req-m2")
        self.assertEqual(turn2["status"], "answered")
        cited_sources = {c["source_id"] for c in turn2["citations"]}
        self.assertEqual(cited_sources, {self.s618, self.sflag})
        called_tasks = [task for task, _ in self.model.calls]
        self.assertNotIn("classify_request", called_tasks)
        self.assertNotIn("contextualize_question", called_tasks)

        state2 = self._session_state("s-multi")
        self.assertEqual(state2["phase"], "grounded")
        self.assertEqual(state2["active_scope"], {"kind": "multi", "project_ids": [self.p618, self.pflag]})
        self.assertIsNone(state2["pending"])

    def test_new_full_question_after_work_scope_clarification_does_not_merge_old_pending(self):
        def handler(task, payload):
            if task == "classify_request" and payload["question"] == "帮我看一下。":
                return {"action": "clarify", "reply": "你想查团队里的哪件事？"}
            if task == "classify_request":
                return {"action": "work", "work_reason": "team_evidence"}
            return None

        self.model.handler = handler
        turn1 = self.chat.ask(self.actor, self.team_id, "s-new", "帮我看一下。", "req-n1")
        self.assertEqual(turn1["status"], "clarify")

        self.model.calls.clear()
        question2 = "旗舰店季度推广的10月目标是多少？"
        turn2 = self.chat.ask(self.actor, self.team_id, "s-new", question2, "req-n2")
        self.assertEqual(turn2["status"], "answered")
        run2 = self.qa.run(self.actor, turn2["run_id"])
        self.assertNotIn("continued_from_run_id", run2)
        self.assertEqual(run2["retrieval"][0]["query"], question2)
        self.assertEqual(self._session_state("s-new")["active_scope"]["project_ids"], [self.pflag])

    def test_social_reply_preserves_grounded_state_while_cancellation_clears_pending(self):
        self.chat.ask(self.actor, self.team_id, "s-social", "618 大促上线的预算多少？", "req-s1")
        grounded = self._session_state("s-social")
        self.assertEqual(grounded["phase"], "grounded")

        self.model.handler = lambda task, payload: (
            {"action": "reply", "reply": "不客气！"} if task == "classify_request" else None
        )
        self.chat.ask(self.actor, self.team_id, "s-social", "谢谢", "req-s2")
        after_social = self._session_state("s-social")
        self.assertEqual(after_social, grounded)

        # In awaiting_clarification, a cancellation reply clears pending.
        self.model.handler = lambda task, payload: (
            {"action": "clarify", "reply": "你想查哪个项目？"}
            if task == "classify_request" and payload["question"] == "预算是多少？"
            else ({"action": "reply", "reply": "好的，先不查了。"} if task == "classify_request" else None)
        )
        self.chat.ask(self.actor, self.team_id, "s-cancel", "预算是多少？", "req-c1")
        self.assertEqual(self._session_state("s-cancel")["phase"], "awaiting_clarification")
        self.chat.ask(self.actor, self.team_id, "s-cancel", "先不用了。", "req-c2")
        after_cancel = self._session_state("s-cancel")
        self.assertEqual(after_cancel["phase"], "idle")
        self.assertIsNone(after_cancel["pending"])

    def test_revoking_project_access_forces_session_state_rollback(self):
        member_token = self._account("member")
        member_actor = self.store.authenticate(member_token)
        self._call("POST", "/teams/join", member_token, json={"invite_code": self.team["inviteCode"]})
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT OR REPLACE INTO memberships(user_id, project_id, role) VALUES (?, ?, 'member')",
                         (member_actor["id"], self.p618))
            conn.execute("INSERT OR REPLACE INTO memberships(user_id, project_id, role) VALUES (?, ?, 'member')",
                         (member_actor["id"], self.pflag))
            self.store.database.bump_access_revision(conn)

        self.chat.ask(member_actor, self.team_id, "s-revoke", "对比 618 大促上线 和 旗舰店季度推广 的预算", "req-r1")
        before = self._session_state("s-revoke", member_actor["id"])
        self.assertEqual(before["active_scope"]["project_ids"], [self.p618, self.pflag])

        # Revoke pflag access before next turn.
        with self.store.database.connect(write=True) as conn:
            conn.execute("DELETE FROM memberships WHERE user_id = ? AND project_id = ?",
                         (member_actor["id"], self.pflag))
            self.store.database.bump_access_revision(conn)
        turn2 = self.chat.ask(member_actor, self.team_id, "s-revoke", "618 大促上线的预算多少？", "req-r2")
        self.assertEqual(turn2["status"], "answered")
        run2 = self.qa.run(member_actor, turn2["run_id"])
        self.assertEqual(run2["session_state_reset"], "access_revoked")
        after = self._session_state("s-revoke", member_actor["id"])
        self.assertEqual(after["active_scope"]["project_ids"], [self.p618])

    def test_insufficient_evidence_turn_carries_context_into_followup_contextualization(self):
        captured = []

        def handler(task, payload):
            if task == "respond" and "实际 ROI" in payload.get("question", ""):
                return {
                    "status": "insufficient_evidence",
                    "answer_parts": [{"text": "记录中没有实际 ROI 数据。", "citation_ids": []}],
                    "core_answer_supported": False,
                }
            if task == "contextualize_question":
                captured.append(payload)
                return {"action": "continue", "query": "618 大促上线的计划预算是什么？"}
            return None

        self.model.handler = handler
        turn1 = self.chat.ask(self.actor, self.team_id, "s-insuff", "618 大促上线实际 ROI 是多少？", "req-i1")
        self.assertEqual(turn1["status"], "insufficient_evidence")
        state1 = self._session_state("s-insuff")
        self.assertEqual(state1["phase"], "grounded")
        self.assertEqual(state1["active_scope"]["project_ids"], [self.p618])

        turn2 = self.chat.ask(self.actor, self.team_id, "s-insuff", "那计划预算呢？", "req-i2")
        self.assertEqual(turn2["status"], "answered")
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0]["active_project_ids"], [self.p618])
        self.assertEqual(captured[0]["history"][-1]["status"], "insufficient_evidence")
        self.assertEqual(captured[0]["history"][-1]["project_ids"], [self.p618])
        self.assertEqual([c["source_id"] for c in turn2["citations"]], [self.s618])

    def test_revoked_insufficient_evidence_turn_is_excluded_from_contextualization(self):
        member_token = self._account("member2")
        member_actor = self.store.authenticate(member_token)
        self._call("POST", "/teams/join", member_token, json={"invite_code": self.team["inviteCode"]})
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT OR REPLACE INTO memberships(user_id, project_id, role) VALUES (?, ?, 'member')",
                         (member_actor["id"], self.pflag))
            self.store.database.bump_access_revision(conn)

        captured = []

        def handler(task, payload):
            if task == "respond" and "实际 ROI" in payload.get("question", ""):
                return {
                    "status": "insufficient_evidence",
                    "answer_parts": [{"text": "无数据。", "citation_ids": []}],
                    "core_answer_supported": False,
                }
            if task == "contextualize_question":
                captured.append(payload)
                return {"action": "new", "query": ""}
            return None

        self.model.handler = handler
        turn1 = self.chat.ask(member_actor, self.team_id, "s-rev-insuff", "旗舰店季度推广实际 ROI 是多少？", "req-ri1")
        self.assertEqual(turn1["status"], "insufficient_evidence")

        with self.store.database.connect(write=True) as conn:
            conn.execute("DELETE FROM memberships WHERE user_id = ? AND project_id = ?",
                         (member_actor["id"], self.pflag))
            self.store.database.bump_access_revision(conn)

        self.chat.ask(member_actor, self.team_id, "s-rev-insuff", "那计划预算呢？", "req-ri2")
        for payload in captured:
            self.assertNotIn(self.pflag, payload.get("active_project_ids", []))
            self.assertTrue(all(self.pflag not in item["project_ids"] for item in payload.get("history", [])))

    def test_contextualize_question_supports_multi_project_ids_output(self):
        def handler(task, payload):
            if task == "classify_request" and payload["question"] == "这几个项目的预算是多少？":
                return {"action": "clarify", "reply": "请说明哪几个项目。"}
            if task == "classify_request":
                return {"action": "work", "work_reason": "work_followup"}
            if task == "contextualize_question":
                return {
                    "action": "continue",
                    "query": "对比618 大促上线和旗舰店季度推广的预算",
                    "project_ids": [self.p618, self.pflag],
                }
            return None

        self.model.handler = handler
        turn1 = self.chat.ask(self.actor, self.team_id, "s-llm-multi", "这几个项目的预算是多少？", "req-lm1")
        self.assertEqual(turn1["status"], "clarify")

        turn2 = self.chat.ask(
            self.actor, self.team_id, "s-llm-multi",
            "帮我把 618 大促上线 和 旗舰店季度推广 的预算一起查一下", "req-lm2",
        )
        self.assertEqual(turn2["status"], "answered")
        self.assertEqual({c["source_id"] for c in turn2["citations"]}, {self.s618, self.sflag})
        self.assertEqual(self._session_state("s-llm-multi")["active_scope"]["project_ids"], [self.p618, self.pflag])

    def test_s2_prompt_contracts_cover_workspace_onboarding_and_multi_project_ids(self):
        classify = PROMPTS["classify_request"].casefold()
        self.assertIn("onboarding", classify)
        self.assertIn("table", classify)
        self.assertIn("facility/venue booking", classify)
        self.assertIn("never use reply to ask the user to name a project", classify)
        self.assertIn("without searching", classify)
        self.assertNotIn("general industry advice", classify)
        self.assertIn("project_ids", PROMPTS["contextualize_question"])
        self.assertIn("stays on active_project_ids", PROMPTS["contextualize_question"])
        respond = PROMPTS["respond"].casefold()
        self.assertIn("without a published version or explicit current-validity confirmation", respond)
        self.assertIn("still use answered", respond)

    def test_interpret_normalizes_unknown_enums_and_degrades_gracefully_instead_of_502(self):
        # 1) Non-enum intent/time_focus and mixed question_parts should normalize without 502.
        def bad_enum_handler(task, payload):
            if task == "interpret":
                return {
                    "intent": "fact_lookup",
                    "time_focus": "none",
                    "subject_texts": "618方案",
                    "question_parts": [{"text": "预算总额"}, "预算总额"],
                }
            return None

        self.model.handler = bad_enum_handler
        turn1 = self.chat.ask(self.actor, self.team_id, "s-interp-1", "618 大促上线预算总额是多少？", "req-int1")
        self.assertEqual(turn1["status"], "answered")
        self.assertEqual([c["source_id"] for c in turn1["citations"]], [self.s618])

        # 2) Malformed JSON error on interpret should degrade to default current intent instead of 502.
        def json_error_handler(task, payload):
            if task == "interpret":
                raise StoreError(502, "invalid_model_output")
            return None

        self.model.handler = json_error_handler
        turn2 = self.chat.ask(self.actor, self.team_id, "s-interp-2", "618 大促上线预算总额是多少？", "req-int2")
        self.assertEqual(turn2["status"], "answered")
        self.assertEqual([c["source_id"] for c in turn2["citations"]], [self.s618])

    def test_legacy_chat_sessions_table_migrates_session_state_column(self):
        with TemporaryDirectory() as legacy_dir:
            legacy_root = Path(legacy_dir)
            db_path = legacy_root / "harness.sqlite3"
            conn = sqlite3.connect(db_path)
            conn.executescript("""
                CREATE TABLE users (id TEXT PRIMARY KEY, email TEXT NOT NULL UNIQUE, password_hash TEXT NOT NULL, is_admin INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE projects (id TEXT PRIMARY KEY, name TEXT NOT NULL);
                CREATE TABLE teams (id TEXT PRIMARY KEY, name TEXT NOT NULL, description TEXT NOT NULL, shared_project_id TEXT NOT NULL UNIQUE, invite_code TEXT NOT NULL UNIQUE, created_at REAL NOT NULL);
                CREATE TABLE chat_sessions (
                    id TEXT NOT NULL, actor_id TEXT NOT NULL, team_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL UNIQUE, title TEXT NOT NULL,
                    title_pending INTEGER NOT NULL DEFAULT 0, updated_at REAL NOT NULL,
                    deleted_at REAL, lease_token TEXT, lease_until REAL,
                    PRIMARY KEY(actor_id, id)
                );
            """)
            conn.close()
            db = Database(legacy_root)
            with db.connect() as migrated:
                cols = {row[1] for row in migrated.execute("PRAGMA table_info(chat_sessions)")}
            self.assertIn("session_state", cols)

    def test_s3_followup_with_grounded_project_ids_skips_select_projects_and_workspace_probes(self):
        def handler(task, payload):
            if task == "contextualize_question":
                return {
                    "action": "continue",
                    "query": "活动计划预算总额的具体构成是什么？",
                    "project_ids": [self.p618],
                }
            return None

        self.model.handler = handler
        turn1 = self.chat.ask(self.actor, self.team_id, "s-s3-fast", "618 大促上线预算总额是多少？", "req-s3-1")
        self.assertEqual(turn1["status"], "answered")

        self.model.calls.clear()
        turn2 = self.chat.ask(self.actor, self.team_id, "s-s3-fast", "具体构成呢？", "req-s3-2")
        self.assertEqual(turn2["status"], "answered")
        tasks = [task for task, _ in self.model.calls]
        self.assertIn("contextualize_question", tasks)
        self.assertNotIn("select_projects", tasks)
        self.assertEqual([c["source_id"] for c in turn2["citations"]], [self.s618])
        trace = self.qa.run(self.actor, turn2["run_id"])
        self.assertEqual([node["project_ids"] for node in trace["retrieval"]], [[self.p618]])

    def test_s3_scope_narrow_honors_newly_named_project_and_rejects_sticky_or_ungrounded_ids(self):
        turn1 = self.chat.ask(self.actor, self.team_id, "s-s3-guard", "618 大促上线预算总额是多少？", "req-s3g-1")
        self.assertEqual(turn1["status"], "answered")

        # Case A: explicit switch/narrow mentioning both old and new project honors newly named target and skips probes.
        def narrow_handler(task, payload):
            if task == "contextualize_question":
                return {
                    "action": "continue",
                    "query": "旗舰店季度推广10月目标是多少？",
                    "project_ids": [self.pflag],
                }
            return None

        self.model.handler = narrow_handler
        self.model.calls.clear()
        turn2 = self.chat.ask(
            self.actor, self.team_id, "s-s3-guard",
            "618 大促上线先不看了，旗舰店季度推广的10月目标是多少？", "req-s3g-2",
        )
        self.assertEqual(turn2["status"], "answered")
        self.assertNotIn("select_projects", [t for t, _ in self.model.calls])
        self.assertEqual([c["source_id"] for c in turn2["citations"]], [self.sflag])

        # Case B: sticky old project_ids ignoring newly named pother must be rejected and fall back to select_projects.
        def sticky_handler(task, payload):
            if task == "contextualize_question":
                return {
                    "action": "continue",
                    "query": "实体服务接口重构新增返回什么状态码？",
                    "project_ids": [self.pflag],
                }
            if task == "select_projects":
                probes = payload.get("evidence") or []
                other_ids = [item["id"] for item in probes if item["project_id"] == self.pother][:1]
                return {
                    "action": "select", "project_ids": [self.pother], "scope_reference": "specific",
                    "direct_evidence": {self.pother: other_ids}, "plausible_evidence": {},
                }
            return None

        self.model.handler = sticky_handler
        self.model.calls.clear()
        turn3 = self.chat.ask(
            self.actor, self.team_id, "s-s3-guard",
            "实体服务接口重构新增返回什么状态码？", "req-s3g-3",
        )
        self.assertEqual(turn3["status"], "answered")
        self.assertEqual([c["source_id"] for c in turn3["citations"]], [self.sother])

        # Case C: ungrounded hallucinated project_id (not in named | active | history) must fall back safely.
        def ungrounded_handler(task, payload):
            if task == "contextualize_question":
                return {
                    "action": "continue",
                    "query": "再补充下接口返回细节",
                    "project_ids": [self.p618],
                }
            if task == "select_projects":
                probes = payload.get("evidence") or []
                other_ids = [item["id"] for item in probes if item["project_id"] == self.pother][:1]
                return {
                    "action": "select", "project_ids": [self.pother], "scope_reference": "specific",
                    "direct_evidence": {self.pother: other_ids}, "plausible_evidence": {},
                }
            return None

        # Start fresh session where only pother is in active_scope/history so p618 is completely ungrounded.
        self.model.handler = None
        self.chat.ask(self.actor, self.team_id, "s-s3-ungrounded", "实体服务接口重构新增返回什么状态码？", "req-s3u-1")
        self.model.handler = ungrounded_handler
        self.model.calls.clear()
        turn_u2 = self.chat.ask(self.actor, self.team_id, "s-s3-ungrounded", "还有其他返回细节吗？", "req-s3u-2")
        self.assertEqual(turn_u2["status"], "answered")
        self.assertIn("select_projects", [t for t, _ in self.model.calls])
        self.assertEqual([c["source_id"] for c in turn_u2["citations"]], [self.sother])

    def test_s3_working_set_evidence_reuse_hits_same_source_and_rolls_back_on_miss_or_revision_bump(self):
        s618_extra = self._ingest(self.p618, "618上线窗口.md", "618 大促上线正式开卖时间为 6 月 18 日零点整。")

        def handler(task, payload):
            if task == "contextualize_question":
                return {
                    "action": "continue",
                    "query": payload["question"],
                    "project_ids": [self.p618],
                }
            if task == "respond":
                q = payload["question"]
                evidence = payload.get("evidence") or []
                if "开卖时间" in q:
                    matching = [item for item in evidence if "零点整" in item["text"]]
                    if not matching:
                        return {
                            "status": "insufficient_evidence",
                            "answer_parts": [{"text": "当前片段未包含开卖时间。", "citation_ids": []}],
                        }
                    return {
                        "status": "answered",
                        "answer_parts": [{"text": matching[0]["text"], "citation_ids": [matching[0]["id"]]}],
                    }
                if "预算总额" in q:
                    matching = [item for item in evidence if "10000" in item["text"]]
                    if matching:
                        return {
                            "status": "answered",
                            "answer_parts": [{"text": matching[0]["text"], "citation_ids": [matching[0]["id"]]}],
                        }
            return None

        self.model.handler = handler
        with patch.dict(os.environ, {"HARNESS_CHAT_EVIDENCE_REUSE": "1"}):
            # Turn 1 grounds working_refs on s618 (budget doc only).
            t1 = self.chat.ask(self.actor, self.team_id, "s-s3-reuse", "618 大促上线预算总额是多少？", "req-r1")
            self.assertEqual(t1["status"], "answered")
            self.assertEqual([c["source_id"] for c in t1["citations"]], [self.s618])

            # Turn 2 asks another question answered by s618 -> hits working_set_reuse without scanning s618_extra.
            t2 = self.chat.ask(self.actor, self.team_id, "s-s3-reuse", "预算总额再确认下是多少？", "req-r2")
            self.assertEqual(t2["status"], "answered")
            trace2 = self.qa.run(self.actor, t2["run_id"])
            self.assertTrue(trace2.get("evidence_reused"))
            self.assertTrue(any(node.get("working_set_reuse") for node in trace2["retrieval"]))

            # Turn 3 asks about 开卖时间 (in s618_extra, NOT s618) -> CRAG local rollback expands to full p618!
            t3 = self.chat.ask(self.actor, self.team_id, "s-s3-reuse", "那正式开卖时间是几点？", "req-r3")
            self.assertEqual(t3["status"], "answered")
            self.assertEqual([c["source_id"] for c in t3["citations"]], [s618_extra])
            trace3 = self.qa.run(self.actor, t3["run_id"])
            self.assertEqual(trace3.get("retry_from_status"), "insufficient_evidence")

            # Ingesting a new source bumps knowledge_revision -> working_refs invalidated, no stale reuse.
            self._ingest(self.p618, "618补充说明.md", "618 大促上线补充说明：客服排班提前一小时。")
            t4 = self.chat.ask(self.actor, self.team_id, "s-s3-reuse", "预算总额是多少？", "req-r4")
            self.assertEqual(t4["status"], "answered")
            trace4 = self.qa.run(self.actor, t4["run_id"])
            self.assertFalse(trace4.get("evidence_reused", False))

    def test_s4_rolling_summary_compacts_overflow_turns_and_invalidates_on_revocation(self):
        seen_contextualize = []
        seen_respond = []

        def handler(task, payload):
            if task == "contextualize_question":
                seen_contextualize.append(payload)
                if "回到一开始" in payload["question"]:
                    return {
                        "action": "continue",
                        "query": "618 大促上线预算总额是多少？",
                        "project_ids": [self.p618],
                    }
                return {"action": "new", "query": ""}
            if task == "respond":
                seen_respond.append(payload)
            return None

        self.model.handler = handler
        # 4 turns -> Turn 1 overflows past RECENT_VERBATIM_TURNS (3) into persisted rolling_summary.
        self.chat.ask(self.actor, self.team_id, "s-s4-long", "618 大促上线预算总额是多少？", "req-s4-1")
        self.chat.ask(self.actor, self.team_id, "s-s4-long", "旗舰店季度推广的10月目标是多少？", "req-s4-2")
        self.chat.ask(self.actor, self.team_id, "s-s4-long", "实体服务接口重构新增返回什么状态码？", "req-s4-3")
        self.chat.ask(self.actor, self.team_id, "s-s4-long", "旗舰店季度推广的预算总额是多少？", "req-s4-4")

        persisted = self._session_state("s-s4-long")
        summary = persisted.get("rolling_summary")
        self.assertIsNotNone(summary)
        self.assertEqual(summary["turn_count"], 1)
        self.assertLessEqual(len(summary["text"]), 400)
        self.assertIn("618", summary["text"])
        self.assertEqual(summary["project_ids"], [self.p618])

        # Turn 5 receives conversation_summary in contextualize_question and resolves back to p618 cleanly!
        seen_contextualize.clear()
        seen_respond.clear()
        t5 = self.chat.ask(self.actor, self.team_id, "s-s4-long", "回到一开始问的那个预算，具体多少？", "req-s4-5")
        self.assertEqual(t5["status"], "answered")
        self.assertEqual([c["source_id"] for c in t5["citations"]], [self.s618])
        self.assertTrue(seen_contextualize and "618" in seen_contextualize[-1].get("conversation_summary", ""))
        # Same-scope p618 summary is allowed in respond on p618.
        self.assertIn("618", seen_respond[-1].get("conversation_summary", ""))

        # Revoking p618 invalidates cached rolling_summary immediately in validate_session_state.
        cleaned, _reason = validate_session_state(persisted, {self.pflag, self.pother})
        self.assertIsNone(cleaned["rolling_summary"])

    def test_s4_memory_slot_enforces_flag_scope_and_source_acl(self):
        from harness.qa.memory_slot import MemoryItem

        class StubMemoryProvider:
            def __init__(self, items):
                self.items = items
                self.calls = 0

            def fetch_context(self, actor, project_ids, query, *, snapshot, role_ceiling=None):
                self.calls += 1
                return self.items

        provider = StubMemoryProvider([
            MemoryItem(
                id="mem-ok", scope_kind="project", project_id=self.p618,
                category="state", summary="618预算已确认1万元", source_ids=[self.s618],
            ),
            # Cross-project item MUST be dropped!
            MemoryItem(
                id="mem-cross", scope_kind="project", project_id=self.pflag,
                category="state", summary="旗舰店预算5000元", source_ids=[self.sflag],
            ),
            # Non-existent / invisible source MUST be dropped!
            MemoryItem(
                id="mem-invisible", scope_kind="project", project_id=self.p618,
                category="conflict", summary="隐藏来源冲突", source_ids=["missing-source-id"],
            ),
        ])
        self.qa.memory_provider = provider
        respond_payloads = []

        def handler(task, payload):
            if task == "respond":
                respond_payloads.append(payload)
            return None

        self.model.handler = handler
        # Default OFF: provider is never called and memory_context is absent.
        with patch.dict(os.environ, {"HARNESS_CHAT_MEMORY_CONTEXT": "0"}):
            t_off = self.chat.ask(self.actor, self.team_id, "s-s4-mem-off", "618 大促上线预算总额是多少？", "req-m1")
            self.assertEqual(t_off["status"], "answered")
            self.assertEqual(provider.calls, 0)
            self.assertNotIn("memory_context", respond_payloads[-1])

        # Enabled ON: only mem-ok passes scope & source ACL filter.
        with patch.dict(os.environ, {"HARNESS_CHAT_MEMORY_CONTEXT": "1"}):
            t_on = self.chat.ask(self.actor, self.team_id, "s-s4-mem-on", "618 大促上线预算总额是多少？", "req-m2")
            self.assertEqual(t_on["status"], "answered")
            self.assertEqual(provider.calls, 1)
            mem_ctx = respond_payloads[-1].get("memory_context") or []
            self.assertEqual([item["id"] for item in mem_ctx], ["mem-ok"])
            trace = self.qa.run(self.actor, t_on["run_id"])
            self.assertEqual(trace.get("memory_context_ids"), ["mem-ok"])


class ChatBoundaryFixTests(ChatSessionFixture):
    def _summary_setup(self):
        self.chat.ask(self.actor,self.team_id,'summary-fix','618 大促上线预算总额是多少？','r1')
        fresh=self._ingest(self.p618,'fresh.md','618 大促上线客服人数为7人。')
        original=self.qa.retriever.search
        def search(*args,**kwargs):
            evidence,trace=original(*args,**kwargs)
            evidence=[e for e in evidence if e['source_id']!=self.s618]
            for key in ('lexical_ids','vector_ids','evidence_ids','candidate_ids'):
                if key in trace:trace[key]=[v for v in trace[key] if not v.startswith(self.s618+':')]
            return evidence,trace
        self.enterContext(patch.object(self.qa.retriever,'search',side_effect=search))
        for i in range(2,6):
            self.chat.ask(self.actor,self.team_id,'summary-fix',f'618 大促上线客服人数第{i}次核对？',f'r{i}')
        return fresh

    def test_summary_revoked_before_respond_is_blocked_and_not_committed(self):
        self._summary_setup();seen=[]
        def handler(task,data):
            if task=='contextualize_question':
                with self.store.database.connect(write=True) as conn:
                    conn.execute("UPDATE sources SET status='failed' WHERE id=?",(self.s618,))
                    self.store.database.bump_revision(conn)
                return {'action':'continue','query':'618 大促上线客服人数？','project_ids':[self.p618]}
            if task=='respond':seen.append(data)
        self.model.handler=handler
        with self.store.database.connect() as conn:before=conn.execute('SELECT count(*) FROM qa_runs').fetchone()[0]
        with self.assertRaises(StoreError):
            self.chat.ask(self.actor,self.team_id,'summary-fix','继续核对人数？','revoked')
        self.assertEqual(seen,[])
        with self.store.database.connect() as conn:self.assertEqual(conn.execute('SELECT count(*) FROM qa_runs').fetchone()[0],before)

    def test_summary_lineage_is_checked_at_commit_and_later_read(self):
        self._summary_setup()
        reply=self.chat.ask(self.actor,self.team_id,'summary-fix','618 大促上线客服人数？','good')
        record=self.qa.run(self.actor,reply['run_id'])
        self.assertIn(self.s618,record['summary_refs']['source_ids'])
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE sources SET status='failed' WHERE id=?",(self.s618,))
        with self.assertRaises(StoreError):self.qa.run(self.actor,reply['run_id'])

    def test_summary_revoked_during_generation_blocks_final_transaction(self):
        self._summary_setup()
        def handler(task,data):
            if task=='respond':
                self.assertIn('10000',data.get('conversation_summary',''))
                with self.store.database.connect(write=True) as conn:
                    conn.execute("UPDATE sources SET status='failed' WHERE id=?",(self.s618,))
        self.model.handler=handler
        with self.assertRaises(StoreError):
            self.chat.ask(self.actor,self.team_id,'summary-fix','618 大促上线客服人数？','during')

    def test_expired_old_executor_cannot_append_run_or_overwrite_new_scope(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        from time import time
        entered=Event();release=Event()
        def handler(task,data):
            if task=='classify_request' and '慢请求' in data['question']:
                entered.set();release.wait(15)
        self.model.handler=handler
        with ThreadPoolExecutor(max_workers=1) as pool:
            old=pool.submit(self.chat.ask,self.actor,self.team_id,'lease-fix','618 大促上线慢请求？','old')
            self.assertTrue(entered.wait(5))
            with self.store.database.connect(write=True) as conn:
                conn.execute("UPDATE chat_sessions SET lease_until=? WHERE id='lease-fix'",(time()-1,))
            self.chat.ask(self.actor,self.team_id,'lease-fix','旗舰店季度推广预算多少？','new')
            release.set()
            with self.assertRaises(StoreError) as err:old.result()
            self.assertEqual(err.exception.code,'chat_lease_lost')
        self.assertEqual(self._session_state('lease-fix')['active_scope']['project_ids'],[self.pflag])
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM qa_runs WHERE json_extract(record,'$.question') LIKE '%慢请求%' ").fetchone()[0],0)

    def test_expired_lease_without_takeover_cannot_commit(self):
        def handler(task,data):
            if task=='respond':
                with self.store.database.connect(write=True) as conn:
                    conn.execute("UPDATE chat_sessions SET lease_until=0 WHERE id='expired-alone'")
        self.model.handler=handler
        with self.assertRaises(StoreError) as err:
            self.chat.ask(self.actor,self.team_id,'expired-alone','618 大促上线预算多少？','old')
        self.assertEqual(err.exception.code,'chat_lease_lost')
        with self.store.database.connect() as conn:self.assertEqual(conn.execute('SELECT count(*) FROM qa_runs').fetchone()[0],0)

    def test_already_active_multi_scope_cannot_lock_unmentioned_old_project(self):
        def compare(task,data):
            if task=='select_projects':
                e=data.get('evidence') or []
                return {'action':'compare','project_ids':[self.p618,self.pflag],'scope_reference':'specific',
                    'direct_evidence':{pid:[r['id'] for r in e if r['project_id']==pid][:1] for pid in (self.p618,self.pflag)}}
        self.model.handler=compare
        self.chat.ask(self.actor,self.team_id,'narrow-fix','对比618 大促上线和旗舰店季度推广预算？','first')
        self.assertEqual(set(self._session_state('narrow-fix')['active_scope']['project_ids']),{self.p618,self.pflag})
        def wrong(task,data):
            if task=='contextualize_question':return {'action':'continue','query':'618 大促上线预算？','project_ids':[self.p618]}
        self.model.handler=wrong;self.model.calls.clear()
        self.chat.ask(self.actor,self.team_id,'narrow-fix','现在只看旗舰店季度推广，预算多少？','next')
        self.assertEqual(self._session_state('narrow-fix')['active_scope']['project_ids'],[self.pflag])

    def test_memory_contract_source_categories_and_time_boundaries(self):
        from harness.qa.memory_slot import filter_memory_items
        from datetime import datetime
        at=datetime.fromisoformat('2026-12-18T00:00:00+00:00').timestamp()
        base={'scope_kind':'project','project_id':self.p618,'summary':'preference','source_ids':[]}
        items=[{**base,'id':cat,'category':cat} for cat in ('state','conflict','playbook','preference')]
        items += [{**base,'id':name,'category':'state','source_ids':[self.s618],**bounds} for name,bounds in (
            ('expired',{'valid_to':'2026-12-18T00:00:00Z'}),
            ('future',{'valid_from':'2026-12-19T00:00:00Z'}),
            ('bad',{'valid_from':'bad-time'}),
            ('naive',{'valid_from':'2026-01-01'}),
            ('valid',{'valid_from':'2026-12-18T00:00:00Z','valid_to':'2026-12-19T00:00:00Z'}))]
        result=filter_memory_items(items,locked_project_ids=[self.p618],snapshot_at=at,check_sources_visible=lambda *_:True)
        self.assertEqual([r['id'] for r in result],['preference','valid'])

if __name__ == "__main__":
    unittest.main()
