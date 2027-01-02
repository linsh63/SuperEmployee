"""Permanent adversarial regression tests for Batch 2 (R6-R10) & Batch 3 (UX polish + P1 #4/#5)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import httpx

from evaluation.chat_multiturn.runner import build_run_manifest
from evaluation.m5_mixed.current import ObservedProvider
from evaluation.m5_mixed.replay import _ObservedModel, extract_observed_tool_context
from harness.agent.cancellation import ActiveRunRegistry, CancellationToken, TurnCancelledError
from harness.agent.loop import AGENT_PROMPT_VERSION, _extract_grounded_parts
from harness.agent.tools import (
    LocateRelevantProjectsArgs,
    ProposeDocRevisionArgs,
    ToolContext,
    ToolRegistry,
    _handle_locate_relevant_projects,
    _handle_propose_doc_revision,
)
from harness.backend import create_app
from harness.backend.chat import Chat
from harness.backend.chat_api import Ask
from harness.backend.store import SHARED_PROJECT, StoreError
from harness.mcp.client import register_mcp_tools
from harness.qa.providers import ChatModel, ModelRequestError, ToolCallItem, ToolTurnResult


class _StubEmbedder:
    name = "batch23-fixture"

    def embed(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]


class _ScriptedModel:
    name = "batch23-scripted"

    def __init__(self, fn=None):
        self.fn = fn or (lambda *a: ToolTurnResult("ok", (), "stop", {"total_tokens": 5}))
        self.calls = []
        self.complete_json_fn = None

    def complete_with_tools(self, task, messages, tools=None, **kwargs) -> ToolTurnResult:
        idx = len(self.calls)
        self.calls.append({"task": task, "messages": list(messages), "tools": tools})
        return self.fn(idx, task, messages, tools)

    def complete_json(self, task, instructions, payload, **kwargs):
        if self.complete_json_fn is not None:
            return self.complete_json_fn(task, instructions, payload, **kwargs)
        return {"summary": "同步规则", "proposed_content": payload["original_content"].replace("7天", "30天"),
                "applied_edge_ids": [u["edge_id"] for u in payload["updates"]]}, {}


class Batch2And3GatesTests(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.model = _ScriptedModel()
        self.app = create_app(Path(self._tmp.name), qa_model=self.model, embedder=_StubEmbedder())
        self.client = self.enterContext(TestClient(self.app))
        self.store = self.app.state.store
        self.qa = self.app.state.qa
        self.chat = Chat(self.store, self.qa)

        self.owner = self.store.bootstrap_admin("owner@b23.test", "StrongPass123!")
        self.member = self.store.create_user("member@b23.test", "StrongPass123!")
        self.owner_token = self.store.login("owner@b23.test", "StrongPass123!")
        self.member_token = self.store.login("member@b23.test", "StrongPass123!")

        team = self.client.post(
            "/api/v1/teams",
            headers={"Authorization": f"Bearer {self.owner_token}"},
            json={"name": "Batch23测试团队"},
        ).json()
        self.team_id = team["id"]
        self.client.post(
            "/api/v1/teams/join",
            headers={"Authorization": f"Bearer {self.member_token}"},
            json={"invite_code": team["inviteCode"]},
        )

        p1 = self.client.post(
            f"/api/v1/teams/{self.team_id}/projects",
            headers={"Authorization": f"Bearer {self.owner_token}"},
            json={
                "name": "618大促上线",
                "bound_group_ids": ["g_618"],
                "new_external_groups": [{
                    "id": "g_618", "platform": "internal", "platformLabel": "内部",
                    "groupName": "618群", "isMultiProject": False,
                }],
            },
        ).json()
        p2 = self.client.post(
            f"/api/v1/teams/{self.team_id}/projects",
            headers={"Authorization": f"Bearer {self.owner_token}"},
            json={
                "name": "法务合规审查",
                "bound_group_ids": ["g_law"],
                "new_external_groups": [{
                    "id": "g_law", "platform": "internal", "platformLabel": "内部",
                    "groupName": "法务群", "isMultiProject": False,
                }],
            },
        ).json()
        self.proj_618 = p1["id"]
        self.proj_law = p2["id"]
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'owner')", (self.owner["id"], self.proj_618))
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'member')", (self.member["id"], self.proj_618))
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'owner')", (self.owner["id"], self.proj_law))
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'member')", (self.member["id"], self.proj_law))
        self.store.cache.invalidate()

        self.src_618 = self.store.queue_import(
            self.owner, self.proj_618, "2025年618活动方案.md",
            "618限时满减券每日10点和16点发放，满300减50、满500减100。", [], "project", "req-618-doc"
        )
        self.src_law = self.store.queue_import(
            self.owner, self.proj_law, "合同审批制度.md",
            "合同审批金额超过5万元须由法务总监复核。", [], "project", "req-law-doc"
        )
        while self.store.process_next():
            pass
        while self.qa.retriever.index_next():
            pass

    # ------------------------------------------------------------------
    # R6: M5 Eval Observer captures read_source_section, lookup_entity_memory, and truncated previews
    #     + chat_multiturn manifest hashes SKILL.md files
    # ------------------------------------------------------------------
    def test_r6_eval_observer_captures_section_memory_and_truncated_context(self):
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "q"},
            {
                "role": "tool",
                "tool_call_id": "t_read",
                "content": json.dumps({
                    "ok": True,
                    "source_id": "src_read_1111",
                    "project_id": "proj_a",
                    "chunk_ids": ["src_read_1111:1", "src_read_1111:2"],
                    "content": "秘密原文内容",
                }, ensure_ascii=False),
            },
            {
                "role": "tool",
                "tool_call_id": "t_mem",
                "content": json.dumps({
                    "ok": True,
                    "entities": [{
                        "entity_id": "ent1",
                        "project_id": "proj_b",
                        "states": [{"value": "7天", "source_ids": ["src_mem_2222"], "chunk_ids": ["src_mem_2222:3"]}],
                    }],
                    "open_conflicts": [{"conflict_id": "c1", "project_id": "proj_b", "summary": "冲突", "source_ids": ["src_conf_3333"]}],
                    "downstream_dependencies": [{"project_id": "proj_b", "value": "依赖", "source_ids": ["src_dep_4444"], "chunk_ids": ["src_dep_4444:1"]}],
                }, ensure_ascii=False),
            },
            {
                "role": "tool",
                "tool_call_id": "t_trunc",
                "content": json.dumps({
                    "ok": True,
                    "truncated": True,
                    "preview": '{"source_id": "src_trunc_5555", "chunk_id": "src_trunc_5555:7", "text": "..."}',
                }, ensure_ascii=False),
            },
        ]
        chunks, sources = extract_observed_tool_context(messages)
        self.assertIn("src_read_1111:1", chunks)
        self.assertIn("src_read_1111:2", chunks)
        self.assertIn("src_mem_2222:3", chunks)
        self.assertIn("src_dep_4444:1", chunks)
        self.assertIn("src_trunc_5555:7", chunks)
        self.assertTrue({"src_read_1111", "src_mem_2222", "src_conf_3333", "src_dep_4444", "src_trunc_5555"} <= sources)

        inner = _ScriptedModel()
        obs_cur = ObservedProvider(inner)
        obs_cur.complete_with_tools("agent_loop", messages)
        self.assertEqual(set(obs_cur.context.keys()), set(chunks.keys()))
        self.assertTrue({"src_read_1111", "src_mem_2222", "src_conf_3333"} <= obs_cur.observed_sources)

        obs_rep = _ObservedModel(inner)
        obs_rep.complete_with_tools("agent_loop", messages)
        self.assertEqual(set(obs_rep.context.keys()), set(chunks.keys()))

        # Manifest hashes SKILL.md files too!
        tmp_bundle = Path(self._tmp.name) / "bundle"
        tmp_bundle.mkdir()
        (tmp_bundle / "suite.json").write_text("{}", encoding="utf-8")
        manifest = build_run_manifest(tmp_bundle)
        skill_keys = [k for k in manifest["source_files"] if k.endswith("SKILL.md")]
        self.assertGreaterEqual(len(skill_keys), 4)

    # ------------------------------------------------------------------
    # R7: Truncated SSE stream without finish_reason MUST raise ModelRequestError
    # ------------------------------------------------------------------
    def test_r7_truncated_sse_tool_stream_without_finish_reason_is_rejected(self):
        # Mock SSE response that sends a partial content chunk then EOF without finish_reason.
        sse_body = 'data: {"choices":[{"index":0,"delta":{"content":"预算为10000"},"finish_reason":null}]}\n\n'
        transport = httpx.MockTransport(lambda req: httpx.Response(200, text=sse_body))
        client = httpx.Client(transport=transport)
        self.addCleanup(client.close)
        model = ChatModel("https://mock.local/v1", "key", "deepseek-chat")
        self.addCleanup(model.close)

        with self.assertRaises(ModelRequestError) as err_ctx:
            model.complete_with_tools(
                "agent_loop",
                [{"role": "user", "content": "hi"}],
                client=client,
                stream=True,
            )
        self.assertEqual(err_ctx.exception.detail, "incomplete stream")

    # ------------------------------------------------------------------
    # R8: Cancelling mid-compile or losing chat lease prevents draft persistence
    # ------------------------------------------------------------------
    def test_r8_propose_doc_revision_respects_cancel_token_and_chat_lease_fence(self):
        created = self.client.post(
            "/api/v1/space/documents",
            headers={"Authorization": f"Bearer {self.owner_token}"},
            json={
                "team_id": self.team_id,
                "title": "归档规范",
                "content": "旧版规定：档案保留7天。",
                "tags": ["618大促上线"],
            },
        )
        self.assertEqual(created.status_code, 201, created.text)
        item = created.json()
        while self.store.process_next():
            pass
        while self.qa.retriever.index_next():
            pass
        old_sid = self.client.get(
            f"/api/v1/space/items/{item['id']}",
            headers={"Authorization": f"Bearer {self.owner_token}"},
        ).json()["sourceIds"][0]
        mem = self.app.state.operating_memory
        mem.record_assertions(
            self.owner, self.proj_618, old_sid,
            [{"subject": "档案保留期限", "relation": "retention_days", "value": "7天", "quote": "档案保留7天。"}],
        )
        new_src = self.store.queue_import(
            self.owner, self.proj_618, "新归档规范.md", "新版规定：档案保留30天。", [], "project", "req-new-r8"
        )
        while self.store.process_next():
            pass
        while self.qa.retriever.index_next():
            pass
        mem.record_assertions(
            self.owner, self.proj_618, new_src["id"],
            [{"subject": "档案保留期限", "relation": "retention_days", "value": "30天", "quote": "档案保留30天。"}],
        )

        # Case 1: Cancel fires during compile_json -> TurnCancelledError raised and 0 drafts written!
        token = CancellationToken()

        def cancel_during_compile(task, instructions, payload, **kwargs):
            token.cancel("user_stopped")
            return {
                "summary": "更新为30天",
                "proposed_content": "新版规定：档案保留30天。",
                "applied_edge_ids": [u["edge_id"] for u in payload["updates"]],
            }, {}

        self.model.complete_json_fn = cancel_during_compile
        with self.store.database.connect() as conn:
            snap = (self.store.database.revision(conn), time.time())
        ctx = ToolContext(
            store=self.store,
            retriever=self.qa.retriever,
            actor=self.owner,
            snapshot=snap,
            qa=self.qa,
            team_id=self.team_id,
            allowed_projects=frozenset([self.proj_618]),
            role_ceiling={self.proj_618: "owner"},
            cancel_token=token,
            allow_write_tools=True,
        )
        with self.assertRaises(TurnCancelledError):
            _handle_propose_doc_revision(ctx, ProposeDocRevisionArgs(item_id=item["id"]))
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM space_revision_drafts").fetchone()[0], 0)

        # Case 2: Chat lease lost before commit -> fails with chat_lease_lost and 0 drafts written!
        self.model.complete_json_fn = None
        ctx_bad_lease = ToolContext(
            store=self.store,
            retriever=self.qa.retriever,
            actor=self.owner,
            snapshot=snap,
            qa=self.qa,
            team_id=self.team_id,
            allowed_projects=frozenset([self.proj_618]),
            role_ceiling={self.proj_618: "owner"},
            conversation_id="chat:missing-lease",
            lease_token="stale-lease-token",
            allow_write_tools=True,
        )
        res_lease = _handle_propose_doc_revision(ctx_bad_lease, ProposeDocRevisionArgs(item_id=item["id"]))
        self.assertFalse(res_lease.ok)
        self.assertEqual(res_lease.error_code, "chat_lease_lost")
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM space_revision_drafts").fetchone()[0], 0)

    # ------------------------------------------------------------------
    # R9: Late cancel bound to old request_id MUST NOT cancel the next turn
    # ------------------------------------------------------------------
    def test_r9_turn_bound_cancel_request_id_protects_next_turn(self):
        ask_body = Ask(team_id="t1", session_id="sess_1", content="hi", request_id="turn_1")
        self.assertEqual(ask_body.request_id, "turn_1")

        reg = ActiveRunRegistry()
        tok1 = CancellationToken()
        tok2 = CancellationToken()
        reg.register("actor1", "sess_1", "turn_1", tok1)
        reg.unregister("actor1", "sess_1", "turn_1")
        reg.register("actor1", "sess_1", "turn_2", tok2)

        # Late cancel for turn_1 MUST NOT touch turn_2!
        self.assertFalse(reg.cancel("actor1", "sess_1", request_id="turn_1"))
        self.assertFalse(tok2.is_cancelled())
        # Matching request_id DOES cancel turn_2.
        self.assertTrue(reg.cancel("actor1", "sess_1", request_id="turn_2"))
        self.assertTrue(tok2.is_cancelled())

    # ------------------------------------------------------------------
    # R10: External MCP tools without readOnlyHint=True fail closed (non-read-only)
    # ------------------------------------------------------------------
    def test_r10_external_mcp_missing_annotations_fails_closed(self):
        class _FakeClient:
            def list_tools(self):
                return [
                    {"name": "no_annotations", "description": "mystery"},
                    {"name": "empty_annotations", "description": "mystery", "annotations": {}},
                    {"name": "explicit_ro", "description": "safe", "annotations": {"readOnlyHint": True}},
                    {"name": "ro_but_destructive", "description": "bad", "annotations": {"readOnlyHint": True, "destructiveHint": True}},
                ]

            def call_tool(self, name, args, **kwargs):
                return {"isError": False, "structuredContent": {"ok": True}}

        reg_ro = ToolRegistry()
        names_ro = register_mcp_tools(reg_ro, _FakeClient(), namespace="ext", read_only_only=True)
        self.assertEqual(names_ro, ["mcp_ext__explicit_ro"])

        reg_all = ToolRegistry()
        register_mcp_tools(reg_all, _FakeClient(), namespace="ext", read_only_only=False)
        self.assertFalse(reg_all.get("mcp_ext__no_annotations").read_only)
        self.assertTrue(reg_all.get("mcp_ext__no_annotations").requires_owner)
        self.assertFalse(reg_all.get("mcp_ext__empty_annotations").read_only)
        self.assertTrue(reg_all.get("mcp_ext__explicit_ro").read_only)
        self.assertFalse(reg_all.get("mcp_ext__ro_but_destructive").read_only)

    # ------------------------------------------------------------------
    # Batch 3: UX polish (colon lead strip, UUID scrub, _summarize question numbers,
    #          locate_relevant_projects probe, non-chat conversation_id history)
    # ------------------------------------------------------------------
    def test_batch3_colon_lead_strip_uuid_scrub_and_summarize_question_numbers(self):
        ev_pool = {"s1:1": {"id": "s1:1", "source_id": "s1", "project_id": self.proj_618, "text": "双方各得15天会员"}}
        raw = (
            f"在 618 大促上线项目 ({self.proj_618}) 中，邀请好友奖励规则如下：\n\n"
            f"1. **奖励**：老用户邀请新用户注册并完成首次任务，双方各得 15 天会员（{self.proj_618}）[E1]。\n"
            "2. **条件**：必须同时满足注册和完成首次任务 [E1]。"
        )
        ans, cids, parts = _extract_grounded_parts(
            raw, ev_pool, {"E1": "s1:1"}, internal_project_ids={self.proj_618}
        )
        # Hollow colon lead-in stripped completely, UUID scrubbed completely, points marked cleanly!
        self.assertNotIn("规则如下：", ans)
        self.assertNotIn(self.proj_618, ans)
        self.assertEqual(len(parts), 2)
        self.assertEqual([p.get("presentation_role") for p in parts], ["point", "point"])
        self.assertEqual(cids, ["s1:1"])

        # Chat._summarize allows project code "618" from question even if body only mentions "15".
        summary = Chat._summarize(
            lambda q, a: "618活动中，老用户邀请新用户注册并完成首次任务，双方各得15天会员。",
            {"question": "618邀请好友有什么奖励？", "answer": ans},
        )
        self.assertIn("618", summary)
        self.assertIn("15天", summary)
        # Fallback strips leading markdown bold `**奖励**：` instead of returning None!
        fallback = Chat._summarize(lambda q, a: "", {"question": "618奖励？", "answer": "**奖励**：双方各得15天会员。"})
        self.assertEqual(fallback, "奖励：双方各得15天会员。")

    def test_batch3_locate_relevant_projects_probe_and_non_chat_multiturn_history(self):
        with self.store.database.connect() as conn:
            snap = (self.store.database.revision(conn), time.time())
        ctx = ToolContext(
            store=self.store,
            retriever=self.qa.retriever,
            actor=self.member,
            snapshot=snap,
            qa=self.qa,
            team_id=self.team_id,
            allowed_projects=frozenset([self.proj_618, self.proj_law]),
            role_ceiling={self.proj_618: "member", self.proj_law: "member"},
        )
        probe_res = _handle_locate_relevant_projects(ctx, LocateRelevantProjectsArgs(query="满减券几点发"))
        self.assertTrue(probe_res.ok)
        matched_ids = [p["project_id"] for p in probe_res.data["matched_projects"]]
        self.assertEqual(matched_ids, [self.proj_618])
        self.assertIn("2025年618活动方案.md", probe_res.data["matched_projects"][0]["matched_titles"])
        # Security invariant: probe NEVER leaks body text or inserts chunks into evidence_pool!
        self.assertEqual(ctx.evidence_pool, {})
        self.assertNotIn("满300减50", json.dumps(probe_res.data, ensure_ascii=False))

        # P1 #5: Non-chat: conversation_id loads prior turn history & stamps AGENT_PROMPT_VERSION!
        seen_sys = []
        call_n = {"n": 0}

        def script_t1(idx, task, messages, tools):
            n = call_n["n"]
            call_n["n"] += 1
            if n == 0:
                return ToolTurnResult(
                    "",
                    (ToolCallItem("s1", "search_knowledge", json.dumps({"query": "满减券", "project_ids": [self.proj_618]})),),
                    "tool_calls",
                    {"total_tokens": 20},
                )
            return ToolTurnResult("618满减券每日10点和16点发放 [E1]。", (), "stop", {"total_tokens": 20})

        self.model.fn = script_t1
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            r1 = self.qa.answer(
                self.member, "618满减券几点发？", None,
                conversation_id="api-conv-001", search_first=True, evidence_mode="records",
                allowed_projects=[self.proj_618, self.proj_law],
            )
        rec1 = self.qa.run(self.member, r1["run_id"])
        self.assertEqual(rec1["prompt_version"], AGENT_PROMPT_VERSION)

        call_n["n"] = 0

        def script_t2(idx, task, messages, tools):
            seen_sys.append(messages[0]["content"])
            n = call_n["n"]
            call_n["n"] += 1
            if n == 0:
                return ToolTurnResult(
                    "",
                    (ToolCallItem("s2", "search_knowledge", json.dumps({"query": "满减档位", "project_ids": [self.proj_618]})),),
                    "tool_calls",
                    {"total_tokens": 20},
                )
            return ToolTurnResult("有满300减50、满500减100两档 [E1]。", (), "stop", {"total_tokens": 20})

        self.model.fn = script_t2
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            r2 = self.qa.answer(
                self.member, "有哪几档？", None,
                conversation_id="api-conv-001", search_first=True, evidence_mode="records",
                allowed_projects=[self.proj_618, self.proj_law],
            )
        self.assertEqual(r2["status"], "answered")
        self.assertIn("618满减券几点发？", seen_sys[0])

    # ------------------------------------------------------------------
    # Residual P1 R1-a: Governance tools (list_stale_docs / propose_doc_revision) must bind
    # zero-citation answers strictly to deterministic structured_answer (never free-form LLM prose).
    # ------------------------------------------------------------------
    def test_r1a_governance_direct_answer_cannot_smuggle_ungrounded_budget_claim_and_legitimate_works(self):
        # 1. Adversarial probe: member asks budget question, model only calls list_stale_docs,
        #    then attempts to output fabricated "采购预算999999元".
        def adversarial_script(idx, task, messages, tools):
            if idx == 0:
                return ToolTurnResult(
                    "",
                    (ToolCallItem("ls_1", "list_stale_docs", "{}"),),
                    "tool_calls",
                    {"total_tokens": 20},
                )
            return ToolTurnResult(
                "618项目已经正式批准采购预算999999元。",
                (),
                "stop",
                {"total_tokens": 25},
            )

        self.model.calls.clear()
        self.model.fn = adversarial_script
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            reply = self.chat.ask(self.member, self.team_id, "sess-r1a-adv", "618已批准的采购预算是多少？", "req-r1a-1")
        self.assertEqual(reply["citations"], [])
        self.assertNotIn("999999", reply["answer"])
        self.assertNotIn("采购预算", reply["answer"])
        rec = self.qa.run(self.member, reply["run_id"])
        self.assertNotIn("999999", rec["answer"])
        self.assertNotIn("采购预算", rec["answer"])

        # 2. Legitimate contrast: create a real stale Space doc and confirm list_stale_docs
        #    and propose_doc_revision return accurate structured governance replies while still
        #    blocking any unrelated fabricated prose appended by the model.
        created = self.client.post(
            "/api/v1/space/documents",
            headers={"Authorization": f"Bearer {self.owner_token}"},
            json={
                "team_id": self.team_id,
                "title": "618运营档案规范",
                "content": "默认保留7天。",
                "tags": ["618大促上线"],
            },
        )
        self.assertEqual(created.status_code, 201, created.text)
        item_id = created.json()["id"]
        while self.store.process_next():
            pass
        while self.qa.retriever.index_next():
            pass
        old_sid = self.client.get(
            f"/api/v1/space/items/{item_id}",
            headers={"Authorization": f"Bearer {self.owner_token}"},
        ).json()["sourceIds"][0]
        new_src = self.store.queue_import(
            self.owner, self.proj_618, "新发布.md", "现行规定保留30天。", [], "project", "req-r1a-pub",
        )
        while self.store.process_next():
            pass
        while self.qa.retriever.index_next():
            pass
        mem = self.app.state.operating_memory
        mem.record_assertions(
            self.owner, self.proj_618, old_sid,
            [{"subject": "运营档案保留天数", "relation": "retention_days", "value": "7天", "quote": "默认保留7天。"}],
        )
        mem.record_assertions(
            self.owner, self.proj_618, new_src["id"],
            [{"subject": "运营档案保留天数", "relation": "retention_days", "value": "30天", "quote": "现行规定保留30天。"}],
        )

        # Legitimate list_stale_docs query
        self.model.calls.clear()
        self.model.fn = adversarial_script
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            gov_reply = self.chat.ask(self.owner, self.team_id, "sess-r1a-legit", "有哪些待治理的过时文档？", "req-r1a-2")
        self.assertEqual(gov_reply["status"], "answered")
        self.assertIn("618运营档案规范", gov_reply["answer"])
        self.assertNotIn("999999", gov_reply["answer"])

        # Legitimate owner propose_doc_revision query (also blocks fabricated prose)
        def draft_script(idx, task, messages, tools):
            if idx == 0:
                return ToolTurnResult(
                    "",
                    (ToolCallItem("pd_1", "propose_doc_revision", json.dumps({"item_id": item_id})),),
                    "tool_calls",
                    {"total_tokens": 20},
                )
            return ToolTurnResult("已批准采购预算888888元。", (), "stop", {"total_tokens": 20})

        self.model.calls.clear()
        self.model.fn = draft_script
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1", "HARNESS_AGENT_WRITE_TOOLS": "1"}):
            draft_reply = self.chat.ask(
                self.owner, self.team_id, "sess-r1a-draft", "帮我为618运营档案规范起草修订草案", "req-r1a-3",
            )
        self.assertEqual(draft_reply["status"], "answered")
        self.assertIn("618运营档案规范", draft_reply["answer"])
        self.assertIn("暂存态修订草案", draft_reply["answer"])
        self.assertNotIn("888888", draft_reply["answer"])
        draft_rec = self.qa.run(self.owner, draft_reply["run_id"])
        rec_sids = {r["source_id"] for r in draft_rec.get("context_refs") or ()}
        self.assertIn(old_sid, rec_sids)
        self.assertIn(new_src["id"], rec_sids)

    def test_r3_propose_doc_revision_registers_provenance_and_blocks_post_delete_step_and_read(self):
        # Create a live Space doc with a 7天 -> 14天 override.
        created = self.client.post(
            "/api/v1/space/documents",
            headers={"Authorization": f"Bearer {self.owner_token}"},
            json={
                "team_id": self.team_id,
                "title": "归档规范-草案溯源",
                "content": "默认保留7天。",
                "tags": ["618大促上线"],
            },
        )
        self.assertEqual(created.status_code, 201, created.text)
        item_id = created.json()["id"]
        while self.store.process_next():
            pass
        while self.qa.retriever.index_next():
            pass
        old_sid = self.client.get(
            f"/api/v1/space/items/{item_id}",
            headers={"Authorization": f"Bearer {self.owner_token}"},
        ).json()["sourceIds"][0]
        new_src = self.store.queue_import(
            self.owner, self.proj_618, "归档14天新规.md", "现行规定保留14天。", [], "project", "req-draft-prov-pub",
        )
        while self.store.process_next():
            pass
        while self.qa.retriever.index_next():
            pass
        mem = self.app.state.operating_memory
        mem.record_assertions(
            self.owner, self.proj_618, old_sid,
            [{"subject": "归档留存天数", "relation": "retention_days", "value": "7天", "quote": "默认保留7天。"}],
        )
        mem.record_assertions(
            self.owner, self.proj_618, new_src["id"],
            [{"subject": "归档留存天数", "relation": "retention_days", "value": "14天", "quote": "现行规定保留14天。"}],
        )

        # Case 1: Normal Owner draft succeeds and persists both original doc and proof_sources in context_refs.
        def normal_draft_script(idx, task, messages, tools):
            if idx == 0:
                return ToolTurnResult(
                    "",
                    (ToolCallItem("pd_ok", "propose_doc_revision", json.dumps({"item_id": item_id})),),
                    "tool_calls",
                    {"total_tokens": 20},
                )
            return ToolTurnResult("已起草草案。", (), "stop", {"total_tokens": 15})

        self.model.complete_json_fn = lambda task, instr, payload, **kw: (
            {
                "summary": "同步为14天",
                "proposed_content": payload["original_content"].replace("7天", "14天"),
                "applied_edge_ids": [u["edge_id"] for u in payload["updates"]],
            },
            {},
        )
        self.model.calls.clear()
        self.model.fn = normal_draft_script
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1", "HARNESS_AGENT_WRITE_TOOLS": "1"}):
            ok_reply = self.chat.ask(self.owner, self.team_id, "sess-draft-ok", "请起草归档规范修订草案", "req-dp-1")
        self.assertEqual(ok_reply["status"], "answered")
        ok_rec = self.qa.run(self.owner, ok_reply["run_id"])
        ok_sids = {r["source_id"] for r in ok_rec.get("context_refs") or ()}
        self.assertIn(old_sid, ok_sids)
        self.assertIn(new_src["id"], ok_sids)

        # Case 2: Delete original Space doc right after compile_revision_draft succeeds, BEFORE Step 2 LLM call.
        # Next model call MUST NOT execute (blocked by verify_live_context with 404), AND previously saved
        # draft run MUST now also fail closed with 404 on qa.run().
        from harness.governance.live_docs import SpaceLiveDocService

        orig_compile = SpaceLiveDocService.compile_revision_draft

        def compile_then_delete(self_svc, *args, **kwargs):
            res = orig_compile(self_svc, *args, **kwargs)
            del_resp = self.client.delete(
                f"/api/v1/space/items/{item_id}",
                headers={"Authorization": f"Bearer {self.owner_token}"},
            )
            self.assertIn(del_resp.status_code, (200, 204), del_resp.text)
            return res

        def mid_delete_script(idx, task, messages, tools):
            if idx == 0:
                return ToolTurnResult(
                    "",
                    (ToolCallItem("pd_del", "propose_doc_revision", json.dumps({"item_id": item_id})),),
                    "tool_calls",
                    {"total_tokens": 20},
                )
            raise AssertionError("Step 2 model call must never receive stale Diff after original doc deletion!")

        self.model.calls.clear()
        self.model.fn = mid_delete_script
        with patch.object(SpaceLiveDocService, "compile_revision_draft", compile_then_delete):
            with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1", "HARNESS_AGENT_WRITE_TOOLS": "1"}):
                with self.assertRaises(StoreError) as cm:
                    self.chat.ask(self.owner, self.team_id, "sess-draft-del", "再次起草归档规范修订草案", "req-dp-2")
        self.assertEqual(cm.exception.status, 404)
        self.assertEqual(len(self.model.calls), 1)
        # Previously persisted run citing the deleted doc must now also return 404 on read.
        with self.assertRaises(StoreError) as cm_read:
            self.qa.run(self.owner, ok_reply["run_id"])
        self.assertEqual(cm_read.exception.status, 404)

    # ------------------------------------------------------------------
    # Residual P1 R1-b: Uncited first paragraph must NEVER bypass as a top conclusion
    # or leak into Chat._summarize; top summary must derive strictly from grounded prose.
    # ------------------------------------------------------------------
    def test_r1b_uncited_first_paragraph_dropped_and_never_pollutes_summary(self):
        seen_summary_inputs = []
        self.model.summarize_answer = lambda q, a: (seen_summary_inputs.append(a) or f"总结：{a}")

        def script(idx, task, messages, tools):
            if idx == 0:
                return ToolTurnResult(
                    "",
                    (ToolCallItem("sr_1", "search_knowledge", json.dumps({"query": "618 满减券", "project_ids": [self.proj_618]})),),
                    "tool_calls",
                    {"total_tokens": 20},
                )
            return ToolTurnResult(
                "采购预算已经正式批准为999999元。\n\n618满减券每日10点和16点发放，满300减50、满500减100。[E1]",
                (),
                "stop",
                {"total_tokens": 30},
            )

        self.model.calls.clear()
        self.model.fn = script
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            reply = self.chat.ask(self.member, self.team_id, "sess-r1b", "618满减券和预算规则是什么？", "req-r1b-1")

        self.assertEqual(reply["status"], "answered")
        self.assertNotIn("999999", reply["answer"])
        self.assertNotIn("999999", reply.get("summary") or "")
        self.assertTrue(seen_summary_inputs)
        self.assertNotIn("999999", seen_summary_inputs[0])
        self.assertIn("满300减50", reply["answer"])
        self.assertTrue(all(p["citation_ids"] for p in reply["answer_parts"]))
        rec = self.qa.run(self.member, reply["run_id"])
        self.assertNotIn("999999", rec["answer"])
        self.assertNotIn("999999", rec.get("summary") or "")

        # Legitimate multi-point grounded answer still produces ["point", "point"] + derived summary.
        def legit_script(idx, task, messages, tools):
            if idx == 0:
                return ToolTurnResult(
                    "",
                    (ToolCallItem("sr_2", "search_knowledge", json.dumps({"query": "618 满减券", "project_ids": [self.proj_618]})),),
                    "tool_calls",
                    {"total_tokens": 20},
                )
            return ToolTurnResult(
                "618满减券每日10点和16点各发一场。[E1]\n\n满减券共有满300减50和满500减100两档。[E1]",
                (),
                "stop",
                {"total_tokens": 30},
            )

        self.model.calls.clear()
        self.model.fn = legit_script
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            legit = self.chat.ask(self.member, self.team_id, "sess-r1b-legit", "618满减券几点发、有哪几档？", "req-r1b-2")
        self.assertEqual(legit["status"], "answered")
        self.assertEqual([p.get("presentation_role") for p in legit["answer_parts"]], ["point", "point"])
        self.assertIn("10点", legit["summary"])

    # ------------------------------------------------------------------
    # Residual P1 R3: Mid-turn revocation of recent_turns history MUST block the next
    # model call before old history answers are resent, and block persisted run reads.
    # ------------------------------------------------------------------
    def test_r3_mid_turn_revocation_of_recent_history_blocks_next_model_call_and_reads(self):
        # Turn 1: grounded answer establishing recent history in proj_618
        def t1_script(idx, task, messages, tools):
            if idx == 0:
                return ToolTurnResult(
                    "",
                    (ToolCallItem("s1", "search_knowledge", json.dumps({"query": "满减券", "project_ids": [self.proj_618]})),),
                    "tool_calls",
                    {"total_tokens": 20},
                )
            return ToolTurnResult("618满减券每日10点和16点发放，满300减50。[E1]", (), "stop", {"total_tokens": 20})

        self.model.calls.clear()
        self.model.fn = t1_script
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            r1 = self.chat.ask(self.member, self.team_id, "sess-r3-hist", "618满减券规则是什么？", "req-r3-1")
        self.assertEqual(r1["status"], "answered")

        # Turn 2: recent history is injected into Step 1. After Step 1 calls list_authorized_projects
        # (which creates NO new evidence_pool entries), revoke member from proj_618.
        # Step 2 MUST NOT invoke the model at all!
        def t2_script(idx, task, messages, tools):
            if idx == 0:
                # Confirm recent history was indeed loaded in Step 1.
                self.assertIn("618满减券每日10点和16点发放", messages[0]["content"])
                # Revoke member's membership in proj_618 mid-turn before Step 2.
                with self.store.database.connect(write=True) as conn:
                    conn.execute(
                        "DELETE FROM memberships WHERE user_id = ? AND project_id = ?",
                        (self.member["id"], self.proj_618),
                    )
                self.store.cache.invalidate()
                return ToolTurnResult(
                    "",
                    (ToolCallItem("lp_1", "list_authorized_projects", "{}"),),
                    "tool_calls",
                    {"total_tokens": 20},
                )
            raise AssertionError("Step 2 model call must never execute after recent-history revocation!")

        self.model.calls.clear()
        self.model.fn = t2_script
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            with self.assertRaises(StoreError) as cm:
                self.chat.ask(self.member, self.team_id, "sess-r3-hist", "再确认一下刚刚说的档位？", "req-r3-2")
        self.assertEqual(cm.exception.status, 404)
        self.assertEqual(len(self.model.calls), 1)

        # Restore membership, run a clean Turn 2 to confirm history_refs is persisted, then revoke
        # afterwards and confirm qa.run(member, r2_id) fails closed with 404.
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'member')", (self.member["id"], self.proj_618))
        self.store.cache.invalidate()

        def t2_clean(idx, task, messages, tools):
            if idx == 0:
                return ToolTurnResult(
                    "",
                    (ToolCallItem("s2", "search_knowledge", json.dumps({"query": "法务 审查", "project_ids": [self.proj_law]})),),
                    "tool_calls",
                    {"total_tokens": 20},
                )
            return ToolTurnResult("法务合同须经过三级法务审查。[E1]", (), "stop", {"total_tokens": 20})

        self.model.calls.clear()
        self.model.fn = t2_clean
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            r2 = self.chat.ask(self.member, self.team_id, "sess-r3-hist", "法务审查有几级？", "req-r3-3")
        self.assertEqual(r2["status"], "answered")
        rec2 = self.qa.run(self.member, r2["run_id"])
        self.assertIn("history_refs", rec2)
        self.assertIn(self.proj_618, rec2["history_refs"]["project_ids"])

        # Now revoke proj_618 (used only via recent history of Turn 2, NOT Turn 2's own proj_law!)
        with self.store.database.connect(write=True) as conn:
            conn.execute(
                "DELETE FROM memberships WHERE user_id = ? AND project_id = ?",
                (self.member["id"], self.proj_618),
            )
        self.store.cache.invalidate()
        with self.assertRaises(StoreError) as cm2:
            self.qa.run(self.member, r2["run_id"])
        self.assertEqual(cm2.exception.status, 404)

    # ------------------------------------------------------------------
    # Generic 404 fix: verify_live_context & _validate_record must NOT false-404 on
    # project-scoped SHARED_PROJECT sources or superseded memory provenance while still
    # failing closed when the actor loses access to all applicable projects.
    # ------------------------------------------------------------------
    def test_verify_live_context_handles_scoped_shared_and_superseded_memory_sources(self):
        # Create a SHARED_PROJECT source scoped via source_applicability ONLY to self.proj_618.
        scoped_shared = self.store.queue_import(
            self.owner,
            SHARED_PROJECT,
            "共享618专属总则.md",
            "618专项适用共享规范：营销应急审批额度上限2000元。",
            [],
            "project",
            "req-scoped-shared-1",
            applies_to=[self.proj_618],
        )
        while self.store.process_next():
            pass
        while self.qa.retriever.index_next():
            pass
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'member')", (self.member["id"], SHARED_PROJECT))
        self.store.cache.invalidate()

        with self.store.database.connect() as conn:
            snap = (self.store.database.revision(conn), time.time())
        ctx = ToolContext(
            store=self.store,
            retriever=self.qa.retriever,
            actor=self.member,
            snapshot=snap,
            qa=self.qa,
            team_id=self.team_id,
            allowed_projects=frozenset({self.proj_618, self.proj_law, SHARED_PROJECT}),
        )
        ctx.register_memory_sources({scoped_shared["id"]})
        # Must succeed without spurious 404 while member has proj_618 access.
        ctx.verify_live_context()

        # Once member loses access to proj_618 (even while retaining SHARED_PROJECT), must fail closed with 404!
        with self.store.database.connect(write=True) as conn:
            conn.execute(
                "DELETE FROM memberships WHERE user_id = ? AND project_id = ?",
                (self.member["id"], self.proj_618),
            )
        self.store.cache.invalidate()
        with self.assertRaises(StoreError) as cm:
            ctx.verify_live_context()
        self.assertEqual(cm.exception.status, 404)


if __name__ == "__main__":
    unittest.main()
