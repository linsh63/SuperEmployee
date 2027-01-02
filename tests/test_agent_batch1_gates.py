"""Permanent adversarial regression tests for Batch 1 reliability gates (R1-R5 + P0 #1-#3)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from harness.agent.loop import AgentLoopConfig, BoundedAgentLoop
from harness.agent.tools import (
    ListStaleDocsArgs,
    LookupEntityMemoryArgs,
    ReadSourceSectionArgs,
    SearchKnowledgeArgs,
    ToolContext,
    _handle_list_stale_docs,
    _handle_lookup_entity_memory,
    _handle_read_source_section,
    _handle_search_knowledge,
    build_default_tool_registry,
)
from harness.backend import create_app
from harness.backend.chat import Chat
from harness.backend.store import StoreError
from harness.operating_memory.service import OperatingMemoryService
from harness.qa.providers import ToolCallItem, ToolTurnResult


class _StubEmbedder:
    name = "batch1-gate-fixture"

    def embed(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]


class _ScriptedModel:
    name = "batch1-scripted"

    def __init__(self, fn):
        self.fn = fn
        self.calls = []

    def complete_with_tools(
        self,
        task,
        messages,
        tools=None,
        *,
        tool_choice="auto",
        max_tokens=1800,
        on_delta=None,
        cancel_token=None,
        client=None,
        stream=True,
    ) -> ToolTurnResult:
        idx = len(self.calls)
        self.calls.append({"task": task, "messages": list(messages), "tools": tools, "tool_choice": tool_choice})
        return self.fn(idx, task, messages, tools)


class Batch1ReliabilityGatesTests(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.model = _ScriptedModel(lambda *a: ToolTurnResult("ok", (), "stop", {"total_tokens": 5}))
        self.app = create_app(Path(self._tmp.name), qa_model=self.model, embedder=_StubEmbedder())
        self.client = self.enterContext(TestClient(self.app))
        self.store = self.app.state.store
        self.qa = self.app.state.qa
        self.chat = Chat(self.store, self.qa)

        self.owner = self.store.bootstrap_admin("owner@b1.test", "StrongPass123!")
        self.member = self.store.create_user("member@b1.test", "StrongPass123!")
        self.owner_token = self.store.login("owner@b1.test", "StrongPass123!")
        self.member_token = self.store.login("member@b1.test", "StrongPass123!")

        team = self.client.post(
            "/api/v1/teams",
            headers={"Authorization": f"Bearer {self.owner_token}"},
            json={"name": "治理安全测试团队"},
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
        self.proj_id = p1["id"]
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'owner')", (self.owner["id"], self.proj_id))
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'member')", (self.member["id"], self.proj_id))
        self.store.cache.invalidate()

        self.src = self.store.queue_import(
            self.owner,
            self.proj_id,
            "档案保留规范.md",
            "档案保留规范：默认档案保留7天，预算总额为10000元。",
            [],
            "project",
            "req-doc-1",
        )
        while self.store.process_next():
            pass
        while self.qa.retriever.index_next():
            pass

    def _snapshot(self):
        with self.store.database.connect() as conn:
            return self.store.database.revision(conn), time.time()

    # ------------------------------------------------------------------
    # R1: Catalog-only fabrication, empty retrieval fabrication, and no lexical citation forgery
    # ------------------------------------------------------------------
    def test_r1_catalog_only_fabrication_cannot_save_answered_or_persist_fake_claim(self):
        def script(idx, task, messages, tools):
            if idx == 0:
                return ToolTurnResult(
                    "",
                    (ToolCallItem("lp_1", "list_authorized_projects", "{}"),),
                    "tool_calls",
                    {"total_tokens": 20},
                )
            # Adversarial model attempts to fabricate a business approval without calling any knowledge tool.
            return ToolTurnResult(
                "已正式批准采购预算999999元。",
                (),
                "stop",
                {"total_tokens": 25},
            )

        self.model.fn = script
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            reply = self.chat.ask(self.member, self.team_id, "sess-r1-cat", "采购预算批了多少？", "req-r1-1")
        self.assertEqual(reply["status"], "insufficient_evidence")
        self.assertEqual(reply["citations"], [])
        self.assertNotIn("999999", reply["answer"])
        record = self.qa.run(self.member, reply["run_id"])
        self.assertEqual(record["status"], "insufficient_evidence")
        self.assertNotIn("999999", record["answer"])

    def test_r1_empty_retrieval_fabrication_is_scrubbed_to_safe_refusal(self):
        # Second project with zero indexed docs.
        p_empty = self.client.post(
            f"/api/v1/teams/{self.team_id}/projects",
            headers={"Authorization": f"Bearer {self.owner_token}"},
            json={
                "name": "空资料项目",
                "bound_group_ids": ["g_empty"],
                "new_external_groups": [{
                    "id": "g_empty", "platform": "internal", "platformLabel": "内部",
                    "groupName": "空群", "isMultiProject": False,
                }],
            },
        ).json()["id"]
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'member')", (self.member["id"], p_empty))
        self.store.cache.invalidate()

        def script(idx, task, messages, tools):
            if idx == 0:
                return ToolTurnResult(
                    "",
                    (ToolCallItem("s_empty", "search_knowledge", json.dumps({"query": "机密预算", "project_ids": [p_empty]})),),
                    "tool_calls",
                    {"total_tokens": 20},
                )
            return ToolTurnResult("已确认机密预算为888888元。", (), "stop", {"total_tokens": 20})

        self.model.fn = script
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            reply = self.chat.ask(self.member, self.team_id, "sess-r1-empty", "空资料项目机密预算是多少？", "req-r1-2")
        self.assertEqual(reply["status"], "insufficient_evidence")
        self.assertEqual(reply["citations"], [])
        self.assertNotIn("888888", reply["answer"])

    def test_r1_no_lexical_overlap_citation_forgery_and_citation_repair(self):
        # Even if model echoes exact numbers/words from retrieved chunk without [E#], system must NOT
        # forge citations by lexical overlap: it triggers citation repair, and if still uncited, rejects.
        def script_refuse_cite(idx, task, messages, tools):
            if idx == 0:
                return ToolTurnResult(
                    "",
                    (ToolCallItem("s1", "search_knowledge", json.dumps({"query": "预算", "project_ids": [self.proj_id]})),),
                    "tool_calls",
                    {"total_tokens": 20},
                )
            # Refuses to add [E1] even after citation repair nudge!
            return ToolTurnResult("档案保留规范默认档案保留7天，预算总额为10000元。", (), "stop", {"total_tokens": 25})

        self.model.fn = script_refuse_cite
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            reply = self.chat.ask(self.member, self.team_id, "sess-r1-nocite", "618预算是多少？", "req-r1-3")
        # Citation repair prompt was sent on step 2, and final answer was NOT forged into `answered`.
        self.assertEqual(len(self.model.calls), 3)
        self.assertEqual(reply["status"], "insufficient_evidence")
        self.assertEqual(reply["citations"], [])
        self.assertNotIn("10000", reply["answer"])

    # ------------------------------------------------------------------
    # R2: Governance list_stale_docs strictly obeys allowed_projects & role_ceiling
    # ------------------------------------------------------------------
    def test_r2_list_stale_docs_enforces_session_allowed_projects_and_role_ceiling(self):
        # Create a Space document + superseded operating-memory edge so it appears in GovernanceViews.queue.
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
        detail = self.client.get(
            f"/api/v1/space/items/{item['id']}",
            headers={"Authorization": f"Bearer {self.owner_token}"},
        ).json()
        old_sid = detail["sourceIds"][0]

        mem = self.app.state.operating_memory
        mem.record_assertions(
            self.owner, self.proj_id, old_sid,
            [{"subject": "档案保留期限", "relation": "retention_days", "value": "7天", "quote": "档案保留7天。"}],
        )
        new_src = self.store.queue_import(
            self.owner, self.proj_id, "新归档规范.md", "新版规定：档案保留30天。", [], "project", "req-new-doc"
        )
        while self.store.process_next():
            pass
        while self.qa.retriever.index_next():
            pass
        mem.record_assertions(
            self.owner, self.proj_id, new_src["id"],
            [{"subject": "档案保留期限", "relation": "retention_days", "value": "30天", "quote": "档案保留30天。"}],
        )

        # Baseline with proj_id allowed: owner sees the stale doc.
        ctx_allowed = ToolContext(
            store=self.store,
            retriever=self.qa.retriever,
            actor=self.owner,
            snapshot=self._snapshot(),
            qa=self.qa,
            team_id=self.team_id,
            allowed_projects=frozenset([self.proj_id]),
            role_ceiling={self.proj_id: "owner"},
        )
        res_ok = _handle_list_stale_docs(ctx_allowed, ListStaleDocsArgs())
        self.assertTrue(res_ok.ok)
        self.assertEqual(res_ok.data["doc_count"], 1)
        self.assertEqual(res_ok.data["docs"][0]["title"], "归档规范")

        # Adversarial session scope: allowed_projects=() / role_ceiling={} MUST return 0 docs & 0 counts!
        ctx_empty = ToolContext(
            store=self.store,
            retriever=self.qa.retriever,
            actor=self.owner,
            snapshot=self._snapshot(),
            qa=self.qa,
            team_id=self.team_id,
            allowed_projects=frozenset(),
            role_ceiling={},
        )
        res_blocked = _handle_list_stale_docs(ctx_empty, ListStaleDocsArgs())
        self.assertTrue(res_blocked.ok)
        self.assertEqual(res_blocked.data["doc_count"], 0)
        self.assertEqual(res_blocked.data["docs"], [])

    # ------------------------------------------------------------------
    # R3: Mid-turn revocation aborts BEFORE the next LLM call
    # ------------------------------------------------------------------
    def test_r3_mid_turn_revocation_aborts_before_next_model_call(self):
        def script(idx, task, messages, tools):
            if idx == 0:
                return ToolTurnResult(
                    "",
                    (ToolCallItem("s_rev", "search_knowledge", json.dumps({"query": "预算", "project_ids": [self.proj_id]})),),
                    "tool_calls",
                    {"total_tokens": 30},
                )
            raise AssertionError("Step 2 LLM must NEVER be called after mid-turn membership revocation!")

        ctx = ToolContext(
            store=self.store,
            retriever=self.qa.retriever,
            actor=self.member,
            snapshot=self._snapshot(),
            qa=self.qa,
            team_id=self.team_id,
            allowed_projects=frozenset([self.proj_id]),
            role_ceiling={self.proj_id: "member"},
        )

        # Wrap executor so membership is revoked in SQLite right after Step 1 tool finishes!
        loop = BoundedAgentLoop(_ScriptedModel(script), build_default_tool_registry(), config=AgentLoopConfig(max_steps=4))
        orig_exec = loop.executor.execute_batch

        def exec_then_revoke(calls, context, **kwargs):
            records = orig_exec(calls, context, **kwargs)
            with self.store.database.connect(write=True) as conn:
                conn.execute("DELETE FROM memberships WHERE user_id = ? AND project_id = ?", (self.member["id"], self.proj_id))
            self.store.cache.invalidate()
            return records

        loop.executor.execute_batch = exec_then_revoke
        with self.assertRaises(StoreError) as err_ctx:
            loop.run(
                ctx,
                "618预算是多少？",
                catalog=[{"id": self.proj_id, "name": "618大促上线", "role": "member"}],
                server_time_cst="2026-12-27T19:00:00+08:00",
            )
        self.assertEqual(err_ctx.exception.status, 404)
        self.assertEqual(len(loop.model.calls), 1)

    # ------------------------------------------------------------------
    # R4: read_source_section preserves governance/review metadata and enforces snapshot visibility
    # ------------------------------------------------------------------
    def test_r4_read_source_section_preserves_existing_metadata_and_checks_snapshot(self):
        with self.store.database.connect() as conn:
            chunk_id = conn.execute("SELECT id FROM qa_chunks WHERE source_id = ? LIMIT 1", (self.src["id"],)).fetchone()["id"]
            rev_now = self.store.database.revision(conn)

        ctx = ToolContext(
            store=self.store,
            retriever=self.qa.retriever,
            actor=self.member,
            snapshot=(rev_now, time.time()),
            qa=self.qa,
            team_id=self.team_id,
            allowed_projects=frozenset([self.proj_id]),
            role_ceiling={self.proj_id: "member"},
        )
        # Seed evidence_pool with rich governance + review metadata (as produced by search_knowledge).
        ctx.register_evidence([{
            "id": chunk_id,
            "source_id": self.src["id"],
            "project_id": self.proj_id,
            "locator": "档案保留规范.md#chunk-1",
            "text": "默认档案保留7天",
            "applicable_project_ids": [self.proj_id],
            "knowledge_version_id": None,
            "governance": {"status": "superseded", "superseded_clauses": [{"clause": "7天"}]},
            "team_reviews": [{"id": "rev1", "status": "approved", "statement": "改为30天"}],
            "source_review_state": "reviewed",
        }])
        res = _handle_read_source_section(ctx, ReadSourceSectionArgs(source_id=self.src["id"], char_start=0))
        self.assertTrue(res.ok)
        stored = ctx.evidence_pool[chunk_id]
        self.assertEqual(stored["governance"]["status"], "superseded")
        self.assertEqual(stored["team_reviews"][0]["id"], "rev1")
        self.assertEqual(stored["source_review_state"], "reviewed")
        # Section observation itself surfaces the preserved governance status!
        self.assertTrue(any(
            m.get("governance", {}).get("status") == "superseded"
            for m in res.data.get("chunk_governance", ())
        ))

        # Snapshot revision earlier than when the source was indexed MUST be denied by read_source_section!
        ctx_old = ToolContext(
            store=self.store,
            retriever=self.qa.retriever,
            actor=self.member,
            snapshot=(0, time.time()),
            qa=self.qa,
            team_id=self.team_id,
            allowed_projects=frozenset([self.proj_id]),
            role_ceiling={self.proj_id: "member"},
        )
        res_old = _handle_read_source_section(ctx_old, ReadSourceSectionArgs(source_id=self.src["id"], char_start=0))
        self.assertFalse(res_old.ok)
        self.assertEqual(res_old.error_code, "permission_denied")

    # ------------------------------------------------------------------
    # R5: Future depends_on edges excluded + same-turn as_of inheritance & multi-point safety
    # ------------------------------------------------------------------
    def test_r5_future_dependencies_excluded_and_as_of_inheritance(self):
        mem = self.app.state.operating_memory
        now = time.time()
        mem.record_assertions(
            self.owner, self.proj_id, self.src["id"],
            [
                {
                    "subject": "档案保留规则",
                    "relation": "retention_days",
                    "value": "7天",
                    "quote": "默认档案保留7天",
                },
                {
                    "subject": "现行归档手册",
                    "relation": "depends_on",
                    "object": "档案保留规则",
                    "value": "依赖档案保留规则",
                    "quote": "默认档案保留7天",
                },
            ],
            valid_at=now - 3600,
        )
        # Future dependency (valid tomorrow!) -> MUST NOT appear at `now`!
        mem.record_assertions(
            self.owner, self.proj_id, self.src["id"],
            [
                {
                    "subject": "供应商未来模板",
                    "relation": "depends_on",
                    "object": "档案保留规则",
                    "value": "明天起依赖档案保留规则",
                    "quote": "默认档案保留7天",
                },
            ],
            valid_at=now + 86400,
        )
        with self.store.database.connect() as conn:
            rev = self.store.database.revision(conn)

        ctx = ToolContext(
            store=self.store,
            retriever=self.qa.retriever,
            actor=self.member,
            snapshot=(rev, now),
            qa=self.qa,
            team_id=self.team_id,
            allowed_projects=frozenset([self.proj_id]),
            role_ceiling={self.proj_id: "member"},
        )
        res = _handle_lookup_entity_memory(ctx, LookupEntityMemoryArgs(query="档案保留规则", project_ids=[self.proj_id], include_hops=2))
        self.assertTrue(res.ok)
        dep_names = [d["dependent_entity"] for d in res.data["downstream_dependencies"]]
        self.assertIn("现行归档手册", dep_names)
        self.assertNotIn("供应商未来模板", dep_names)
        # Entity state card also carries real grounded [E#] ref registered into evidence_pool!
        self.assertTrue(any(st.get("refs") for ent in res.data["entities"] for st in ent["states"]))

        # Same-turn as_of inheritance: search_knowledge(as_of=2025-01-01) -> lookup_entity_memory() inherits 2025-01-01!
        ctx_hist = ToolContext(
            store=self.store,
            retriever=self.qa.retriever,
            actor=self.member,
            snapshot=(rev, now),
            qa=self.qa,
            team_id=self.team_id,
            allowed_projects=frozenset([self.proj_id]),
            role_ceiling={self.proj_id: "member"},
        )
        r_search = _handle_search_knowledge(ctx_hist, SearchKnowledgeArgs(query="档案", project_ids=[self.proj_id], as_of="2025-01-01"))
        self.assertTrue(r_search.ok)
        self.assertTrue(r_search.data["knowledge_at_cst"].startswith("2025-01-01"))
        r_mem = _handle_lookup_entity_memory(ctx_hist, LookupEntityMemoryArgs(query="档案保留规则", project_ids=[self.proj_id]))
        self.assertTrue(r_mem.ok)
        self.assertTrue(r_mem.data["knowledge_at_cst"].startswith("2025-01-01"))
        self.assertIsNotNone(ctx_hist.requested_as_of)

        # Multi-timestamp comparison: second distinct as_of clears single-timestamp requested_as_of!
        _handle_search_knowledge(ctx_hist, SearchKnowledgeArgs(query="档案", project_ids=[self.proj_id], as_of="2025-06-01"))
        self.assertIsNone(ctx_hist.requested_as_of)

    # ------------------------------------------------------------------
    # P0 #2 & #3: Single-project / explicit scope auto-lock & record['request_type']
    # ------------------------------------------------------------------
    def test_p0_single_project_scope_auto_locks_and_clarify_records_request_type(self):
        seen_sys = []

        def script_single(idx, task, messages, tools):
            seen_sys.append(messages[0]["content"])
            if idx == 0:
                return ToolTurnResult(
                    "",
                    (ToolCallItem("s_only", "search_knowledge", json.dumps({"query": "预算", "project_ids": [self.proj_id]})),),
                    "tool_calls",
                    {"total_tokens": 20},
                )
            return ToolTurnResult("预算总额为10000元 [E1]。", (), "stop", {"total_tokens": 20})

        self.model.fn = script_single
        # Mimic Feishu dedicated group: allowed_projects=[self.proj_id] (single non-shared project).
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            res = self.qa.answer(
                self.member,
                "这个项目的预算是多少？",
                None,
                search_first=True,
                evidence_mode="records",
                allowed_projects=[self.proj_id],
            )
        self.assertEqual(res["status"], "answered")
        self.assertIn("【本轮已确定锁定的目标项目】618大促上线", seen_sys[0])
        rec = self.qa.run(self.member, res["run_id"])
        self.assertEqual(rec["request_type"], "work")

        # Clarify with zero context_refs MUST record request_type == 'clarify' for feishu._answer_delivery!
        self.model.calls.clear()
        self.model.fn = lambda idx, task, messages, tools: ToolTurnResult(
            "",
            (ToolCallItem("cl_1", "ask_clarification", json.dumps({"message": "请问是哪个项目？", "candidate_project_ids": [self.proj_id]})),),
            "tool_calls",
            {"total_tokens": 15},
        )
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            cl_res = self.chat.ask(self.member, self.team_id, "sess-p0-cl", "预算多少？", "req-p0-cl")
        cl_rec = self.qa.run(self.member, cl_res["run_id"])
        self.assertEqual(cl_rec["status"], "clarify")
        self.assertEqual(cl_rec["request_type"], "clarify")


if __name__ == "__main__":
    unittest.main()
