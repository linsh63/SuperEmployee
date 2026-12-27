import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from harness.agent.cancellation import CancellationToken, TurnCancelledError
from harness.agent.loop import AgentLoopConfig, BoundedAgentLoop
from harness.agent.tools import ToolContext, build_default_tool_registry
from harness.backend import create_app
from harness.backend.chat import Chat, _evidence_line
from harness.backend.chat_api import Ask, chat_routes
from harness.qa.providers import ToolCallItem, ToolTurnResult


class _StubEmbedder:
    name = "agent-loop-fixture"

    def embed(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]


class _ScriptedToolModel:
    name = "scripted-tool-model"

    def __init__(self, script_fn):
        self._script_fn = script_fn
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
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        call_index = len(self.calls)
        self.calls.append({"task": task, "messages": list(messages), "tools": tools, "tool_choice": tool_choice})
        return self._script_fn(call_index, task, messages, tools, cancel_token)


class AgentLoopE2ETests(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.model = _ScriptedToolModel(lambda *args: ToolTurnResult("你好！", (), "stop", {"total_tokens": 10}))
        self.app = create_app(Path(self._tmp.name), qa_model=self.model, embedder=_StubEmbedder())
        self.client = self.enterContext(TestClient(self.app))
        self.store = self.app.state.store
        self.qa = self.app.state.qa
        self.chat = Chat(self.store, self.qa)

        self.owner = self.store.bootstrap_admin("owner@loop.test", "StrongPass123!")
        self.member = self.store.create_user("member@loop.test", "StrongPass123!")
        self.owner_token = self.store.login("owner@loop.test", "StrongPass123!")
        self.member_token = self.store.login("member@loop.test", "StrongPass123!")

        res = self.client.post(
            "/api/v1/teams",
            headers={"Authorization": f"Bearer {self.owner_token}"},
            json={"name": "研发协作团队"},
        )
        self.assertEqual(res.status_code, 201)
        self.team = res.json()
        self.team_id = self.team["id"]
        self.client.post(
            "/api/v1/teams/join",
            headers={"Authorization": f"Bearer {self.member_token}"},
            json={"invite_code": self.team["inviteCode"]},
        )
        proj = self.client.post(
            f"/api/v1/teams/{self.team_id}/projects",
            headers={"Authorization": f"Bearer {self.owner_token}"},
            json={
                "name": "618大促上线",
                "bound_group_ids": ["grp_618"],
                "new_external_groups": [{
                    "id": "grp_618",
                    "platform": "internal",
                    "platformLabel": "内部",
                    "groupName": "618专项群",
                    "isMultiProject": False,
                }],
            },
        )
        self.assertEqual(proj.status_code, 201)
        self.proj_id = proj.json()["id"]
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'owner')", (self.owner["id"], self.proj_id))
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'member')", (self.member["id"], self.proj_id))
        self.store.cache.invalidate()

        self.doc_text = (
            "# 2025年618活动方案\n\n"
            "## 预算分配表\n"
            "| 科目 | 金额 | 备注 |\n"
            "| --- | --- | --- |\n"
            "| 奖品成本 | 5000 | 会员时长、实物周边等 |\n"
            "| 广告投放 | 3000 | 站内信息流投放 |\n"
            "| 设计制作 | 1000 | 页面视觉设计 |\n"
            "| 应急备用 | 1000 | 突发活动保障 |\n"
            "| 总计 | 10000 | 2025年618方案总预算10000元 |\n"
        )
        self.src = self.store.queue_import(
            self.owner, self.proj_id, "2025年618活动方案.md", self.doc_text, [], "project", "req-618"
        )
        while self.store.process_next():
            pass
        while self.qa.retriever.index_next():
            pass

    def test_bc16_evidence_line_prefers_conclusion_total_row_over_detail_row(self):
        answer = "现有2025年618方案列明总预算10000元。\n\n1. 其中奖品成本5000元（会员时长、实物周边等），广告投放3000元。"
        line = _evidence_line(self.doc_text, "这个项目的预算是多少？", answer)
        self.assertIn("10000", line)
        self.assertNotIn("5000", line)

    def test_multihop_parallel_tools_grounded_citations_and_hallucination_strip(self):
        captured_chunk_id = {}

        def script(idx, task, messages, tools, cancel_token):
            if idx == 0:
                return ToolTurnResult(
                    content="",
                    tool_calls=(
                        ToolCallItem("tc_1", "search_knowledge", json.dumps({"query": "618 总预算", "project_ids": [self.proj_id]})),
                        ToolCallItem("tc_2", "lookup_entity_memory", json.dumps({"query": "618 预算", "project_ids": [self.proj_id]})),
                    ),
                    finish_reason="tool_calls",
                    usage={"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130},
                )
            if idx == 1:
                # Inspect search_knowledge observation to grab real chunk_id and source_id.
                obs = json.loads(messages[-2]["content"])
                ev = obs["evidence"][0]
                captured_chunk_id["id"] = ev["chunk_id"]
                return ToolTurnResult(
                    content="",
                    tool_calls=(
                        ToolCallItem("tc_3", "read_source_section", json.dumps({
                            "source_id": ev["source_id"], "char_start": 0, "char_end": 600
                        })),
                    ),
                    finish_reason="tool_calls",
                    usage={"prompt_tokens": 180, "completion_tokens": 20, "total_tokens": 200},
                )
            # Emit one real citation and one hallucinated citation ID to verify strict whitelist.
            real_cid = captured_chunk_id["id"]
            return ToolTurnResult(
                content=f"2025年618大促方案总预算为10000元 [{real_cid}]，其他未证实项 [fake_src:99]。",
                tool_calls=(),
                finish_reason="stop",
                usage={"prompt_tokens": 220, "completion_tokens": 40, "total_tokens": 260},
            )

        self.model._script_fn = script
        events = []
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            reply = self.chat.ask(
                self.member,
                self.team_id,
                "sess-multihop",
                "618大促总预算是多少？",
                "req-mh-1",
                on_event=lambda k, d: events.append((k, d)),
            )

        self.assertEqual(reply["status"], "answered")
        self.assertIn("10000元", reply["answer"])
        self.assertNotIn("fake_src:99", reply["answer"])
        self.assertEqual([c["id"] for c in reply["citations"]], [captured_chunk_id["id"]])
        self.assertIn("10000", reply["citations"][0]["snippet"])

        # Verify persisted qa_runs audit record has tool_trace & stop_reason.
        record = self.qa.run(self.member, reply["run_id"])
        self.assertTrue(record["agent_loop"])
        self.assertEqual(record["stop_reason"], "completed")
        self.assertEqual(len(record["tool_trace"]), 3)
        self.assertEqual(record["tool_trace"][0]["parallel_batch_size"], 2)
        self.assertEqual(record["usage"]["total_tokens"], 590)
        self.assertTrue(any(k == "progress" and d.get("tool_name") == "search_knowledge" for k, d in events))

    def test_duplicate_tool_spin_triggers_force_finalize_without_tools(self):
        def script(idx, task, messages, tools, cancel_token):
            if idx in (0, 1):
                # Identical tool call repeated on step 2 triggers duplicate_tool_loop!
                return ToolTurnResult(
                    content="",
                    tool_calls=(ToolCallItem(f"dup_{idx}", "search_knowledge", json.dumps({"query": "618 总预算", "project_ids": [self.proj_id]})),),
                    finish_reason="tool_calls",
                    usage={"total_tokens": 40},
                )
            self.assertEqual(task, "agent_finalize")
            finalize_names = {t["function"]["name"] for t in (tools or ())}
            self.assertNotIn("search_knowledge", finalize_names)
            self.assertNotIn("list_authorized_projects", finalize_names)
            self.assertIn("report_insufficient_evidence", finalize_names)
            return ToolTurnResult(
                content="618大促上线方案总预算为10000元 [E1]。",
                tool_calls=(),
                finish_reason="stop",
                usage={"total_tokens": 30},
            )

        self.model._script_fn = script
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            reply = self.chat.ask(self.member, self.team_id, "sess-spin", "618总预算是多少？", "req-spin")
        record = self.qa.run(self.member, reply["run_id"])
        self.assertEqual(record["stop_reason"], "duplicate_tool_loop")
        self.assertEqual(len(record["tool_trace"]), 1)  # Second duplicate call was blocked before executing!
        self.assertEqual(reply["status"], "answered")
        self.assertIn("10000元", reply["answer"])

    def test_self_healing_invalid_args_and_max_steps_finalize(self):
        with self.store.database.connect() as conn:
            rev = self.store.database.revision(conn)
        ctx = ToolContext(
            store=self.store,
            retriever=self.qa.retriever,
            actor=self.member,
            snapshot=(rev, time.time()),
            qa=self.qa,
            team_id=self.team_id,
        )

        def script(idx, task, messages, tools, cancel_token):
            if idx == 0:
                # Bad arguments -> Executor returns retryable invalid_arguments observation.
                return ToolTurnResult(
                    content="",
                    tool_calls=(ToolCallItem("bad_arg", "search_knowledge", '{"query":""}'),),
                    finish_reason="tool_calls",
                    usage={"total_tokens": 20},
                )
            if idx == 1:
                obs = json.loads(messages[-1]["content"])
                self.assertEqual(obs["error_code"], "invalid_arguments")
                self.assertTrue(obs["retryable"])
                return ToolTurnResult(
                    content="",
                    tool_calls=(ToolCallItem("ok_arg", "search_knowledge", json.dumps({"query": "预算", "project_ids": [self.proj_id]})),),
                    finish_reason="tool_calls",
                    usage={"total_tokens": 30},
                )
            self.assertEqual(task, "agent_finalize")
            finalize_names = {t["function"]["name"] for t in (tools or ())}
            self.assertNotIn("search_knowledge", finalize_names)
            self.assertIn("report_insufficient_evidence", finalize_names)
            cid = next(iter(ctx.evidence_pool.keys()))
            return ToolTurnResult(
                content=f"已根据证据确认预算为10000元 [{cid}]。",
                tool_calls=(),
                finish_reason="stop",
                usage={"total_tokens": 25},
            )

        model = _ScriptedToolModel(script)
        loop = BoundedAgentLoop(model, build_default_tool_registry(), config=AgentLoopConfig(max_steps=2))
        res = loop.run(ctx, "查预算", catalog=[{"id": self.proj_id, "name": "618大促上线", "role": "member"}], server_time_cst="2026-12-27 14:00")
        self.assertEqual(res.stop_reason, "max_steps")
        self.assertEqual(res.status, "answered")
        self.assertEqual(len(res.citation_ids), 1)
        self.assertFalse(res.tool_trace[0]["ok"])
        self.assertTrue(res.tool_trace[1]["ok"])

    def test_explicit_cancel_releases_lease_immediately_and_preserves_session_integrity(self):
        entered = threading.Event()

        def blocking_script(idx, task, messages, tools, cancel_token):
            if idx == 0:
                entered.set()
                # Wait until cancelled.
                cancel_token.sleep(10.0)
            return ToolTurnResult("第二问已正常回答。", (), "stop", {"total_tokens": 15})

        self.model._script_fn = blocking_script
        caught = []

        def run_first():
            try:
                with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
                    self.chat.ask(self.member, self.team_id, "sess-cancel", "长耗时问题", "req-c1")
            except TurnCancelledError as err:
                caught.append(err.reason)

        t = threading.Thread(target=run_first, daemon=True)
        t.start()
        self.assertTrue(entered.wait(timeout=3.0))

        # Outsider/other user cannot cancel member's session.
        resp_other = self.client.post(
            f"/api/v1/chat/sessions/sess-cancel/cancel?team_id={self.team_id}",
            headers={"Authorization": f"Bearer {self.owner_token}"},
        )
        self.assertEqual(resp_other.status_code, 404)

        # Member cancels their own active turn cleanly.
        started = time.perf_counter()
        self.assertTrue(self.chat.cancel(self.member, self.team_id, "sess-cancel", request_id="req-c1"))
        t.join(timeout=2.0)
        self.assertFalse(t.is_alive())
        self.assertLess(time.perf_counter() - started, 0.5)
        self.assertEqual(caught, ["user_stopped"])

        # Lease is released immediately -> follow-up greeting succeeds via reply_conversational without 409!
        self.model._script_fn = lambda *a: ToolTurnResult(
            "",
            (ToolCallItem("rc_hi", "reply_conversational", json.dumps({"message": "你好，已恢复。"})),),
            "tool_calls",
            {"total_tokens": 15},
        )
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            reply2 = self.chat.ask(self.member, self.team_id, "sess-cancel", "你好", "req-c2")
        self.assertEqual(reply2["status"], "conversational")

        # Audit table keeps cancelled run, while Chat.list() hides it from user-visible history.
        with self.store.database.connect() as conn:
            statuses = [
                json.loads(r["record"])["status"]
                for r in conn.execute("SELECT record FROM qa_runs WHERE actor_id = ? ORDER BY created_at", (self.member["id"],))
            ]
        self.assertIn("cancelled", statuses)
        sessions = self.chat.list(self.member, self.team_id)
        turns = next(s["turns"] for s in sessions if s["id"] == "sess-cancel")
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0]["question"], "你好")

    def test_sse_client_disconnect_propagates_cancellation_to_backend(self):
        seen_token = {}
        started = threading.Event()
        exited = threading.Event()

        def slow_ask(*_args, cancel_token, **_kwargs):
            seen_token["token"] = cancel_token
            started.set()
            try:
                cancel_token.sleep(10.0)
            finally:
                exited.set()

        disconnected = False

        async def is_disconnected():
            return disconnected

        router = chat_routes(SimpleNamespace(ask=slow_ask, cancel=lambda *a, **kw: False), lambda: None)
        endpoint = next(route.endpoint for route in router.routes if route.path == "/chat/ask/stream")

        async def check():
            nonlocal disconnected
            response = await endpoint(
                Ask(team_id="t", session_id="s-disc", content="慢查询"),
                SimpleNamespace(state=SimpleNamespace(request_id="req-disc"), is_disconnected=is_disconnected),
                {},
            )
            frames = response.body_iterator

            async def flip_disconnect():
                while not started.is_set():
                    await asyncio.sleep(0.01)
                nonlocal disconnected
                disconnected = True

            trigger = asyncio.create_task(flip_disconnect())
            collected = [frame async for frame in frames]
            await trigger
            return collected

        asyncio.run(check())
        self.assertTrue(seen_token["token"].is_cancelled())
        self.assertEqual(seen_token["token"].reason, "client_disconnected")
        self.assertTrue(exited.wait(timeout=1.0))

    def test_multi_project_memory_sources_pass_validate_record_and_e1_alias_grounds(self):
        # Create a second project + source + memory edge to verify multi-project provenance does not 404.
        proj2 = self.client.post(
            f"/api/v1/teams/{self.team_id}/projects",
            headers={"Authorization": f"Bearer {self.owner_token}"},
            json={
                "name": "法务合同合规专项",
                "bound_group_ids": ["grp_law"],
                "new_external_groups": [{
                    "id": "grp_law", "platform": "internal", "platformLabel": "内部",
                    "groupName": "法务群", "isMultiProject": False,
                }],
            },
        ).json()
        proj2_id = proj2["id"]
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'owner')", (self.owner["id"], proj2_id))
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'member')", (self.member["id"], proj2_id))
        self.store.cache.invalidate()
        src2 = self.store.queue_import(
            self.owner, proj2_id, "合同审批制度.md", "合同审批必须覆盖法务审阅环节，金额超5万需总监复核。", [], "project", "req-law"
        )
        while self.store.process_next():
            pass
        while self.qa.retriever.index_next():
            pass

        def script(idx, task, messages, tools, cancel_token):
            if idx == 0:
                return ToolTurnResult(
                    content="",
                    tool_calls=(
                        ToolCallItem("m_a", "search_knowledge", json.dumps({"query": "618 总预算", "project_ids": [self.proj_id]})),
                        ToolCallItem("m_b", "read_source_section", json.dumps({"source_id": src2["id"], "char_start": 0})),
                    ),
                    finish_reason="tool_calls",
                    usage={"total_tokens": 80},
                )
            # Cite using compact [E1] and [E2] aliases!
            return ToolTurnResult(
                content="618方案总预算为10000元 [E1]；法务合同审批必须覆盖法务审阅环节 [E2]。",
                tool_calls=(),
                finish_reason="stop",
                usage={"total_tokens": 50},
            )

        self.model._script_fn = script
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            reply = self.chat.ask(self.member, self.team_id, "sess-multi-proj", "对比618预算和法务审批", "req-mp-1")
        self.assertEqual(reply["status"], "answered")
        self.assertEqual(len(reply["citations"]), 2)
        self.assertNotIn("[E1]", reply["answer"])
        self.assertNotIn("[E2]", reply["answer"])

    def test_revocation_clears_active_scope_and_never_leaks_prior_history(self):
        # T1 answers inside proj_id.
        def script_t1(idx, task, messages, tools, cancel_token):
            if idx == 0:
                return ToolTurnResult(
                    content="",
                    tool_calls=(ToolCallItem("s1", "search_knowledge", json.dumps({"query": "总预算", "project_ids": [self.proj_id]})),),
                    finish_reason="tool_calls",
                    usage={"total_tokens": 40},
                )
            return ToolTurnResult("总预算为10000元 [E1]。", (), "stop", {"total_tokens": 30})

        self.model._script_fn = script_t1
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            r1 = self.chat.ask(self.member, self.team_id, "sess-revoke", "618大促总预算是多少？", "req-rev-1")
        self.assertEqual(r1["status"], "answered")

        # Revoke member's access to proj_id before T2!
        with self.store.database.connect(write=True) as conn:
            conn.execute("DELETE FROM memberships WHERE user_id = ? AND project_id = ?", (self.member["id"], self.proj_id))
            self.store.database.bump_revision(conn)
        self.store.cache.invalidate()

        seen_messages = []

        def script_t2(idx, task, messages, tools, cancel_token):
            seen_messages.extend(messages)
            return ToolTurnResult(
                "",
                (ToolCallItem("cl_rev", "ask_clarification", json.dumps({"message": "您当前无权访问该项目，请确认要查询的其他项目。"})),),
                "tool_calls",
                {"total_tokens": 20},
            )

        self.model._script_fn = script_t2
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            r2 = self.chat.ask(self.member, self.team_id, "sess-revoke", "那明细项各是多少？", "req-rev-2")
        self.assertEqual(r2["status"], "clarify")
        # T1's revoked answer MUST NOT appear in T2's prompt messages!
        prompt_blob = json.dumps(seen_messages, ensure_ascii=False)
        self.assertNotIn("10000元", prompt_blob)
        # Persisted session_state active_scope MUST NOT retain revoked proj_id!
        with self.store.database.connect() as conn:
            raw_ss = conn.execute(
                "SELECT session_state FROM chat_sessions WHERE id = ? AND actor_id = ?",
                ("sess-revoke", self.member["id"]),
            ).fetchone()["session_state"]
        ss = json.loads(raw_ss)
        self.assertIsNone(ss.get("active_scope"))

    def test_multiturn_keeps_history_in_system_prompt_without_toolless_assistant_turns(self):
        # T1 answered normally.
        def script_t1(idx, task, messages, tools, cancel_token):
            if idx == 0:
                return ToolTurnResult(
                    content="",
                    tool_calls=(ToolCallItem("h1", "search_knowledge", json.dumps({"query": "总预算", "project_ids": [self.proj_id]})),),
                    finish_reason="tool_calls",
                    usage={"total_tokens": 30},
                )
            return ToolTurnResult("总预算为10000元 [E1]。", (), "stop", {"total_tokens": 20})

        self.model._script_fn = script_t1
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            r1 = self.chat.ask(self.member, self.team_id, "sess-pair", "618大促总预算是多少？", "req-pair-1")
        self.assertEqual(r1["status"], "answered")

        # T2 inspects message roles: MUST strictly be [system, user] (no tool-less assistant turns)
        # while same-revision history topic appears inside the read-only system prompt section.
        captured_messages = []
        t2_step = {"n": 0}

        def script_t2(idx, task, messages, tools, cancel_token):
            step = t2_step["n"]
            t2_step["n"] += 1
            if step == 0:
                captured_messages.extend(messages)
                return ToolTurnResult(
                    content="",
                    tool_calls=(ToolCallItem("h2", "search_knowledge", json.dumps({"query": "广告投放", "project_ids": [self.proj_id]})),),
                    finish_reason="tool_calls",
                    usage={"total_tokens": 30},
                )
            return ToolTurnResult("广告投放预算为3000元 [E1]。", (), "stop", {"total_tokens": 20})

        self.model._script_fn = script_t2
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            r2 = self.chat.ask(self.member, self.team_id, "sess-pair", "那广告投放是多少？", "req-pair-2")
        self.assertEqual(r2["status"], "answered")
        roles = [m["role"] for m in captured_messages]
        self.assertEqual(roles, ["system", "user"])
        self.assertIn("618大促总预算是多少？", captured_messages[0]["content"])
        self.assertIn("10000元", captured_messages[0]["content"])

    def test_revision_bump_prunes_stale_answer_a_and_surfaces_live_review_metadata(self):
        from harness.schedule.reviews import ReviewService

        # T1 answers old value 10000元 at revision R1.
        def script_t1(idx, task, messages, tools, cancel_token):
            if idx == 0:
                return ToolTurnResult(
                    content="",
                    tool_calls=(ToolCallItem("rev1", "search_knowledge", json.dumps({"query": "总预算", "project_ids": [self.proj_id]})),),
                    finish_reason="tool_calls",
                    usage={"total_tokens": 30},
                )
            return ToolTurnResult("总预算为10000元 [E1]。", (), "stop", {"total_tokens": 20})

        self.model._script_fn = script_t1
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            r1 = self.chat.ask(self.member, self.team_id, "sess-fresh", "618大促总预算是多少？", "req-fr-1")
        self.assertEqual(r1["status"], "answered")

        # Background real-time state transition: chat/source arrives & review approves new budget 25000元 (bumps revision!).
        src_update = self.store.queue_import(
            self.owner, self.proj_id, "群聊更新.md", "经会议拍板，2025年618总预算调整为25000元。", [], "project", "req-upd-b"
        )
        while self.store.process_next():
            pass
        while self.qa.retriever.index_next():
            pass
        reviews = ReviewService(self.store)
        rev_detail = reviews.create(
            self.owner,
            self.team_id,
            src_update["id"],
            {
                "subject": "618总预算",
                "statement": "2025年618总预算正式调整为25000元。",
                "quote": "2025年618总预算调整为25000元。",
            },
        )
        while self.store.process_next():
            pass
        while self.qa.retriever.index_next():
            pass
        # Vote +2 net votes -> approved & published as official rule_publication!
        reviews.vote(self.owner, rev_detail["id"], vote="agree", content_hash=rev_detail["content_digest"], request_id="v1")
        reviews.vote(self.member, rev_detail["id"], vote="agree", content_hash=rev_detail["content_digest"], request_id="v2")

        # T2 asks again: prompt MUST NOT contain stale answer "10000元", and search_knowledge MUST expose
        # live rule_publication & team_reviews metadata!
        captured_sys = []
        captured_obs = []
        t2_step = {"n": 0}

        def script_t2(idx, task, messages, tools, cancel_token):
            step = t2_step["n"]
            t2_step["n"] += 1
            if step == 0:
                captured_sys.append(messages[0]["content"])
                return ToolTurnResult(
                    content="",
                    tool_calls=(ToolCallItem("rev2", "search_knowledge", json.dumps({"query": "618总预算", "project_ids": [self.proj_id]})),),
                    finish_reason="tool_calls",
                    usage={"total_tokens": 30},
                )
            captured_obs.append(json.loads(messages[-1]["content"]))
            return ToolTurnResult("最新已生效口径显示，2025年618总预算已调整为25000元 [E1]。", (), "stop", {"total_tokens": 25})

        self.model._script_fn = script_t2
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            r2 = self.chat.ask(self.member, self.team_id, "sess-fresh", "现在618大促总预算是多少？", "req-fr-2")
        self.assertEqual(r2["status"], "answered")
        self.assertIn("25000元", r2["answer"])
        # Old value "10000元" MUST be completely pruned from T2's system prompt after revision bump!
        self.assertNotIn("10000元", captured_sys[0])
        self.assertIn("旧答复已作废", captured_sys[0])
        # search_knowledge tool output MUST include live publication and review metadata!
        obs = captured_obs[0]
        self.assertIn("team_review_policy", obs)
        has_pub = any(ev.get("rule_publication", {}).get("authority") == "member_vote" for ev in obs["evidence"])
        has_rev = any(ev.get("team_reviews") and ev["team_reviews"][0]["status"] == "approved" for ev in obs["evidence"])
        self.assertTrue(has_pub, f"expected rule_publication in {obs['evidence']}")
        self.assertTrue(has_rev, f"expected approved team_reviews in {obs['evidence']}")

    def test_ungrounded_fact_guard_intercepts_zero_tool_fabrication_and_forces_tool_call(self):
        step_n = {"n": 0}

        def script(idx, task, messages, tools, cancel_token):
            s = step_n["n"]
            step_n["n"] += 1
            if s == 0:
                # Model tries to skip tools and fabricate a fake number directly!
                return ToolTurnResult(
                    content="618大促总预算是99999元，包含广告50000元。",
                    tool_calls=(),
                    finish_reason="stop",
                    usage={"total_tokens": 25},
                )
            if s == 1:
                # After grounding_guard intercepts, model is forced with tool_choice='required'.
                return ToolTurnResult(
                    content="",
                    tool_calls=(ToolCallItem("g1", "search_knowledge", json.dumps({"query": "618 总预算", "project_ids": [self.proj_id]})),),
                    finish_reason="tool_calls",
                    usage={"total_tokens": 30},
                )
            return ToolTurnResult("2025年618活动方案总预算为10000元 [E1]。", (), "stop", {"total_tokens": 25})

        self.model._script_fn = script
        self.model.calls.clear()
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            reply = self.chat.ask(self.member, self.team_id, "sess-guard", "618大促总预算是多少？", "req-guard-1")
        self.assertEqual(reply["status"], "answered")
        self.assertIn("10000元", reply["answer"])
        self.assertNotIn("99999", reply["answer"])
        self.assertEqual(self.model.calls[1]["tool_choice"], "required")
        rec = self.qa.run(self.member, reply["run_id"])
        self.assertTrue(any(st.get("stage") == "grounding_guard" for st in rec.get("processing_steps") or ()))

    def test_clarify_fast_path_locks_project_and_as_of_time_and_loads_aliases(self):
        # T1 calls ask_clarification with candidate proj_id.
        def script_t1(idx, task, messages, tools, cancel_token):
            return ToolTurnResult(
                content="",
                tool_calls=(ToolCallItem(
                    "fp1",
                    "ask_clarification",
                    json.dumps({"message": "请问您想查哪个项目的预算？", "candidate_project_ids": [self.proj_id]}),
                ),),
                finish_reason="tool_calls",
                usage={"total_tokens": 25},
            )

        self.model._script_fn = script_t1
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            r1 = self.chat.ask(self.member, self.team_id, "sess-fp", "咱们这边总预算批了多少？", "req-fp-1")
        self.assertEqual(r1["status"], "clarify")

        # T2 user replies with exact project name -> deterministic fast-path merges question & locks project!
        seen_t2 = []
        t2_step = {"n": 0}

        def script_t2(idx, task, messages, tools, cancel_token):
            s = t2_step["n"]
            t2_step["n"] += 1
            if s == 0:
                seen_t2.extend(messages)
                return ToolTurnResult(
                    content="",
                    tool_calls=(ToolCallItem(
                        "fp2",
                        "search_knowledge",
                        json.dumps({"query": "总预算", "project_ids": [self.proj_id], "as_of": "2026-12-27"}),
                    ),),
                    finish_reason="tool_calls",
                    usage={"total_tokens": 30},
                )
            return ToolTurnResult("618大促上线总预算为10000元 [E1]。", (), "stop", {"total_tokens": 20})

        self.model._script_fn = script_t2
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            r2 = self.chat.ask(self.member, self.team_id, "sess-fp", "618大促上线", "req-fp-2")
        self.assertEqual(r2["status"], "answered")
        self.assertIn("关于618大促上线，咱们这边总预算批了多少？", seen_t2[1]["content"])
        self.assertIn("【本轮已确定锁定的目标项目】618大促上线", seen_t2[0]["content"])
        rec2 = self.qa.run(self.member, r2["run_id"])
        self.assertEqual(rec2["continued_from_run_id"], r1["run_id"])
        self.assertTrue(rec2["requested_time"])
        self.assertTrue(rec2["knowledge_at"].startswith("2026-12-26T16:00:00"))

    def test_ask_clarification_tool_sets_pending_and_resumes_or_cancels_cleanly(self):
        # T1 calls ask_clarification control tool -> deterministic clarify + pending state.
        def script_clarify(idx, task, messages, tools, cancel_token):
            return ToolTurnResult(
                content="",
                tool_calls=(ToolCallItem(
                    "cl_1",
                    "ask_clarification",
                    json.dumps({"message": "请问您想查哪个项目的预算？", "candidate_project_ids": [self.proj_id]}),
                ),),
                finish_reason="tool_calls",
                usage={"total_tokens": 35},
            )

        self.model._script_fn = script_clarify
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            r1 = self.chat.ask(self.member, self.team_id, "sess-clarify", "咱们这边预算批了多少？", "req-cl-1")
        self.assertEqual(r1["status"], "clarify")
        rec1 = self.qa.run(self.member, r1["run_id"])
        self.assertEqual(rec1["scope_issue"]["candidate_project_ids"], [self.proj_id])

        # Verify session_state stores pending original_question.
        with self.store.database.connect() as conn:
            ss1 = json.loads(conn.execute(
                "SELECT session_state FROM chat_sessions WHERE id = ? AND actor_id = ?",
                ("sess-clarify", self.member["id"]),
            ).fetchone()["session_state"])
        self.assertEqual(ss1["phase"], "awaiting_clarification")
        self.assertEqual(ss1["pending"]["original_question"], "咱们这边预算批了多少？")

        # T2 cancels ("算了先不查了") -> reply_conversational terminates cleanly & clears pending!
        seen_sys = []
        seen_tools_step1 = []

        def script_cancel(idx, task, messages, tools, cancel_token):
            seen_sys.append(messages[0]["content"])
            seen_tools_step1.extend(t["function"]["name"] for t in (tools or ()))
            return ToolTurnResult(
                "",
                (ToolCallItem("rc_cancel", "reply_conversational", json.dumps({"message": "好的，有需要随时告诉我。"})),),
                "tool_calls",
                {"total_tokens": 15},
            )

        self.model._script_fn = script_cancel
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            r2 = self.chat.ask(self.member, self.team_id, "sess-clarify", "算了先不查了", "req-cl-2")
        self.assertEqual(r2["status"], "conversational")
        self.assertIn("咱们这边预算批了多少？", seen_sys[0])
        self.assertIn("reply_conversational", seen_tools_step1)
        self.assertNotIn("report_insufficient_evidence", seen_tools_step1)
        with self.store.database.connect() as conn:
            ss2 = json.loads(conn.execute(
                "SELECT session_state FROM chat_sessions WHERE id = ? AND actor_id = ?",
                ("sess-clarify", self.member["id"]),
            ).fetchone()["session_state"])
        self.assertIsNone(ss2["pending"])
        self.assertEqual(ss2["phase"], "idle")

    def test_report_insufficient_evidence_protocol_and_active_scope_focus(self):
        # Add a second authorized project to verify deterministic named_projects takes priority over
        # speculative multi-project IDs reported in report_insufficient_evidence.
        extra_proj = self.client.post(
            f"/api/v1/teams/{self.team_id}/projects",
            headers={"Authorization": f"Bearer {self.owner_token}"},
            json={
                "name": "旗舰店季度推广",
                "bound_group_ids": ["grp_flag"],
                "new_external_groups": [{
                    "id": "grp_flag", "platform": "internal", "platformLabel": "内部",
                    "groupName": "旗舰店群", "isMultiProject": False,
                }],
            },
        ).json()
        extra_id = extra_proj["id"]
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'member')", (self.member["id"], extra_id))
        self.store.cache.invalidate()

        step2_tools = []
        step_n = {"n": 0}

        def script(idx, task, messages, tools, cancel_token):
            s = step_n["n"]
            step_n["n"] += 1
            if s == 0:
                return ToolTurnResult(
                    content="",
                    tool_calls=(ToolCallItem("ins_1", "search_knowledge", json.dumps({"query": "抖音KOL特批", "project_ids": [self.proj_id, extra_id]})),),
                    finish_reason="tool_calls",
                    usage={"total_tokens": 30},
                )
            step2_tools.extend(t["function"]["name"] for t in (tools or ()))
            return ToolTurnResult(
                content="",
                tool_calls=(ToolCallItem(
                    "ins_2",
                    "report_insufficient_evidence",
                    json.dumps({
                        "message": "授权知识库中未检索到关于抖音头部KOL直播是否需要总经理特批的任何规定。",
                        "missing_points": ["总经理特批规定", "单场费用上限"],
                        "project_ids": [self.proj_id, extra_id],
                    }),
                ),),
                finish_reason="tool_calls",
                usage={"total_tokens": 25},
            )

        self.model._script_fn = script
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            reply = self.chat.ask(self.member, self.team_id, "sess-insuff", "618大促上线请抖音头部KOL要总经理特批吗？", "req-ins-1")
        self.assertEqual(reply["status"], "insufficient_evidence")
        self.assertEqual(reply["citations"], [])
        self.assertIn("report_insufficient_evidence", step2_tools)
        self.assertNotIn("reply_conversational", step2_tools)
        self.assertNotIn("report_pending_confirmation", step2_tools)
        with self.store.database.connect() as conn:
            ss = json.loads(conn.execute(
                "SELECT session_state FROM chat_sessions WHERE id = ? AND actor_id = ?",
                ("sess-insuff", self.member["id"]),
            ).fetchone()["session_state"])
        # Deterministic named project (618大促上线) MUST prevent extra_id from polluting active_scope!
        self.assertEqual(ss["active_scope"]["project_ids"], [self.proj_id])

    def test_force_finalize_allows_report_insufficient_evidence_without_retrieval_tools(self):
        # Simulate hitting duplicate_tool_loop when knowledge base truly lacks the answer ->
        # agent_finalize exposes ONLY terminal tools so model cleanly declares insufficient_evidence!
        step = {"n": 0}

        def script(idx, task, messages, tools, cancel_token):
            n = step["n"]
            step["n"] += 1
            if n in (0, 1):
                return ToolTurnResult(
                    "",
                    (ToolCallItem(f"ff_{n}", "search_knowledge", json.dumps({"query": "海外KOL特批", "project_ids": [self.proj_id]})),),
                    "tool_calls",
                    {"total_tokens": 30},
                )
            self.assertEqual(task, "agent_finalize")
            tool_names = {t["function"]["name"] for t in (tools or ())}
            self.assertNotIn("search_knowledge", tool_names)
            self.assertIn("report_insufficient_evidence", tool_names)
            return ToolTurnResult(
                "",
                (ToolCallItem(
                    "ff_end",
                    "report_insufficient_evidence",
                    json.dumps({"message": "未找到海外KOL特批相关规定。", "project_ids": [self.proj_id]}),
                ),),
                "tool_calls",
                {"total_tokens": 25},
            )

        self.model._script_fn = script
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            reply = self.chat.ask(self.member, self.team_id, "sess-ff-insuff", "618海外KOL特批标准是什么？", "req-ff-1")
        self.assertEqual(reply["status"], "insufficient_evidence")
        self.assertEqual(reply["citations"], [])
        self.assertIn("未找到海外KOL特批", reply["answer"])

    def test_structured_points_presentation_roles_and_clean_user_progress(self):
        # Verify single-newline numbered output + decorative heading is normalized into atomic cited
        # `point` parts, `chat.py` promotes concise lead summary without duplication, `reading_sources`
        # resolves to document names, and `load_skill` stays hidden from user processing_steps.
        self.model.summarize_answer = lambda q, a: "本次方案总预算为10000元，分四项科目分配。"

        def script(idx, task, messages, tools, cancel_token):
            if idx == 0:
                return ToolTurnResult(
                    "",
                    (
                        ToolCallItem("sk_1", "load_skill", json.dumps({"name": "table-evidence-verify"})),
                        ToolCallItem("sr_1", "search_knowledge", json.dumps({"query": "618 预算", "project_ids": [self.proj_id]})),
                    ),
                    "tool_calls",
                    {"total_tokens": 50},
                )
            return ToolTurnResult(
                content=(
                    "## 结论\n"
                    "当前检索到的预算分配明细分别是：\n\n"
                    "### 详情\n"
                    "1. 奖品成本5000元，包含会员时长与实物周边 [E1]。\n"
                    "2. 广告投放3000元、设计制作1000元、应急备用1000元，合计10000元 [E1]。"
                ),
                tool_calls=(),
                finish_reason="stop",
                usage={"total_tokens": 60},
            )

        self.model._script_fn = script
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1", "HARNESS_AGENT_SKILLS": "1"}):
            reply = self.chat.ask(self.member, self.team_id, "sess-layout", "618的预算怎么分配的？", "req-lay-1")

        self.assertEqual(reply["status"], "answered")
        # Hollow colon intro must NEVER be promoted into summary; summarizer produces the real bold summary
        # while the uncited colon intro is stripped from answer_parts.
        self.assertEqual(reply["summary"], "本次方案总预算为10000元，分四项科目分配。")
        self.assertNotIn("分别是：", reply["answer"])
        self.assertNotIn("## 结论", reply["answer"])
        self.assertNotIn("### 详情", reply["answer"])
        self.assertEqual(len(reply["answer_parts"]), 2)
        self.assertEqual([p.get("presentation_role") for p in reply["answer_parts"]], ["point", "point"])
        self.assertFalse(reply["answer_parts"][0]["text"].startswith("1."))
        self.assertTrue(all(p["citation_ids"] for p in reply["answer_parts"]))

        # User-facing processing_steps: clean milestones + resolved reading_sources, NO load_skill!
        stages = [step["stage"] for step in reply["processing_steps"]]
        self.assertIn("authorization_scope", stages)
        self.assertIn("context_selection", stages)
        self.assertIn("tool:search_knowledge", stages)
        self.assertIn("reading_sources", stages)
        self.assertIn("answer_generation", stages)
        self.assertIn("summarizing", stages)
        self.assertNotIn("tool:load_skill", stages)
        reading = next(step for step in reply["processing_steps"] if step["stage"] == "reading_sources")
        self.assertIn("2025年618活动方案.md", reading["source_names"])

        # Engineering audit record still retains load_skill in tool_trace and loaded_skills!
        record = self.qa.run(self.member, reply["run_id"])
        self.assertEqual(record["loaded_skills"], ["table-evidence-verify"])
        self.assertTrue(any(t["tool_name"] == "load_skill" for t in record["tool_trace"]))

    def test_clarify_short_name_fast_path_and_multi_turn_clarify_memory(self):
        # Add a second project so T1 clarify has multiple candidates.
        p2 = self.client.post(
            f"/api/v1/teams/{self.team_id}/projects",
            headers={"Authorization": f"Bearer {self.owner_token}"},
            json={
                "name": "旗舰店季度推广",
                "bound_group_ids": ["grp_flag_cl"],
                "new_external_groups": [{
                    "id": "grp_flag_cl", "platform": "internal", "platformLabel": "内部",
                    "groupName": "旗舰店群", "isMultiProject": False,
                }],
            },
        ).json()
        p2_id = p2["id"]
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'member')", (self.member["id"], p2_id))
        self.store.cache.invalidate()

        # Case A: T1 clarify -> T2 replies short name "618" -> deterministic fast-path locks 618大促上线!
        def script_t1(idx, task, messages, tools, cancel_token):
            return ToolTurnResult(
                "",
                (ToolCallItem("cl1", "ask_clarification", json.dumps({
                    "message": "请告诉我是哪个项目：618大促上线 还是 旗舰店季度推广？",
                    "candidate_project_ids": [self.proj_id, p2_id],
                    "reason": "scope_unresolved",
                })),),
                "tool_calls",
                {"total_tokens": 20},
            )

        self.model._script_fn = script_t1
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            r1 = self.chat.ask(self.member, self.team_id, "sess-cl-short", "这个项目的预算是多少？", "req-cls-1")
        self.assertEqual(r1["status"], "clarify")

        seen_sys = []
        t2_step = {"n": 0}

        def script_t2(idx, task, messages, tools, cancel_token):
            seen_sys.append(messages[0]["content"])
            step = t2_step["n"]
            t2_step["n"] += 1
            if step == 0:
                return ToolTurnResult(
                    "",
                    (ToolCallItem("sr_618", "search_knowledge", json.dumps({"query": "预算", "project_ids": [self.proj_id]})),),
                    "tool_calls",
                    {"total_tokens": 30},
                )
            return ToolTurnResult("2025年618方案总预算为10000元 [E1]。", (), "stop", {"total_tokens": 30})

        self.model._script_fn = script_t2
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            r2 = self.chat.ask(self.member, self.team_id, "sess-cl-short", "618", "req-cls-2")
        self.assertEqual(r2["status"], "answered")
        self.assertIn("【本轮已确定锁定的目标项目】618大促上线", seen_sys[0])

        # Case B: Multi-turn clarify retains clarify_turns so replying "是的" sees the prior confirmation prompt.
        def script_b1(idx, task, messages, tools, cancel_token):
            return ToolTurnResult(
                "",
                (ToolCallItem("clb1", "ask_clarification", json.dumps({
                    "message": "您是想问「618大促上线」的预算吗？请确认。",
                    "candidate_project_ids": [self.proj_id],
                    "reason": "scope_unresolved",
                })),),
                "tool_calls",
                {"total_tokens": 20},
            )

        self.model._script_fn = script_b1
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            self.chat.ask(self.member, self.team_id, "sess-cl-yes", "那个大促项目的预算是多少？", "req-cly-1")

        seen_yes_sys = []
        b2_step = {"n": 0}

        def script_b2(idx, task, messages, tools, cancel_token):
            seen_yes_sys.append(messages[0]["content"])
            step = b2_step["n"]
            b2_step["n"] += 1
            if step == 0:
                return ToolTurnResult(
                    "",
                    (ToolCallItem("sr_yes", "search_knowledge", json.dumps({"query": "618 预算", "project_ids": [self.proj_id]})),),
                    "tool_calls",
                    {"total_tokens": 30},
                )
            return ToolTurnResult("618大促上线总预算为10000元 [E1]。", (), "stop", {"total_tokens": 30})

        self.model._script_fn = script_b2
        with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1"}):
            ry = self.chat.ask(self.member, self.team_id, "sess-cl-yes", "是的", "req-cly-2")
        self.assertEqual(ry["status"], "answered")
        self.assertIn("【当前未决澄清对话", seen_yes_sys[0])
        self.assertIn("您是想问「618大促上线」的预算吗", seen_yes_sys[0])
        self.assertIn(self.proj_id, seen_yes_sys[0])

    def test_retriever_warmup_invokes_embedder_reranker_and_tokenizer(self):
        called = {"embedder": 0, "reranker": 0}

        class _WarmEmbedder:
            name = "warm-embedder"

            def embed(self, texts):
                return [[1.0, 0.0] for _ in texts]

            def warmup(self):
                called["embedder"] += 1
                return True

        class _WarmReranker:
            def warmup(self):
                called["reranker"] += 1
                return True

        old_embedder, old_reranker = self.qa.retriever.embedder, self.qa.retriever.reranker
        self.qa.retriever.embedder = _WarmEmbedder()
        self.qa.retriever.reranker = _WarmReranker()
        try:
            stats = self.qa.retriever.warmup()
        finally:
            self.qa.retriever.embedder = old_embedder
            self.qa.retriever.reranker = old_reranker
        self.assertTrue(stats["tokenizer"])
        self.assertTrue(stats["embedder"])
        self.assertTrue(stats["reranker"])
        self.assertEqual(called, {"embedder": 1, "reranker": 1})


if __name__ == "__main__":
    unittest.main()
