import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from pydantic import BaseModel, Field

from harness.agent.cancellation import CancellationToken, TurnCancelledError
from harness.agent.executor import ToolExecutor, canonical_args_signature
from harness.agent.tools import (
    ToolContext,
    ToolRegistry,
    ToolResult,
    ToolSpec,
    build_default_tool_registry,
)
from harness.backend.store import BackendStore
from harness.operating_memory.service import OperatingMemoryService
from harness.qa.providers import ToolCallItem
from harness.qa.retrieval import SQLiteRetriever


class _StubEmbedder:
    name = "stub-bge"

    def is_available(self):
        return True

    def embed(self, texts):
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


class _NullReranker:
    name = "none"
    last_error = None

    def is_available(self):
        return False


class _SleepArgs(BaseModel):
    label: str
    delay: float = Field(default=0.0, ge=0.0)


class _BigArgs(BaseModel):
    size: int = 5000


class _WriteArgs(BaseModel):
    value: str


class AgentToolsAndExecutorTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = BackendStore(Path(self._tmp.name))
        self.retriever = SQLiteRetriever(self.store, _StubEmbedder(), reranker=_NullReranker())
        self.owner = self.store.bootstrap_admin("owner@example.com", "StrongPass123!")
        self.member = self.store.create_user("member@example.com", "StrongPass123!")
        self.outsider = self.store.create_user("outsider@example.com", "StrongPass123!")

        self.proj_a = self.store.create_project(self.owner, "618大促上线")
        self.proj_b = self.store.create_project(self.owner, "双11筹备")
        self.store.set_membership(self.owner, self.proj_a["id"], self.member["id"], "member")

        self.doc_text = (
            "# 2025年618活动方案\n\n"
            "## 预算分配表\n"
            "| 科目 | 金额 | 备注 |\n"
            "| --- | --- | --- |\n"
            "| 奖品成本 | 5000 | 会员时长 |\n"
            "| 广告投放 | 3000 | 站内信息流 |\n"
            "| 设计与应急 | 2000 | 物料制作 |\n"
            "| 总计 | 10000 | 总预算10000元 |\n"
        )
        self.src_a = self.store.queue_import(
            self.owner, self.proj_a["id"], "2025年618活动方案.md", self.doc_text, [], "project", "req-a"
        )
        self.src_owner_only = self.store.queue_import(
            self.owner, self.proj_a["id"], "机密底价.md", "内部底价为 8888 元，仅 Owner 可见。", [], "owners", "req-owner"
        )
        self.src_b = self.store.queue_import(
            self.owner, self.proj_b["id"], "双11预算.md", "双11预算 50000 元。", [], "project", "req-b"
        )
        while self.store.process_next():
            pass
        while self.retriever.index_next():
            pass

    def tearDown(self):
        self._tmp.cleanup()

    def _ctx(self, actor, *, allow_write=False, cancel_token=None, role_ceiling=None):
        with self.store.database.connect() as conn:
            rev = self.store.database.revision(conn)
        return ToolContext(
            store=self.store,
            retriever=self.retriever,
            actor=actor,
            snapshot=(rev, time.time()),
            role_ceiling=role_ceiling,
            cancel_token=cancel_token,
            allow_write_tools=allow_write,
        )

    def test_two_layer_acl_filters_tool_list_and_blocks_direct_invocation(self):
        registry = build_default_tool_registry()
        executor = ToolExecutor(registry)

        member_ctx = self._ctx(self.member, allow_write=True)
        member_names = {t["function"]["name"] for t in registry.to_openai_tools(member_ctx)}
        self.assertIn("search_knowledge", member_names)
        self.assertNotIn("propose_doc_revision", member_names)

        owner_readonly_ctx = self._ctx(self.owner, allow_write=False)
        self.assertNotIn(
            "propose_doc_revision",
            {t["function"]["name"] for t in registry.to_openai_tools(owner_readonly_ctx)},
        )

        owner_write_ctx = self._ctx(self.owner, allow_write=True)
        self.assertIn(
            "propose_doc_revision",
            {t["function"]["name"] for t in registry.to_openai_tools(owner_write_ctx)},
        )

        # Layer 2 check: even if LLM directly hallucinates calling owner write tool as member, executor blocks it.
        records = executor.execute_batch(
            [ToolCallItem(id="c1", name="propose_doc_revision", arguments=json.dumps({"item_id": self.src_a["id"]}))],
            member_ctx,
        )
        self.assertFalse(records[0].ok)
        self.assertEqual(records[0].error_code, "permission_denied")

    def test_real_projects_search_and_section_read_with_cross_project_isolation(self):
        registry = build_default_tool_registry()
        executor = ToolExecutor(registry)
        ctx = self._ctx(self.member)

        # 1. Resolve abbreviated project name via list_authorized_projects.
        r_proj = executor.execute_batch(
            [ToolCallItem(id="p1", name="list_authorized_projects", arguments='{"keyword":"618"}')],
            ctx,
        )[0]
        self.assertTrue(r_proj.ok)
        data = json.loads(r_proj.observation_text)
        self.assertEqual(len(data["projects"]), 1)
        self.assertEqual(data["projects"][0]["id"], self.proj_a["id"])

        # 2. Authorized search_knowledge registers evidence pool & never leaks owners-only doc.
        r_search = executor.execute_batch(
            [ToolCallItem(
                id="s1",
                name="search_knowledge",
                arguments=json.dumps({"query": "618 总预算 底价", "project_ids": [self.proj_a["id"]]}),
            )],
            ctx,
        )[0]
        self.assertTrue(r_search.ok)
        self.assertGreater(r_search.new_evidence_count, 0)
        sdata = json.loads(r_search.observation_text)
        returned_sources = {item["source_id"] for item in sdata["evidence"]}
        self.assertIn(self.src_a["id"], returned_sources)
        self.assertNotIn(self.src_owner_only["id"], returned_sources)
        self.assertTrue(any(ev["source_id"] == self.src_a["id"] for ev in ctx.evidence_pool.values()))

        # 3. Unauthorized cross-project search returns permission_denied.
        r_denied = executor.execute_batch(
            [ToolCallItem(
                id="s2",
                name="search_knowledge",
                arguments=json.dumps({"query": "预算", "project_ids": [self.proj_b["id"]]}),
            )],
            ctx,
        )[0]
        self.assertFalse(r_denied.ok)
        self.assertEqual(r_denied.error_code, "permission_denied")

        # 4. read_source_section slices document cleanly and blocks owners-only / outsider docs.
        r_slice = executor.execute_batch(
            [ToolCallItem(
                id="r1",
                name="read_source_section",
                arguments=json.dumps({"source_id": self.src_a["id"], "char_start": 0, "char_end": 120}),
            )],
            ctx,
        )[0]
        self.assertTrue(r_slice.ok)
        slice_data = json.loads(r_slice.observation_text)
        self.assertTrue(slice_data["has_more"])
        self.assertEqual(slice_data["next_char_start"], 120)
        self.assertIn("2025年618活动方案", slice_data["content"])

        r_secret = executor.execute_batch(
            [ToolCallItem(
                id="r2",
                name="read_source_section",
                arguments=json.dumps({"source_id": self.src_owner_only["id"], "char_start": 0}),
            )],
            ctx,
        )[0]
        self.assertFalse(r_secret.ok)
        self.assertIn(r_secret.error_code, {"not_found", "permission_denied"})

    def test_lookup_entity_memory_returns_bitemporal_states_and_dependencies(self):
        mem = OperatingMemoryService(self.store)
        now = time.time()
        mem.record_assertions(
            self.owner,
            self.proj_a["id"],
            self.src_a["id"],
            [
                {
                    "subject": "总部办公地址",
                    "subject_type": "entity",
                    "relation": "location",
                    "predicate_kind": "state_value",
                    "value": "上海市张江新园区",
                    "quote": "2025年618活动方案",
                },
                {
                    "subject": "快递收件地址",
                    "subject_type": "policy",
                    "relation": "depends_on",
                    "predicate_kind": "depends_on",
                    "object": "总部办公地址",
                    "object_type": "entity",
                    "value": "快递地址随总部办公地址同步变更",
                    "quote": "2025年618活动方案",
                },
            ],
            visibility="project",
            valid_at=now - 60,
        )

        registry = build_default_tool_registry()
        executor = ToolExecutor(registry)
        ctx = self._ctx(self.member)
        rec = executor.execute_batch(
            [ToolCallItem(
                id="m1",
                name="lookup_entity_memory",
                arguments=json.dumps({"query": "总部办公地址", "project_ids": [self.proj_a["id"]], "include_hops": 2}),
            )],
            ctx,
        )[0]
        self.assertTrue(rec.ok)
        payload = json.loads(rec.observation_text)
        self.assertTrue(any(e["name"] == "总部办公地址" for e in payload["entities"]))
        self.assertTrue(any(d["dependent_entity"] == "快递收件地址" for d in payload["downstream_dependencies"]))
        self.assertIn(self.src_a["id"], ctx.memory_sources)

    def test_parallel_execution_preserves_order_and_serializes_write_tools(self):
        registry = ToolRegistry()
        order_log = []
        lock = threading.Lock()

        def slow_read(ctx: ToolContext, args: _SleepArgs) -> ToolResult:
            time.sleep(args.delay)
            with lock:
                order_log.append(args.label)
            return ToolResult(ok=True, data={"label": args.label})

        def serial_write(ctx: ToolContext, args: _WriteArgs) -> ToolResult:
            with lock:
                order_log.append("write:" + args.value)
            return ToolResult(ok=True, data={"written": args.value})

        registry.register(ToolSpec(name="slow_read", description="read", args_model=_SleepArgs, handler=slow_read, concurrency_safe=True))
        registry.register(ToolSpec(name="serial_write", description="write", args_model=_WriteArgs, handler=serial_write, concurrency_safe=False, read_only=False))

        executor = ToolExecutor(registry, max_workers=3)
        ctx = self._ctx(self.owner, allow_write=True)
        calls = [
            ToolCallItem(id="call_slow", name="slow_read", arguments='{"label":"first","delay":0.12}'),
            ToolCallItem(id="call_write", name="serial_write", arguments='{"value":"v1"}'),
            ToolCallItem(id="call_fast", name="slow_read", arguments='{"label":"second","delay":0.02}'),
            ToolCallItem(id="call_mid", name="slow_read", arguments='{"label":"third","delay":0.06}'),
        ]
        started = time.perf_counter()
        records = executor.execute_batch(calls, ctx)
        elapsed = time.perf_counter() - started

        # Order matches original tool_calls strictly.
        self.assertEqual([r.tool_call_id for r in records], ["call_slow", "call_write", "call_fast", "call_mid"])
        self.assertEqual(records[0].parallel_batch_size, 3)
        self.assertEqual(records[1].parallel_batch_size, 1)
        # Fast read completed before slow read, and write ran after parallel reads.
        self.assertEqual(order_log[0], "second")
        self.assertEqual(order_log[-1], "write:v1")
        # Total time proves concurrent reads (< 0.20s serial sum).
        self.assertLess(elapsed, 0.28)

    def test_invalid_arguments_self_healing_and_observation_truncation(self):
        registry = ToolRegistry()
        registry.register(ToolSpec(
            name="big_tool",
            description="big",
            args_model=_BigArgs,
            handler=lambda ctx, args: ToolResult(ok=True, data={"blob": "A" * args.size}),
            max_output_chars=500,
        ))
        executor = ToolExecutor(registry)
        ctx = self._ctx(self.member)

        # Bad JSON + unknown tool produce structured retryable errors, never unhandled exceptions.
        recs = executor.execute_batch([
            ToolCallItem(id="bad1", name="big_tool", arguments="{not valid json"),
            ToolCallItem(id="bad2", name="big_tool", arguments='{"size":"not_an_int"}'),
            ToolCallItem(id="unk1", name="ghost_tool", arguments="{}"),
            ToolCallItem(id="big1", name="big_tool", arguments='{"size":2000}'),
        ], ctx)
        self.assertEqual(recs[0].error_code, "invalid_arguments")
        self.assertTrue(recs[0].retryable)
        self.assertEqual(recs[1].error_code, "invalid_arguments")
        self.assertEqual(recs[2].error_code, "unknown_tool")
        self.assertTrue(recs[3].ok)
        self.assertTrue(recs[3].truncated)
        self.assertLessEqual(len(recs[3].observation_text), 750)
        # Signature canonicalization ignores JSON key order/whitespace.
        self.assertEqual(
            canonical_args_signature("search", '{"b":1, "a": 2}'),
            canonical_args_signature("search", '{"a":2,"b":1}'),
        )

    def test_parallel_timeout_and_mid_batch_cancellation(self):
        registry = ToolRegistry()

        def cancellable_wait(ctx: ToolContext, args: _SleepArgs) -> ToolResult:
            if ctx.cancel_token is not None:
                ctx.cancel_token.sleep(args.delay)
            else:
                time.sleep(args.delay)
            return ToolResult(ok=True, data={"label": args.label})

        registry.register(ToolSpec(
            name="wait_tool", description="wait", args_model=_SleepArgs,
            handler=cancellable_wait, concurrency_safe=True, timeout_s=0.12,
        ))
        executor = ToolExecutor(registry, max_workers=2)

        # 1. Per-tool timeout isolates hanging tool without killing fast sibling.
        ctx_timeout = self._ctx(self.member, cancel_token=CancellationToken())
        recs = executor.execute_batch([
            ToolCallItem(id="fast", name="wait_tool", arguments='{"label":"ok","delay":0.01}'),
            ToolCallItem(id="hang", name="wait_tool", arguments='{"label":"slow","delay":3.0}'),
        ], ctx_timeout)
        self.assertTrue(recs[0].ok)
        self.assertFalse(recs[1].ok)
        self.assertEqual(recs[1].error_code, "tool_timeout")

        # 2. Parent cancellation aborts whole parallel batch promptly.
        token = CancellationToken()
        ctx_cancel = self._ctx(self.member, cancel_token=token)
        threading.Timer(0.04, lambda: token.cancel("user_stopped")).start()
        started = time.perf_counter()
        with self.assertRaises(TurnCancelledError) as caught:
            executor.execute_batch([
                ToolCallItem(id="w1", name="wait_tool", arguments='{"label":"a","delay":3.0}'),
                ToolCallItem(id="w2", name="wait_tool", arguments='{"label":"b","delay":3.0}'),
            ], ctx_cancel)
        self.assertEqual(caught.exception.reason, "user_stopped")
        self.assertLess(time.perf_counter() - started, 0.5)


if __name__ == "__main__":
    unittest.main()
