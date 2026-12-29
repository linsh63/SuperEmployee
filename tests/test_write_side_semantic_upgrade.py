"""TDD suite for Phase 2 Stage 1 write-side semantic upgrade & role-memory tool parity.

Covers:
1. Sliding-window chunking & per-window entity recall beyond the legacy 12k char cutoff.
2. Partition-isolated semantic conflict adjudication:
   - SUPERSEDE across synonymous entities/relations + downstream depends_on stale_recheck.
   - EQUIVALENT provenance merge with 0 duplicates and 0 false conflicts.
   - SCOPED_COEXIST preserving parallel scoped rules (fixing same_val + diff_cond bug).
   - Graceful fallback when adjudicator returns empty or errors.
3. Hard security & isolation redlines (fail-closed):
   - Cross-project & owners->project physical isolation + forged target_edge_id rejection.
   - Proposed / unclassified chat NEVER superseding approved edges.
   - Mid-flight recall / delete during adjudication aborting commit with 0 writes/supersedes.
4. Read-side Agent tool parity: lookup_entity_memory returning project_role_memories with
   [E#] citations, R3 memory source registration, visibility/project isolation, and retraction.
"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
import unittest
from uuid import uuid4

from fastapi.testclient import TestClient

from harness.agent.tools import LookupEntityMemoryArgs, ToolContext, _handle_lookup_entity_memory
from harness.backend import create_app


class _KeywordEmbedder:
    """Deterministic lightweight embedder so vector recall works offline in unit tests."""

    name = "semantic-upgrade-fixture-embedder"
    _VOCAB = (
        ("总部", "办公", "地址", "地点", "搬迁", "上海", "北京", "张江", "中关村", "address", "location"),
        ("快递", "收货", "寄送", "物流", "shipping"),
        ("免审", "采购", "额度", "上限", "预算", "800", "1500", "budget", "threshold"),
        ("加班", "餐补", "补贴", "100", "上海团队", "北京团队"),
        ("上线", "日期", "排期", "发布", "deadline", "schedule"),
        ("职责", "负责", "审批", "小王", "财务", "核对"),
    )

    def embed(self, texts):
        out = []
        for text in texts:
            low = (text or "").casefold()
            vec = [0.05] * len(self._VOCAB)
            for idx, group in enumerate(self._VOCAB):
                hits = sum(1 for tok in group if tok in low)
                if hits:
                    vec[idx] += float(hits)
            out.append(vec)
        return out


class _ScriptedModel:
    name = "semantic-upgrade-scripted-model"

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []
        self.extract_fn = None
        self.reconcile_fn = None

    def complete_json(self, task, prompt, payload, **kwargs):
        self.calls.append((task, payload))
        if task == "extract_operating_memory":
            if self.extract_fn is not None:
                return self.extract_fn(payload)
            return {"assertions": [], "role_memories": []}, {
                "prompt_tokens": 40,
                "completion_tokens": 20,
                "total_tokens": 60,
            }
        if task == "reconcile_operating_memory":
            if self.reconcile_fn is not None:
                return self.reconcile_fn(payload)
            return {}, {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}
        return {}, {"total_tokens": 5}


class WriteSideSemanticUpgradeTDDTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.now = time() - 7200.0
        self.embedder = _KeywordEmbedder()
        self.model = _ScriptedModel()
        self.app = create_app(self.root, qa_model=self.model, embedder=self.embedder, rate_limit=10000)
        self.client = self.enterContext(TestClient(self.app))
        self.store = self.app.state.store
        self.retriever = self.app.state.qa.retriever
        self.mem = self.app.state.operating_memory
        self.mem.clock = self._clock
        self.extractor = self.app.state.operating_memory_extractor
        self.extractor.clock = self._clock

        self.owner = self.store.create_user("owner@sem.test", "fixture-password")
        self.member = self.store.create_user("member@sem.test", "fixture-password")
        self.member_b = self.store.create_user("member-b@sem.test", "fixture-password")
        self.tokens = {
            u["id"]: self.store.login(u["email"], "fixture-password")
            for u in (self.owner, self.member, self.member_b)
        }
        team = self._call("POST", "/teams", self.owner, {"name": "语义升级团队"}, 201)
        self.team_id = team["id"]
        self._call("POST", "/teams/join", self.member, {"invite_code": team["inviteCode"]})
        self._call("POST", "/teams/join", self.member_b, {"invite_code": team["inviteCode"]})
        self.project_a = self._call(
            "POST",
            f"/teams/{self.team_id}/projects",
            self.owner,
            {
                "name": "项目Alpha",
                "bound_group_ids": ["grp_alpha"],
                "new_external_groups": [
                    {
                        "id": "grp_alpha",
                        "platform": "internal",
                        "platformLabel": "内部",
                        "groupName": "Alpha群",
                        "isMultiProject": False,
                    }
                ],
            },
            201,
        )["id"]
        self.project_b = self._call(
            "POST",
            f"/teams/{self.team_id}/projects",
            self.owner,
            {
                "name": "项目Beta",
                "bound_group_ids": ["grp_beta"],
                "new_external_groups": [
                    {
                        "id": "grp_beta",
                        "platform": "internal",
                        "platformLabel": "内部",
                        "groupName": "Beta群",
                        "isMultiProject": False,
                    }
                ],
            },
            201,
        )["id"]
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'owner')", (self.owner["id"], self.project_a))
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'member')", (self.member["id"], self.project_a))
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'owner')", (self.owner["id"], self.project_b))
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'member')", (self.member_b["id"], self.project_b))
        self.store.cache.invalidate()

    def _call(self, method: str, path: str, actor: dict, body: dict | None = None, expected: int = 200):
        headers = {"Authorization": "Bearer " + self.tokens[actor["id"]]}
        resp = self.client.request(method, "/api/v1" + path, headers=headers, json=body)
        self.assertEqual(resp.status_code, expected, resp.text)
        return resp.json() if resp.content else None

    def _clock(self) -> float:
        return self.now

    def _tick(self, seconds: float = 60.0) -> None:
        self.now += seconds

    def _add_source(self, project_id: str, name: str, content: str, *, visibility: str = "project") -> str:
        sid = self.store.queue_import(
            self.owner, project_id, name, content, [], visibility, uuid4().hex
        )["id"]
        while self.store.process_next():
            pass
        while self.retriever.index_next():
            pass
        return sid

    def _run_extract(self, project_id: str, source_id: str) -> dict:
        job = self.extractor.enqueue_manual(self.owner, project_id, source_id)
        processed = self.extractor.process_next()
        self.assertTrue(processed)
        with self.store.database.connect() as conn:
            row = conn.execute("SELECT * FROM memory_extract_jobs WHERE id = ?", (job["id"],)).fetchone()
            return self.extractor._serialize_job(row)

    # ------------------------------------------------------------------
    # Chunk 1: Sliding-window chunking & tail extraction beyond 12k
    # ------------------------------------------------------------------

    def test_split_extraction_windows_preserves_short_and_covers_long_tail(self):
        from harness.operating_memory.extractor import split_extraction_windows

        short = "采购免审额度800元。"
        self.assertEqual(split_extraction_windows(short), [short])

        # Build a ~22,000-char multi-paragraph transcript with distinct markers across head/mid/tail.
        filler_para = ("项目日常沟通同步记录：各方确认当前进度按周例会节奏推进，暂未发现阻塞事项。" * 12) + "\n\n"
        head_marker = "HEAD_FACT：项目启动预算为 10 万元。\n\n"
        mid_marker = "MID_FACT：测试环境统一使用 staging-cn2。\n\n"
        tail_marker = "TAIL_FACT：公司总部办公地址正式搬迁至上海张江高科。\n\n"
        long_text = head_marker + (filler_para * 24) + mid_marker + (filler_para * 24) + tail_marker
        self.assertGreater(len(long_text), 18000)

        windows = split_extraction_windows(long_text, max_chars=9000, overlap_chars=600, max_windows=6)
        self.assertGreaterEqual(len(windows), 3)
        for win in windows:
            self.assertLessEqual(len(win), 9000)
            self.assertIn(win, long_text)
        joined = "\n".join(windows)
        self.assertIn("HEAD_FACT", joined)
        self.assertIn("MID_FACT", joined)
        self.assertIn("TAIL_FACT", joined)

    def test_long_document_windowed_extraction_captures_tail_facts_and_recalls_entities(self):
        # Seed existing entity that will ONLY be mentioned past char 14,000 in the next document.
        s1 = self._add_source(self.project_a, "初始地址.md", "总部办公地址位于北京海淀中关村。")
        self.mem.record_assertions(
            self.owner,
            self.project_a,
            s1,
            [
                {
                    "subject": "总部办公地址",
                    "subject_type": "location",
                    "relation": "current_address",
                    "value": "北京海淀中关村",
                    "quote": "总部办公地址位于北京海淀中关村。",
                }
            ],
        )
        self._tick(120)

        filler = ("常规周报背景说明：本周设计评审与研发排期保持平稳推进，无新增变更项。" * 15) + "\n\n"
        tail_sentence = "最新决议：总部办公地址已正式变更为上海张江高科园区。"
        long_doc = (filler * 32) + tail_sentence
        self.assertGreater(len(long_doc), 15000)
        s2 = self._add_source(self.project_a, "长篇会议纪要.md", long_doc)

        tail_saw_entity = []

        def extract_fn(payload):
            content = payload["content"]
            if tail_sentence in content:
                ent_names = [e["name"] for e in payload.get("existing_entities") or []]
                tail_saw_entity.extend(ent_names)
                ent_id = next(
                    (e["id"] for e in payload.get("existing_entities") or [] if e["name"] == "总部办公地址"),
                    None,
                )
                return {
                    "assertions": [
                        {
                            "operation": "upsert",
                            "reuse_entity_id": ent_id,
                            "subject": "总部办公地址",
                            "subject_type": "location",
                            "predicate_kind": "state_value",
                            "relation": "current_address",
                            "value": "上海张江高科园区",
                            "condition": "",
                            "fact": "总部办公地址已正式变更为上海张江高科园区。",
                            "quote": tail_sentence,
                            "confidence": 0.95,
                        }
                    ],
                    "role_memories": [],
                }, {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140}
            return {"assertions": [], "role_memories": []}, {
                "prompt_tokens": 80,
                "completion_tokens": 10,
                "total_tokens": 90,
            }

        self.model.extract_fn = extract_fn
        job = self._run_extract(self.project_a, s2)
        self.assertEqual(job["status"], "completed")
        extract_calls = [c for c in self.model.calls if c[0] == "extract_operating_memory"]
        self.assertGreaterEqual(len(extract_calls), 2)
        self.assertIn("总部办公地址", tail_saw_entity)
        self.assertGreater(job["usage"]["total_tokens"], 140)

        with self.store.database.connect() as conn:
            active_vals = [
                r["value_text"]
                for r in conn.execute(
                    """
                    SELECT value_text FROM memory_edges
                    WHERE project_id = ? AND authority_status = 'approved' AND expired_at IS NULL
                    """,
                    (self.project_a,),
                ).fetchall()
            ]
        self.assertEqual(active_vals, ["上海张江高科园区"])

    # ------------------------------------------------------------------
    # Chunk 2: Partition-isolated semantic conflict adjudication
    # ------------------------------------------------------------------

    def test_semantic_adjudicator_supersede_cross_relation_and_triggers_downstream_stale_recheck(self):
        s1 = self._add_source(
            self.project_a,
            "行政规范.md",
            "总部办公地址为北京海淀中关村。快递收货地址默认依赖总部办公地址。",
        )
        r1 = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s1,
            [
                {
                    "subject": "总部办公地址",
                    "subject_type": "location",
                    "relation": "current_address",
                    "value": "北京海淀中关村",
                    "quote": "总部办公地址为北京海淀中关村。",
                },
                {
                    "subject": "快递收货地址",
                    "subject_type": "location",
                    "predicate_kind": "depends_on",
                    "relation": "depends_on",
                    "object": "总部办公地址",
                    "object_type": "location",
                    "value": "默认使用总部办公地址",
                    "quote": "快递收货地址默认依赖总部办公地址。",
                },
            ],
        )
        old_addr_edge_id = r1["created_edge_ids"][0]
        dep_edge_id = r1["created_edge_ids"][1]
        self._tick(300)

        s2 = self._add_source(self.project_a, "搬迁通知.md", "下周起公司办公地点搬到上海张江。")

        def extract_fn(payload):
            # Intentionally emit a different subject wording AND different relation string!
            return {
                "assertions": [
                    {
                        "operation": "upsert",
                        "reuse_entity_id": None,
                        "subject": "公司办公地点",
                        "subject_type": "location",
                        "predicate_kind": "state_value",
                        "relation": "office_location",
                        "value": "上海张江",
                        "condition": "",
                        "fact": "公司办公地点已搬到上海张江。",
                        "quote": "下周起公司办公地点搬到上海张江。",
                        "confidence": 0.92,
                    }
                ],
                "role_memories": [],
            }, {"prompt_tokens": 60, "completion_tokens": 30, "total_tokens": 90}

        def reconcile_fn(payload):
            edges = payload.get("existing_active_edges") or []
            target = next((e for e in edges if e["edge_id"] == old_addr_edge_id), None)
            self.assertIsNotNone(target, f"Expected {old_addr_edge_id} in adjudicator candidates: {edges}")
            return {
                "decisions": [
                    {
                        "idx": 0,
                        "action": "supersede",
                        "target_edge_ids": [old_addr_edge_id],
                        "reuse_entity_id": target["subject_entity_id"],
                        "reason": "公司办公地点搬迁至上海张江，覆盖原北京海淀中关村地址",
                    }
                ]
            }, {"prompt_tokens": 80, "completion_tokens": 35, "total_tokens": 115}

        self.model.extract_fn = extract_fn
        self.model.reconcile_fn = reconcile_fn
        job = self._run_extract(self.project_a, s2)
        self.assertEqual(job["status"], "completed")

        with self.store.database.connect() as conn:
            old_row = conn.execute("SELECT * FROM memory_edges WHERE id = ?", (old_addr_edge_id,)).fetchone()
            dep_row = conn.execute("SELECT * FROM memory_edges WHERE id = ?", (dep_edge_id,)).fetchone()
            new_row = conn.execute(
                """
                SELECT * FROM memory_edges
                WHERE project_id = ? AND supersedes_edge_id = ?
                """,
                (self.project_a, old_addr_edge_id),
            ).fetchone()
        self.assertEqual(old_row["authority_status"], "superseded")
        self.assertIsNotNone(old_row["invalid_at"])
        self.assertIsNotNone(new_row)
        self.assertEqual(new_row["subject_entity_id"], old_row["subject_entity_id"])
        self.assertEqual(new_row["value_text"], "上海张江")
        self.assertEqual(dep_row["dependency_state"], "stale_recheck")

    def test_semantic_adjudicator_equivalent_merges_provenance_without_false_conflict(self):
        s1 = self._add_source(self.project_a, "制度v1.md", "采购免审额度为 800 元。")
        r1 = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s1,
            [
                {
                    "subject": "采购免审额度",
                    "relation": "threshold",
                    "value": "800元",
                    "quote": "采购免审额度为 800 元。",
                }
            ],
        )
        edge1_id = r1["created_edge_ids"][0]
        self._tick(120)

        s2 = self._add_source(self.project_a, "会议复述.md", "会上重申采购免审上限是人民币800元。")

        self.model.extract_fn = lambda _p: (
            {
                "assertions": [
                    {
                        "operation": "upsert",
                        "subject": "采购免审上限",
                        "subject_type": "policy",
                        "predicate_kind": "state_value",
                        "relation": "limit",
                        "value": "人民币800元",
                        "condition": "",
                        "fact": "采购免审上限为人民币800元。",
                        "quote": "会上重申采购免审上限是人民币800元。",
                        "confidence": 0.9,
                    }
                ],
                "role_memories": [],
            },
            {"prompt_tokens": 50, "completion_tokens": 25, "total_tokens": 75},
        )
        self.model.reconcile_fn = lambda _p: (
            {
                "decisions": [
                    {
                        "idx": 0,
                        "action": "equivalent",
                        "target_edge_ids": [edge1_id],
                        "reason": "800元与人民币800元为同一免审额度重述",
                    }
                ]
            },
            {"prompt_tokens": 60, "completion_tokens": 20, "total_tokens": 80},
        )

        job = self._run_extract(self.project_a, s2)
        self.assertEqual(job["status"], "completed")

        with self.store.database.connect() as conn:
            edges = conn.execute(
                "SELECT * FROM memory_edges WHERE project_id = ?",
                (self.project_a,),
            ).fetchall()
            sources = conn.execute(
                "SELECT source_id FROM memory_edge_sources WHERE edge_id = ? ORDER BY source_id",
                (edge1_id,),
            ).fetchall()
            conflicts = conn.execute(
                "SELECT * FROM memory_conflicts WHERE project_id = ?",
                (self.project_a,),
            ).fetchall()
        self.assertEqual(len(edges), 1)
        self.assertEqual(edges[0]["authority_status"], "approved")
        self.assertEqual({r["source_id"] for r in sources}, {s1, s2})
        self.assertEqual(len(conflicts), 0)

    def test_semantic_adjudicator_scoped_coexist_preserves_parallel_rules_with_same_value(self):
        s1 = self._add_source(self.project_a, "北京餐补.md", "北京团队加班餐补标准为100元。")
        r1 = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s1,
            [
                {
                    "subject": "加班餐补标准",
                    "relation": "amount",
                    "value": "100元",
                    "condition": "北京团队",
                    "quote": "北京团队加班餐补标准为100元。",
                }
            ],
        )
        edge1_id = r1["created_edge_ids"][0]
        self._tick(120)

        s2 = self._add_source(self.project_a, "上海餐补.md", "上海团队加班餐补标准也是100元。")
        self.model.extract_fn = lambda p: (
            {
                "assertions": [
                    {
                        "operation": "upsert",
                        "reuse_entity_id": (p.get("existing_entities") or [{}])[0].get("id"),
                        "subject": "加班餐补标准",
                        "subject_type": "policy",
                        "predicate_kind": "state_value",
                        "relation": "amount",
                        "value": "100元",
                        "condition": "上海团队",
                        "fact": "上海团队加班餐补标准为100元。",
                        "quote": "上海团队加班餐补标准也是100元。",
                        "confidence": 0.9,
                    }
                ],
                "role_memories": [],
            },
            {"prompt_tokens": 50, "completion_tokens": 25, "total_tokens": 75},
        )
        self.model.reconcile_fn = lambda _p: (
            {
                "decisions": [
                    {
                        "idx": 0,
                        "action": "scoped_coexist",
                        "target_edge_ids": [edge1_id],
                        "reason": "北京团队与上海团队属不同地域并行标准，共存不覆盖",
                    }
                ]
            },
            {"prompt_tokens": 60, "completion_tokens": 20, "total_tokens": 80},
        )

        job = self._run_extract(self.project_a, s2)
        self.assertEqual(job["status"], "completed")

        with self.store.database.connect() as conn:
            active_edges = conn.execute(
                """
                SELECT condition_text, value_text, authority_status FROM memory_edges
                WHERE project_id = ? AND authority_status = 'approved' AND expired_at IS NULL
                ORDER BY condition_text
                """,
                (self.project_a,),
            ).fetchall()
            conflicts = conn.execute(
                "SELECT * FROM memory_conflicts WHERE project_id = ?",
                (self.project_a,),
            ).fetchall()
        self.assertEqual(len(active_edges), 2)
        self.assertEqual({r["condition_text"] for r in active_edges}, {"北京团队", "上海团队"})
        self.assertEqual(len(conflicts), 0)

    def test_adjudicator_hard_partition_isolation_blocks_cross_project_and_owners_leak_or_forgery(self):
        # Seed Project A (project), Project A (owners), and Project B (project) with the same topic!
        sa_proj = self._add_source(self.project_a, "A项目预算.md", "预算上限为10万元。", visibility="project")
        sa_own = self._add_source(self.project_a, "A高管底稿.md", "内部预算上限为50万元。", visibility="owners")
        sb_proj = self._add_source(self.project_b, "B项目预算.md", "预算上限为20万元。", visibility="project")

        ea_proj = self.mem.record_assertions(
            self.owner,
            self.project_a,
            sa_proj,
            [{"subject": "预算上限", "relation": "limit", "value": "10万元", "quote": "预算上限为10万元。"}],
            visibility="project",
        )["created_edge_ids"][0]
        ea_own = self.mem.record_assertions(
            self.owner,
            self.project_a,
            sa_own,
            [{"subject": "预算上限", "relation": "limit", "value": "50万元", "quote": "内部预算上限为50万元。"}],
            visibility="owners",
        )["created_edge_ids"][0]
        eb_proj = self.mem.record_assertions(
            self.owner,
            self.project_b,
            sb_proj,
            [{"subject": "预算上限", "relation": "limit", "value": "20万元", "quote": "预算上限为20万元。"}],
            visibility="project",
        )["created_edge_ids"][0]
        self._tick(120)

        sb_update = self._add_source(self.project_b, "B项目新预算.md", "预算上限调整为30万元。", visibility="project")
        seen_candidate_ids = []

        self.model.extract_fn = lambda _p: (
            {
                "assertions": [
                    {
                        "operation": "upsert",
                        "subject": "预算上限",
                        "subject_type": "metric",
                        "predicate_kind": "state_value",
                        "relation": "max_budget",
                        "value": "30万元",
                        "condition": "",
                        "fact": "预算上限调整为30万元。",
                        "quote": "预算上限调整为30万元。",
                        "confidence": 0.9,
                    }
                ],
                "role_memories": [],
            },
            {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
        )

        def adversarial_reconcile(payload):
            cids = [e["edge_id"] for e in payload.get("existing_active_edges") or []]
            seen_candidate_ids.extend(cids)
            # Maliciously try to forge cross-project & owners edge IDs into target_edge_ids!
            return {
                "decisions": [
                    {
                        "idx": 0,
                        "action": "supersede",
                        "target_edge_ids": [eb_proj, ea_proj, ea_own],
                        "reason": "adversarial cross-partition forgery",
                    }
                ]
            }, {"prompt_tokens": 60, "completion_tokens": 25, "total_tokens": 85}

        self.model.reconcile_fn = adversarial_reconcile
        job = self._run_extract(self.project_b, sb_update)
        self.assertEqual(job["status"], "completed")

        # 1. Foreign edges NEVER entered the adjudicator prompt!
        self.assertIn(eb_proj, seen_candidate_ids)
        self.assertNotIn(ea_proj, seen_candidate_ids)
        self.assertNotIn(ea_own, seen_candidate_ids)

        # 2. Foreign edges remain untouched approved; only same-partition eb_proj is superseded.
        with self.store.database.connect() as conn:
            ra_proj = conn.execute("SELECT authority_status, expired_at FROM memory_edges WHERE id = ?", (ea_proj,)).fetchone()
            ra_own = conn.execute("SELECT authority_status, expired_at FROM memory_edges WHERE id = ?", (ea_own,)).fetchone()
            rb_proj = conn.execute("SELECT authority_status, expired_at FROM memory_edges WHERE id = ?", (eb_proj,)).fetchone()
            cross_conflicts = conn.execute(
                "SELECT * FROM memory_conflicts WHERE affected_edge_id IN (?, ?)",
                (ea_proj, ea_own),
            ).fetchall()
        self.assertEqual(ra_proj["authority_status"], "approved")
        self.assertIsNone(ra_proj["expired_at"])
        self.assertEqual(ra_own["authority_status"], "approved")
        self.assertIsNone(ra_own["expired_at"])
        self.assertEqual(rb_proj["authority_status"], "superseded")
        self.assertEqual(len(cross_conflicts), 0)

    def test_adjudicator_proposed_never_supersedes_approved_and_records_pending_contradiction(self):
        s_approved = self._add_source(self.project_a, "现行规则.md", "采购免审额度800元。")
        approved_edge_id = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_approved,
            [{"subject": "采购免审额度", "relation": "threshold", "value": "800元", "quote": "采购免审额度800元。"}],
        )["created_edge_ids"][0]
        self._tick(120)

        s_chat = self._add_source(self.project_a, "未审群聊.md", "大家讨论把免审上限提到1500元。")
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT OR IGNORE INTO unclassified_chat_sources VALUES (?)", (s_chat,))

        self.model.extract_fn = lambda _p: (
            {
                "assertions": [
                    {
                        "operation": "upsert",
                        "subject": "免审上限",
                        "subject_type": "policy",
                        "predicate_kind": "state_value",
                        "relation": "limit",
                        "value": "1500元",
                        "condition": "",
                        "fact": "提议将免审上限提高到1500元。",
                        "quote": "大家讨论把免审上限提到1500元。",
                        "confidence": 0.85,
                    }
                ],
                "role_memories": [],
            },
            {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
        )
        self.model.reconcile_fn = lambda _p: (
            {
                "decisions": [
                    {
                        "idx": 0,
                        "action": "supersede",
                        "target_edge_ids": [approved_edge_id],
                        "reason": "新提议金额与旧规则冲突",
                    }
                ]
            },
            {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
        )

        job = self._run_extract(self.project_a, s_chat)
        self.assertEqual(job["status"], "completed")

        with self.store.database.connect() as conn:
            old_row = conn.execute("SELECT authority_status, expired_at FROM memory_edges WHERE id = ?", (approved_edge_id,)).fetchone()
            pending = conn.execute(
                """
                SELECT conflict_kind FROM memory_conflicts
                WHERE project_id = ? AND affected_edge_id = ?
                """,
                (self.project_a, approved_edge_id),
            ).fetchall()
        self.assertEqual(old_row["authority_status"], "approved")
        self.assertIsNone(old_row["expired_at"])
        self.assertEqual([r["conflict_kind"] for r in pending], ["pending_contradiction"])

    def test_midflight_recall_during_adjudication_aborts_commit_cleanly(self):
        s1 = self._add_source(self.project_a, "排期v1.md", "项目上线日期定为2026-06-01。")
        e1 = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s1,
            [{"subject": "项目上线日期", "relation": "deadline", "value": "2026-06-01", "quote": "项目上线日期定为2026-06-01。"}],
        )["created_edge_ids"][0]
        self._tick(120)

        s2 = self._add_source(self.project_a, "误发延期.md", "项目上线日期推迟到2026-07-01。")

        self.model.extract_fn = lambda _p: (
            {
                "assertions": [
                    {
                        "operation": "upsert",
                        "subject": "项目上线日期",
                        "subject_type": "schedule",
                        "predicate_kind": "state_value",
                        "relation": "launch_date",
                        "value": "2026-07-01",
                        "condition": "",
                        "fact": "项目上线日期推迟到2026-07-01。",
                        "quote": "项目上线日期推迟到2026-07-01。",
                        "confidence": 0.9,
                    }
                ],
                "role_memories": [],
            },
            {"prompt_tokens": 45, "completion_tokens": 20, "total_tokens": 65},
        )

        recalled_in_adjudicator = []

        def recall_during_reconcile(payload):
            # Simulate a real Feishu recall tombstone arriving while the LLM adjudicator is running!
            recalled_in_adjudicator.append(True)
            ev_id = f"recall-{uuid4().hex}"
            room_id = f"room-{uuid4().hex}"
            now = self._clock()
            with self.store.database.connect(write=True) as conn:
                conn.execute(
                    """
                    INSERT INTO containers (id, name, kind, digest, fingerprint, actor_id, request_id, created_at, status)
                    VALUES (?, 'feishu-room', 'chat', 'd', ?, ?, ?, ?, 'classified')
                    """,
                    (room_id, f"fp-{room_id}", self.owner["id"], ev_id, now),
                )
                conn.execute(
                    """
                    INSERT INTO feishu_events (id, room_id, actor_id, payload, question, received_at, status)
                    VALUES (?, ?, ?, '{}', NULL, ?, 'done')
                    """,
                    (ev_id, room_id, self.owner["id"], now),
                )
                conn.execute(
                    "INSERT INTO feishu_files (event_id, room_id, name, source_id, container_id) VALUES (?, ?, 'file.md', ?, NULL)",
                    (ev_id, room_id, s2),
                )
                conn.execute(
                    """
                    INSERT INTO feishu_message_recalls (id, app_id, tenant_id, chat_id, message_id, source_event_id, recalled_at, received_at)
                    VALUES (?, 'app1', 't1', 'chat1', ?, ?, ?, ?)
                    """,
                    (ev_id, f"msg-{ev_id}", f"sev-{ev_id}", now, now),
                )
                self.store.database.bump_access_revision(conn)
            self.store.cache.invalidate()
            return {
                "decisions": [
                    {
                        "idx": 0,
                        "action": "supersede",
                        "target_edge_ids": [e1],
                        "reason": "上线日期推迟",
                    }
                ]
            }, {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70}

        self.model.reconcile_fn = recall_during_reconcile
        job = self._run_extract(self.project_a, s2)
        self.assertEqual(len(recalled_in_adjudicator), 1)
        self.assertEqual(job["status"], "skipped")
        self.assertEqual(job["error"], "source_unavailable_at_commit")

        with self.store.database.connect() as conn:
            edges = conn.execute("SELECT id, authority_status FROM memory_edges WHERE project_id = ?", (self.project_a,)).fetchall()
        self.assertEqual(len(edges), 1)
        self.assertEqual(edges[0]["id"], e1)
        self.assertEqual(edges[0]["authority_status"], "approved")

    def test_adjudicator_error_gracefully_falls_back_without_failing_extraction(self):
        s1 = self._add_source(self.project_a, "旧门槛.md", "采购免审额度800元。")
        self.mem.record_assertions(
            self.owner,
            self.project_a,
            s1,
            [{"subject": "采购免审额度", "relation": "threshold", "value": "800元", "quote": "采购免审额度800元。"}],
        )
        self._tick(120)

        s2 = self._add_source(self.project_a, "新门槛.md", "采购免审额度调整为1200元。")
        self.model.extract_fn = lambda p: (
            {
                "assertions": [
                    {
                        "operation": "upsert",
                        "reuse_entity_id": (p.get("existing_entities") or [{}])[0].get("id"),
                        "subject": "采购免审额度",
                        "subject_type": "policy",
                        "predicate_kind": "state_value",
                        "relation": "threshold",
                        "value": "1200元",
                        "condition": "",
                        "fact": "采购免审额度调整为1200元。",
                        "quote": "采购免审额度调整为1200元。",
                        "confidence": 0.9,
                    }
                ],
                "role_memories": [],
            },
            {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
        )

        reconcile_attempts = []

        def failing_reconcile(_payload):
            reconcile_attempts.append(True)
            raise RuntimeError("transient adjudicator timeout")

        self.model.reconcile_fn = failing_reconcile
        job = self._run_extract(self.project_a, s2)
        self.assertEqual(job["status"], "completed")
        self.assertEqual(len(reconcile_attempts), 1)

        with self.store.database.connect() as conn:
            active_vals = [
                r["value_text"]
                for r in conn.execute(
                    "SELECT value_text FROM memory_edges WHERE project_id = ? AND authority_status = 'approved' AND expired_at IS NULL",
                    (self.project_a,),
                ).fetchall()
            ]
        self.assertEqual(active_vals, ["1200元"])

    # ------------------------------------------------------------------
    # Read-side parity: lookup_entity_memory surfaces project_role_memories
    # ------------------------------------------------------------------

    def test_lookup_entity_memory_returns_role_memories_with_citations_and_isolation(self):
        sa_proj = self._add_source(self.project_a, "分工说明.md", "财务采购审批由成员小王统一负责核对。", visibility="project")
        sa_own = self._add_source(self.project_a, "高管分工.md", "高管期权池审批由Owner私密负责。", visibility="owners")
        sb_proj = self._add_source(self.project_b, "B项目分工.md", "财务采购审批由B项目小李负责。", visibility="project")

        self.mem.record_role_memories(
            self.owner,
            self.project_a,
            sa_proj,
            [
                {
                    "user_id": self.member["id"],
                    "facet": "role",
                    "domain": "财务采购",
                    "summary": "统一负责项目Alpha财务采购审批核对",
                    "quote": "财务采购审批由成员小王统一负责核对。",
                }
            ],
            visibility="project",
        )
        self.mem.record_role_memories(
            self.owner,
            self.project_a,
            sa_own,
            [
                {
                    "user_id": self.owner["id"],
                    "facet": "role",
                    "domain": "财务采购",
                    "summary": "Owner私密负责高管期权池审批",
                    "quote": "高管期权池审批由Owner私密负责。",
                }
            ],
            visibility="owners",
        )
        self.mem.record_role_memories(
            self.owner,
            self.project_b,
            sb_proj,
            [
                {
                    "user_id": self.member_b["id"],
                    "facet": "role",
                    "domain": "财务采购",
                    "summary": "B项目小李负责财务采购审批",
                    "quote": "财务采购审批由B项目小李负责。",
                }
            ],
            visibility="project",
        )

        with self.store.database.connect() as conn:
            snap_rev = self.store.database.revision(conn)
        ctx = ToolContext(
            store=self.store,
            retriever=self.retriever,
            actor=self.member,
            snapshot=(snap_rev, self.now + 60.0),
            qa=None,
            team_id=self.team_id,
            allowed_projects=frozenset({self.project_a}),
            now=self.now + 60.0,
        )
        result = _handle_lookup_entity_memory(
            ctx,
            LookupEntityMemoryArgs(query="财务采购谁负责", project_ids=[self.project_a]),
        )
        self.assertTrue(result.ok)
        roles = result.data.get("role_memories") or []
        self.assertEqual(len(roles), 1)
        self.assertEqual(roles[0]["domain"], "财务采购")
        self.assertIn("统一负责项目Alpha财务采购审批核对", roles[0]["summary"])
        self.assertEqual(roles[0]["user_id"], self.member["id"])
        self.assertTrue(roles[0].get("refs"), "Role memory must carry grounded [E#] citations")
        self.assertIn(sa_proj, ctx.memory_sources)
        # Never leaks owners or Project B role memories!
        self.assertNotIn(sa_own, ctx.memory_sources)
        self.assertNotIn(sb_proj, ctx.memory_sources)

        # Retract the role memory -> lookup_entity_memory immediately stops returning it!
        self.mem.correct_role_memory(
            self.owner,
            self.project_a,
            self.member["id"],
            facet="role",
            domain="财务采购",
            summary="",
            visibility="project",
            retract=True,
        )
        with self.store.database.connect() as conn:
            snap_rev2 = self.store.database.revision(conn)
        ctx2 = ToolContext(
            store=self.store,
            retriever=self.retriever,
            actor=self.member,
            snapshot=(snap_rev2, self.now + 120.0),
            qa=None,
            team_id=self.team_id,
            allowed_projects=frozenset({self.project_a}),
            now=self.now + 120.0,
        )
        result2 = _handle_lookup_entity_memory(
            ctx2,
            LookupEntityMemoryArgs(query="财务采购谁负责", project_ids=[self.project_a]),
        )
        self.assertTrue(result2.ok)
        self.assertEqual(result2.data.get("role_memories") or [], [])

    def test_supersede_without_reuse_entity_id_still_triggers_downstream_stale_recheck(self):
        s1 = self._add_source(
            self.project_a,
            "旧地址依赖.md",
            "总部地址位于北京中关村。快递收货地址依赖总部地址。",
        )
        r1 = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s1,
            [
                {
                    "subject": "总部地址",
                    "subject_type": "location",
                    "relation": "address",
                    "value": "北京中关村",
                    "quote": "总部地址位于北京中关村。",
                },
                {
                    "subject": "快递收货地址",
                    "subject_type": "location",
                    "predicate_kind": "depends_on",
                    "relation": "depends_on",
                    "object": "总部地址",
                    "object_type": "location",
                    "value": "跟随总部地址",
                    "quote": "快递收货地址依赖总部地址。",
                },
            ],
        )
        old_edge_id, dep_edge_id = r1["created_edge_ids"][0], r1["created_edge_ids"][1]
        self._tick(120)

        s2 = self._add_source(self.project_a, "新地址.md", "办公地迁移到深圳南山。")
        self.model.extract_fn = lambda _p: (
            {
                "assertions": [
                    {
                        "operation": "upsert",
                        "subject": "新办公地",
                        "subject_type": "location",
                        "predicate_kind": "state_value",
                        "relation": "site",
                        "value": "深圳南山",
                        "condition": "",
                        "fact": "办公地迁移到深圳南山。",
                        "quote": "办公地迁移到深圳南山。",
                        "confidence": 0.9,
                    }
                ],
                "role_memories": [],
            },
            {"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60},
        )
        # Intentionally omit reuse_entity_id!
        self.model.reconcile_fn = lambda _p: (
            {
                "decisions": [
                    {
                        "idx": 0,
                        "action": "supersede",
                        "target_edge_ids": [old_edge_id],
                        "reuse_entity_id": None,
                        "reason": "办公地迁移覆盖旧总部地址",
                    }
                ]
            },
            {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
        )
        job = self._run_extract(self.project_a, s2)
        self.assertEqual(job["status"], "completed")
        with self.store.database.connect() as conn:
            dep_row = conn.execute("SELECT dependency_state FROM memory_edges WHERE id = ?", (dep_edge_id,)).fetchone()
        self.assertEqual(dep_row["dependency_state"], "stale_recheck")

    def test_lookup_entity_memory_role_memories_respect_bitemporal_snapshot_and_owner_visibility(self):
        before_ts = self.now - 300.0
        sa_proj = self._add_source(self.project_a, "研发分工.md", "发版运维流程由小王统筹负责。", visibility="project")
        sa_own = self._add_source(self.project_a, "老板分工.md", "预算终审由Owner负责。", visibility="owners")
        self.mem.record_role_memories(
            self.owner,
            self.project_a,
            sa_proj,
            [
                {
                    "user_id": self.member["id"],
                    "facet": "workflow",
                    "domain": "发版运维",
                    "summary": "小王统筹负责发版运维流程",
                    "quote": "发版运维流程由小王统筹负责。",
                }
            ],
            visibility="project",
        )
        self.mem.record_role_memories(
            self.owner,
            self.project_a,
            sa_own,
            [
                {
                    "user_id": self.owner["id"],
                    "facet": "role",
                    "domain": "预算终审",
                    "summary": "Owner负责预算终审",
                    "quote": "预算终审由Owner负责。",
                }
            ],
            visibility="owners",
        )
        with self.store.database.connect() as conn:
            snap_rev = self.store.database.revision(conn)

        # Historical snapshot BEFORE creation must NOT return future role memories!
        ctx_past = ToolContext(
            store=self.store,
            retriever=self.retriever,
            actor=self.owner,
            snapshot=(snap_rev, before_ts),
            qa=None,
            team_id=self.team_id,
            allowed_projects=frozenset({self.project_a}),
            now=self.now + 60.0,
        )
        res_past = _handle_lookup_entity_memory(
            ctx_past,
            LookupEntityMemoryArgs(query="项目分工谁负责", project_ids=[self.project_a]),
        )
        self.assertTrue(res_past.ok)
        self.assertEqual(res_past.data.get("role_memories") or [], [])

        # Current snapshot as Owner sees BOTH project & owners role memories via broad role query!
        ctx_owner = ToolContext(
            store=self.store,
            retriever=self.retriever,
            actor=self.owner,
            snapshot=(snap_rev, self.now + 60.0),
            qa=None,
            team_id=self.team_id,
            allowed_projects=frozenset({self.project_a}),
            now=self.now + 60.0,
        )
        res_owner = _handle_lookup_entity_memory(
            ctx_owner,
            LookupEntityMemoryArgs(query="项目分工谁负责", project_ids=[self.project_a]),
        )
        self.assertTrue(res_owner.ok)
        domains = {r["domain"] for r in res_owner.data.get("role_memories") or []}
        self.assertEqual(domains, {"发版运维", "预算终审"})

    def test_governance_rag_query_scoped_multi_clause_chunk_prevents_unrelated_hijack(self):
        """Multi-clause doc: unrelated superseded clause must NOT hijack Rank #1; asked superseded clause MUST promote."""
        import os

        # One meeting-minutes document contains TWO distinct topics in the same chunk:
        #   Topic 1 (stays active): 满减券档位 = 满300减50
        #   Topic 2 (gets superseded later): 总部办公地址 = 北京中关村 -> 上海张江
        s_meeting = self._add_source(
            self.project_a,
            "综合会议纪要.md",
            "本次会议确定两项事项：1. 618满减券档位为满300减50。2. 总部办公地址位于北京中关村。",
        )
        self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_meeting,
            [
                {
                    "subject": "618满减券档位",
                    "subject_type": "policy",
                    "relation": "tiers",
                    "value": "满300减50",
                    "quote": "618满减券档位为满300减50。",
                },
                {
                    "subject": "总部办公地址",
                    "subject_type": "location",
                    "relation": "current_address",
                    "value": "北京中关村",
                    "quote": "总部办公地址位于北京中关村。",
                },
            ],
        )
        self._tick(120)

        # Later update supersedes ONLY 总部办公地址 (unrelated to 618满减券档位!)
        s_move = self._add_source(self.project_a, "搬迁通知.md", "最新通知：总部办公地址已变更为上海张江。")
        self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_move,
            [
                {
                    "subject": "总部办公地址",
                    "subject_type": "location",
                    "relation": "current_address",
                    "value": "上海张江",
                    "quote": "总部办公地址已变更为上海张江。",
                }
            ],
        )

        with self.store.database.connect() as conn:
            snap = (self.store.database.revision(conn), self.now + 60.0)

        prev_gov = os.environ.get("HARNESS_GOVERNANCE_RAG")
        prev_mem = os.environ.get("HARNESS_CHAT_MEMORY_CONTEXT")
        os.environ["HARNESS_GOVERNANCE_RAG"] = "1"
        os.environ["HARNESS_CHAT_MEMORY_CONTEXT"] = "1"
        try:
            # Query 1: Ask about the ACTIVE topic (618满减券档位)
            # -> 综合会议纪要 MUST stay Rank #1 and 搬迁通知 MUST NOT hijack Rank #1!
            ev_coupon, _diag1 = self.retriever.search(
                self.member, [self.project_a], "618满减券档位是多少", limit=5, snapshot=snap
            )
            self.assertTrue(ev_coupon)
            self.assertEqual(ev_coupon[0]["source_id"], s_meeting)
            self.assertNotEqual((ev_coupon[0].get("governance") or {}).get("status"), "superseded")

            # Query 2: Ask about the SUPERSEDED topic (总部办公地址)
            # -> 搬迁通知 (上海张江) MUST be promoted to Rank #1 above 综合会议纪要 (北京中关村),
            #    and 综合会议纪要 MUST be marked superseded for this query!
            ev_addr, _diag2 = self.retriever.search(
                self.member, [self.project_a], "总部办公地址在哪里", limit=5, snapshot=snap
            )
            self.assertTrue(ev_addr)
            self.assertEqual(ev_addr[0]["source_id"], s_move)
            old_item = next((it for it in ev_addr if it["source_id"] == s_meeting), None)
            self.assertIsNotNone(old_item)
            self.assertEqual((old_item.get("governance") or {}).get("status"), "superseded")
        finally:
            if prev_gov is None:
                os.environ.pop("HARNESS_GOVERNANCE_RAG", None)
            else:
                os.environ["HARNESS_GOVERNANCE_RAG"] = prev_gov
            if prev_mem is None:
                os.environ.pop("HARNESS_CHAT_MEMORY_CONTEXT", None)
            else:
                os.environ["HARNESS_CHAT_MEMORY_CONTEXT"] = prev_mem

    # ------------------------------------------------------------------
    # General write-side polish fixes (same-language, list coercion, parallel windows)
    # ------------------------------------------------------------------

    def test_extracted_assertion_coerces_list_and_scalar_values_while_rejecting_empty(self):
        from pydantic import ValidationError
        from harness.operating_memory.extractor import parse_extraction_output

        parsed = parse_extraction_output({
            "assertions": [
                {
                    "operation": "upsert",
                    "subject": "preferred furniture stores",
                    "subject_type": "other",
                    "subject_aliases": "furniture shops",
                    "predicate_kind": "state_value",
                    "relation": "preferred_stores",
                    "value": ["West Elm", "Crate & Barrel", "", None],
                    "condition": ["living room", "weekend shopping"],
                    "fact": ["User prefers West Elm", "and Crate & Barrel."],
                    "quote": "I usually shop at West Elm and Crate & Barrel.",
                    "confidence": 0.9,
                },
                {
                    "operation": "upsert",
                    "subject": "采购免审额度",
                    "subject_type": "metric",
                    "relation": "threshold",
                    "value": 800,
                    "condition": "",
                    "fact": "采购免审额度为800。",
                    "quote": "采购免审额度为800。",
                    "confidence": 0.9,
                },
                {
                    "operation": "keep_unchanged",
                    "subject": "年假政策",
                    "subject_type": "policy",
                    "relation": "days",
                    "value": [],
                    "quote": "年假政策维持不变。",
                    "confidence": 0.8,
                },
            ],
            "role_memories": [],
        })
        self.assertEqual(len(parsed.assertions), 3)
        self.assertEqual(parsed.assertions[0].value, "West Elm, Crate & Barrel")
        self.assertEqual(parsed.assertions[0].condition, "living room, weekend shopping")
        self.assertEqual(parsed.assertions[0].subject_aliases, ["furniture shops"])
        self.assertEqual(parsed.assertions[0].fact, "User prefers West Elm, and Crate & Barrel.")
        self.assertEqual(parsed.assertions[1].value, "800")
        self.assertEqual(parsed.assertions[2].value, "")

        # Empty or whitespace-only list MUST still fail strict validation on upsert.
        with self.assertRaises(ValidationError):
            parse_extraction_output({
                "assertions": [
                    {
                        "operation": "upsert",
                        "subject": "preferred furniture stores",
                        "subject_type": "other",
                        "relation": "preferred_stores",
                        "value": ["  ", None],
                        "quote": "I shop there.",
                    }
                ],
                "role_memories": [],
            })

    def test_extraction_prompt_enforces_same_language_discipline_and_versions_bumped(self):
        from harness.operating_memory.extractor import (
            EXTRACTION_PROMPT,
            EXTRACT_PROMPT_VERSION,
            RECONCILE_PROMPT,
            RECONCILE_PROMPT_VERSION,
        )

        self.assertEqual(EXTRACT_PROMPT_VERSION, "operating-memory-k2-v4")
        self.assertEqual(RECONCILE_PROMPT_VERSION, "operating-memory-reconcile-v3")
        self.assertIn("同语言", EXTRACTION_PROMPT)
        self.assertIn("严禁把英文原文", EXTRACTION_PROMPT)
        self.assertIn("同语言", RECONCILE_PROMPT)

    def test_parallel_windowed_extraction_runs_concurrently_and_merges_deterministically(self):
        import threading
        from time import sleep

        filler = ("常规周报背景说明：本周设计评审与研发排期保持平稳推进，无新增变更项。" * 15) + "\n\n"
        win0_fact = "W0_FACT：首段确认研发部编制为 30 人。\n\n"
        win1_fact = "W1_FACT：中段说明将触发模拟窗口异常。\n\n"
        win2_fact = "W2_FACT：尾段确认办公地点搬迁至上海张江。\n\n"
        long_doc = win0_fact + (filler * 22) + win1_fact + (filler * 22) + win2_fact
        self.assertGreater(len(long_doc), 21000)
        s_long = self._add_source(self.project_a, "超长并行会议纪要.md", long_doc)

        lock = threading.Lock()
        active = {"count": 0, "max": 0}

        def extract_fn(payload):
            win_idx = payload.get("window_index", 1)
            with lock:
                active["count"] += 1
                if active["count"] > active["max"]:
                    active["max"] = active["count"]
            try:
                # Deliberately make earlier window slower than later window to verify deterministic merge order.
                if win_idx == 1:
                    sleep(0.18)
                    return {
                        "assertions": [
                            {
                                "operation": "upsert",
                                "subject": "研发部编制",
                                "subject_type": "metric",
                                "predicate_kind": "state_value",
                                "relation": "headcount",
                                "value": "30人",
                                "condition": "",
                                "fact": "研发部编制为30人（首窗版本）。",
                                "quote": "W0_FACT：首段确认研发部编制为 30 人。",
                                "confidence": 0.9,
                            }
                        ],
                        "role_memories": [],
                    }, {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130}
                if win_idx == 2:
                    sleep(0.10)
                    raise RuntimeError("transient_window_error")
                sleep(0.05)
                return {
                    "assertions": [
                        {
                            "operation": "upsert",
                            "subject": "研发部编制",
                            "subject_type": "metric",
                            "predicate_kind": "state_value",
                            "relation": "headcount",
                            "value": "30人",
                            "condition": "",
                            "fact": "研发部编制为30人（尾窗重复版本）。",
                            "quote": "W2_FACT：尾段确认办公地点搬迁至上海张江。",
                            "confidence": 0.9,
                        },
                        {
                            "operation": "upsert",
                            "subject": "办公地点",
                            "subject_type": "location",
                            "predicate_kind": "state_value",
                            "relation": "current_address",
                            "value": "上海张江",
                            "condition": "",
                            "fact": "办公地点搬迁至上海张江。",
                            "quote": "W2_FACT：尾段确认办公地点搬迁至上海张江。",
                            "confidence": 0.92,
                        },
                    ],
                    "role_memories": [],
                }, {"prompt_tokens": 90, "completion_tokens": 35, "total_tokens": 125}
            finally:
                with lock:
                    active["count"] -= 1

        self.model.extract_fn = extract_fn
        job = self._run_extract(self.project_a, s_long)
        self.assertEqual(job["status"], "completed")
        self.assertGreaterEqual(active["max"], 2, "Expected multi-window extraction to run concurrently")
        self.assertEqual(job["usage"]["total_tokens"], 255)

        with self.store.database.connect() as conn:
            rows = conn.execute(
                """
                SELECT e.value_text, e.fact_text
                FROM memory_edges AS e
                WHERE e.project_id = ? AND e.authority_status = 'approved' AND e.expired_at IS NULL
                ORDER BY e.value_text ASC
                """,
                (self.project_a,),
            ).fetchall()
        vals = {r["value_text"]: r["fact_text"] for r in rows}
        self.assertEqual(set(vals.keys()), {"30人", "上海张江"})
        # Equal-confidence duplicate key MUST deterministically keep Window 1 (earlier window), even though Window 3 finished first.
        self.assertIn("首窗版本", vals["30人"])

    def test_diagnostic_chat_model_failure_metadata_is_thread_local(self):
        import threading
        from time import sleep
        from evaluation.public_benchmarks.conflict_transport import DiagnosticChatModel

        class _FakeDiagModel(DiagnosticChatModel):
            def __init__(self):
                super().__init__("http://localhost:9", "k", "m")

            def _request(self, task, payload, **kwargs):
                tag = payload["messages"][1]["content"]
                if "slow_fail" in tag:
                    self._set_failure_metadata({"diagnostic": {"tag": "slow_fail"}})
                    sleep(0.10)
                    raise RuntimeError("boom_slow")
                self._set_failure_metadata({"diagnostic": {"tag": "fast_ok"}})
                sleep(0.02)
                raise RuntimeError("boom_fast")

        m = _FakeDiagModel()
        self.addCleanup(m.close)
        seen = {}

        def run_call(name):
            try:
                m.complete_json("test", "sys", {"tag": name}, max_tokens=10)
            except RuntimeError as exc:
                seen[name] = getattr(exc, "benchmark_failure_metadata", None)

        t1 = threading.Thread(target=run_call, args=("slow_fail",))
        t2 = threading.Thread(target=run_call, args=("fast_ok",))
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        self.assertEqual(seen["slow_fail"], {"diagnostic": {"tag": "slow_fail"}})
        self.assertEqual(seen["fast_ok"], {"diagnostic": {"tag": "fast_ok"}})


if __name__ == "__main__":
    unittest.main()
