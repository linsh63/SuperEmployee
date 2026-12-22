"""Phase K1-2: Extractor EDC CanonicalCatalog alignment and write-side rule catalog alignment."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from harness.backend import create_app
from harness.schedule import layered
from test_chat_topic_state_machine import ChatTopicFixture
from test_schedule_reviews import ScheduleFixture


class OrthogSemanticEmbedder:
    """Deterministic fixture embedder with disjoint semantic axes for zero-lexical-overlap testing."""

    name = "k1-2-semantic-embedder"

    def embed(self, texts):
        out = []
        for text in texts:
            t = text or ""
            # Axis 0: zero-lexical-overlap emergency logistics pair
            v0 = 1.0 if ("跨区仓储应急调度预案" in t or "异地灾备转运处置手册" in t) else 0.0
            # Axis 1: cold-chain policy
            v1 = 1.0 if ("冷链" in t or "温控" in t) else 0.0
            # Axis 2: generic filler dimension
            v2 = 1.0 if (v0 == 0.0 and v1 == 0.0) else 0.0
            out.append([v0, v1, v2, 0.01])
        return out


class ScriptedExtractModel:
    name = "k1-2-scripted-model"

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []
        self.extract_handler = None

    def complete_json(self, task, prompt, payload, **kwargs):
        self.calls.append((task, payload))
        if task == "extract_operating_memory" and self.extract_handler is not None:
            return self.extract_handler(payload)
        return {"assertions": [], "role_memories": []}, {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}


class ExtractorK12AlignmentTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.now = time() - 7200.0
        self.model = ScriptedExtractModel()
        self.embedder = OrthogSemanticEmbedder()
        self.app = create_app(self.root, qa_model=self.model, embedder=self.embedder)
        self.client = self.enterContext(TestClient(self.app))
        self.store = self.app.state.store
        self.mem = self.app.state.operating_memory
        self.mem.clock = self._clock
        self.extractor = self.app.state.operating_memory_extractor
        self.extractor.clock = self._clock
        self.reviews = self.app.state.reviews
        self.reviews.clock = self._clock

        self.owner = self.store.create_user("owner@k12.test", "fixture-password")
        self.member = self.store.create_user("member@k12.test", "fixture-password")
        self.member2 = self.store.create_user("member2@k12.test", "fixture-password")
        self.tokens = {
            u["id"]: self.store.login(u["email"], "fixture-password")
            for u in (self.owner, self.member, self.member2)
        }

        team = self.call("POST", "/teams", self.owner, {"name": "K12抽取对齐团队"}, 201)
        self.team_id = team["id"]
        for u in (self.member, self.member2):
            self.call("POST", "/teams/join", u, {"invite_code": team["inviteCode"]})

        proj = self.call(
            "POST",
            f"/teams/{self.team_id}/projects",
            self.owner,
            {
                "name": "全国仓储运营",
                "bound_group_ids": ["grp_k12"],
                "new_external_groups": [
                    {
                        "id": "grp_k12",
                        "platform": "internal",
                        "platformLabel": "内部",
                        "groupName": "全国仓储运营群",
                        "isMultiProject": False,
                    }
                ],
            },
            201,
        )
        self.project_id = proj["id"]
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'owner')", (self.owner["id"], self.project_id))
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'member')", (self.member["id"], self.project_id))
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'member')", (self.member2["id"], self.project_id))
        self.store.cache.invalidate()

    def _clock(self) -> float:
        self.now += 10.0
        return self.now

    def call(self, method: str, path: str, user=None, body=None, expected_status: int = 200):
        user = user or self.owner
        resp = self.client.request(
            method,
            f"/api/v1{path}",
            headers={"Authorization": f"Bearer {self.tokens[user['id']]}"},
            json=body,
        )
        self.assertEqual(resp.status_code, expected_status, resp.text)
        return resp.json() if resp.content else None

    def _add_source(self, filename: str, content: str, *, visibility: str = "project") -> str:
        resp = self.call(
            "POST",
            f"/projects/{self.project_id}/sources",
            self.owner,
            {"filename": filename, "content": content, "visibility": visibility},
            202,
        )
        sid = resp["id"]
        while self.store.process_next():
            pass
        while self.app.state.qa.retriever.index_next():
            pass
        return sid

    def test_extractor_recalls_canonical_entities_beyond_limit_40_by_fts_and_vector_and_reuses_id(self):
        # 1. Seed 2 oldest target entities (one lexical/alias, one zero-lexical-overlap vector) + 80 newer filler entities.
        s_cold = self._add_source("冷链标准v1.md", "华东大区主仓冷链交付规范（简称华东主仓冷链规范）要求全程2-8度。")
        s_vec = self._add_source("应急预案v1.md", "跨区仓储应急调度预案要求6小时内启动备用线路。")
        self.mem.record_assertions(
            self.owner,
            self.project_id,
            s_cold,
            [
                {
                    "subject": "华东大区主仓冷链交付规范",
                    "subject_type": "policy",
                    "subject_description": "华东大区冷链温控与交付标准",
                    "subject_aliases": ["华东主仓冷链规范"],
                    "relation": "temperature",
                    "value": "全程2-8度",
                    "quote": "华东大区主仓冷链交付规范（简称华东主仓冷链规范）要求全程2-8度。",
                }
            ],
        )
        self.mem.record_assertions(
            self.owner,
            self.project_id,
            s_vec,
            [
                {
                    "subject": "跨区仓储应急调度预案",
                    "subject_type": "policy",
                    "subject_description": "跨区物流受阻时的应急切换流程",
                    "relation": "response_sla",
                    "value": "6小时内启动备用线路",
                    "quote": "跨区仓储应急调度预案要求6小时内启动备用线路。",
                }
            ],
        )
        # Seed owners-only entity to verify partition isolation & fail-closed reuse_entity_id.
        s_owner = self._add_source("高管保密仓.md", "高管保密库容上限为9999托。", visibility="owners")
        self.mem.record_assertions(
            self.owner,
            self.project_id,
            s_owner,
            [
                {
                    "subject": "高管保密库容上限",
                    "subject_type": "policy",
                    "relation": "cap",
                    "value": "9999托",
                    "quote": "高管保密库容上限为9999托。",
                }
            ],
        )
        with self.store.database.connect() as conn:
            cold_ent_id = conn.execute(
                "SELECT id FROM memory_entities WHERE project_id = ? AND name = '华东大区主仓冷链交付规范'",
                (self.project_id,),
            ).fetchone()["id"]
            vec_ent_id = conn.execute(
                "SELECT id FROM memory_entities WHERE project_id = ? AND name = '跨区仓储应急调度预案'",
                (self.project_id,),
            ).fetchone()["id"]
            owner_ent_id = conn.execute(
                "SELECT id FROM memory_entities WHERE project_id = ? AND visibility = 'owners'",
                (self.project_id,),
            ).fetchone()["id"]

        # Seed 80 newer unrelated entities (pushing cold_ent_id & vec_ent_id past legacy LIMIT 40).
        filler_lines = [f"常规仓储编号{i:03d}巡检周期为每{i % 7 + 1}天一次。" for i in range(80)]
        s_fill = self._add_source("常规巡检清单.md", "\n".join(filler_lines))
        self.mem.record_assertions(
            self.owner,
            self.project_id,
            s_fill,
            [
                {
                    "subject": f"常规仓储编号{i:03d}",
                    "subject_type": "resource",
                    "relation": "inspection_cycle",
                    "value": f"每{i % 7 + 1}天一次",
                    "quote": filler_lines[i],
                }
                for i in range(80)
            ],
        )

        # 2. FTS/alias recall beyond LIMIT 40 + explicit reuse_entity_id merge with drifted subject wording!
        s_cold_v2 = self._add_source(
            "冷链修订v2.md",
            "华东主仓冷链规范调整：华东冷链温控交付标准改为全程0-4度。",
        )
        seen_payloads: list[dict] = []

        def handle_cold(payload):
            seen_payloads.append(payload)
            return (
                {
                    "assertions": [
                        {
                            "reuse_entity_id": cold_ent_id,
                            "subject": "华东冷链温控交付标准",
                            "subject_type": "policy",
                            "predicate_kind": "state_value",
                            "relation": "temperature",
                            "value": "全程0-4度",
                            "quote": "华东冷链温控交付标准改为全程0-4度。",
                        }
                    ],
                    "role_memories": [],
                },
                {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130},
            )

        self.model.extract_handler = handle_cold
        self.extractor.enqueue_manual(self.owner, self.project_id, s_cold_v2)
        self.assertTrue(self.extractor.process_next())

        supplied_by_id = {e["id"]: e for e in seen_payloads[-1]["existing_entities"]}
        self.assertIn(cold_ent_id, supplied_by_id)
        self.assertEqual(supplied_by_id[cold_ent_id]["description"], "华东大区冷链温控与交付标准")
        self.assertNotIn(owner_ent_id, supplied_by_id)

        with self.store.database.connect() as conn:
            # Must NOT create a duplicate entity; drifted name added as alias on canonical cold_ent_id!
            dup = conn.execute(
                "SELECT id FROM memory_entities WHERE project_id = ? AND name = '华东冷链温控交付标准'",
                (self.project_id,),
            ).fetchone()
            self.assertIsNone(dup)
            ent_row = conn.execute("SELECT aliases_json FROM memory_entities WHERE id = ?", (cold_ent_id,)).fetchone()
            self.assertIn("华东冷链温控交付标准", json.loads(ent_row["aliases_json"]))
            active_edges = conn.execute(
                "SELECT value_text FROM memory_edges WHERE subject_entity_id = ? AND expired_at IS NULL",
                (cold_ent_id,),
            ).fetchall()
            self.assertEqual([r["value_text"] for r in active_edges], ["全程0-4度"])
            conflicts = conn.execute(
                "SELECT conflict_kind FROM memory_conflicts WHERE project_id = ? AND status = 'open'",
                (self.project_id,),
            ).fetchall()
            self.assertEqual([c["conflict_kind"] for c in conflicts], ["direct_override"])

        # 3. Zero-lexical-overlap vector recall beyond LIMIT 40!
        s_vec_v2 = self._add_source("异地灾备转运处置手册.md", "异地灾备转运处置手册最新标准：4小时内启动备用线路。")

        def handle_vec(payload):
            seen_payloads.append(payload)
            return (
                {
                    "assertions": [
                        {
                            "reuse_entity_id": vec_ent_id,
                            "subject": "异地灾备转运处置手册",
                            "subject_type": "policy",
                            "predicate_kind": "state_value",
                            "relation": "response_sla",
                            "value": "4小时内启动备用线路",
                            "quote": "异地灾备转运处置手册最新标准：4小时内启动备用线路。",
                        }
                    ],
                    "role_memories": [],
                },
                {"prompt_tokens": 80, "completion_tokens": 25, "total_tokens": 105},
            )

        self.model.extract_handler = handle_vec
        self.extractor.enqueue_manual(self.owner, self.project_id, s_vec_v2)
        self.assertTrue(self.extractor.process_next())

        supplied_vec_ids = {e["id"] for e in seen_payloads[-1]["existing_entities"]}
        self.assertIn(vec_ent_id, supplied_vec_ids)

        # 4. Fail-closed against hallucinated or cross-partition reuse_entity_id!
        s_guard = self._add_source("独立条款.md", "独立备件盘点频率为每月一次。")

        def handle_hallucinated(payload):
            return (
                {
                    "assertions": [
                        {
                            "reuse_entity_id": owner_ent_id,  # Cross-partition ID not supplied!
                            "subject": "独立备件盘点频率",
                            "subject_type": "policy",
                            "relation": "cycle",
                            "value": "每月一次",
                            "quote": "独立备件盘点频率为每月一次。",
                        }
                    ],
                    "role_memories": [],
                },
                {"prompt_tokens": 40, "completion_tokens": 15, "total_tokens": 55},
            )

        self.model.extract_handler = handle_hallucinated
        self.extractor.enqueue_manual(self.owner, self.project_id, s_guard)
        self.assertTrue(self.extractor.process_next())
        with self.store.database.connect() as conn:
            created = conn.execute(
                "SELECT id, visibility FROM memory_entities WHERE project_id = ? AND name = '独立备件盘点频率'",
                (self.project_id,),
            ).fetchone()
            # An explicit invalid canonical reuse must be rejected, not silently forked.
            self.assertIsNone(created)

    def test_extractor_k1_fields_valid_until_resilience_and_review_rule_key_propagation(self):
        # 1. Valid future valid_until persisted; malformed valid_until gracefully ignored without dropping valid assertion.
        future_ts = datetime.fromtimestamp(self.now + 7200.0, tz=timezone.utc).isoformat()
        s_ttl = self._add_source(
            "临时规则.md",
            "大促期间临时补贴额度为每日200元，有效期至本月底。常规值班响应时限为15分钟。",
        )

        def handle_ttl(payload):
            return (
                {
                    "assertions": [
                        {
                            "subject": "大促临时补贴额度",
                            "subject_type": "policy",
                            "subject_description": "大促阶段执行的临时人员补贴标准",
                            "predicate_kind": "effective_window",
                            "relation": "temp_allowance",
                            "value": "每日200元",
                            "valid_until": future_ts,
                            "quote": "大促期间临时补贴额度为每日200元，有效期至本月底。",
                        },
                        {
                            "subject": "常规值班响应时限",
                            "subject_type": "schedule",
                            "predicate_kind": "state_value",
                            "relation": "sla",
                            "value": "15分钟",
                            "valid_until": "不是合法ISO时间",
                            "quote": "常规值班响应时限为15分钟。",
                        },
                    ],
                    "role_memories": [],
                },
                {"prompt_tokens": 60, "completion_tokens": 30, "total_tokens": 90},
            )

        self.model.extract_handler = handle_ttl
        self.extractor.enqueue_manual(self.owner, self.project_id, s_ttl)
        self.assertTrue(self.extractor.process_next())

        with self.store.database.connect() as conn:
            e_ttl = conn.execute(
                """
                SELECT e.predicate_kind, e.valid_until, ent.description
                FROM memory_edges AS e JOIN memory_entities AS ent ON ent.id = e.subject_entity_id
                WHERE ent.name = '大促临时补贴额度' AND e.expired_at IS NULL
                """
            ).fetchone()
            self.assertIsNotNone(e_ttl)
            self.assertEqual(e_ttl["predicate_kind"], "effective_window")
            self.assertIsNotNone(e_ttl["valid_until"])
            self.assertEqual(e_ttl["description"], "大促阶段执行的临时人员补贴标准")

            e_sla = conn.execute(
                """
                SELECT e.value_text, e.valid_until
                FROM memory_edges AS e JOIN memory_entities AS ent ON ent.id = e.subject_entity_id
                WHERE ent.name = '常规值班响应时限' AND e.expired_at IS NULL
                """
            ).fetchone()
            self.assertIsNotNone(e_sla)
            self.assertEqual(e_sla["value_text"], "15分钟")
            self.assertIsNone(e_sla["valid_until"])

        # 2. Approved review auto-extract propagates schedule_reviews.rule_key onto single-clause entity & edge.
        origin_text = "差旅住宿报销标准统一调整为一线城市650元/晚。"
        s_orig = self._add_source("差旅议题.md", origin_text)
        review = self.reviews.create(
            self.owner,
            self.team_id,
            s_orig,
            {"statement": origin_text, "quote": origin_text, "subject": "差旅住宿报销标准"},
        )
        while self.store.process_next():
            pass
        while self.app.state.qa.retriever.index_next():
            pass

        with patch.dict(os.environ, {"HARNESS_OPERATING_MEMORY_AUTO_EXTRACT": "1"}):
            self.reviews.vote(self.owner, review["id"], vote="agree", content_hash=review["content_digest"], request_id="r1")
            approved = self.reviews.vote(
                self.member, review["id"], vote="agree", content_hash=review["content_digest"], request_id="r2"
            )
        self.assertEqual(approved["status"], "approved")

        self.model.extract_handler = lambda payload: (
            {
                "assertions": [
                    {
                        "subject": "差旅住宿报销标准",
                        "subject_type": "policy",
                        "predicate_kind": "state_value",
                        "relation": "tier1_cap",
                        "value": "一线城市650元/晚",
                        "quote": origin_text,
                    }
                ],
                "role_memories": [],
            },
            {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
        )
        self.assertTrue(self.extractor.process_next())
        with self.store.database.connect() as conn:
            expected_rule_key = conn.execute(
                "SELECT rule_key FROM schedule_reviews WHERE id = ?", (review["id"],)
            ).fetchone()["rule_key"]
            linked = conn.execute(
                """
                SELECT e.rule_key, ent.canonical_rule_key
                FROM memory_edges AS e JOIN memory_entities AS ent ON ent.id = e.subject_entity_id
                WHERE ent.name = '差旅住宿报销标准' AND e.expired_at IS NULL
                """
            ).fetchone()
            self.assertEqual(linked["rule_key"], expected_rule_key)
            self.assertEqual(linked["canonical_rule_key"], expected_rule_key)

        # 3. Multi-attribute assertions on same (subject, state_value) in one approved review MUST NOT self-supersede!
        origin_multi = "采购分级标准：单次免审上限500元，部门负责人审批上限5000元。"
        s_multi = self._add_source("采购分级.md", origin_multi)
        rev_multi = self.reviews.create(
            self.owner,
            self.team_id,
            s_multi,
            {"statement": origin_multi, "quote": origin_multi, "subject": "采购分级标准"},
        )
        while self.store.process_next():
            pass
        while self.app.state.qa.retriever.index_next():
            pass
        with patch.dict(os.environ, {"HARNESS_OPERATING_MEMORY_AUTO_EXTRACT": "1"}):
            self.reviews.vote(self.owner, rev_multi["id"], vote="agree", content_hash=rev_multi["content_digest"], request_id="m1")
            self.reviews.vote(self.member, rev_multi["id"], vote="agree", content_hash=rev_multi["content_digest"], request_id="m2")
        self.model.extract_handler = lambda payload: (
            {
                "assertions": [
                    {
                        "subject": "采购分级标准",
                        "subject_type": "policy",
                        "predicate_kind": "state_value",
                        "relation": "exempt_cap",
                        "value": "500元",
                        "quote": "单次免审上限500元",
                    },
                    {
                        "subject": "采购分级标准",
                        "subject_type": "policy",
                        "predicate_kind": "state_value",
                        "relation": "dept_cap",
                        "value": "5000元",
                        "quote": "部门负责人审批上限5000元",
                    },
                ],
                "role_memories": [],
            },
            {"prompt_tokens": 50, "completion_tokens": 25, "total_tokens": 75},
        )
        self.assertTrue(self.extractor.process_next())
        with self.store.database.connect() as conn:
            active_rels = [
                r["relation"]
                for r in conn.execute(
                    """
                    SELECT e.relation FROM memory_edges AS e
                    JOIN memory_entities AS ent ON ent.id = e.subject_entity_id
                    WHERE ent.name = '采购分级标准' AND e.expired_at IS NULL
                    ORDER BY e.relation ASC
                    """
                ).fetchall()
            ]
        self.assertEqual(active_rels, ["dept_cap", "exempt_cap"])


class LayeredRuleCatalogK12Tests(ScheduleFixture):
    def setUp(self):
        super().setUp()
        self.app.state.writing.admission_mode = "layered"

    def _publish_rule(self, text: str, subject: str, *, visibility: str = "project"):
        src = self.source(text, visibility=visibility)
        while self.store.process_next():
            pass
        while self.app.state.qa.retriever.index_next():
            pass
        rev = self.app.state.reviews.create(
            self.owner,
            self.team,
            src,
            {"statement": text, "quote": text, "subject": subject, "rule_key": None},
        )
        while self.store.process_next():
            pass
        while self.app.state.qa.retriever.index_next():
            pass
        if visibility == "owners":
            with self.store.database.connect(write=True) as conn:
                conn.execute("UPDATE memberships SET role = 'owner' WHERE user_id = ? AND project_id = ?", (self.users[1]["id"], self.project))
                conn.execute("UPDATE memberships SET role = 'owner' WHERE user_id = ? AND project_id = ?", (self.users[2]["id"], self.project))
            self.store.cache.invalidate()
            pub = self.vote(rev, self.users[1])
            pub = self.vote(rev, self.users[2])
            with self.store.database.connect(write=True) as conn:
                conn.execute("UPDATE memberships SET role = 'member' WHERE user_id = ? AND project_id = ?", (self.users[1]["id"], self.project))
                conn.execute("UPDATE memberships SET role = 'member' WHERE user_id = ? AND project_id = ?", (self.users[2]["id"], self.project))
            self.store.cache.invalidate()
        else:
            self.vote(rev, self.users[1])
            pub = self.vote(rev, self.users[2])
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE write_intakes SET status = 'completed' WHERE source_id = ?", (src,))
        with self.store.database.connect() as conn:
            pub["rule_key"] = conn.execute(
                "SELECT rule_key FROM schedule_reviews WHERE id = ?", (rev["id"],)
            ).fetchone()["rule_key"]
        return src, pub

    def test_layered_rule_catalog_chains_drifted_subject_and_enforces_provenance_and_acl(self):
        src1, pub1 = self._publish_rule("续费转化归因观察窗口为7天。", "续费转化归因观察窗口")
        _src_owner, pub_owner = self._publish_rule(
            "续费转化归因观察窗口高管内部考核底线为21天。", "续费转化归因高管底线", visibility="owners"
        )

        # Ingest revised project doc with drifted subject wording!
        text_v2 = "经评审确认，续费转化归因观察窗口及补录范围统一调整为14天。"
        src2 = self.source(text_v2)
        while self.store.process_next():
            pass

        captured_payloads = []

        def fake_complete(task, prompt, payload, **kwargs):
            captured_payloads.append(payload)
            return (
                {
                    "claims": [
                        {
                            "statement": "续费转化归因观察窗口及补录范围统一调整为14天。",
                            "quote": text_v2,
                            "subject": "续费转化归因观察窗口及补录范围",
                            "rule_key": pub1["rule_key"],
                        }
                    ],
                    "state_requests": [],
                },
                {"total_tokens": 30},
            )

        with patch.object(self.model, "complete_json", side_effect=fake_complete):
            self.assertTrue(self.app.state.writing.process_next())

        # Supplied rules must contain pub1 and NEVER leak owners-only pub_owner!
        supplied_keys = {r["rule_key"] for r in captured_payloads[0]["supplied_rules"]}
        self.assertIn(pub1["rule_key"], supplied_keys)
        self.assertNotIn(pub_owner["rule_key"], supplied_keys)

        state = self.call("GET", f"/sources/{src2}/writing")
        self.assertEqual((state["status"], state["error"], state["admission"]), ("completed", None, "review"))
        review_id = state["review_ids"][0]
        with self.store.database.connect() as conn:
            row = conn.execute(
                "SELECT rule_key, base_version_id, subject FROM schedule_reviews WHERE id = ?",
                (review_id,),
            ).fetchone()
            deps = {
                r["source_id"]
                for r in conn.execute(
                    "SELECT source_id FROM schedule_review_dependencies WHERE review_id = ?",
                    (review_id,),
                ).fetchall()
            }
        # Chained cleanly onto pub1 despite subject wording drift!
        self.assertEqual(row["rule_key"], pub1["rule_key"])
        self.assertEqual(row["base_version_id"], pub1["version_id"])
        self.assertEqual(row["subject"], "续费转化归因观察窗口及补录范围")
        # Full origin closure: original src1 MUST be in dependencies!
        self.assertIn(src1, deps)

        # Failing/recalling upstream origin src1 immediately invalidates derived review (404)!
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE sources SET status = 'failed' WHERE id = ?", (src1,))
        self.store.cache.invalidate()
        self.call("GET", f"/schedule/reviews/{review_id}", status=404)

    def test_layered_sanitizes_hallucinated_and_cross_visibility_rule_keys(self):
        # Direct validation contract check: hallucinated rule_key cleared to None fail-closed.
        text = "采购单笔免审额度提高到900元。"
        data = layered.payload(
            text,
            supplied_rules=[
                {"id": "v1", "rule_key": "schedule-valid-1", "subject": "采购免审额度", "statement": "免审额度500元。"}
            ],
        )
        units = layered.validate_assessment(
            {
                "claims": [
                    {
                        "statement": text,
                        "quote": text,
                        "subject": "采购免审额度",
                        "rule_key": "schedule-hallucinated-999",
                    }
                ],
                "state_requests": [],
            },
            data,
        )
        self.assertIsNone(units[0]["claim"]["rule_key"])

        units_ok = layered.validate_assessment(
            {
                "claims": [
                    {
                        "statement": text,
                        "quote": text,
                        "subject": "采购免审额度",
                        "rule_key": "schedule-valid-1",
                    }
                ],
                "state_requests": [],
            },
            data,
        )
        self.assertEqual(units_ok[0]["claim"]["rule_key"], "schedule-valid-1")


class ChatTopicRuleCatalogK12Tests(ChatTopicFixture):
    def _publish_rule(self, text: str, subject: str):
        src = self.store.queue_import(
            self.owner, self.project_a, f"{uuid4().hex}.md", text, [], "project", uuid4().hex
        )["id"]
        self.drain_review_index()
        rev = self.app.state.reviews.create(
            self.owner,
            self.team,
            src,
            {"statement": text, "quote": text, "subject": subject, "rule_key": None},
        )
        self.drain_review_index()
        for voter in (self.users[1], self.users[2]):
            res = self.call(
                "POST",
                f"/schedule/reviews/{rev['id']}/votes",
                voter,
                {"vote": "agree", "content_digest": rev["content_digest"], "request_id": uuid4().hex},
            )
        with self.store.database.connect() as conn:
            res["rule_key"] = conn.execute(
                "SELECT rule_key FROM schedule_reviews WHERE id = ?", (rev["id"],)
            ).fetchone()["rule_key"]
        return src, res

    def test_chat_window_recalls_rule_beyond_limit_16_and_chains_drifted_subject(self):
        # Publish target rule FIRST, then 20 unrelated newer rules (pushing rule #0 beyond legacy LIMIT 16).
        _src0, pub0 = self._publish_rule("跨境冷链清关时效标准为48小时内完成。", "跨境冷链清关时效标准")
        for i in range(20):
            self._publish_rule(f"常规行政物料编号{i:02d}申领周期为每月{i % 20 + 1}日。", f"常规行政物料编号{i:02d}")

        msg_text = "大家确认完毕：跨境冷链清关及检验时效统一压缩到24小时内完成。"
        sid = self.post_chat(self.room_a, self.owner, msg_text)
        self.now_ref[0] += 95

        seen_payloads = []

        def handler(task, _prompt, payload):
            seen_payloads.append(payload)
            return (
                {
                    "topics": [
                        {
                            "topic_id": "t_cold",
                            "subject": "跨境冷链清关及检验时效",
                            "status": "converged",
                            "latest_proposal": "跨境冷链清关及检验时效统一压缩到24小时内完成",
                            "open_blockers": None,
                            "evidence_msg_ids": [sid],
                            "emit_claim": {
                                "statement": "跨境冷链清关及检验时效统一压缩到24小时内完成。",
                                "quote_msg_id": sid,
                                "quote": msg_text,
                                "subject": "跨境冷链清关及检验时效",
                                "rule_key": pub0["rule_key"],
                                "supporting_quotes": [],
                            },
                            "state_request": None,
                        }
                    ]
                },
                {"total_tokens": 45},
            )

        self.model.handler = handler
        self.assertTrue(self.app.state.writing.process_next())
        self.drain_review_index()

        # Verify oldest rule #0 was recalled into rule_catalog & existing_rules despite 20 newer rules!
        catalog_keys = {r["rule_key"] for r in seen_payloads[0]["rule_catalog"]}
        self.assertIn(pub0["rule_key"], catalog_keys)
        self.assertTrue(any("跨境冷链清关时效标准" in s for s in seen_payloads[0]["existing_rules"]))

        pending = self.call("GET", f"/teams/{self.team}/schedule/reviews")["items"]
        rev = next(r for r in pending if r["source_id"] == sid)
        with self.store.database.connect() as conn:
            row = conn.execute(
                "SELECT rule_key, base_version_id FROM schedule_reviews WHERE id = ?",
                (rev["id"],),
            ).fetchone()
        self.assertEqual(row["rule_key"], pub0["rule_key"])
        self.assertEqual(row["base_version_id"], pub0["version_id"])

        # Hallucinated rule_key in chat emit_claim must fail closed to None and create a clean new rule_key!
        msg2 = "新设立华南备件仓每日盘点时间为18点，大家一致同意。"
        sid2 = self.post_chat(self.room_a, self.users[1], msg2, advance_sec=120)
        self.now_ref[0] += 95
        self.model.handler = lambda _t, _p, _d: (
            {
                "topics": [
                    {
                        "topic_id": "t_new",
                        "subject": "华南备件仓盘点时间",
                        "status": "converged",
                        "latest_proposal": "每日18点盘点",
                        "open_blockers": None,
                        "evidence_msg_ids": [sid2],
                        "emit_claim": {
                            "statement": "华南备件仓每日盘点时间为18点。",
                            "quote_msg_id": sid2,
                            "quote": msg2,
                            "subject": "华南备件仓盘点时间",
                            "rule_key": "schedule-hallucinated-chat-key",
                            "supporting_quotes": [],
                        },
                        "state_request": None,
                    }
                ]
            },
            {"total_tokens": 30},
        )
        self.assertTrue(self.app.state.writing.process_next())
        self.drain_review_index()
        pending2 = self.call("GET", f"/teams/{self.team}/schedule/reviews")["items"]
        rev2 = next(r for r in pending2 if r["source_id"] == sid2)
        with self.store.database.connect() as conn:
            rev2_key = conn.execute(
                "SELECT rule_key FROM schedule_reviews WHERE id = ?", (rev2["id"],)
            ).fetchone()["rule_key"]
        self.assertNotEqual(rev2_key, "schedule-hallucinated-chat-key")


class ExtractorK12BoundaryTests(unittest.TestCase):
    setUp = ExtractorK12AlignmentTests.setUp
    call = ExtractorK12AlignmentTests.call
    _add_source = ExtractorK12AlignmentTests._add_source

    def _clock(self):
        return self.now

    def seed(self, name="展馆影像留存", text=None, **extra):
        text = text or name + "为7天。"
        sid = self._add_source(uuid4().hex + ".md", text)
        self.mem.record_assertions(self.owner, self.project_id, sid, [dict(
            subject=name, subject_type="policy", relation="retention", value="7天", quote=text, **extra)])
        with self.store.database.connect() as conn:
            eid = conn.execute("SELECT id FROM memory_entities WHERE name=? AND project_id=?", (name,self.project_id)).fetchone()[0]
        return sid, eid

    def extract(self, text, handler):
        sid = self._add_source(uuid4().hex + ".md", text)
        self.model.extract_handler = handler
        self.extractor.enqueue_manual(self.owner, self.project_id, sid)
        self.assertTrue(self.extractor.process_next())
        return sid

    def test_reused_entity_recalled_during_call_cannot_be_resurrected(self):
        sid, eid = self.seed()
        text = "展馆档案保存调整为14天。"
        def handler(payload):
            self.assertIn(eid, [e['id'] for e in payload['existing_entities']])
            from evaluation.operating_memory.pilot import _recall_source
            _recall_source(self.store, self.owner['id'], sid)
            return {'assertions':[{'reuse_entity_id':eid,'subject':'展馆档案保存','relation':'retention','value':'14天','quote':text}], 'role_memories':[]}, {}
        self.extract(text, handler)
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM memory_edges WHERE value_text='14天'").fetchone()[0],0)

    def test_forged_reuse_id_does_not_silently_create_fresh_entity(self):
        text = "独立回声厅时限为9天。"
        self.extract(text, lambda _: ({'assertions':[{'reuse_entity_id':'unprovided-id','subject':'独立回声厅时限',
            'relation':'retention','value':'9天','quote':text}], 'role_memories':[]}, {}))
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM memory_entities WHERE name='独立回声厅时限'").fetchone()[0],0)

    def test_explicit_expired_ttl_never_becomes_permanent(self):
        expiry=datetime.fromtimestamp(self.now-10,tz=timezone.utc).isoformat()
        text="临时展位免票安排已于昨日结束。"
        self.extract(text,lambda _: ({'assertions':[{'subject':'临时展位免票安排','relation':'rule_value','value':'免票',
            'valid_until':expiry,'quote':text}], 'role_memories':[]}, {}))
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM memory_edges WHERE value_text='免票'").fetchone()[0],0)

    def test_vector_failure_and_malformed_vectors_fall_back_without_aborting_extraction(self):
        self.seed()
        class Broken:
            name='broken-vector'
            def embed(self,texts): raise RuntimeError('unavailable')
        class Malformed:
            name='malformed-vector'
            def embed(self,texts): return [['not-a-number'] for _ in texts]
        for embed in (Broken(), Malformed()):
            self.extractor.embedder=embed
            text="展馆影像留存为14天。"
            self.extract(text,lambda p: ({'assertions':[], 'role_memories':[]}, {}))
            with self.store.database.connect() as conn:
                found=self.mem.catalog.search_entities(conn,self.owner,self.project_id,'project','展馆影像留存',embedder=embed)
            self.assertTrue(found)

    def test_vector_writeback_does_not_save_pre_edit_entity_document(self):
        _,eid=self.seed()
        original=self.embedder
        store=self.store
        class Racing:
            name=original.name
            def embed(self,texts):
                with store.database.connect(write=True) as conn:
                    conn.execute("UPDATE memory_entities SET description='changed during embed' WHERE id=?",(eid,))
                return original.embed(texts)
        self.extractor.embedder=Racing()
        self.extractor._sync_partition_vectors_nonblocking(team_id=self.team_id,project_id=self.project_id,visibility='project')
        with self.store.database.connect() as conn:
            self.assertIsNone(conn.execute('SELECT 1 FROM memory_entity_vectors WHERE entity_id=?',(eid,)).fetchone())

    def test_old_worker_lease_cannot_commit_even_if_model_returned_valid_assertion(self):
        text="巡展进场登记提前30分钟。"
        def handler(payload):
            with self.store.database.connect(write=True) as conn:
                conn.execute("UPDATE memory_extract_jobs SET lease_token='new-worker',lease_until=? WHERE status='running'",(self.now+900,))
            return {'assertions':[{'subject':'巡展进场登记','relation':'lead_time','value':'30分钟','quote':text}], 'role_memories':[]}, {}
        self.extract(text,handler)
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM memory_edges WHERE value_text='30分钟'").fetchone()[0],0)
            self.assertEqual(conn.execute("SELECT lease_token FROM memory_extract_jobs WHERE status='running'").fetchone()[0],'new-worker')

    def test_chunk_mutual_index_both_orders_reindex_and_live_recall(self):
        from evaluation.operating_memory.pilot import _recall_source
        for before in (True,False):
            text='\n'.join(['前言记录。'*80, '展馆影像留存为7天。','结束记录。'*90])
            if before:
                sid=self._add_source(uuid4().hex+'.md',text)
            else:
                sid=self.store.queue_import(self.owner,self.project_id,uuid4().hex+'.md',text,[],'project',uuid4().hex)['id']
                while self.store.process_next():pass
            self.mem.record_assertions(self.owner,self.project_id,sid,[{'subject':'展馆影像留存'+str(before),'relation':'retention','value':'7天','quote':'展馆影像留存为7天。'}])
            while self.app.state.qa.retriever.index_next():pass
            def bindings():
                with self.store.database.connect() as conn:
                    row=conn.execute('SELECT * FROM memory_edge_sources WHERE source_id=?',(sid,)).fetchone()
                    self.assertEqual(text[row['char_start']:row['char_end']],row['quote'])
                    actual=json.loads(row['chunk_ids_json'])
                    expect=[r[0] for r in conn.execute('SELECT id FROM qa_chunks WHERE source_id=? AND char_start<? AND char_end>? ORDER BY ordinal',(sid,row['char_end'],row['char_start']))]
                    self.assertEqual(actual,expect);self.assertTrue(actual)
            bindings()
            with self.store.database.connect(write=True) as conn:conn.execute('DELETE FROM qa_index WHERE source_id=?',(sid,))
            while self.app.state.qa.retriever.index_next():pass
            bindings()
            _recall_source(self.store,self.owner['id'],sid)
            self.call('GET','/sources/'+sid,expected_status=404)
            with self.store.database.connect() as conn:
                rows=conn.execute('SELECT * FROM memory_edges WHERE id IN (SELECT edge_id FROM memory_edge_sources WHERE source_id=?)',(sid,))
                self.assertTrue(all(self.mem._edge_sources_visible(conn,self.owner['id'],r) is None for r in rows))

    def test_space_revision_and_deletion_do_not_rebind_old_edges_to_new_text(self):
        content='展馆影像留存为7天。'
        item=self.call('POST','/space/documents',body={'team_id':self.team_id,'title':'展馆留存.md',
            'content':content,'tags':['全国仓储运营']},expected_status=201)['id']
        while self.store.process_next():pass
        while self.app.state.qa.retriever.index_next():pass
        with self.store.database.connect() as conn:
            sid=conn.execute('SELECT source_id FROM space_sources WHERE item_id=?',(item,)).fetchone()[0]
        self.mem.record_assertions(self.owner,self.project_id,sid,[{'subject':'展馆影像留存','relation':'retention','value':'7天','quote':content}])
        with self.store.database.connect() as conn:
            eid=conn.execute("SELECT id FROM memory_entities WHERE name='展馆影像留存'").fetchone()[0]
            old=dict(conn.execute('SELECT * FROM memory_edge_sources WHERE source_id=?',(sid,)).fetchone())
        self.call('PUT','/space/items/'+item,body={'title':'展馆留存.md','content':'展馆影像留存为14天。'})
        while self.store.process_next():pass
        while self.app.state.qa.retriever.index_next():pass
        with self.store.database.connect() as conn:
            row=conn.execute('SELECT * FROM memory_edges WHERE id=?',(old['edge_id'],)).fetchone()
            self.assertIsNone(self.mem._edge_sources_visible(conn,self.owner['id'],row))
            current=dict(conn.execute('SELECT * FROM memory_edge_sources WHERE edge_id=? AND source_id=?',(old['edge_id'],sid)).fetchone())
            self.assertEqual(current['chunk_ids_json'],old['chunk_ids_json'])
            self.assertEqual((current['char_start'],current['char_end']),(old['char_start'],old['char_end']))
            new=conn.execute('SELECT source_id FROM space_sources WHERE item_id=? AND source_id!=?',(item,sid)).fetchone()[0]
        self.mem.record_assertions(self.owner,self.project_id,new,[{'subject':'展馆影像留存','relation':'retention','value':'14天','quote':'展馆影像留存为14天。'}])
        self.call('DELETE','/space/items/'+item,expected_status=204)
        with self.store.database.connect() as conn:
            rows=conn.execute('SELECT * FROM memory_edges WHERE subject_entity_id=?',(eid,))
            self.assertTrue(all(self.mem._edge_sources_visible(conn,self.owner['id'],r) is None for r in rows))


class LayeredK12BoundaryTests(unittest.TestCase):
    def setUp(self):
        ScheduleFixture.setUp(self)
        self.app.state.writing.admission_mode='layered'
    call=LayeredRuleCatalogK12Tests.call
    source=LayeredRuleCatalogK12Tests.source
    vote=LayeredRuleCatalogK12Tests.vote
    _publish_rule=LayeredRuleCatalogK12Tests._publish_rule

    def test_catalog_source_recall_mid_model_call_reports_context_conflict_without_review(self):
        sid,pub=self._publish_rule('展馆影像保存期为7天。','展馆影像保存期')
        text='建议展馆影像保存期调整为14天。';target=self.source(text)
        def model(task,prompt,payload,**kwargs):
            from evaluation.operating_memory.pilot import _recall_source
            self.assertIn(pub['rule_key'],[r['rule_key'] for r in payload['supplied_rules']])
            _recall_source(self.store,self.owner['id'],sid)
            return {'claims':[{'subject':'展馆影像保存期','statement':text,'quote':text,'rule_key':pub['rule_key']}],'state_requests':[]},{}
        with patch.object(self.model,'complete_json',side_effect=model):self.assertTrue(self.app.state.writing.process_next())
        with self.store.database.connect() as conn:
            row=conn.execute('SELECT status,error FROM write_intakes WHERE source_id=?',(target,)).fetchone()
            self.assertEqual((row['status'],row['error']),('failed','write_context_changed'))
            self.assertEqual(conn.execute('SELECT count(*) FROM schedule_reviews WHERE source_id=?',(target,)).fetchone()[0],0)

    def test_state_requests_share_total_dependency_budget(self):
        from harness.backend.store import StoreError
        sid,pub=self._publish_rule('展馆影像保存期为7天。','展馆影像保存期')
        target=self.source('请核实展馆影像保存期。')
        with self.store.database.connect() as conn:
            source=self.store._source(conn,self.owner,target)
            units=[{'quote':'请核实展馆影像保存期。','state_request':{'kind':'verify_existing','subject':'展馆影像保存期'}}]
            with self.assertRaises(StoreError) as error:
                layered.resolve_state_requests(self.store,self.app.state.reviews,conn,self.owner,source,units,
                    existing_deps={f'old-{i}':'digest' for i in range(32)})
            self.assertEqual(error.exception.code,'write_context_scope_too_large')

    def test_rule_subject_is_bound_to_selected_version_not_future_owner_version(self):
        from harness.operating_memory.catalog import CanonicalCatalog
        _,public=self._publish_rule('节目影像保存7天。','节目影像保存')
        _,private=self._publish_rule('PRIVATE_FUTURE_SUBJECT 为21天。','PRIVATE_FUTURE_SUBJECT',visibility='owners')
        with self.store.database.connect(write=True) as conn:
            conn.execute('UPDATE knowledge_publications SET rule_key=?,effective_at=? WHERE version_id=?',
                (public['rule_key'],time()+86400,private['version_id']))
            conn.execute('UPDATE schedule_reviews SET rule_key=?,base_version_id=? WHERE version_id=?',
                (public['rule_key'],public['version_id'],private['version_id']))
        with self.store.database.connect() as conn:
            rules=CanonicalCatalog(self.store).search_rules(conn,self.users[1],self.project,'project','节目影像')
            self.assertEqual(next(r for r in rules if r['rule_key']==public['rule_key'])['subject'],'节目影像保存')

    def test_multi_chunk_catalog_deps_accumulate_and_cas_checks_every_chunk(self):
        from harness.qa.chunking import chunk_document
        first,p1=self._publish_rule('展馆影像保存期为7天。','展馆影像保存期')
        second,p2=self._publish_rule('展馆借调设备归还时限为3天。','展馆借调设备归还时限')
        text='建议展馆影像保存期调整为14天。\n'+('仅记录本周一般情况。'*80)+'\n建议展馆借调设备归还时限调整为5天。'
        target=self.source(text);seen=[]
        def model(task,prompt,payload,**kwargs):
            seen.append(payload)
            return {'claims':[],'state_requests':[]},{}
        with patch.object(self.model,'complete_json',side_effect=model):self.app.state.writing.process_next()
        self.assertGreater(len(seen),1)
        with self.store.database.connect() as conn:
            deps={r[0] for r in conn.execute('SELECT dependency_id FROM write_context_dependencies WHERE source_id=?',(target,))}
        self.assertTrue({first,second}<=deps)
        self.assertLessEqual(len(deps),24)


class K12OfflineScaleTests(unittest.TestCase):
    setUp=ExtractorK12AlignmentTests.setUp
    call=ExtractorK12AlignmentTests.call
    _add_source=ExtractorK12AlignmentTests._add_source

    def _clock(self):return self.now

    def test_250_entities_60_rules_early_alignment_acl_recall_and_latency(self):
        from time import perf_counter
        target='蓝桥展厅影像留存期';text=target+'（简称蓝桥留存）为7天。'
        sid=self._add_source('早期留存规则.md',text)
        self.mem.record_assertions(self.owner,self.project_id,sid,[{'subject':target,'subject_aliases':['蓝桥留存'],
            'relation':'retention','value':'7天','quote':text}])
        private=self._add_source('保密限额.md','内部布展预算上限为9237万元。',visibility='owners')
        self.mem.record_assertions(self.owner,self.project_id,private,[{'subject':'内部布展预算上限','relation':'cap','value':'9237万元','quote':'内部布展预算上限为9237万元。'}],visibility='owners')
        self.now+=1
        fillers=[f'展位编号{i:03d}每{i%9+1}天检查一次。' for i in range(248)]
        fill=self._add_source('巡展设备目录.md','\n'.join(fillers))
        self.mem.record_assertions(self.owner,self.project_id,fill,[{'subject':f'展位编号{i:03d}','subject_type':'resource',
            'relation':'inspection','value':f'{i%9+1}天','quote':line} for i,line in enumerate(fillers)])
        origin_pub=None
        for i in range(60):
            subject=target if i==0 else f'排练场次{i:03d}开场时间'
            body=text if i==0 else subject+f'提前{i%12+1}分钟。'
            source=self._add_source(f'规则{i}.md',body)
            rev=self.reviews.create(self.owner,self.team_id,source,{'subject':subject,'statement':body,'quote':body})
            while self.store.process_next():pass
            while self.app.state.qa.retriever.index_next():pass
            self.reviews.vote(self.owner,rev['id'],vote='agree',content_hash=rev['content_digest'],request_id=uuid4().hex)
            pub=self.reviews.vote(self.member,rev['id'],vote='agree',content_hash=rev['content_digest'],request_id=uuid4().hex)
            if i==0:
                with self.store.database.connect() as conn:
                    origin_pub=dict(conn.execute('SELECT * FROM schedule_reviews WHERE id=?',(rev['id'],)).fetchone())
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE write_intakes SET status='completed' WHERE status='queued'")
            eid=conn.execute('SELECT id FROM memory_entities WHERE name=?',(target,)).fetchone()[0]
            private_eid=conn.execute('SELECT id FROM memory_entities WHERE name=?',('内部布展预算上限',)).fetchone()[0]
            self.assertEqual(conn.execute('SELECT count(*) FROM memory_entities').fetchone()[0],250)
            self.assertEqual(conn.execute('SELECT count(*) FROM knowledge_publications').fetchone()[0],60)
        durations=[]
        for _ in range(3):
            started=perf_counter()
            with self.store.database.connect() as conn:
                ents=self.mem.catalog.search_entities(conn,self.member,self.project_id,'project','蓝桥留存')
                rules,_=self.app.state.writing._collect_rule_catalog(conn,self.member,self.project_id,'project','蓝桥留存调整为14天',now=self.now)
            durations.append(perf_counter()-started)
            self.assertIn(eid,[e['id'] for e in ents])
            self.assertIn(origin_pub['rule_key'],[r['rule_key'] for r in rules])
            self.assertNotIn(private_eid,[entity['id'] for entity in ents])
            # UUIDs can legitimately contain the same digits as the secret.
            # Check the exact private entity and all returned content fields,
            # excluding opaque identifiers, rather than a random ID substring.
            content=[{k:v for k,v in entity.items() if k not in ('id','canonical_rule_key','active_states')}
                | {'active_states':[{k:v for k,v in state.items() if k!='edge_id'}
                    for state in entity['active_states']]} for entity in ents]
            self.assertNotIn('9237',json.dumps(content,ensure_ascii=False))
        self.assertLess(max(durations),5.)
        revised='蓝桥留存统一调整为14天。';source=self._add_source('留存修订.md',revised)
        # This is the FTS/alias scale gate. The orthogonal fixture intentionally
        # gives this unrelated vocabulary identical dense vectors, so UUID ties
        # would randomly crowd out the target in both legacy and cached ranking.
        # Dense parity and true disjoint-vector recall have separate test gates.
        self.extractor.embedder=None
        self.model.extract_handler=lambda p: ({'assertions':[{'subject':'蓝桥留存','reuse_entity_id':eid,'relation':'retention','value':'14天','quote':revised}], 'role_memories':[]},{})
        self.extractor.enqueue_manual(self.owner,self.project_id,source);self.extractor.process_next()
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT count(*) FROM memory_entities').fetchone()[0],250)
            self.assertEqual(conn.execute("SELECT subject_entity_id FROM memory_edges WHERE value_text='14天'").fetchone()[0],eid)
        # Both writing modes use the real catalog, not an expected-answer prompt fixture.
        self.app.state.writing.admission_mode='layered'
        def assess(task,prompt,payload,**kw):
            return {'claims':[{'subject':'蓝桥留存','statement':revised,'quote':revised,'rule_key':origin_pub['rule_key']}],'state_requests':[]},{}
        with patch.object(self.model,'complete_json',side_effect=assess):self.app.state.writing.process_next()
        with self.store.database.connect() as conn:
            review=conn.execute('SELECT rule_key,base_version_id FROM schedule_reviews WHERE source_id=?',(source,)).fetchone()
            self.assertEqual(tuple(review),(origin_pub['rule_key'],origin_pub['version_id']))
        from evaluation.operating_memory.pilot import _recall_source
        _recall_source(self.store,self.owner['id'],sid)
        with self.store.database.connect() as conn:
            visible=self.mem.catalog.search_entities(conn,self.member,self.project_id,'project','蓝桥留存')
            self.assertIn(eid,[e['id'] for e in visible]) # new independent source remains valid
        _recall_source(self.store,self.owner['id'],source)
        with self.store.database.connect() as conn:
            visible=self.mem.catalog.search_entities(conn,self.member,self.project_id,'project','蓝桥留存')
            self.assertNotIn(eid,[e['id'] for e in visible])
        from pathlib import Path
        out=os.environ.get('K1_SCALE_METRICS_PATH')
        if out:Path(out).write_text(json.dumps({'entities':250,'published_rules':60,'catalog_seconds':durations,'acl_leaks':0,'reused_entity':True,'rule_key_chained':True,'recall_invisible':True}))


class ChatK12BoundaryTests(ChatTopicFixture):
    _publish_rule=ChatTopicRuleCatalogK12Tests._publish_rule

    def test_catalog_recall_mid_call_is_context_conflict_and_private_rules_not_supplied(self):
        from evaluation.operating_memory.pilot import _recall_source
        source,pub=self._publish_rule('展馆影像保存期为7天。','展馆影像保存期')
        private=self.store.queue_import(self.owner,self.project_a,'内部影像.md','PRIVATE_CATALOG_SECRET 为21天。',[],'owners',uuid4().hex)['id']
        self.drain_review_index()
        rev=self.app.state.reviews.create(self.owner,self.team,private,{'subject':'PRIVATE_CATALOG_SECRET','statement':'PRIVATE_CATALOG_SECRET 为21天。','quote':'PRIVATE_CATALOG_SECRET 为21天。'})
        self.drain_review_index()
        with self.store.database.connect(write=True) as conn:conn.execute("UPDATE memberships SET role='owner' WHERE user_id=? AND project_id=?",(self.users[1]['id'],self.project_a))
        self.store.cache.invalidate()
        for user in (self.owner,self.users[1]):
            self.app.state.reviews.vote(user,rev['id'],vote='agree',content_hash=rev['content_digest'],request_id=uuid4().hex)
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE memberships SET role='member' WHERE user_id=? AND project_id=?",(self.users[1]['id'],self.project_a))
            conn.execute("UPDATE write_intakes SET status='completed' WHERE status='queued'")
        self.store.cache.invalidate()
        sid=self.post_chat(self.room_a,self.users[1],'展馆影像保存期拟改为14天。',advance_sec=120)
        self.now_ref[0]+=95
        def model(task,prompt,payload):
            self.assertNotIn('PRIVATE_CATALOG_SECRET',json.dumps(payload,ensure_ascii=False))
            self.assertIn(pub['rule_key'],[r['rule_key'] for r in payload['rule_catalog']])
            _recall_source(self.store,self.owner['id'],source)
            return {'topics':[]},{}
        self.model.handler=model
        self.assertTrue(self.app.state.writing.process_next())
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT error FROM write_intakes WHERE source_id=?',(sid,)).fetchone()[0],'write_context_changed')
            self.assertEqual(conn.execute('SELECT count(*) FROM schedule_reviews WHERE source_id=?',(sid,)).fetchone()[0],0)

    def test_250_entities_60_rules_chat_revision_echo_and_context_cap(self):
        from time import perf_counter
        target='星幕节目缓存周期';origin,pub=self._publish_rule(target+'为7天。',target)
        for i in range(59):self._publish_rule(f'剧场段位{i:03d}开场前{i%8+1}分钟检票。',f'剧场段位{i:03d}检票')
        lines=[f'演示装置{i:03d}状态为待检。' for i in range(250)]
        sid=self.store.queue_import(self.owner,self.project_a,'装置目录.md','\n'.join(lines),[],'project',uuid4().hex)['id']
        self.drain_review_index()
        self.app.state.operating_memory.record_assertions(self.owner,self.project_a,sid,[{'subject':f'演示装置{i:03d}',
            'relation':'state','value':'待检','quote':line} for i,line in enumerate(lines)])
        with self.store.database.connect(write=True) as conn:conn.execute("UPDATE write_intakes SET status='completed' WHERE status='queued'")
        timings=[];texts=[]
        def response(statement,msg_id):
            return {'topics':[{'topic_id':'cache-topic','subject':target,'status':'converged','latest_proposal':statement,
                'open_blockers':None,'evidence_msg_ids':[msg_id],
                'emit_claim':{'statement':statement,'quote_msg_id':msg_id,'quote':statement,'subject':target,'rule_key':pub['rule_key'],'supporting_quotes':[]},'state_request':None}]},{}
        for number,days in enumerate((14,14,21)):
            statement=target+f'调整为{days}天。'
            msg=self.post_chat(self.room_a,self.users[1],statement,advance_sec=120)
            self.now_ref[0]+=95;texts.append((msg,statement))
            def model(task,prompt,payload):
                self.assertIn(pub['rule_key'],[r['rule_key'] for r in payload['rule_catalog']])
                return response(statement,msg)
            self.model.handler=model
            start=perf_counter();self.app.state.writing.process_next();timings.append(perf_counter()-start)
            self.drain_review_index()
            with self.store.database.connect() as conn:
                reviews=conn.execute('SELECT id,rule_key,base_version_id FROM schedule_reviews WHERE status="pending" AND project_id=?',(self.project_a,)).fetchall()
                self.assertEqual(len(reviews),1 if number<2 else 2)
                self.assertTrue(all(r['rule_key']==pub['rule_key'] and r['base_version_id']==pub['version_id'] for r in reviews))
                boards=[json.loads(r[0]) for r in conn.execute('SELECT topics_json FROM chat_topic_boards')]
                self.assertTrue(any(card.get('context_sources') for b in boards for card in b))
        self.assertLess(max(timings),10.)
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT count(*) FROM memory_entities').fetchone()[0],250)
            self.assertEqual(conn.execute('SELECT count(*) FROM knowledge_publications').fetchone()[0],60)
        out=os.environ.get('K1_CHAT_SCALE_METRICS_PATH')
        if out:Path(out).write_text(json.dumps({'entities':250,'published_rules':60,'window_seconds':timings,'early_rule_recalled':True,'late_echo_suppressed':True,'revision_chained':True}))
        with self.store.database.connect(write=True) as conn:
            row=conn.execute('SELECT scope_key,topics_json FROM chat_topic_boards').fetchone()
            board=json.loads(row['topics_json'])
            excluded={x[0] for x in texts}
            candidates=[r for r in conn.execute("SELECT id,digest FROM sources WHERE project_id=? AND visibility='project' AND status='ready'",(self.project_a,)) if r['id'] not in excluded][:64]
            self.assertEqual(len(candidates),64)
            board[0]['context_sources']={r['id']:r['digest'] for r in candidates}
            conn.execute('UPDATE chat_topic_boards SET topics_json=? WHERE scope_key=?',(json.dumps(board),row['scope_key']))
        extra=self.post_chat(self.room_a,self.users[1],'继续核对既有安排。',advance_sec=120)
        self.now_ref[0]+=95;self.model.handler=lambda *args:({'topics':[]},{})
        self.app.state.writing.process_next()
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT error FROM write_intakes WHERE source_id=?',(extra,)).fetchone()[0],'write_context_scope_too_large')


if __name__ == "__main__":
    unittest.main()
