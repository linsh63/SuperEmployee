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
            self.assertIsNotNone(created)
            self.assertEqual(created["visibility"], "project")
            self.assertNotEqual(created["id"], owner_ent_id)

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


if __name__ == "__main__":
    unittest.main()
