"""Phase K1-1: Canonical Catalog, controlled predicates, condition isolation, TTL, cascade stale, and mutual indexing."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import time
import unittest
from uuid import uuid4

from fastapi.testclient import TestClient

from harness.backend import create_app
from harness.backend.store import BackendStore, StoreError
from harness.operating_memory.catalog import CanonicalCatalog
from harness.operating_memory.provider import OperatingMemoryProvider
from harness.operating_memory.service import OperatingMemoryService


class SemanticFixtureEmbedder:
    """Deterministic local fixture embedder with orthogonal topic dimensions."""

    name = "k1-semantic-fixture"

    def embed(self, texts):
        vectors = []
        for text in texts:
            lower = (text or "").lower()
            v0 = 1.0 if ("冷链" in text or "温控" in text or "refrigerated" in lower) else 0.0
            v1 = 1.0 if ("税务" in text or "发票" in text or "tax" in lower) else 0.0
            v2 = 1.0 if ("差旅" in text or "住宿" in text or "travel" in lower) else 0.0
            v3 = 0.05  # small baseline so every vector is non-zero
            vectors.append([v0, v1, v2, v3])
        return vectors


class SemanticGovernanceK1Tests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.now = time() - 7200.0
        self.embedder = SemanticFixtureEmbedder()
        self.app = create_app(self.root, embedder=self.embedder)
        self.client = self.enterContext(TestClient(self.app))
        self.store = self.app.state.store
        self.mem = self.app.state.operating_memory
        self.mem.clock = self._clock
        self.catalog = CanonicalCatalog(self.store, self.mem, clock=self._clock)
        self.reviews = self.app.state.reviews
        self.reviews.clock = self._clock

        self.owner = self.store.create_user("owner@k1.test", "fixture-password")
        self.member = self.store.create_user("member@k1.test", "fixture-password")
        self.member2 = self.store.create_user("member2@k1.test", "fixture-password")
        self.tokens = {
            u["id"]: self.store.login(u["email"], "fixture-password")
            for u in (self.owner, self.member, self.member2)
        }

        team = self.call("POST", "/teams", self.owner, {"name": "K1语义治理团队"}, 201)
        self.team_id = team["id"]
        for u in (self.member, self.member2):
            self.call("POST", "/teams/join", u, {"invite_code": team["inviteCode"]})

        proj_a = self.call(
            "POST",
            f"/teams/{self.team_id}/projects",
            self.owner,
            {
                "name": "供应链运营",
                "bound_group_ids": ["grp_k1_a"],
                "new_external_groups": [
                    {
                        "id": "grp_k1_a",
                        "platform": "internal",
                        "platformLabel": "内部",
                        "groupName": "供应链运营群",
                        "isMultiProject": False,
                    }
                ],
            },
            201,
        )
        proj_b = self.call(
            "POST",
            f"/teams/{self.team_id}/projects",
            self.owner,
            {
                "name": "财务内控",
                "bound_group_ids": ["grp_k1_b"],
                "new_external_groups": [
                    {
                        "id": "grp_k1_b",
                        "platform": "internal",
                        "platformLabel": "内部",
                        "groupName": "财务内控群",
                        "isMultiProject": False,
                    }
                ],
            },
            201,
        )
        self.project_a = proj_a["id"]
        self.project_b = proj_b["id"]

        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'owner')", (self.owner["id"], self.project_a))
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'member')", (self.member["id"], self.project_a))
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'member')", (self.member2["id"], self.project_a))
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'owner')", (self.owner["id"], self.project_b))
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

    def _add_source(
        self,
        project_id: str,
        filename: str,
        content: str,
        *,
        actor=None,
        visibility: str = "project",
        run_index: bool = True,
    ) -> str:
        actor = actor or self.owner
        resp = self.call(
            "POST",
            f"/projects/{project_id}/sources",
            actor,
            {"filename": filename, "content": content, "visibility": visibility},
            202,
        )
        source_id = resp["id"]
        while self.store.process_next():
            pass
        if run_index:
            while self.app.state.qa.retriever.index_next():
                pass
        return source_id

    def _recall_source(self, source_id: str):
        """Simulate a genuine Feishu recall tombstone feeding the feishu_recalled_sources view."""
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
                (ev_id, room_id, source_id),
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

    def test_legacy_db_auto_migration_and_backfill(self):
        """Simulate a genuine pre-K1 SQLite DB without K1-1 columns/tables and verify clean idempotent upgrade."""
        with TemporaryDirectory() as tmp:
            legacy_root = Path(tmp)
            # Initialize a baseline DB, then replace memory_* tables with exact pre-K1 definitions.
            store1 = BackendStore(legacy_root)
            owner = store1.create_user("legacy@k1.test", "fixture-password")
            with store1.database.connect(write=True) as conn:
                conn.execute("INSERT INTO projects(id, name) VALUES ('p_legacy', '旧项目')")
                conn.execute("INSERT INTO memberships VALUES (?, 'p_legacy', 'owner')", (owner["id"],))
                digest = store1.blobs.put("总部地址在A座；快递地址依赖总部地址。".encode("utf-8"))
                conn.execute(
                    "INSERT INTO sources VALUES ('s_leg', 'p_legacy', 'leg.md', ?, 'fp_leg', 'project', ?, 'ready')",
                    (digest, owner["id"]),
                )
            db_path = legacy_root / "harness.sqlite3"
            with sqlite3.connect(db_path) as raw:
                raw.execute("PRAGMA foreign_keys = OFF")
                raw.executescript(
                    """
                    DROP TABLE IF EXISTS memory_entity_aliases;
                    DROP TABLE IF EXISTS memory_entity_vectors;
                    DROP TABLE IF EXISTS memory_entity_fts;
                    DROP TABLE IF EXISTS memory_conflicts;
                    DROP TABLE IF EXISTS memory_edge_sources;
                    DROP TABLE IF EXISTS memory_edges;
                    DROP TABLE IF EXISTS memory_entities;
                    CREATE TABLE memory_entities (
                        id TEXT PRIMARY KEY,
                        team_id TEXT NOT NULL DEFAULT '',
                        project_id TEXT NOT NULL REFERENCES projects(id),
                        visibility TEXT NOT NULL CHECK (visibility IN ('project', 'owners')),
                        scope_kind TEXT NOT NULL CHECK (scope_kind IN ('team_shared', 'project')),
                        canonical_key TEXT NOT NULL,
                        name TEXT NOT NULL,
                        entity_type TEXT NOT NULL,
                        aliases_json TEXT NOT NULL DEFAULT '[]',
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL,
                        UNIQUE (team_id, project_id, visibility, canonical_key)
                    );
                    CREATE TABLE memory_edges (
                        id TEXT PRIMARY KEY,
                        team_id TEXT NOT NULL DEFAULT '',
                        project_id TEXT NOT NULL REFERENCES projects(id),
                        visibility TEXT NOT NULL CHECK (visibility IN ('project', 'owners')),
                        scope_kind TEXT NOT NULL CHECK (scope_kind IN ('team_shared', 'project')),
                        subject_entity_id TEXT NOT NULL REFERENCES memory_entities(id),
                        object_entity_id TEXT REFERENCES memory_entities(id),
                        relation TEXT NOT NULL,
                        fact_text TEXT NOT NULL,
                        value_text TEXT NOT NULL,
                        condition_text TEXT NOT NULL DEFAULT '',
                        authority_status TEXT NOT NULL,
                        supersedes_edge_id TEXT REFERENCES memory_edges(id),
                        rule_key TEXT,
                        review_id TEXT,
                        version_id TEXT,
                        created_at REAL NOT NULL,
                        valid_at REAL NOT NULL,
                        invalid_at REAL,
                        expired_at REAL,
                        created_revision INTEGER NOT NULL DEFAULT 0,
                        expired_revision INTEGER,
                        confidence REAL NOT NULL DEFAULT 0.8,
                        content_digest TEXT NOT NULL
                    );
                    CREATE TABLE memory_edge_sources (
                        edge_id TEXT NOT NULL REFERENCES memory_edges(id),
                        source_id TEXT NOT NULL REFERENCES sources(id),
                        source_digest TEXT NOT NULL,
                        quote TEXT NOT NULL,
                        recorded_at REAL NOT NULL,
                        PRIMARY KEY (edge_id, source_id)
                    );
                    """
                )
                raw.execute(
                    """
                    INSERT INTO memory_entities VALUES
                    ('ent_old', '', 'p_legacy', 'project', 'project', '总部地址', '总部地址', 'location', '["公司地址"]', 100.0, 100.0),
                    ('ent_ship', '', 'p_legacy', 'project', 'project', '快递地址', '快递地址', 'location', '[]', 100.0, 100.0)
                    """
                )
                raw.execute(
                    """
                    INSERT INTO memory_edges VALUES
                    ('edge_dep', '', 'p_legacy', 'project', 'project', 'ent_ship', 'ent_old', 'depends_on',
                     '快递地址依赖总部地址', '默认使用总部地址', '国内件适用', 'approved', NULL, NULL, NULL, NULL,
                     100.0, 100.0, NULL, NULL, 1, NULL, 0.9, 'dig1')
                    """
                )
                raw.execute(
                    "INSERT INTO memory_edge_sources VALUES ('edge_dep', 's_leg', ?, '快递地址依赖总部地址。', 100.0)",
                    (digest,),
                )
                raw.commit()

            # Re-open via BackendStore -> triggers K1-1 additive migrations + backfill.
            upgraded = BackendStore(legacy_root)
            # Opening a second time must remain 100% idempotent.
            upgraded_again = BackendStore(legacy_root)
            with upgraded_again.database.connect() as conn:
                ent_cols = {r[1] for r in conn.execute("PRAGMA table_info(memory_entities)")}
                edge_cols = {r[1] for r in conn.execute("PRAGMA table_info(memory_edges)")}
                src_cols = {r[1] for r in conn.execute("PRAGMA table_info(memory_edge_sources)")}
                self.assertTrue({"description", "canonical_rule_key", "lifecycle_status"} <= ent_cols)
                self.assertTrue({"predicate_kind", "condition_key", "valid_until", "dependency_state", "stale_reason", "stale_by_edge_id"} <= edge_cols)
                self.assertTrue({"chunk_ids_json", "char_start", "char_end"} <= src_cols)

                alias_rows = conn.execute(
                    "SELECT alias_key FROM memory_entity_aliases WHERE entity_id = 'ent_old'"
                ).fetchall()
                self.assertEqual({r["alias_key"] for r in alias_rows}, {"总部地址", "公司地址"})

                fts_row = conn.execute(
                    "SELECT entity_id FROM memory_entity_fts WHERE entity_id = 'ent_old'"
                ).fetchone()
                self.assertIsNotNone(fts_row)

                edge = conn.execute("SELECT predicate_kind, condition_key, dependency_state FROM memory_edges WHERE id = 'edge_dep'").fetchone()
                self.assertEqual(edge["predicate_kind"], "depends_on")
                self.assertEqual(edge["condition_key"], "国内件适用")
                self.assertEqual(edge["dependency_state"], "clean")

    def test_scale_500_entities_breaks_limit_40_and_uses_indexed_aliases(self):
        """500 entities in one project: entity #0 (earliest, far past LIMIT 40) is recalled via exact/alias/FTS/vector."""
        s0 = self._add_source(
            self.project_a,
            "cold_chain.md",
            "冷链物流温控规范（简称温控红线）：生鲜仓全程保持2至8摄氏度，保障冷链品质。",
        )
        self.mem.record_assertions(
            self.owner,
            self.project_a,
            s0,
            [
                {
                    "subject": "冷链物流温控规范",
                    "subject_type": "policy",
                    "subject_aliases": ["温控红线"],
                    "subject_description": "规定生鲜仓库冷链保鲜与温度监控上限的核心制度",
                    "relation": "temperature_range",
                    "value": "2至8摄氏度",
                    "quote": "生鲜仓全程保持2至8摄氏度，保障冷链品质。",
                }
            ],
        )

        # Bulk-insert 499 newer entities + live edges strictly after entity #0 (simulating 500-entity project).
        bulk_lines = [f"条目{i:03d}执行标准值为V{i:03d}。" for i in range(1, 500)]
        s_bulk = self._add_source(self.project_a, "bulk_rules.md", "\n".join(bulk_lines), run_index=False)
        assertions = [
            {
                "subject": f"通用业务条目{i:03d}",
                "subject_type": "policy",
                "relation": "standard_value",
                "value": f"V{i:03d}",
                "quote": f"条目{i:03d}执行标准值为V{i:03d}。",
            }
            for i in range(1, 500)
        ]
        self.mem.record_assertions(self.owner, self.project_a, s_bulk, assertions)

        with self.store.database.connect(write=True) as conn:
            total_entities = conn.execute(
                "SELECT COUNT(*) FROM memory_entities WHERE project_id = ?",
                (self.project_a,),
            ).fetchone()[0]
            self.assertEqual(total_entities, 500)
            team_id, _ = self.mem._scope_partition(conn, self.project_a)
            written = self.catalog.sync_partition_vectors(
                conn, team_id=team_id, project_id=self.project_a, visibility="project", embedder=self.embedder
            )
            self.assertEqual(written, 500)

        with self.store.database.connect() as conn:
            # 1. Exact canonical name recall
            by_name = self.catalog.search_entities(conn, self.member, self.project_a, "project", "冷链物流温控规范", limit=5)
            self.assertTrue(by_name)
            self.assertEqual(by_name[0]["name"], "冷链物流温控规范")

            # 2. O(log N) alias recall
            by_alias = self.catalog.search_entities(conn, self.member, self.project_a, "project", "温控红线", limit=5)
            self.assertTrue(by_alias)
            self.assertEqual(by_alias[0]["name"], "冷链物流温控规范")

            # 3. FTS description keyword recall (word only appears in description!)
            by_desc = self.catalog.search_entities(conn, self.member, self.project_a, "project", "监控上限核心制度", limit=5)
            self.assertIn("冷链物流温控规范", [item["name"] for item in by_desc])

            # 4. Vector semantic recall with ZERO lexical overlap ("refrigerated" matches embedder v0!)
            by_vec = self.catalog.search_entities(
                conn, self.member, self.project_a, "project", "refrigerated", embedder=self.embedder, limit=5
            )
            self.assertTrue(by_vec)
            self.assertEqual(by_vec[0]["name"], "冷链物流温控规范")

        # Updating via alias must reuse entity #0 via memory_entity_aliases without creating a 501st entity.
        s_upd = self._add_source(self.project_a, "cold_update.md", "温控红线调整为1至6摄氏度。")
        self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_upd,
            [
                {
                    "subject": "温控红线",
                    "relation": "temperature_range",
                    "value": "1至6摄氏度",
                    "quote": "温控红线调整为1至6摄氏度。",
                }
            ],
        )
        with self.store.database.connect() as conn:
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM memory_entities WHERE project_id = ?", (self.project_a,)).fetchone()[0],
                500,
            )

    def test_condition_scope_isolation_parallel_clauses_and_rule_key_slot(self):
        """Parallel scoped clauses coexist cleanly; same condition supersedes; polarity flip still conflicts."""
        s1 = self._add_source(
            self.project_a,
            "travel_policy.md",
            "差旅住宿标准：一线城市600元/晚；二线城市450元/晚。",
        )
        r1 = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s1,
            [
                {
                    "subject": "差旅住宿标准",
                    "subject_type": "policy",
                    "predicate_kind": "state_value",
                    "relation": "nightly_cap",
                    "value": "600元/晚",
                    "condition": "一线城市",
                    "rule_key": "rule-travel-hotel",
                    "quote": "一线城市600元/晚",
                },
                {
                    "subject": "差旅住宿标准",
                    "subject_type": "policy",
                    "predicate_kind": "state_value",
                    "relation": "nightly_cap",
                    "value": "450元/晚",
                    "condition": "二线城市",
                    "rule_key": "rule-travel-hotel",
                    "quote": "二线城市450元/晚",
                },
            ],
        )
        self.assertEqual(len(r1["created_edge_ids"]), 2)
        self.assertEqual(r1["superseded_edge_ids"], [])
        tier1_edge, tier2_edge = r1["created_edge_ids"]

        # Update ONLY 一线城市 with a drifted relation name ("cap_limit") but same canonical rule_key!
        s2 = self._add_source(self.project_a, "travel_update.md", "一线城市差旅住宿标准上调至700元/晚。")
        r2 = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s2,
            [
                {
                    "subject": "差旅住宿标准",
                    "subject_type": "policy",
                    "predicate_kind": "state_value",
                    "relation": "cap_limit",
                    "value": "700元/晚",
                    "condition": "一线城市",
                    "rule_key": "rule-travel-hotel",
                    "quote": "一线城市差旅住宿标准上调至700元/晚。",
                }
            ],
        )
        # Only tier1_edge is superseded; tier2_edge remains active untouched!
        self.assertEqual(r2["superseded_edge_ids"], [tier1_edge])
        idx = self.mem.search_index(self.member, self.project_a, query="差旅住宿标准")
        active_vals = {(e["condition"], e["value"]) for e in idx["states"]}
        self.assertEqual(active_vals, {("一线城市", "700元/晚"), ("二线城市", "450元/晚")})
        self.assertIn(tier2_edge, [e["id"] for e in idx["states"]])

        # Polarity reversal with same value still supersedes and raises condition_conflict.
        s3 = self._add_source(self.project_a, "exc1.md", "采购免审800元，外包不适用。")
        s4 = self._add_source(self.project_a, "exc2.md", "采购免审800元，外包同样适用。")
        r3 = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s3,
            [{"subject": "采购免审", "relation": "threshold", "value": "800元", "condition": "外包不适用", "quote": "采购免审800元，外包不适用。"}],
        )
        r4 = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s4,
            [{"subject": "采购免审", "relation": "threshold", "value": "800元", "condition": "外包同样适用", "quote": "采购免审800元，外包同样适用。"}],
        )
        self.assertEqual(r4["superseded_edge_ids"], r3["created_edge_ids"])
        conflicts = self.mem.list_conflicts(self.member, self.project_a)
        self.assertTrue(any(c["conflict_kind"] == "condition_conflict" for c in conflicts))

    def test_multi_dependency_coexistence_and_cascade_stale_recheck_roundtrip(self):
        """Multiple depends_on targets coexist; upstream change marks 1-2 hop stale_recheck; resolve/retract restores clean."""
        s_addr = self._add_source(self.project_a, "addr.md", "总部地址为A座。")
        s_tax = self._add_source(self.project_a, "tax.md", "增值税率为6%。")
        s_ship = self._add_source(self.project_a, "ship.md", "快递地址依赖总部地址，同时结算单依赖税率政策。")
        s_tpl = self._add_source(self.project_a, "tpl.md", "供应商发货模板引用快递地址。")
        s_move = self._add_source(self.project_a, "move.md", "总部地址搬迁至B座。")

        self.mem.record_assertions(
            self.owner, self.project_a, s_addr,
            [{"subject": "总部地址", "relation": "current_address", "value": "A座", "quote": "总部地址为A座。"}],
        )
        self.mem.record_assertions(
            self.owner, self.project_a, s_tax,
            [{"subject": "税率政策", "relation": "rate", "value": "6%", "quote": "增值税率为6%。"}],
        )
        # Same subject ("快递地址") depends on TWO distinct objects -> must NOT supersede each other!
        dep_res = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_ship,
            [
                {
                    "subject": "快递地址",
                    "predicate_kind": "depends_on",
                    "relation": "depends_on",
                    "object": "总部地址",
                    "value": "默认使用总部地址",
                    "quote": "快递地址依赖总部地址",
                },
                {
                    "subject": "快递地址",
                    "predicate_kind": "depends_on",
                    "relation": "depends_on",
                    "object": "税率政策",
                    "value": "开票信息联动税率政策",
                    "quote": "同时结算单依赖税率政策。",
                },
            ],
        )
        self.assertEqual(len(dep_res["created_edge_ids"]), 2)
        self.assertEqual(dep_res["superseded_edge_ids"], [])
        hop1_addr_edge, hop1_tax_edge = dep_res["created_edge_ids"]

        tpl_res = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_tpl,
            [
                {
                    "subject": "供应商发货模板",
                    "predicate_kind": "depends_on",
                    "relation": "depends_on",
                    "object": "快递地址",
                    "value": "引用快递地址",
                    "quote": "供应商发货模板引用快递地址。",
                }
            ],
        )
        hop2_edge = tpl_res["created_edge_ids"][0]

        # Move HQ -> both hop1_addr_edge and hop2_edge become stale_recheck, while hop1_tax_edge stays clean!
        move_res = self.mem.record_assertions(
            self.owner, self.project_a, s_move,
            [{"subject": "总部地址", "relation": "current_address", "value": "B座", "quote": "总部地址搬迁至B座。"}],
        )
        trigger_edge_id = move_res["created_edge_ids"][0]

        d_hop1 = self.mem.edge_detail(self.member, self.project_a, hop1_addr_edge)
        d_tax = self.mem.edge_detail(self.member, self.project_a, hop1_tax_edge)
        d_hop2 = self.mem.edge_detail(self.member, self.project_a, hop2_edge)
        self.assertEqual(d_hop1["dependency_state"], "stale_recheck")
        self.assertIn("总部地址", d_hop1["stale_reason"])
        self.assertEqual(d_tax["dependency_state"], "clean")
        self.assertEqual(d_hop2["dependency_state"], "stale_recheck")

        # Recovery path 1: resolving hop-1 conflict resets hop-1 to clean while hop-2 stays stale_recheck.
        conflicts = self.mem.list_conflicts(self.member, self.project_a)
        hop1_cid = next(c["id"] for c in conflicts if c["affected_edge_id"] == hop1_addr_edge)
        self.mem.resolve_conflict(self.member, self.project_a, hop1_cid, status="resolved", note="已核对")
        self.assertEqual(self.mem.edge_detail(self.member, self.project_a, hop1_addr_edge)["dependency_state"], "clean")
        self.assertEqual(self.mem.edge_detail(self.member, self.project_a, hop2_edge)["dependency_state"], "stale_recheck")

        # Recovery path 2: retracting trigger edge automatically resets remaining hop-2 to clean.
        self.mem.retract_edge(self.owner, self.project_a, trigger_edge_id)
        self.assertEqual(self.mem.edge_detail(self.member, self.project_a, hop2_edge)["dependency_state"], "clean")

    def test_valid_until_expiration_and_historical_as_of(self):
        """Temporary rule auto-retires after valid_until in active views while remaining queryable at earlier as_of."""
        s_temp = self._add_source(self.project_a, "promo_temp.md", "大促临时特批：满减券审核门槛临时放宽至2000元。")
        t0 = self.now + 100.0
        # Invalid valid_until <= valid_at rejected with 422.
        with self.assertRaises(StoreError) as err:
            self.mem.record_assertions(
                self.owner,
                self.project_a,
                s_temp,
                [
                    {
                        "subject": "满减券审核门槛",
                        "relation": "threshold",
                        "value": "2000元",
                        "valid_until": t0,
                        "quote": "满减券审核门槛临时放宽至2000元。",
                    }
                ],
                valid_at=t0,
            )
        self.assertEqual(err.exception.code, "invalid_memory_validity_window")

        res = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_temp,
            [
                {
                    "subject": "满减券审核门槛",
                    "relation": "threshold",
                    "value": "2000元",
                    "valid_until": t0 + 100.0,
                    "quote": "满减券审核门槛临时放宽至2000元。",
                }
            ],
            valid_at=t0,
        )
        edge_id = res["created_edge_ids"][0]
        provider = OperatingMemoryProvider(self.store, self.mem)
        with self.store.database.connect() as conn:
            rev = self.store.database.revision(conn)

        # Within validity window [t0, t0+100): visible in active index, catalog, and provider.
        self.now = t0 + 30.0
        idx_live = self.mem.search_index(self.member, self.project_a, query="满减券审核门槛")
        self.assertEqual([e["id"] for e in idx_live["states"]], [edge_id])
        self.assertIsNotNone(idx_live["states"][0]["valid_until"])
        with self.store.database.connect() as conn:
            cat_live = self.catalog.search_entities(
                conn, self.member, self.project_a, "project", "满减券审核门槛", snapshot_at=t0 + 40.0
            )
            self.assertEqual(len(cat_live), 1)
        items_live = provider.fetch_context(self.member, [self.project_a], "满减券审核门槛", snapshot=(rev, t0 + 40.0))
        self.assertTrue(any(it.id == f"edge:{edge_id}" for it in items_live))
        self.assertIsNotNone(items_live[0].valid_to)

        # After valid_until (t0 + 200): retired from active views, yet historical as_of(t0+40) still returns it!
        self.now = t0 + 200.0
        idx_expired = self.mem.search_index(self.member, self.project_a, query="满减券审核门槛")
        self.assertEqual(idx_expired["states"], [])
        with self.store.database.connect() as conn:
            cat_expired = self.catalog.search_entities(
                conn, self.member, self.project_a, "project", "满减券审核门槛", snapshot_at=t0 + 210.0
            )
            self.assertEqual(cat_expired, [])
        items_expired = provider.fetch_context(self.member, [self.project_a], "满减券审核门槛", snapshot=(rev, t0 + 210.0))
        self.assertEqual(items_expired, [])
        items_as_of = provider.fetch_context(self.member, [self.project_a], "满减券审核门槛", snapshot=(rev, t0 + 40.0))
        self.assertTrue(any(it.id == f"edge:{edge_id}" for it in items_as_of))

        # A new rule added after expiration must NOT falsely conflict with the already-expired temporary rule.
        s_post = self._add_source(self.project_a, "promo_post.md", "大促结束恢复满减券审核门槛为500元。")
        post_res = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_post,
            [{"subject": "满减券审核门槛", "relation": "threshold", "value": "500元", "quote": "大促结束恢复满减券审核门槛为500元。"}],
            valid_at=t0 + 250.0,
        )
        self.assertEqual(post_res["superseded_edge_ids"], [])

    def test_bidirectional_chunk_mutual_indexing_both_orderings_and_replacement(self):
        """Chunk mutual indexing works whether qa_chunks is built before OR after assertion extraction."""
        filler = "这是一段背景说明材料，用于填充文档前半部分确保切片跨越多块。" * 25
        target_quote = "特殊审批SLA明确规定为4小时内完成复核。"
        doc_a = f"# 流程总览\n\n{filler}\n\n# 核心条款\n\n{target_quote}\n"

        # Ordering A: index BEFORE extract
        s_a = self._add_source(self.project_a, "sla_v1.md", doc_a, run_index=True)
        res_a = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_a,
            [{"subject": "特殊审批SLA", "relation": "deadline", "value": "4小时内完成复核", "quote": target_quote}],
        )
        edge_a = res_a["created_edge_ids"][0]
        detail_a = self.mem.edge_detail(self.member, self.project_a, edge_a)
        chunks_a = detail_a["provenance"][0]["chunk_ids"]
        self.assertTrue(chunks_a)
        self.assertTrue(all(cid.startswith(f"{s_a}:") for cid in chunks_a))

        # Ordering B: extract BEFORE index -> index_next() must rebind chunk_ids_json automatically!
        new_quote = "特殊审批SLA已升级为2小时内完成复核。"
        s_b = self._add_source(self.project_a, "sla_v2.md", f"# 修订通知\n\n{new_quote}\n", run_index=False)
        res_b = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_b,
            [{"subject": "特殊审批SLA", "relation": "deadline", "value": "2小时内完成复核", "quote": new_quote}],
        )
        edge_b = res_b["created_edge_ids"][0]
        # Before indexing, chunk_ids is empty; char_start/end is already located.
        pre_detail = self.mem.edge_detail(self.member, self.project_a, edge_b)
        self.assertEqual(pre_detail["provenance"][0]["chunk_ids"], [])
        self.assertIsNotNone(pre_detail["provenance"][0]["char_start"])

        # Now run retriever index_next() -> mutual index rebounds automatically!
        while self.app.state.qa.retriever.index_next():
            pass
        post_detail = self.mem.edge_detail(self.member, self.project_a, edge_b)
        chunks_b = post_detail["provenance"][0]["chunk_ids"]
        self.assertTrue(chunks_b)
        self.assertTrue(all(cid.startswith(f"{s_b}:") for cid in chunks_b))

        # Reverse lookup on old chunk returns effective_status='superseded' + replacement pointing to edge_b & chunks_b!
        with self.store.database.connect() as conn:
            found = self.catalog.find_edges_by_chunks(
                conn, self.member, chunks_a, project_ids=[self.project_a]
            )
        self.assertIn(chunks_a[0], found)
        hit = found[chunks_a[0]][0]
        self.assertEqual(hit["edge_id"], edge_a)
        self.assertEqual(hit["effective_status"], "superseded")
        self.assertIsNotNone(hit["replacement"])
        self.assertEqual(hit["replacement"]["id"], edge_b)
        self.assertEqual(hit["replacement"]["value"], "2小时内完成复核")
        self.assertEqual(hit["replacement"]["chunk_ids"], chunks_b)

    def test_security_partition_isolation_rules_catalog_lifecycle_and_recall(self):
        """Strict partition ACL, owners isolation, lifecycle permission, rules catalog, and recall hiding."""
        s_priv = self._add_source(
            self.project_a,
            "secret_salary.md",
            "高管薪酬系数（机密别名：薪酬秘钥）为1.8倍。",
            visibility="owners",
        )
        priv_res = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_priv,
            [
                {
                    "subject": "高管薪酬系数",
                    "subject_aliases": ["薪酬秘钥"],
                    "relation": "multiplier",
                    "value": "1.8倍",
                    "quote": "高管薪酬系数（机密别名：薪酬秘钥）为1.8倍。",
                }
            ],
            visibility="owners",
        )
        priv_edge = priv_res["created_edge_ids"][0]
        priv_chunks = self.mem.edge_detail(self.owner, self.project_a, priv_edge)["provenance"][0]["chunk_ids"]

        s_other_proj = self._add_source(self.project_b, "fin.md", "财务复核口径为T+1。")
        self.mem.record_assertions(
            self.owner,
            self.project_b,
            s_other_proj,
            [{"subject": "财务复核口径", "relation": "sla", "value": "T+1", "quote": "财务复核口径为T+1。"}],
        )

        s_pub = self._add_source(self.project_a, "public_rule.md", "常规入库质检抽检比例为10%。")
        pub_res = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_pub,
            [{"subject": "常规入库质检抽检比例", "relation": "ratio", "value": "10%", "quote": "常规入库质检抽检比例为10%。"}],
        )
        pub_edge = pub_res["created_edge_ids"][0]
        pub_chunks = self.mem.edge_detail(self.member, self.project_a, pub_edge)["provenance"][0]["chunk_ids"]

        with self.store.database.connect() as conn:
            # 1. Member cannot query owners catalog -> 404.
            with self.assertRaises(StoreError) as err:
                self.catalog.search_entities(conn, self.member, self.project_a, "owners", "薪酬秘钥")
            self.assertEqual(err.exception.status, 404)

            # 2. Project catalog never leaks owners entities or other projects' entities.
            proj_hits = self.catalog.search_entities(conn, self.member, self.project_a, "project", "薪酬秘钥")
            self.assertEqual(proj_hits, [])
            cross_hits = self.catalog.search_entities(conn, self.member, self.project_a, "project", "财务复核口径")
            self.assertEqual(cross_hits, [])

            # 3. find_edges_by_chunks never leaks owners chunks to member, while owner sees them.
            self.assertEqual(
                self.catalog.find_edges_by_chunks(conn, self.member, priv_chunks, project_ids=[self.project_a]),
                {},
            )
            owner_found = self.catalog.find_edges_by_chunks(conn, self.owner, priv_chunks, project_ids=[self.project_a])
            self.assertTrue(owner_found)

        # 4. Lifecycle status requires owner role and shows in catalog.
        with self.store.database.connect() as conn:
            pub_entity_id = conn.execute(
                "SELECT subject_entity_id FROM memory_edges WHERE id = ?", (pub_edge,)
            ).fetchone()["subject_entity_id"]
        with self.assertRaises(StoreError) as err_life:
            self.mem.set_entity_lifecycle(self.member, self.project_a, pub_entity_id, lifecycle_status="verified")
        self.assertEqual(err_life.exception.status, 404)
        updated_ent = self.mem.set_entity_lifecycle(
            self.owner, self.project_a, pub_entity_id, lifecycle_status="verified", description="已由项目负责人核验"
        )
        self.assertEqual(updated_ent["lifecycle_status"], "verified")
        with self.store.database.connect() as conn:
            hits = self.catalog.search_entities(conn, self.member, self.project_a, "project", "抽检比例")
            self.assertEqual(hits[0]["lifecycle_status"], "verified")

        # 5. Active rules catalog via ReviewService publication.
        rev = self.reviews.create(
            self.owner,
            self.team_id,
            s_pub,
            {
                "subject": "入库抽检比例标准",
                "statement": "常规入库质检抽检比例正式定为10%。",
                "quote": "常规入库质检抽检比例为10%。",
            },
        )
        while self.store.process_next():
            pass
        while self.app.state.qa.retriever.index_next():
            pass
        self.reviews.vote(self.member, rev["id"], vote="agree", content_hash=rev["content_digest"], request_id="k1-vote-1")
        self.reviews.vote(self.member2, rev["id"], vote="agree", content_hash=rev["content_digest"], request_id="k1-vote-2")
        with self.store.database.connect() as conn:
            expected_rk = conn.execute(
                "SELECT rule_key FROM schedule_reviews WHERE id = ?", (rev["id"],)
            ).fetchone()["rule_key"]
            rules = self.catalog.search_rules(conn, self.member, self.project_a, "project", "抽检比例")
            self.assertEqual(len(rules), 1)
            self.assertEqual(rules[0]["subject"], "入库抽检比例标准")
            self.assertEqual(rules[0]["rule_key"], expected_rk)

        # 6. Recall hides entity from catalog and hides edge from find_edges_by_chunks immediately!
        self._recall_source(s_pub)
        with self.store.database.connect() as conn:
            self.assertEqual(
                self.catalog.search_entities(conn, self.member, self.project_a, "project", "常规入库质检抽检比例"),
                [],
            )
            self.assertEqual(
                self.catalog.find_edges_by_chunks(conn, self.member, pub_chunks, project_ids=[self.project_a]),
                {},
            )


if __name__ == "__main__":
    unittest.main()
