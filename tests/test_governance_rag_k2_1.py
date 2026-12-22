"""Phase K2-1: Governance-Aware Main RAG assembly, 1-2 hop graph expansion, and object_entity_id alignment."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from harness.backend import create_app


class DisjointTopicEmbedder:
    """Deterministic fixture embedder keeping unrelated texts orthogonal for strict graph-expansion checks."""

    name = "k2-1-disjoint-embedder"

    def embed(self, texts):
        out = []
        for text in texts:
            t = text or ""
            v0 = 1.0 if ("张江高科" in t or "原流程登记" in t) else 0.0
            v1 = 1.0 if ("漕河泾" in t or "搬迁" in t) else 0.0
            v2 = 1.0 if ("项目甲交付规范" in t) else 0.0
            v3 = 1.0 if ("网关签章凭证" in t) else 0.0
            v4 = 1.0 if ("密钥轮换周期" in t) else 0.0
            v5 = 1.0 if ("供应商发货模板" in t) else 0.0
            v6 = 1.0 if ("常规补贴" in t or "大促临时补贴" in t) else 0.0
            v7 = 1.0 if (v0 == v1 == v2 == v3 == v4 == v5 == v6 == 0.0) else 0.0
            out.append([v0, v1, v2, v3, v4, v5, v6, v7])
        return out


class ScriptedK2Model:
    name = "k2-1-scripted-model"

    def __init__(self):
        self.extract_handler = None
        self.respond_payloads: list[dict] = []

    def complete(self, task, payload, **kwargs):
        out, _ = self.complete_json(task, "", payload, **kwargs)
        return out

    def complete_json(self, task, prompt, payload, **kwargs):
        if task == "extract_operating_memory" and self.extract_handler is not None:
            return self.extract_handler(payload)
        if task == "route":
            pids = payload.get("selected_project_ids") or [p["id"] for p in payload.get("project_catalog", [])]
            return {"action": "search", "project_ids": pids, "query": payload.get("question", "")}, {"total_tokens": 10}
        if task == "respond":
            self.respond_payloads.append(payload)
            ev = payload.get("evidence") or []
            cids = [ev[0]["id"]] if ev else []
            return {
                "status": "answered" if cids else "insufficient_evidence",
                "answer": "已按最新权威记录与上游变更核对答复。" if cids else "暂无依据",
                "citation_ids": cids,
            }, {"total_tokens": 20}
        return {}, {"total_tokens": 5}


class GovernanceRagK21Tests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.now = time() - 7200.0
        self.model = ScriptedK2Model()
        self.embedder = DisjointTopicEmbedder()
        self.app = create_app(self.root, qa_model=self.model, embedder=self.embedder)
        self.client = self.enterContext(TestClient(self.app))
        self.store = self.app.state.store
        self.mem = self.app.state.operating_memory
        self.mem.clock = self._clock
        self.extractor = self.app.state.operating_memory_extractor
        self.extractor.clock = self._clock
        self.retriever = self.app.state.qa.retriever

        self.owner = self.store.create_user("owner@k21.test", "fixture-password")
        self.member = self.store.create_user("member@k21.test", "fixture-password")
        self.tokens = {
            u["id"]: self.store.login(u["email"], "fixture-password")
            for u in (self.owner, self.member)
        }

        team = self.call("POST", "/teams", self.owner, {"name": "K2治理检索团队"}, 201)
        self.team_id = team["id"]
        self.call("POST", "/teams/join", self.member, {"invite_code": team["inviteCode"]})

        self.project_a = self._make_project("行政运营项目", "grp_k2_a", "行政运营群")
        self.project_b = self._make_project("机密财务项目", "grp_k2_b", "机密财务群")
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'owner')", (self.owner["id"], self.project_a))
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'member')", (self.member["id"], self.project_a))
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'owner')", (self.owner["id"], self.project_b))
        self.store.cache.invalidate()

    def _clock(self) -> float:
        self.now += 10.0
        return self.now

    def _make_project(self, name: str, gid: str, gname: str) -> str:
        return self.call(
            "POST",
            f"/teams/{self.team_id}/projects",
            self.owner,
            {
                "name": name,
                "bound_group_ids": [gid],
                "new_external_groups": [
                    {
                        "id": gid,
                        "platform": "internal",
                        "platformLabel": "内部",
                        "groupName": gname,
                        "isMultiProject": False,
                    }
                ],
            },
            201,
        )["id"]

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

    def _add_source(self, project_id: str, filename: str, content: str, *, visibility: str = "project") -> str:
        resp = self.call(
            "POST",
            f"/projects/{project_id}/sources",
            self.owner,
            {"filename": filename, "content": content, "visibility": visibility},
            202,
        )
        sid = resp["id"]
        while self.store.process_next():
            pass
        while self.retriever.index_next():
            pass
        return sid

    def _recall_source(self, source_id: str):
        from uuid import uuid4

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

    def test_superseded_space_doc_demoted_replacement_pulled_and_historical_snapshot_preserved(self):
        # Old Space doc matches the user's exact query wording; new move doc uses completely disjoint phrasing!
        old_text = "旧版办公指引：张江高科A座3楼请按原流程登记领取门禁卡。"
        new_text = "最新搬迁正式通知：公司新办公场所启用漕河泾B座8楼。"
        s_old = self._add_source(self.project_a, "旧版办公指引.md", old_text)
        s_new = self._add_source(self.project_a, "搬迁通知.md", new_text)

        t1 = self.now - 100.0
        r1 = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_old,
            [
                {
                    "subject": "总部办公地址",
                    "subject_type": "location",
                    "relation": "current_address",
                    "value": "张江高科A座3楼",
                    "quote": old_text,
                }
            ],
            valid_at=t1,
        )
        rev1 = r1["revision"]

        t2 = self.now - 20.0
        r2 = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_new,
            [
                {
                    "subject": "总部办公地址",
                    "subject_type": "location",
                    "relation": "current_address",
                    "value": "漕河泾B座8楼",
                    "quote": new_text,
                }
            ],
            valid_at=t2,
        )
        rev2 = r2["revision"]

        query = "张江高科A座3楼原流程登记领取门禁卡"

        # 1. Baseline OFF: pure RAG ranks stale Space doc #1 and completely misses disjoint new move doc!
        with patch.dict(os.environ, {"HARNESS_GOVERNANCE_RAG": "0"}):
            ev_off, _trace_off = self.retriever.search(
                self.member, [self.project_a], query, limit=4, snapshot=(rev2, t2 + 10.0)
            )
        self.assertEqual(ev_off[0]["source_id"], s_old)
        self.assertNotIn("governance", ev_off[0])

        # 2. K2-1 ON: pulls in disjoint authoritative s_new, promotes it to Rank #1, demotes & annotates s_old!
        with patch.dict(os.environ, {"HARNESS_GOVERNANCE_RAG": "1"}):
            ev_on, trace_on = self.retriever.search(
                self.member, [self.project_a], query, limit=4, snapshot=(rev2, t2 + 10.0)
            )
        self.assertEqual(ev_on[0]["source_id"], s_new)
        self.assertEqual(trace_on["post_rerank_top_ids"][0], ev_on[0]["id"])
        self.assertIn(f"{s_new}:1", trace_on["replacement_ids"])
        self.assertIn(f"{s_old}:1", trace_on["superseded_chunk_ids"])

        old_item = next(item for item in ev_on if item["source_id"] == s_old)
        # Original chunk body MUST remain verbatim untouched!
        self.assertIn(old_text, old_item["text"])
        self.assertEqual(old_item["governance"]["status"], "superseded")
        self.assertEqual(old_item["governance"]["replacement_chunk_ids"], [f"{s_new}:1"])
        self.assertEqual(old_item["governance"]["superseded_clauses"][0]["replaced_by_value"], "漕河泾B座8楼")

        # 3. Historical time-travel snapshot (rev1, t1+5): s_old is STILL active, s_new NOT pulled in!
        with patch.dict(os.environ, {"HARNESS_GOVERNANCE_RAG": "1"}):
            ev_past, trace_past = self.retriever.search(
                self.member, [self.project_a], query, limit=4, snapshot=(rev1, t1 + 5.0)
            )
        self.assertEqual(ev_past[0]["source_id"], s_old)
        self.assertEqual(ev_past[0]["governance"]["status"], "active")
        self.assertEqual(trace_past["replacement_ids"], [])
        self.assertEqual(trace_past["superseded_chunk_ids"], [])

    def test_expired_ttl_rule_demoted_and_annotated_after_valid_until(self):
        s_temp = self._add_source(self.project_a, "大促临时补贴.md", "大促临时补贴标准为每日200元，大促结束自动失效。")
        s_perm = self._add_source(self.project_a, "常规补贴.md", "常规补贴标准为每日80元，长期执行。")

        t_start = self.now
        t_expire = t_start + 3600.0
        self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_temp,
            [
                {
                    "subject": "大促临时补贴",
                    "predicate_kind": "effective_window",
                    "relation": "allowance",
                    "value": "每日200元",
                    "valid_until": t_expire,
                    "quote": "大促临时补贴标准为每日200元，大促结束自动失效。",
                }
            ],
            valid_at=t_start,
        )
        r_perm = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_perm,
            [
                {
                    "subject": "常规补贴",
                    "predicate_kind": "state_value",
                    "relation": "allowance",
                    "value": "每日80元",
                    "quote": "常规补贴标准为每日80元，长期执行。",
                }
            ],
            valid_at=t_start,
        )
        rev = r_perm["revision"]

        with patch.dict(os.environ, {"HARNESS_GOVERNANCE_RAG": "1"}):
            ev_before, _ = self.retriever.search(
                self.member, [self.project_a], "大促临时补贴每日多少元？", limit=4, snapshot=(rev, t_start + 60.0)
            )
            ev_after, trace_after = self.retriever.search(
                self.member, [self.project_a], "大促临时补贴每日多少元？", limit=4, snapshot=(rev, t_expire + 60.0)
            )
        temp_before = next(item for item in ev_before if item["source_id"] == s_temp)
        self.assertEqual(temp_before["governance"]["status"], "active")

        temp_after = next(item for item in ev_after if item["source_id"] == s_temp)
        self.assertEqual(temp_after["governance"]["status"], "expired_ttl")
        self.assertIn(f"{s_temp}:1", trace_after["expired_chunk_ids"])
        # Permanent active chunk outranks the expired temporary rule!
        self.assertEqual(ev_after[0]["source_id"], s_perm)

    def test_stale_recheck_downstream_paired_with_upstream_trigger_and_recall_invalidates_run(self):
        s_office = self._add_source(self.project_a, "办公信息.md", "总部办公地址为张江高科A座3楼。")
        s_ship = self._add_source(self.project_a, "采购收货指南.md", "快递收货地址依赖总部办公地址。")
        s_vendor = self._add_source(self.project_a, "供应商发货模板.md", "供应商发货模板收件地址依赖快递收货地址。")
        s_move = self._add_source(self.project_a, "搬迁公告.md", "最新通知：总部办公地址变更为漕河泾B座8楼。")

        self.mem.record_assertions(
            self.owner, self.project_a, s_office,
            [{"subject": "总部办公地址", "relation": "current_address", "value": "张江高科A座3楼", "quote": "总部办公地址为张江高科A座3楼。"}],
        )
        self.mem.record_assertions(
            self.owner, self.project_a, s_ship,
            [{"subject": "快递收货地址", "relation": "depends_on", "object": "总部办公地址", "value": "依赖总部办公地址", "quote": "快递收货地址依赖总部办公地址。"}],
        )
        self.mem.record_assertions(
            self.owner, self.project_a, s_vendor,
            [{"subject": "供应商发货模板", "relation": "depends_on", "object": "快递收货地址", "value": "依赖快递收货地址", "quote": "供应商发货模板收件地址依赖快递收货地址。"}],
        )
        self.mem.record_assertions(
            self.owner, self.project_a, s_move,
            [{"subject": "总部办公地址", "relation": "current_address", "value": "漕河泾B座8楼", "quote": "最新通知：总部办公地址变更为漕河泾B座8楼。"}],
        )

        # Ask ONLY about 供应商发货模板 (0 lexical overlap with 搬迁公告/漕河泾!)
        with patch.dict(os.environ, {"HARNESS_GOVERNANCE_RAG": "1", "HARNESS_CHAT_MEMORY_CONTEXT": "0"}):
            resp = self.call(
                "POST",
                "/answers",
                self.member,
                {
                    "question": "供应商发货模板现在还能照旧直接用吗？",
                    "scope": {"kind": "projects", "project_ids": [self.project_a]},
                },
            )
        self.assertEqual(resp["status"], "answered")
        respond_ev = self.model.respond_payloads[-1]["evidence"]
        by_src = {item["source_id"]: item for item in respond_ev}
        self.assertIn(s_vendor, by_src)
        # Upstream move announcement MUST be pulled in automatically!
        self.assertIn(s_move, by_src)
        self.assertEqual(by_src[s_vendor]["governance"]["status"], "stale_recheck")
        self.assertEqual(by_src[s_vendor]["governance"]["upstream_chunk_ids"], [f"{s_move}:1"])

        # Recalling upstream s_move MUST immediately invalidate GET /runs/{run_id} (404)!
        run_id = resp["run_id"]
        self.call("GET", f"/runs/{run_id}", self.member)
        self._recall_source(s_move)
        self.call("GET", f"/runs/{run_id}", self.member, expected_status=404)

    def test_two_hop_graph_expansion_recalls_zero_overlap_bridge_with_strict_acl_and_lifecycle(self):
        s_hop0 = self._add_source(self.project_a, "交付规范.md", "项目甲交付规范严格依赖网关签章凭证。")
        s_hop1 = self._add_source(self.project_a, "签章凭证.md", "网关签章凭证有效期依赖密钥轮换周期。")
        s_hop2 = self._add_source(self.project_a, "轮换周期.md", "密钥轮换周期固定为每14天执行一次。")
        # Add 25 lexical distractors (> rerank_pool=24) mentioning 项目甲交付规范 so pure single-hop RAG excludes s_hop1/s_hop2!
        for i in range(25):
            self._add_source(
                self.project_a,
                f"周报_{i:02d}.md",
                f"项目甲交付规范例行周报第{i:02d}期：本周完成常规进度同步，未涉及外部凭证变更。",
            )

        # Seed owners-only linked entity & cross-project entity to verify 0% ACL leak!
        s_owner_link = self._add_source(
            self.project_a, "高管密钥说明.md", "项目甲交付规范高管底线机密口令9981。", visibility="owners"
        )
        s_other_proj = self._add_source(self.project_b, "机密财务.md", "项目甲交付规范财务底线8888万。")

        self.mem.record_assertions(
            self.owner, self.project_a, s_hop0,
            [{"subject": "项目甲交付规范", "relation": "depends_on", "object": "网关签章凭证", "value": "依赖网关签章凭证", "quote": "项目甲交付规范严格依赖网关签章凭证。"}],
        )
        self.mem.record_assertions(
            self.owner, self.project_a, s_hop1,
            [{"subject": "网关签章凭证", "relation": "depends_on", "object": "密钥轮换周期", "value": "依赖密钥轮换周期", "quote": "网关签章凭证有效期依赖密钥轮换周期。"}],
        )
        self.mem.record_assertions(
            self.owner, self.project_a, s_hop2,
            [{"subject": "密钥轮换周期", "relation": "interval", "value": "每14天执行一次", "quote": "密钥轮换周期固定为每14天执行一次。"}],
        )
        self.mem.record_assertions(
            self.owner, self.project_a, s_owner_link,
            [{"subject": "项目甲交付规范", "relation": "secret_code", "value": "机密口令9981", "quote": "项目甲交付规范高管底线机密口令9981。"}],
            visibility="owners",
        )
        self.mem.record_assertions(
            self.owner, self.project_b, s_other_proj,
            [{"subject": "项目甲交付规范", "relation": "budget", "value": "8888万", "quote": "项目甲交付规范财务底线8888万。"}],
        )

        # Baseline OFF: query "项目甲交付规范" misses Hop-2 "每14天执行一次" completely!
        with patch.dict(os.environ, {"HARNESS_GOVERNANCE_RAG": "0"}):
            ev_off, _ = self.retriever.search(self.member, [self.project_a], "项目甲交付规范", limit=6)
        self.assertNotIn(s_hop2, {item["source_id"] for item in ev_off})

        # K2-1 ON: pulls Hop-1 & Hop-2 automatically, NEVER leaks owners or project_b!
        with patch.dict(os.environ, {"HARNESS_GOVERNANCE_RAG": "1"}):
            ev_on, trace_on = self.retriever.search(self.member, [self.project_a], "项目甲交付规范", limit=6)
        found_sources = {item["source_id"] for item in ev_on}
        self.assertIn(s_hop0, found_sources)
        self.assertIn(s_hop1, found_sources)
        self.assertIn(s_hop2, found_sources)
        self.assertNotIn(s_owner_link, found_sources)
        self.assertNotIn(s_other_proj, found_sources)
        self.assertIn(f"{s_hop2}:1", trace_on["graph_expanded_ids"])
        self.assertNotIn("机密口令9981", json.dumps(ev_on, ensure_ascii=False))
        self.assertNotIn("8888万", json.dumps(ev_on, ensure_ascii=False))

        hop2_item = next(item for item in ev_on if item["source_id"] == s_hop2)
        self.assertEqual(hop2_item["governance"]["graph_path"]["hop"], 2)

        # Recalling s_hop2 immediately clears it from graph expansion in 0ms!
        self._recall_source(s_hop2)
        with patch.dict(os.environ, {"HARNESS_GOVERNANCE_RAG": "1"}):
            ev_recalled, trace_recalled = self.retriever.search(self.member, [self.project_a], "项目甲交付规范", limit=6)
        self.assertNotIn(s_hop2, {item["source_id"] for item in ev_recalled})
        self.assertNotIn(f"{s_hop2}:1", trace_recalled["graph_expanded_ids"])

        # Lifecycle weights: verified entity outranks deprecated entity on identical lexical match!
        s_dep_ent = self._add_source(self.project_a, "旧口径.md", "季度复盘验收核查要求：旧口径方案。")
        s_ver_ent = self._add_source(self.project_a, "新核验口径.md", "季度复盘验收核查要求：新核验方案。")
        e_dep = self.mem.record_assertions(
            self.owner, self.project_a, s_dep_ent,
            [{"subject": "旧口径核查", "relation": "rule", "value": "旧口径方案", "quote": "季度复盘验收核查要求：旧口径方案。"}],
        )["created_edge_ids"][0]
        e_ver = self.mem.record_assertions(
            self.owner, self.project_a, s_ver_ent,
            [{"subject": "新核验核查", "relation": "rule", "value": "新核验方案", "quote": "季度复盘验收核查要求：新核验方案。"}],
        )["created_edge_ids"][0]
        with self.store.database.connect() as conn:
            dep_eid = conn.execute("SELECT subject_entity_id FROM memory_edges WHERE id = ?", (e_dep,)).fetchone()[0]
            ver_eid = conn.execute("SELECT subject_entity_id FROM memory_edges WHERE id = ?", (e_ver,)).fetchone()[0]
        self.mem.set_entity_lifecycle(self.owner, self.project_a, dep_eid, lifecycle_status="deprecated")
        self.mem.set_entity_lifecycle(self.owner, self.project_a, ver_eid, lifecycle_status="verified")
        with patch.dict(os.environ, {"HARNESS_GOVERNANCE_RAG": "1"}):
            ev_life, _ = self.retriever.search(self.member, [self.project_a], "季度复盘验收核查要求", limit=4)
        self.assertEqual(ev_life[0]["source_id"], s_ver_ent)
        self.assertEqual(ev_life[0]["governance"]["status"], "verified")

    def test_extractor_reuse_object_entity_id_connects_drifted_dependency_and_fails_closed(self):
        s_dept = self._add_source(self.project_a, "研发编制v1.md", "研发部当前人员编制为30人。")
        s_budget = self._add_source(self.project_a, "团建预算公式.md", "部门团建预算额度按人数计算，直接依赖研发部的人员编制。")
        s_dept_v2 = self._add_source(self.project_a, "研发编制v2.md", "最新组织调整：研发部人员编制扩充为45人。")
        s_owner_ent = self._add_source(self.project_a, "高管组织.md", "高管研发委员会人数为5人。", visibility="owners")

        self.mem.record_assertions(
            self.owner, self.project_a, s_dept,
            [{"subject": "研发部", "subject_type": "organization", "relation": "headcount", "value": "30人", "quote": "研发部当前人员编制为30人。"}],
        )
        self.mem.record_assertions(
            self.owner, self.project_a, s_owner_ent,
            [{"subject": "高管研发委员会", "subject_type": "organization", "relation": "headcount", "value": "5人", "quote": "高管研发委员会人数为5人。"}],
            visibility="owners",
        )
        with self.store.database.connect() as conn:
            dept_ent_id = conn.execute(
                "SELECT id FROM memory_entities WHERE project_id = ? AND name = '研发部'", (self.project_a,)
            ).fetchone()["id"]
            owner_ent_id = conn.execute(
                "SELECT id FROM memory_entities WHERE project_id = ? AND visibility = 'owners'", (self.project_a,)
            ).fetchone()["id"]

        # Extractor uses drifted object name "研发部的人员编制" + exact reuse_object_entity_id=dept_ent_id!
        self.model.extract_handler = lambda payload: (
            {
                "assertions": [
                    {
                        "subject": "部门团建预算额度",
                        "subject_type": "policy",
                        "predicate_kind": "depends_on",
                        "relation": "depends_on",
                        "object": "研发部的人员编制",
                        "reuse_object_entity_id": dept_ent_id,
                        "object_type": "organization",
                        "value": "按研发部人员编制人数计算",
                        "quote": "部门团建预算额度按人数计算，直接依赖研发部的人员编制。",
                    }
                ],
                "role_memories": [],
            },
            {"prompt_tokens": 50, "completion_tokens": 25, "total_tokens": 75},
        )
        self.extractor.enqueue_manual(self.owner, self.project_a, s_budget)
        self.assertTrue(self.extractor.process_next())

        # Now update 研发部 -> MUST trigger dependency_impact on s_budget AND mark stale_recheck!
        self.mem.record_assertions(
            self.owner, self.project_a, s_dept_v2,
            [{"subject": "研发部", "subject_type": "organization", "relation": "headcount", "value": "45人", "quote": "最新组织调整：研发部人员编制扩充为45人。"}],
        )
        conflicts = self.call("GET", f"/projects/{self.project_a}/operating-memory/conflicts", self.member)["items"]
        self.assertTrue(
            any(c["conflict_kind"] == "dependency_impact" and c["affected_source_id"] == s_budget for c in conflicts)
        )
        with self.store.database.connect() as conn:
            ghost = conn.execute(
                "SELECT id FROM memory_entities WHERE project_id = ? AND name = '研发部的人员编制'",
                (self.project_a,),
            ).fetchone()
            self.assertIsNone(ghost)
            budget_edge = conn.execute(
                """
                SELECT dependency_state FROM memory_edges AS e
                JOIN memory_entities AS ent ON ent.id = e.subject_entity_id
                WHERE ent.name = '部门团建预算额度' AND e.expired_at IS NULL
                """
            ).fetchone()
            self.assertEqual(budget_edge["dependency_state"], "stale_recheck")

        # Fail-closed: cross-partition (owners) reuse_object_entity_id MUST be dropped!
        s_bad_obj = self._add_source(self.project_a, "越界依赖.md", "某模板依赖高管研发委员会。")
        self.model.extract_handler = lambda payload: (
            {
                "assertions": [
                    {
                        "subject": "某模板",
                        "subject_type": "deliverable",
                        "predicate_kind": "depends_on",
                        "relation": "depends_on",
                        "object": "高管研发委员会",
                        "reuse_object_entity_id": owner_ent_id,
                        "object_type": "organization",
                        "value": "依赖高管研发委员会",
                        "quote": "某模板依赖高管研发委员会。",
                    }
                ],
                "role_memories": [],
            },
            {"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60},
        )
        self.extractor.enqueue_manual(self.owner, self.project_a, s_bad_obj)
        self.assertTrue(self.extractor.process_next())
        with self.store.database.connect() as conn:
            leaked = conn.execute(
                "SELECT 1 FROM memory_entities WHERE project_id = ? AND name = '某模板'", (self.project_a,)
            ).fetchone()
            self.assertIsNone(leaked)


class GovernanceK22BoundaryTests(unittest.TestCase):
    setUp=GovernanceRagK21Tests.setUp
    _clock=GovernanceRagK21Tests._clock
    _make_project=GovernanceRagK21Tests._make_project
    call=GovernanceRagK21Tests.call
    _add_source=GovernanceRagK21Tests._add_source
    _recall_source=GovernanceRagK21Tests._recall_source

    def test_all_governance_proof_sources_are_traced_and_working_set_scoped(self):
        text='剧场档案保留7天。'
        one=self._add_source(self.project_a,'档案一.md',text)
        two=self._add_source(self.project_a,'档案二.md',text)
        for sid in (one,two):
            self.mem.record_assertions(self.owner,self.project_a,sid,[{'subject':'剧场档案','relation':'retention','value':'7天','quote':text}])
        with patch.dict(os.environ,{'HARNESS_GOVERNANCE_RAG':'1'}):
            evidence,trace=self.retriever.search(self.member,[self.project_a],'剧场档案',limit=8)
            self.assertTrue({one,two}<=set(trace.get('memory_sources',[])))
            limited,t=self.retriever.search(self.member,[self.project_a],'剧场档案',limit=8,source_ids=[one])
        self.assertTrue(limited)
        self.assertNotIn(two,t.get('memory_sources',[]))
        self.assertTrue(all('governance' not in x for x in limited))

    def test_future_dedup_evidence_cannot_backfill_historical_governance(self):
        one=self._add_source(self.project_a,'旧据.md','剧场档案保留7天。')
        r=self.mem.record_assertions(self.owner,self.project_a,one,[{'subject':'剧场档案','relation':'retention','value':'7天','quote':'剧场档案保留7天。'}])
        snap=(r['revision'],self.now)
        two=self._add_source(self.project_a,'新据.md','剧场档案保留7天。')
        self.mem.record_assertions(self.owner,self.project_a,two,[{'subject':'剧场档案','relation':'retention','value':'7天','quote':'剧场档案保留7天。'}])
        with patch.dict(os.environ,{'HARNESS_GOVERNANCE_RAG':'1'}):
            ev,tr=self.retriever.search(self.member,[self.project_a],'剧场档案',snapshot=snap,limit=8)
        self.assertNotIn(two,tr.get('memory_sources',[]))
        self.assertTrue(all(x['source_id']!=two for x in ev))

    def test_explicit_object_reuse_without_object_is_rejected(self):
        from harness.operating_memory.extractor import parse_extraction_output
        with self.assertRaises(ValueError):
            parse_extraction_output({'assertions':[{'subject':'剧场档案','relation':'depends_on','object':None,
                'reuse_object_entity_id':'known','value':'7天','quote':'剧场档案保留7天。'}],'role_memories':[]})

    def test_proposed_graph_claim_is_never_annotated_as_active(self):
        from harness.qa.governance_rag import apply_governance_assembly
        candidate={'id':'source:1','source_id':'source','text':'原提议'}
        rows,_,trace=apply_governance_assembly([candidate],{'source:1':.8},
            {'source:1':[{'effective_status':'proposed','source_ids':['source']}]})
        self.assertNotIn('governance',rows[0])

    def test_vector_adapter_cannot_label_private_chunk_as_public_source(self):
        from harness.qa.retrieval import _indexed_scope
        public=self._add_source(self.project_a,'公开适配器.md','公开记录。')
        private=self._add_source(self.project_a,'内部适配器.md','内部记录。',visibility='owners')
        class Adapter:
            def candidates(self,*args):return [(private+':1',public,1.)]
        with self.store.database.connect() as conn:
            snap=(self.store.database.revision(conn),self.now)
            scope,args=_indexed_scope(self.store._project_roles(conn,self.member),[self.project_a],snap,self.member['id'],'knowledge')
            with patch.object(self.retriever,'vector_index',Adapter()):
                self.assertEqual(self.retriever._dense(conn,scope,args,[0.,0.,0.,0.,0.,0.,0.,1.],8,project_ids=[self.project_a]),[])

    def test_fts_prefix_cache_rechecks_actor_and_direct_fts_mutation(self):
        import sqlite3
        from harness.qa.retrieval import _indexed_scope
        public=self._add_source(self.project_a,'公开前缀.md','mask42 public record')
        private=self._add_source(self.project_a,'私有前缀.md','mask42 private record',visibility='owners')
        def lexical(actor):
            with self.store.database.connect() as conn:
                scope,args=_indexed_scope(self.store._project_roles(conn,actor),[self.project_a],
                    (self.store.database.revision(conn),self.now),actor['id'],'knowledge')
                terms,ids=self.retriever._query_terms('mask42')
                rows,_=self.retriever._lexical(conn,scope,args,terms,ids,16)
                return {r['id'] for r in rows}
        self.assertIn(private+':1',lexical(self.owner))
        self.assertNotIn(private+':1',lexical(self.member))
        with sqlite3.connect(self.store.database.path) as writer:
            writer.execute('UPDATE qa_fts SET tokens=? WHERE chunk_id=?',('changedtoken',public+':1'))
        self.assertEqual(lexical(self.member),set())

    def test_dense_and_catalog_match_frozen_legacy_acl_snapshot_and_recall(self):
        from evaluation.retrieval_components.k2_scale_benchmark import _baseline
        from harness.operating_memory.catalog import CanonicalCatalog
        from harness.qa.retrieval import _indexed_scope
        OldRetriever,OldCatalog,_=_baseline(Path(__file__).resolve().parents[1],'1d9e78b')
        first=self._add_source(self.project_a,'公开.md','剧场档案保留7天。')
        secret=self._add_source(self.project_a,'内部.md','剧场档案秘密保留71天。',visibility='owners')
        for sid,visibility,text,value in ((first,'project','剧场档案保留7天。','7天'),(secret,'owners','剧场档案秘密保留71天。','71天')):
            self.mem.record_assertions(self.owner,self.project_a,sid,[{'subject':'剧场档案','relation':'retention','value':value,'quote':text}],visibility=visibility)
        old=OldRetriever(self.store,self.embedder)
        with self.store.database.connect() as conn:
            snap=(self.store.database.revision(conn),self.now)
            for actor,ceiling in ((self.member,None),(self.owner,{self.project_a:'member'}),(self.owner,None)):
                roles=self.store._effective_project_roles(conn,actor,role_ceiling=ceiling)
                scope,args=_indexed_scope(roles,[self.project_a],snap,actor['id'],'knowledge')
                for narrowed in (None,[first]):
                    selected_scope,selected_args=scope,list(args)
                    if narrowed is not None:
                        selected_scope+=' AND s.id IN (SELECT value FROM json_each(?))';selected_args.append(json.dumps(narrowed))
                    self.assertEqual(self.retriever._dense(conn,selected_scope,selected_args,[0.,0.,0.,0.,0.,0.,0.,1.],20),old._dense(conn,selected_scope,selected_args,[0.,0.,0.,0.,0.,0.,0.,1.],20))
                    self.assertEqual(self.retriever._dense(conn,selected_scope,selected_args,[0.,0.,0.,0.,0.,0.,0.,1.],20,project_ids=[self.project_a]),old._dense(conn,selected_scope,selected_args,[0.,0.,0.,0.,0.,0.,0.,1.],20))
                    terms,identifiers=self.retriever._query_terms('剧场档案')
                    new_lex,new_features=self.retriever._lexical(conn,selected_scope,selected_args,terms,identifiers,20)
                    old_lex,old_features=old._lexical(conn,selected_scope,selected_args,terms,identifiers,20)
                    self.assertEqual([dict(r) for r in new_lex],[dict(r) for r in old_lex])
                    self.assertEqual(new_features,old_features)
                for vis in self.mem._allowed_visibilities(roles[self.project_a]):
                    self.assertEqual(CanonicalCatalog(self.store).search_entities(conn,actor,self.project_a,vis,'剧场档案',snapshot_at=self.now,role_ceiling=ceiling),
                                     OldCatalog(self.store).search_entities(conn,actor,self.project_a,vis,'剧场档案',snapshot_at=self.now,role_ceiling=ceiling))
        self._recall_source(first)
        with self.store.database.connect() as conn:
            scope,args=_indexed_scope(self.store._project_roles(conn,self.member),[self.project_a],snap,self.member['id'],'knowledge')
            self.assertEqual(self.retriever._dense(conn,scope,args,[0.,0.,0.,0.,0.,0.,0.,1.],20),old._dense(conn,scope,args,[0.,0.,0.,0.,0.,0.,0.,1.],20))
            self.assertEqual(CanonicalCatalog(self.store).search_entities(conn,self.member,self.project_a,'project','剧场档案'),
                             OldCatalog(self.store).search_entities(conn,self.member,self.project_a,'project','剧场档案'))

    def test_saved_run_rechecks_original_active_edge_proof_sources(self):
        text='剧场档案保留7天。'
        first=self._add_source(self.project_a,'证明一.md',text)
        second=self._add_source(self.project_a,'证明二.md',text)
        for sid in (first,second):self.mem.record_assertions(self.owner,self.project_a,sid,[{'subject':'剧场档案','relation':'retention','value':'7天','quote':text}])
        with patch.dict(os.environ,{'HARNESS_GOVERNANCE_RAG':'1','HARNESS_CHAT_MEMORY_CONTEXT':'0'}):
            result=self.call('POST','/answers',self.member,{'question':'剧场档案保留多久？','scope':{'kind':'projects','project_ids':[self.project_a]}})
        self.call('GET','/runs/'+result['run_id'],self.member)
        self._recall_source(second)
        self.call('GET','/runs/'+result['run_id'],self.member,expected_status=404)

    def test_saved_governance_run_rejects_in_place_proof_digest_change(self):
        text='剧场档案保留7天。'
        first=self._add_source(self.project_a,'旧据.md',text)
        second=self._add_source(self.project_a,'旁据.md',text)
        for sid in (first,second):self.mem.record_assertions(self.owner,self.project_a,sid,[{'subject':'剧场档案','relation':'retention','value':'7天','quote':text}])
        with patch.dict(os.environ,{'HARNESS_GOVERNANCE_RAG':'1','HARNESS_CHAT_MEMORY_CONTEXT':'0'}):
            result=self.call('POST','/answers',self.member,{'question':'剧场档案保存期？','scope':{'kind':'projects','project_ids':[self.project_a]}})
        with self.store.database.connect(write=True) as conn:
            conn.execute('UPDATE sources SET digest=? WHERE id=?',(self.store.blobs.put(b'changed proof'),second))
        self.call('GET','/runs/'+result['run_id'],self.member,expected_status=404)

    def test_governance_proof_recall_during_respond_prevents_run_commit(self):
        text='剧场档案保留7天。'
        first=self._add_source(self.project_a,'证明主.md',text)
        second=self._add_source(self.project_a,'证明辅.md',text)
        for sid in (first,second):self.mem.record_assertions(self.owner,self.project_a,sid,[{'subject':'剧场档案','relation':'retention','value':'7天','quote':text}])
        original=self.model.complete_json
        def complete(task,prompt,payload,**kwargs):
            if task=='respond':self._recall_source(second)
            return original(task,prompt,payload,**kwargs)
        with patch.dict(os.environ,{'HARNESS_GOVERNANCE_RAG':'1','HARNESS_CHAT_MEMORY_CONTEXT':'0'}), \
                patch.object(self.model,'complete_json',side_effect=complete):
            self.call('POST','/answers',self.member,{'question':'剧场档案保存期？','scope':{'kind':'projects','project_ids':[self.project_a]}},expected_status=404)
        with self.store.database.connect() as conn:self.assertEqual(conn.execute('SELECT count(*) FROM qa_runs').fetchone()[0],0)

    def test_partial_chunk_three_versions_and_dependency_cycle_terminate(self):
        old='档案保留7天。设备检查3天一次。'
        a=self._add_source(self.project_a,'旧章.md',old)
        r1=self.mem.record_assertions(self.owner,self.project_a,a,[{'subject':'档案保留','relation':'retention','value':'7天','quote':'档案保留7天。'},
            {'subject':'设备检查','relation':'interval','value':'3天','quote':'设备检查3天一次。'}])
        b=self._add_source(self.project_a,'二版.md','档案保留14天。')
        self.mem.record_assertions(self.owner,self.project_a,b,[{'subject':'档案保留','relation':'retention','value':'14天','quote':'档案保留14天。'}])
        c=self._add_source(self.project_a,'三版.md','档案保留21天。')
        r3=self.mem.record_assertions(self.owner,self.project_a,c,[{'subject':'档案保留','relation':'retention','value':'21天','quote':'档案保留21天。'}])
        with patch.dict(os.environ,{'HARNESS_GOVERNANCE_RAG':'1'}):
            ev,tr=self.retriever.search(self.member,[self.project_a],'档案保留7天设备检查',limit=8,snapshot=(r3['revision'],self.now))
        self.assertEqual(ev[0]['source_id'],c)
        original=next(x for x in ev if x['source_id']==a)
        self.assertEqual(original['governance']['status'],'partial_superseded')
        self.assertIn(old,original['text'])
        loop=self._add_source(self.project_a,'环.md','装置甲依赖装置乙。装置乙依赖装置甲。')
        self.mem.record_assertions(self.owner,self.project_a,loop,[{'subject':x,'relation':'depends_on','object':y,'value':'跟随上游','quote':q}
            for x,y,q in (('装置甲','装置乙','装置甲依赖装置乙。'),('装置乙','装置甲','装置乙依赖装置甲。'))])
        with patch.dict(os.environ,{'HARNESS_GOVERNANCE_RAG':'1'}):
            result,trace=self.retriever.search(self.member,[self.project_a],'装置甲',limit=8)
        self.assertLessEqual(len(result),8)
        self.assertLessEqual(len(trace['graph_expanded_ids']),12)


if __name__ == "__main__":
    unittest.main()
