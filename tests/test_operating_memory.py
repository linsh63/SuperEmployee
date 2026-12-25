"""Phase M1 operating memory: bi-temporal states, 1-2 hop conflicts, roles, and 0/N ACL contracts."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from harness.backend import create_app
from harness.backend.store import StoreError
from harness.operating_memory.extractor import OperatingMemoryExtractor


class DeterministicEmbedder:
    name = "operating-memory-fixture"

    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


class OperatingMemoryFixtureModel:
    name = "operating-memory-fixture"

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []
        self.call_kwargs: list[tuple[str, dict]] = []
        self.extract_handler = None
        self.answer_handler = None

    def complete(self, task, payload, **kwargs):
        result, _usage = self.complete_json(task, "", payload, **kwargs)
        return result

    def complete_json(self, task, prompt, payload, **kwargs):
        self.calls.append((task, payload))
        self.call_kwargs.append((task, dict(kwargs)))
        if task == "extract_operating_memory":
            if self.extract_handler is not None:
                return self.extract_handler(payload)
            return {"assertions": [], "role_memories": []}, {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70}
        if task == "classify_request":
            return {"request_type": "work", "reason": "project_rule", "reply": None}, {"total_tokens": 10}
        if task == "route":
            pids = payload.get("selected_project_ids") or [p["id"] for p in payload.get("project_catalog", [])]
            return {"action": "search", "project_ids": pids, "query": payload.get("question", "")}, {"total_tokens": 10}
        if task == "interpret":
            return {
                "intent": "current",
                "subject_texts": [],
                "question_parts": [payload.get("question", "")],
                "time_focus": "current",
            }, {"total_tokens": 10}
        if task == "assess_changes":
            return {"relevant_pending_ids": []}, {"total_tokens": 10}
        if task == "respond":
            if self.answer_handler is not None:
                return self.answer_handler(payload)
            ev = payload.get("evidence") or []
            cids = [ev[0]["id"]] if ev else []
            mem = payload.get("memory_context") or []
            suffix = f"（关联提示：{mem[0]['summary']}）" if mem else ""
            return {
                "status": "answered" if cids else "insufficient_evidence",
                "answer": (f"已核对当前规则{suffix}" if cids else "暂无依据"),
                "citation_ids": cids,
            }, {"total_tokens": 20}
        if task == "review_answer_citations":
            return {"citation_ids": payload.get("citation_ids") or []}, {"total_tokens": 10}
        return {}, {"total_tokens": 5}


class OperatingMemoryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.now = time() - 3600.0
        self.model = OperatingMemoryFixtureModel()
        self.app = create_app(self.root, qa_model=self.model, embedder=DeterministicEmbedder())
        self.client = self.enterContext(TestClient(self.app))
        self.store = self.app.state.store
        self.mem = self.app.state.operating_memory
        self.mem.clock = self._clock
        self.extractor = self.app.state.operating_memory_extractor
        self.extractor.clock = self._clock
        self.reviews = self.app.state.reviews
        self.reviews.clock = self._clock

        self.owner = self.store.create_user("owner@mem.test", "fixture-password")
        self.member = self.store.create_user("member@mem.test", "fixture-password")
        self.member2 = self.store.create_user("member2@mem.test", "fixture-password")
        self.outsider = self.store.create_user("outsider@mem.test", "fixture-password")
        self.tokens = {
            u["id"]: self.store.login(u["email"], "fixture-password")
            for u in (self.owner, self.member, self.member2, self.outsider)
        }

        team = self.call("POST", "/teams", self.owner, {"name": "记忆测试团队"}, 201)
        self.team_id = team["id"]
        self.shared_project = team["sharedProjectId"]
        for u in (self.member, self.member2):
            self.call("POST", "/teams/join", u, {"invite_code": team["inviteCode"]})

        proj_a = self.call(
            "POST",
            f"/teams/{self.team_id}/projects",
            self.owner,
            {
                "name": "行政采购项目",
                "bound_group_ids": ["grp_a"],
                "new_external_groups": [
                    {
                        "id": "grp_a",
                        "platform": "internal",
                        "platformLabel": "内部",
                        "groupName": "行政采购群",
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
                "name": "研发交付项目",
                "bound_group_ids": ["grp_b"],
                "new_external_groups": [
                    {
                        "id": "grp_b",
                        "platform": "internal",
                        "platformLabel": "内部",
                        "groupName": "研发交付群",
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
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'owner')", (self.owner["id"], self.shared_project))
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'member')", (self.member["id"], self.shared_project))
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

    def _add_source(self, project_id: str, filename: str, content: str, *, actor=None, visibility="project") -> str:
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
        while self.app.state.qa.retriever.index_next():
            pass
        return source_id

    def _recall_source(self, source_id: str):
        """Simulate a genuine Feishu recall tombstone feeding the feishu_recalled_sources view."""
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

    def test_bitemporal_override_preserves_raw_source_and_flags_conflict(self):
        doc1_text = "公司采购制度规定：采购免审额度为500元，外包采购不适用。"
        doc2_text = "最新审批结论：采购免审额度提高到800元，外包采购不适用。"
        s1 = self._add_source(self.project_a, "采购制度v1.md", doc1_text)
        s2 = self._add_source(self.project_a, "采购决议v2.md", doc2_text)

        res1 = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s1,
            [
                {
                    "subject": "采购免审额度",
                    "subject_type": "policy",
                    "relation": "threshold",
                    "value": "500元",
                    "condition": "外包采购不适用",
                    "fact": "采购免审额度为500元（外包采购不适用）",
                    "quote": "采购免审额度为500元，外包采购不适用。",
                }
            ],
        )
        self.assertEqual(len(res1["created_edge_ids"]), 1)
        e1_id = res1["created_edge_ids"][0]

        res2 = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s2,
            [
                {
                    "subject": "采购免审额度",
                    "subject_type": "policy",
                    "relation": "threshold",
                    "value": "800元",
                    "condition": "外包采购不适用",
                    "fact": "采购免审额度提高到800元（外包采购不适用）",
                    "quote": "采购免审额度提高到800元，外包采购不适用。",
                }
            ],
        )
        self.assertEqual(res2["superseded_edge_ids"], [e1_id])
        self.assertEqual(len(res2["created_conflict_ids"]), 1)
        e2_id = res2["created_edge_ids"][0]

        # Original raw source in Space/blobs MUST remain 100% untouched!
        raw_resp = self.client.get(
            f"/api/v1/sources/{s1}/raw",
            headers={"Authorization": f"Bearer {self.tokens[self.member['id']]}"},
        )
        self.assertEqual(raw_resp.status_code, 200)
        self.assertEqual(raw_resp.text, doc1_text)

        # Layer 1 active index returns only 800元 + open direct_override conflict.
        idx = self.call("GET", f"/projects/{self.project_a}/operating-memory/index?q=采购免审额度", self.member)
        self.assertEqual([item["id"] for item in idx["states"]], [e2_id])
        self.assertEqual(idx["states"][0]["value"], "800元")
        self.assertEqual(len(idx["conflicts"]), 1)
        self.assertEqual(idx["conflicts"][0]["conflict_kind"], "direct_override")
        self.assertEqual(idx["conflicts"][0]["affected_source_id"], s1)

        # Layer 1 with include_history=true preserves bi-temporal history (valid_to set on old edge).
        hist = self.call(
            "GET", f"/projects/{self.project_a}/operating-memory/index?include_history=true", self.member
        )
        by_id = {item["id"]: item for item in hist["states"]}
        self.assertEqual(by_id[e1_id]["authority_status"], "superseded")
        self.assertIsNotNone(by_id[e1_id]["valid_to"])
        self.assertEqual(by_id[e2_id]["supersedes_edge_id"], e1_id)

        # Layer 2 edge detail returns verbatim provenance & linked conflict.
        detail = self.call("GET", f"/projects/{self.project_a}/operating-memory/edges/{e2_id}", self.member)
        self.assertEqual(detail["provenance"][0]["quote"], "采购免审额度提高到800元，外包采购不适用。")
        self.assertEqual(len(detail["conflicts"]), 1)

    def test_dependency_impact_two_hops_moving_house_case(self):
        # Classic "user moved house -> shipping address & vendor template impacted" 1-2 hop propagation!
        s_office = self._add_source(self.project_a, "办公信息.md", "总部办公地址为上海市浦东新区张江高科A座3楼。")
        s_ship = self._add_source(
            self.project_a, "采购收货指南.md", "快递收货地址默认寄送至总部办公地址（张江高科A座3楼）。"
        )
        s_vendor = self._add_source(
            self.project_a, "供应商发货模板.md", "供应商发货模板中的收件地址引用快递收货地址。"
        )
        s_move = self._add_source(
            self.project_a, "搬迁公告.md", "总部办公地址正式变更为上海市徐汇区漕河泾B座8楼。"
        )

        self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_office,
            [
                {
                    "subject": "总部办公地址",
                    "subject_type": "location",
                    "relation": "current_address",
                    "value": "上海市浦东新区张江高科A座3楼",
                    "quote": "总部办公地址为上海市浦东新区张江高科A座3楼。",
                }
            ],
        )
        self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_ship,
            [
                {
                    "subject": "快递收货地址",
                    "subject_type": "location",
                    "relation": "depends_on",
                    "object": "总部办公地址",
                    "object_type": "location",
                    "value": "默认寄送至总部办公地址（张江高科A座3楼）",
                    "quote": "快递收货地址默认寄送至总部办公地址（张江高科A座3楼）。",
                }
            ],
        )
        self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_vendor,
            [
                {
                    "subject": "供应商发货模板",
                    "subject_type": "deliverable",
                    "relation": "depends_on",
                    "object": "快递收货地址",
                    "object_type": "location",
                    "value": "收件地址引用快递收货地址",
                    "quote": "供应商发货模板中的收件地址引用快递收货地址。",
                }
            ],
        )

        # Trigger move!
        move_res = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_move,
            [
                {
                    "subject": "总部办公地址",
                    "subject_type": "location",
                    "relation": "current_address",
                    "value": "上海市徐汇区漕河泾B座8楼",
                    "quote": "总部办公地址正式变更为上海市徐汇区漕河泾B座8楼。",
                }
            ],
        )
        self.assertEqual(len(move_res["created_conflict_ids"]), 3)

        conflicts = self.call("GET", f"/projects/{self.project_a}/operating-memory/conflicts", self.member)["items"]
        by_hop = {(c["conflict_kind"], c["hop_distance"]): c for c in conflicts}
        self.assertIn(("direct_override", 0), by_hop)
        self.assertEqual(by_hop[("direct_override", 0)]["affected_source_id"], s_office)
        self.assertIn(("dependency_impact", 1), by_hop)
        self.assertEqual(by_hop[("dependency_impact", 1)]["affected_source_id"], s_ship)
        self.assertIn("快递收货地址", by_hop[("dependency_impact", 1)]["summary"])
        self.assertIn(("dependency_impact", 2), by_hop)
        self.assertEqual(by_hop[("dependency_impact", 2)]["affected_source_id"], s_vendor)
        self.assertIn("供应商发货模板", by_hop[("dependency_impact", 2)]["summary"])

        # Resolve hop-1 conflict via API -> leaves open list.
        hop1_id = by_hop[("dependency_impact", 1)]["id"]
        resolved = self.call(
            "POST",
            f"/projects/{self.project_a}/operating-memory/conflicts/{hop1_id}/resolve",
            self.member,
            {"status": "resolved", "note": "已更新收货指南"},
        )
        self.assertEqual(resolved["status"], "resolved")
        remaining = self.call("GET", f"/projects/{self.project_a}/operating-memory/conflicts", self.member)["items"]
        self.assertNotIn(hop1_id, [c["id"] for c in remaining])

    def test_condition_reversal_creates_condition_conflict(self):
        # Reinforces BC-01: same numeric value (800元) with polarity flip in condition MUST supersede & conflict!
        s1 = self._add_source(self.project_a, "条款1.md", "采购免审额度800元，外包类除外。")
        s2 = self._add_source(self.project_a, "条款2.md", "采购免审额度800元，外包类也适用。")
        self.mem.record_assertions(
            self.owner,
            self.project_a,
            s1,
            [
                {
                    "subject": "采购免审额度",
                    "relation": "threshold",
                    "value": "800元",
                    "condition": "外包类除外",
                    "quote": "采购免审额度800元，外包类除外。",
                }
            ],
        )
        res2 = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s2,
            [
                {
                    "subject": "采购免审额度",
                    "relation": "threshold",
                    "value": "800元",
                    "condition": "外包类也适用",
                    "quote": "采购免审额度800元，外包类也适用。",
                }
            ],
        )
        self.assertEqual(len(res2["superseded_edge_ids"]), 1)
        conflicts = self.call("GET", f"/projects/{self.project_a}/operating-memory/conflicts", self.member)["items"]
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0]["conflict_kind"], "condition_conflict")

    def test_proposed_never_overrides_approved_and_unclassified_chat_forced_proposed(self):
        s_rule = self._add_source(self.project_a, "现行规则.md", "现行采购免审额度800元。")
        s_chat = self._add_source(self.project_a, "群聊讨论.md", "建议把采购免审额度提到900元。")
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT OR IGNORE INTO unclassified_chat_sources VALUES (?)", (s_chat,))

        r1 = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_rule,
            [{"subject": "采购免审额度", "relation": "threshold", "value": "800元", "quote": "现行采购免审额度800元。"}],
        )
        approved_id = r1["created_edge_ids"][0]

        # Even if caller asks for 'approved', unclassified chat without review_id is forced to 'proposed'!
        r2 = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_chat,
            [
                {
                    "subject": "采购免审额度",
                    "relation": "threshold",
                    "value": "900元",
                    "authority_status": "approved",
                    "quote": "建议把采购免审额度提到900元。",
                }
            ],
        )
        self.assertEqual(r2["superseded_edge_ids"], [])
        detail_approved = self.call("GET", f"/projects/{self.project_a}/operating-memory/edges/{approved_id}", self.member)
        self.assertEqual(detail_approved["authority_status"], "approved")
        self.assertIsNone(detail_approved["valid_to"])

        prop_id = r2["created_edge_ids"][0]
        detail_prop = self.call("GET", f"/projects/{self.project_a}/operating-memory/edges/{prop_id}", self.member)
        self.assertEqual(detail_prop["authority_status"], "proposed")

        conflicts = self.call("GET", f"/projects/{self.project_a}/operating-memory/conflicts", self.member)["items"]
        self.assertEqual([c["conflict_kind"] for c in conflicts], ["pending_contradiction"])

    def test_role_memory_real_user_and_human_override_precedence(self):
        s1 = self._add_source(self.project_a, "分工说明.md", "成员甲负责财务采购初审，成员乙负责供应商对账。")

        # Reject non-existent / prose user names.
        with self.assertRaises(StoreError) as ctx:
            self.mem.record_role_memories(
                self.owner,
                self.project_a,
                s1,
                [
                    {
                        "user_id": "张三(未核验人名)",
                        "facet": "role",
                        "domain": "财务采购",
                        "summary": "负责财务采购初审",
                        "quote": "成员甲负责财务采购初审",
                    }
                ],
            )
        self.assertEqual(ctx.exception.code, "unknown_role_member")

        # Valid real member extraction.
        r1 = self.mem.record_role_memories(
            self.owner,
            self.project_a,
            s1,
            [
                {
                    "user_id": self.member["id"],
                    "facet": "role",
                    "domain": "财务采购",
                    "summary": "负责财务采购初审",
                    "quote": "成员甲负责财务采购初审",
                }
            ],
        )
        self.assertEqual(len(r1["created_role_ids"]), 1)

        # Non-owner cannot manually override role memories.
        self.call(
            "PUT",
            f"/projects/{self.project_a}/operating-memory/roles/{self.member['id']}",
            self.member,
            {"facet": "role", "domain": "财务采购", "summary": "我自己升级为终审"},
            expected_status=404,
        )

        # Owner applies explicit human correction.
        corrected = self.call(
            "PUT",
            f"/projects/{self.project_a}/operating-memory/roles/{self.member['id']}",
            self.owner,
            {"facet": "role", "domain": "财务采购", "summary": "负责财务采购初审及500元以下对账"},
        )
        self.assertEqual(corrected["origin"], "user_corrected")
        self.assertEqual(corrected["corrected_by"], self.owner["id"])

        # Subsequent automated extraction MUST NOT overwrite human correction!
        s2 = self._add_source(self.project_a, "补充会议.md", "成员甲仅协助财务采购录入。")
        r2 = self.mem.record_role_memories(
            self.owner,
            self.project_a,
            s2,
            [
                {
                    "user_id": self.member["id"],
                    "facet": "role",
                    "domain": "财务采购",
                    "summary": "仅协助财务采购录入",
                    "quote": "成员甲仅协助财务采购录入。",
                }
            ],
        )
        self.assertEqual(r2["created_role_ids"], [])
        self.assertEqual(len(r2["skipped_user_override_ids"]), 1)
        roles = self.call("GET", f"/projects/{self.project_a}/operating-memory/roles", self.member)["items"]
        self.assertEqual(len(roles), 1)
        self.assertEqual(roles[0]["summary"], "负责财务采购初审及500元以下对账")

        # Owner retracts role memory cleanly.
        self.call(
            "PUT",
            f"/projects/{self.project_a}/operating-memory/roles/{self.member['id']}",
            self.owner,
            {"facet": "role", "domain": "财务采购", "retract": True},
        )
        roles_after = self.call("GET", f"/projects/{self.project_a}/operating-memory/roles", self.member)["items"]
        self.assertEqual(roles_after, [])

    def test_strict_project_and_owners_visibility_isolation(self):
        s_owner_a = self._add_source(
            self.project_a, "高管预算底线.md", "高管内部底线：年度预算上限120万元。", visibility="owners"
        )
        s_owner_a2 = self._add_source(
            self.project_a, "高管预算修订.md", "高管内部底线修订：年度预算上限调整为150万元。", visibility="owners"
        )
        s_proj_b = self._add_source(self.project_b, "研发发布窗口.md", "研发发布窗口固定为每周四晚。")
        s_shared = self._add_source(self.shared_project, "通用差旅制度.md", "全团队统一差旅餐补标准为100元/天。")

        # Attempting to downgrade an owners source into project-visible memory MUST fail!
        with self.assertRaises(StoreError) as ctx:
            self.mem.record_assertions(
                self.owner,
                self.project_a,
                s_owner_a,
                [
                    {
                        "subject": "年度预算上限",
                        "relation": "cap",
                        "value": "120万元",
                        "quote": "年度预算上限120万元。",
                    }
                ],
                visibility="project",
            )
        self.assertEqual(ctx.exception.code, "memory_visibility_downgrade")

        # Record valid owners edges + conflict, project_b edge, and team_shared edge.
        o1 = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_owner_a,
            [{"subject": "年度预算上限", "relation": "cap", "value": "120万元", "quote": "年度预算上限120万元。"}],
        )
        o2 = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_owner_a2,
            [{"subject": "年度预算上限", "relation": "cap", "value": "150万元", "quote": "年度预算上限调整为150万元。"}],
        )
        self.mem.record_role_memories(
            self.owner,
            self.project_a,
            s_owner_a,
            [
                {
                    "user_id": self.owner["id"],
                    "facet": "role",
                    "domain": "高管预算",
                    "summary": "掌握年度预算底线审批权",
                    "quote": "高管内部底线：年度预算上限120万元。",
                }
            ],
        )
        self.mem.record_assertions(
            self.owner,
            self.project_b,
            s_proj_b,
            [{"subject": "研发发布窗口", "relation": "schedule", "value": "每周四晚", "quote": "研发发布窗口固定为每周四晚。"}],
        )
        sh = self.mem.record_assertions(
            self.owner,
            self.shared_project,
            s_shared,
            [{"subject": "差旅餐补标准", "relation": "allowance", "value": "100元/天", "quote": "全团队统一差旅餐补标准为100元/天。"}],
        )
        self.assertEqual(sh["scope_kind"], "team_shared")

        # Regular member in project_a sees ZERO owners edges/conflicts/roles!
        member_idx = self.call("GET", f"/projects/{self.project_a}/operating-memory/index", self.member)
        self.assertEqual(member_idx["states"], [])
        self.assertEqual(member_idx["conflicts"], [])
        self.assertEqual(member_idx["roles"], [])
        # Direct edge detail & visibility=owners probe return 404!
        self.call(
            "GET",
            f"/projects/{self.project_a}/operating-memory/edges/{o2['created_edge_ids'][0]}",
            self.member,
            expected_status=404,
        )
        self.call(
            "GET",
            f"/projects/{self.project_a}/operating-memory/index?visibility=owners",
            self.member,
            expected_status=404,
        )

        # Owner sees owners edge + conflict + role cleanly.
        owner_idx = self.call("GET", f"/projects/{self.project_a}/operating-memory/index", self.owner)
        self.assertEqual([s["id"] for s in owner_idx["states"]], o2["created_edge_ids"])
        self.assertEqual(len(owner_idx["conflicts"]), 1)
        self.assertEqual(len(owner_idx["roles"]), 1)

        # Member has NO access to project_b, outsider has NO access anywhere.
        self.call("GET", f"/projects/{self.project_b}/operating-memory/index", self.member, expected_status=404)
        self.call("GET", f"/projects/{self.project_a}/operating-memory/index", self.outsider, expected_status=404)
        self.call("GET", f"/projects/{self.shared_project}/operating-memory/index", self.outsider, expected_status=404)

        # Team shared memory is visible to member in shared_project, never mixed into project_a.
        shared_idx = self.call("GET", f"/projects/{self.shared_project}/operating-memory/index", self.member)
        self.assertEqual(len(shared_idx["states"]), 1)
        self.assertEqual(shared_idx["states"][0]["scope_kind"], "team_shared")
        self.assertEqual(o1["scope_kind"], "project")

    def test_instant_invalidation_on_recall_space_edit_delete_and_member_revoke(self):
        # 1. Create a Space document (v1) and a superseding source -> creates conflict against Space doc v1.
        item = self.call(
            "POST",
            "/space/documents",
            self.owner,
            {
                "team_id": self.team_id,
                "title": "收货地址指南",
                "content": "快递收货地址默认使用张江A座3楼。",
                "tags": ["行政采购项目"],
            },
            201,
        )
        while self.store.process_next():
            pass
        while self.app.state.qa.retriever.index_next():
            pass
        with self.store.database.connect() as conn:
            s_space_v1 = conn.execute(
                "SELECT source_id FROM space_sources WHERE item_id = ? AND version = 1",
                (item["id"],),
            ).fetchone()["source_id"]

        s_change = self._add_source(self.project_a, "地址变更.md", "快递收货地址现调整为漕河泾B座8楼。")
        e_v1 = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_space_v1,
            [{"subject": "快递收货地址", "relation": "current_address", "value": "张江A座3楼", "quote": "快递收货地址默认使用张江A座3楼。"}],
        )["created_edge_ids"][0]
        e_v2_res = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_change,
            [{"subject": "快递收货地址", "relation": "current_address", "value": "漕河泾B座8楼", "quote": "快递收货地址现调整为漕河泾B座8楼。"}],
        )
        e_v2 = e_v2_res["created_edge_ids"][0]
        self.assertEqual(len(self.call("GET", f"/projects/{self.project_a}/operating-memory/conflicts", self.member)["items"]), 1)

        # 2. Space edit (v1 -> v2) IMMEDIATELY hides v1 conflict & v1 edge in 0ms!
        self.call(
            "PUT",
            f"/space/items/{item['id']}",
            self.owner,
            {"title": "收货地址指南", "content": "快递收货地址已同步更新为漕河泾B座8楼。"},
        )
        while self.store.process_next():
            pass
        while self.app.state.qa.retriever.index_next():
            pass
        self.assertEqual(
            self.call("GET", f"/projects/{self.project_a}/operating-memory/conflicts", self.member)["items"], []
        )
        self.call(
            "GET", f"/projects/{self.project_a}/operating-memory/edges/{e_v1}", self.member, expected_status=404
        )

        # 3. Record edge on Space v2, then DELETE Space item -> 0ms invisible!
        with self.store.database.connect() as conn:
            s_space_v2 = conn.execute(
                "SELECT source_id FROM space_sources WHERE item_id = ? AND version = 2",
                (item["id"],),
            ).fetchone()["source_id"]
        e_space_v2 = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_space_v2,
            [{"subject": "收货文档状态", "relation": "status", "value": "已更新", "quote": "快递收货地址已同步更新为漕河泾B座8楼。"}],
        )["created_edge_ids"][0]
        self.call("DELETE", f"/space/items/{item['id']}", self.owner, expected_status=204)
        self.call(
            "GET", f"/projects/{self.project_a}/operating-memory/edges/{e_space_v2}", self.member, expected_status=404
        )

        # 4. Feishu recall on s_change IMMEDIATELY hides e_v2 in 0ms!
        self._recall_source(s_change)
        self.call("GET", f"/projects/{self.project_a}/operating-memory/edges/{e_v2}", self.member, expected_status=404)
        self.assertEqual(self.call("GET", f"/projects/{self.project_a}/operating-memory/index", self.member)["states"], [])

        # 5. Member revoke IMMEDIATELY blocks all endpoints (404)!
        s_live = self._add_source(self.project_a, "正常文档.md", "周会时间为每周一上午十点。")
        self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_live,
            [{"subject": "周会时间", "relation": "schedule", "value": "每周一上午十点", "quote": "周会时间为每周一上午十点。"}],
        )
        self.assertEqual(len(self.call("GET", f"/projects/{self.project_a}/operating-memory/index", self.member)["states"]), 1)
        with self.store.database.connect(write=True) as conn:
            conn.execute(
                "DELETE FROM memberships WHERE user_id = ? AND project_id = ?",
                (self.member["id"], self.project_a),
            )
            self.store.database.bump_access_revision(conn)
        self.store.cache.invalidate()
        self.call("GET", f"/projects/{self.project_a}/operating-memory/index", self.member, expected_status=404)

    def test_transitive_review_origin_recall_hides_derived_memory(self):
        origin_text = "大家确认完：差旅住宿上限提高到600元，通过审核后执行。"
        s_origin = self._add_source(self.project_a, "群消息原件.md", origin_text)

        review = self.reviews.create(
            self.owner,
            self.team_id,
            s_origin,
            {
                "statement": "差旅住宿上限提高到600元。",
                "quote": "差旅住宿上限提高到600元，通过审核后执行。",
                "subject": "差旅住宿上限",
            },
        )
        while self.store.process_next():
            pass
        while self.app.state.qa.retriever.index_next():
            pass

        with patch.dict(os.environ, {"HARNESS_OPERATING_MEMORY_AUTO_EXTRACT": "1"}):
            self.reviews.vote(
                self.owner, review["id"], vote="agree", content_hash=review["content_digest"], request_id="v1"
            )
            approved = self.reviews.vote(
                self.member, review["id"], vote="agree", content_hash=review["content_digest"], request_id="v2"
            )
        self.assertEqual(approved["status"], "approved")
        pub_source = approved["published_source_id"]

        # Verify auto-extract job was queued in the same approval transaction!
        with self.store.database.connect() as conn:
            job = conn.execute(
                "SELECT * FROM memory_extract_jobs WHERE source_id = ? AND trigger_kind = 'review_approved'",
                (pub_source,),
            ).fetchone()
        self.assertIsNotNone(job)

        # Record memory derived from published conclusion source.
        edge_id = self.mem.record_assertions(
            self.owner,
            self.project_a,
            pub_source,
            [{"subject": "差旅住宿上限", "relation": "limit", "value": "600元", "quote": "差旅住宿上限提高到600元。"}],
            trigger_review_id=review["id"],
            trigger_version_id=approved["version_id"],
        )["created_edge_ids"][0]

        # Visible before recall.
        self.call("GET", f"/projects/{self.project_a}/operating-memory/edges/{edge_id}", self.member)

        # Recall the UPSTREAM origin message -> derived memory edge immediately becomes 404!
        self._recall_source(s_origin)
        self.call("GET", f"/projects/{self.project_a}/operating-memory/edges/{edge_id}", self.member, expected_status=404)

    def test_extractor_team_directory_profile_and_email_fallback(self):
        for display_name in ("成员甲", ""):
            with self.subTest(display_name=display_name):
                with self.store.database.connect(write=True) as conn:
                    conn.execute(
                        """INSERT INTO team_directory_profiles
                        (team_id,user_id,display_name,avatar_color,phone,contact_email,demo_feishu,demo_wechat)
                        VALUES (?,?,?,'blue','','','','')
                        ON CONFLICT(team_id,user_id) DO UPDATE SET display_name=excluded.display_name""",
                        (self.team_id, self.member["id"], display_name),
                    )
                source = self._add_source(
                    self.project_a, f"目录-{display_name or '空名称'}.md", "采购制度保留现行口径。"
                )
                job = self.extractor.enqueue_manual(self.owner, self.project_a, source)

                self.assertTrue(self.extractor.process_next())
                payload = [p for task, p in self.model.calls if task == "extract_operating_memory"][-1]
                members = {m["user_id"]: m for m in payload["project_members"]}
                self.assertEqual(members[self.member["id"]]["name"], display_name or "member")
                self.assertEqual(members[self.owner["id"]]["name"], "owner")
                with self.store.database.connect() as conn:
                    status = conn.execute(
                        "SELECT status FROM memory_extract_jobs WHERE id=?", (job["id"],)
                    ).fetchone()["status"]
                self.assertEqual(status, "completed")

    def test_extractor_worker_echo_strip_reasoning_tokens_and_midflight_recall(self):
        doc_text = "最新政策：总部办公地址为漕河泾B座8楼。成员甲负责采购审批初审。"
        s_doc = self._add_source(self.project_a, "办公政策.md", doc_text)

        # Simulate DeepSeek json_object echo + 1 bad fabricated quote (must drop) + 1 valid quote + reasoning_tokens!
        def handle_extract(payload):
            return (
                {
                    "type": "json_object",
                    "assertions": [
                        {
                            "subject": "总部办公地址",
                            "subject_type": "location",
                            "relation": "current_address",
                            "value": "漕河泾B座8楼",
                            "quote": "总部办公地址为漕河泾B座8楼。",
                            "confidence": 0.95,
                        },
                        {
                            "subject": "编造条款",
                            "relation": "fake",
                            "value": "999元",
                            "quote": "这是一句原文不存在的编造引文",
                        },
                    ],
                    "role_memories": [
                        {
                            "user_id": self.member["id"],
                            "facet": "role",
                            "domain": "采购审批",
                            "summary": "负责采购审批初审",
                            "quote": "成员甲负责采购审批初审。",
                        }
                    ],
                },
                {
                    "prompt_tokens": 100,
                    "completion_tokens": 40,
                    "completion_tokens_details": {"reasoning_tokens": 60},
                    "total_tokens": 140,
                },
            )

        self.model.extract_handler = handle_extract
        job = self.call("POST", f"/projects/{self.project_a}/operating-memory/extract/{s_doc}", self.owner, expected_status=202)
        self.assertEqual(job["status"], "queued")

        self.assertTrue(self.extractor.process_next())
        self.assertFalse(self.extractor.process_next())

        # Valid assertion & role saved; fabricated quote dropped; reasoning_tokens counted into total_tokens (200)!
        idx = self.call("GET", f"/projects/{self.project_a}/operating-memory/index", self.member)
        self.assertEqual([s["subject"] for s in idx["states"]], ["总部办公地址"])
        self.assertEqual(len(idx["roles"]), 1)
        with self.store.database.connect() as conn:
            row = conn.execute("SELECT status, usage_json FROM memory_extract_jobs WHERE id = ?", (job["id"],)).fetchone()
        self.assertEqual(row["status"], "completed")
        import json
        usage = json.loads(row["usage_json"])
        self.assertEqual(usage["reasoning_tokens"], 60)
        self.assertEqual(usage["total_tokens"], 200)

        # Mid-flight recall test: source recalled WHILE LLM call is in flight -> job skips with 0 writes!
        s_mid = self._add_source(self.project_a, "中途撤回文档.md", "测试条文：机密补贴500元。")

        def recall_midflight(payload):
            self._recall_source(s_mid)
            return (
                {
                    "assertions": [
                        {
                            "subject": "机密补贴",
                            "relation": "amount",
                            "value": "500元",
                            "quote": "机密补贴500元。",
                        }
                    ],
                    "role_memories": [],
                },
                {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            )

        self.model.extract_handler = recall_midflight
        mid_job = self.call("POST", f"/projects/{self.project_a}/operating-memory/extract/{s_mid}", self.owner, expected_status=202)
        self.assertTrue(self.extractor.process_next())
        with self.store.database.connect() as conn:
            mid_row = conn.execute("SELECT status, error FROM memory_extract_jobs WHERE id = ?", (mid_job["id"],)).fetchone()
            leaked = conn.execute("SELECT 1 FROM memory_entities WHERE canonical_key = '机密补贴'").fetchone()
        self.assertEqual(mid_row["status"], "skipped")
        self.assertEqual(mid_row["error"], "source_unavailable_at_commit")
        self.assertIsNone(leaked)

    def test_chat_memory_provider_integration_and_acl_enforcement(self):
        # Set up moving-house conflict (project visibility) + owners-only state (owners visibility).
        s_office = self._add_source(self.project_a, "旧办公地址.md", "总部办公地址是张江高科A座3楼。")
        s_ship = self._add_source(self.project_a, "收货规则.md", "快递收货地址默认寄送至总部办公地址。")
        s_move = self._add_source(self.project_a, "搬迁通知.md", "总部办公地址变更为漕河泾B座8楼。")
        s_secret = self._add_source(
            self.project_a, "高管地址机密.md", "总部办公地址租金预算为每月50万元。", visibility="owners"
        )

        self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_office,
            [{"subject": "总部办公地址", "relation": "current_address", "value": "张江高科A座3楼", "quote": "总部办公地址是张江高科A座3楼。"}],
        )
        self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_ship,
            [
                {
                    "subject": "快递收货地址",
                    "relation": "depends_on",
                    "object": "总部办公地址",
                    "value": "默认寄送至总部办公地址",
                    "quote": "快递收货地址默认寄送至总部办公地址。",
                }
            ],
        )
        self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_move,
            [{"subject": "总部办公地址", "relation": "current_address", "value": "漕河泾B座8楼", "quote": "总部办公地址变更为漕河泾B座8楼。"}],
        )
        self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_secret,
            [{"subject": "总部办公地址租金", "relation": "budget", "value": "每月50万元", "quote": "总部办公地址租金预算为每月50万元。"}],
        )

        captured_payloads: list[dict] = []

        def capture_respond(payload):
            captured_payloads.append(payload)
            ev = payload.get("evidence") or []
            cids = [ev[0]["id"]] if ev else []
            req = payload.get("required_status")
            status = req or ("answered" if cids else "insufficient_evidence")
            return {
                "status": status,
                "answer": "总部办公地址已变更为漕河泾B座8楼。",
                "citation_ids": cids if status != "clarify" else [],
            }, {"total_tokens": 20}

        self.model.answer_handler = capture_respond

        # 1. Default OFF: HARNESS_CHAT_MEMORY_CONTEXT=0 -> memory_context NOT injected!
        with patch.dict(os.environ, {"HARNESS_CHAT_MEMORY_CONTEXT": "0"}):
            self.call(
                "POST",
                "/answers",
                self.member,
                {"question": "总部办公地址和快递收货地址现在怎么用？", "scope": {"kind": "projects", "project_ids": [self.project_a]}},
            )
        self.assertNotIn("memory_context", captured_payloads[-1])

        # 2. Enabled: HARNESS_CHAT_MEMORY_CONTEXT=1 -> member receives conflict/state but NEVER owners secret!
        with patch.dict(os.environ, {"HARNESS_CHAT_MEMORY_CONTEXT": "1"}):
            resp = self.call(
                "POST",
                "/answers",
                self.member,
                {"question": "总部办公地址和快递收货地址现在怎么用？", "scope": {"kind": "projects", "project_ids": [self.project_a]}},
            )
        mem_ctx = captured_payloads[-1].get("memory_context") or []
        self.assertGreaterEqual(len(mem_ctx), 1)
        self.assertTrue(any(item["category"] == "conflict" for item in mem_ctx))
        self.assertFalse(any("50万元" in item["summary"] for item in mem_ctx))

        # 3. Recalling a source referenced by memory_context invalidates historical run read cleanly!
        run_id = resp["run_id"]
        self.call("GET", f"/runs/{run_id}", self.member)
        self._recall_source(s_ship)
        self.call("GET", f"/runs/{run_id}", self.member, expected_status=404)

    def test_owner_retraction_and_value_readoption_without_collision(self):
        s1 = self._add_source(self.project_a, "制度1.md", "免审额度500元。")
        s2 = self._add_source(self.project_a, "制度2.md", "免审额度800元。")
        s3 = self._add_source(self.project_a, "制度3.md", "免审额度回调回500元。")

        e1 = self.mem.record_assertions(
            self.owner, self.project_a, s1,
            [{"subject": "免审额度", "relation": "threshold", "value": "500元", "quote": "免审额度500元。"}],
        )["created_edge_ids"][0]
        e2 = self.mem.record_assertions(
            self.owner, self.project_a, s2,
            [{"subject": "免审额度", "relation": "threshold", "value": "800元", "quote": "免审额度800元。"}],
        )["created_edge_ids"][0]
        # Re-adopting 500元 MUST NOT collide with superseded e1!
        e3_res = self.mem.record_assertions(
            self.owner, self.project_a, s3,
            [{"subject": "免审额度", "relation": "threshold", "value": "500元", "quote": "免审额度回调回500元。"}],
        )
        e3 = e3_res["created_edge_ids"][0]
        self.assertEqual(e3_res["superseded_edge_ids"], [e2])
        self.assertNotEqual(e3, e1)

        # Non-owner cannot retract an edge.
        self.call("DELETE", f"/projects/{self.project_a}/operating-memory/edges/{e3}", self.member, expected_status=404)

        # Owner retracts e3 -> disappears from active index & open conflicts auto-dismissed, raw doc untouched!
        retracted = self.call("DELETE", f"/projects/{self.project_a}/operating-memory/edges/{e3}", self.owner)
        self.assertEqual(retracted["authority_status"], "retracted")
        idx = self.call("GET", f"/projects/{self.project_a}/operating-memory/index", self.member)
        self.assertEqual(idx["states"], [])
        self.assertEqual(idx["conflicts"], [])
        raw = self.client.get(
            f"/api/v1/sources/{s3}/raw", headers={"Authorization": f"Bearer {self.tokens[self.member['id']]}"}
        )
        self.assertEqual(raw.status_code, 200)
        self.assertEqual(raw.text, "免审额度回调回500元。")

    def test_bitemporal_snapshot_time_travel_in_provider(self):
        s1 = self._add_source(self.project_a, "一月规则.md", "报销限额为300元。")
        s2 = self._add_source(self.project_a, "二月规则.md", "报销限额调整为600元。")

        t1 = self.now - 100.0
        r1 = self.mem.record_assertions(
            self.owner, self.project_a, s1,
            [{"subject": "报销限额", "relation": "limit", "value": "300元", "quote": "报销限额为300元。"}],
            valid_at=t1,
        )
        rev1 = r1["revision"]

        t2 = self.now - 50.0
        r2 = self.mem.record_assertions(
            self.owner, self.project_a, s2,
            [{"subject": "报销限额", "relation": "limit", "value": "600元", "quote": "报销限额调整为600元。"}],
            valid_at=t2,
        )
        rev2 = r2["revision"]

        provider = self.app.state.qa.memory_provider
        # Historical snapshot (rev1, t1+10) sees ONLY 300元, never future 600元!
        past_items = provider.fetch_context(self.member, [self.project_a], "报销限额是多少？", snapshot=(rev1, t1 + 10.0))
        self.assertEqual([i.category for i in past_items], ["state"])
        self.assertIn("300元", past_items[0].summary)

        # Current snapshot (rev2, t2+10) sees 600元 state + direct_override conflict, never active 300元 state!
        curr_items = provider.fetch_context(self.member, [self.project_a], "报销限额是多少？", snapshot=(rev2, t2 + 10.0))
        states = [i for i in curr_items if i.category == "state"]
        self.assertEqual(len(states), 1)
        self.assertIn("600元", states[0].summary)

    def test_extractor_lease_fencing_and_default_off_zero_overhead(self):
        # 1. Default OFF: importing a document creates ZERO extract jobs.
        with patch.dict(os.environ, {"HARNESS_OPERATING_MEMORY_AUTO_EXTRACT": "0"}):
            s_off = self._add_source(self.project_a, "普通文档.md", "默认关闭时不自动入队。")
        with self.store.database.connect() as conn:
            cnt_off = conn.execute("SELECT COUNT(*) FROM memory_extract_jobs WHERE source_id = ?", (s_off,)).fetchone()[0]
        self.assertEqual(cnt_off, 0)

        # 2. Enabled: importing a document auto-enqueues 'document_ready'; expired worker cannot overwrite newer completion!
        with patch.dict(os.environ, {"HARNESS_OPERATING_MEMORY_AUTO_EXTRACT": "1"}):
            s_on = self._add_source(self.project_a, "自动提取文档.md", "部署窗口为周三晚上十点。")
        with self.store.database.connect() as conn:
            job_row = conn.execute(
                "SELECT id, trigger_kind, status FROM memory_extract_jobs WHERE source_id = ?", (s_on,)
            ).fetchone()
        self.assertIsNotNone(job_row)
        self.assertEqual(job_row["trigger_kind"], "document_ready")

        def hijack_lease(payload):
            # Simulate worker 1 pausing past lease expiry and worker 2 completing the job first!
            with self.store.database.connect(write=True) as conn:
                conn.execute(
                    "UPDATE memory_extract_jobs SET status = 'completed', lease_token = NULL, lease_until = NULL, usage_json = '{\"winner\": 2}' WHERE id = ?",
                    (job_row["id"],),
                )
            return (
                {
                    "assertions": [
                        {
                            "subject": "部署窗口",
                            "relation": "schedule",
                            "value": "旧worker不应写入",
                            "quote": "部署窗口为周三晚上十点。",
                        }
                    ],
                    "role_memories": [],
                },
                {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            )

        self.model.extract_handler = hijack_lease
        self.assertTrue(self.extractor.process_next())
        with self.store.database.connect() as conn:
            after = conn.execute("SELECT status, usage_json FROM memory_extract_jobs WHERE id = ?", (job_row["id"],)).fetchone()
            edges = conn.execute("SELECT COUNT(*) FROM memory_edges").fetchone()[0]
        self.assertEqual(after["status"], "completed")
        self.assertEqual(after["usage_json"], '{"winner": 2}')
        self.assertEqual(edges, 0)


    def test_member_cannot_write_or_enqueue_and_outsider_cannot_be_corrected(self):
        source=self._add_source(self.project_a,'boundary.md','免审额度800元。')
        for fn in (lambda:self.extractor.enqueue_manual(self.member,self.project_a,source),
                   lambda:self.mem.record_assertions(self.member,self.project_a,source,
                       [{'subject':'额度','relation':'limit','value':'800','quote':'免审额度800元。'}]),
                   lambda:self.mem.correct_role_memory(self.owner,self.project_a,self.outsider['id'],
                       facet='role',domain='财务',summary='负责人')):
            with self.assertRaises(StoreError) as error:fn()
            self.assertEqual(error.exception.status,404)

    def test_expired_extractor_without_takeover_never_commits(self):
        source=self._add_source(self.project_a,'lease.md','免审额度800元。')
        self.extractor.enqueue_manual(self.owner,self.project_a,source)
        def expired(payload):
            with self.store.database.connect(write=True) as conn:
                conn.execute("UPDATE memory_extract_jobs SET lease_until=0 WHERE status='running'")
            return {'assertions':[{'subject':'额度','relation':'limit','value':'800','quote':'免审额度800元。'}]},{}
        self.model.extract_handler=expired
        self.extractor.process_next()
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT count(*) FROM memory_edges').fetchone()[0],0)
            self.assertEqual(conn.execute('SELECT error FROM memory_extract_jobs').fetchone()[0],'lease_expired')

    def test_retired_entity_names_never_enter_extraction_context(self):
        source=self._add_source(self.project_a,'old.md','秘密采购地址为A楼。')
        self.mem.record_assertions(self.owner,self.project_a,source,
            [{'subject':'秘密采购地址','relation':'address','value':'A楼','quote':'秘密采购地址为A楼。'}])
        self._recall_source(source)
        new=self._add_source(self.project_a,'new.md','采购额度800元。')
        self.extractor.enqueue_manual(self.owner,self.project_a,new)
        seen=[]
        self.model.extract_handler=lambda payload:(seen.append(payload['existing_entities']) or {'assertions':[]}, {})
        self.extractor.process_next()
        self.assertEqual(seen,[[]])

    def test_proposal_cannot_borrow_unrelated_review_trigger(self):
        source=self._add_source(self.project_a,'pending.md','建议免审额度1200元。')
        with self.store.database.connect(write=True) as conn:
            conn.execute('INSERT INTO unclassified_chat_sources VALUES (?)',(source,))
        review=self.reviews.create(self.owner,self.team_id,source,{'statement':'建议免审额度1200元。','quote':'建议免审额度1200元。','subject':'额度'})
        result=self.mem.record_assertions(self.owner,self.project_a,source,
            [{'subject':'额度','relation':'limit','value':'1200','quote':'建议免审额度1200元。'}],trigger_review_id=review['id'])
        with self.store.database.connect() as conn:
            row=conn.execute('SELECT authority_status FROM memory_edges WHERE id=?',(result['created_edge_ids'][0],)).fetchone()
        self.assertEqual(row[0],'proposed')

    def test_future_conflict_not_in_historical_provider_context(self):
        old=self._add_source(self.project_a,'old.md','额度800元。')
        new=self._add_source(self.project_a,'new.md','额度900元。')
        first=self.mem.record_assertions(self.owner,self.project_a,old,
            [{'subject':'额度','relation':'limit','value':'800','quote':'额度800元。'}])
        before=self.now
        self.mem.record_assertions(self.owner,self.project_a,new,
            [{'subject':'额度','relation':'limit','value':'900','quote':'额度900元。'}],valid_at=before+10000)
        with self.store.database.connect() as conn:rev=self.store.database.revision(conn)
        items=self.app.state.qa.memory_provider.fetch_context(self.member,[self.project_a],'额度',snapshot=(rev,before))
        self.assertFalse(any(item.category=='conflict' for item in items))
        self.assertFalse(any('900' in item.summary for item in items))

    def test_human_role_retraction_blocks_later_automatic_resurrection(self):
        source=self._add_source(self.project_a,'roles.md','成员甲负责采购。')
        self.mem.correct_role_memory(self.owner,self.project_a,self.member['id'],facet='role',domain='采购',summary='采购审核')
        self.mem.correct_role_memory(self.owner,self.project_a,self.member['id'],facet='role',domain='采购',retract=True)
        result=self.mem.record_role_memories(self.owner,self.project_a,source,
            [{'user_id':self.member['id'],'facet':'role','domain':'采购','summary':'负责采购','quote':'成员甲负责采购。'}])
        self.assertEqual(result['created_role_ids'],[])

    def test_memory_withdrawn_during_respond_blocks_qa_commit(self):
        source=self._add_source(self.project_a,'memory-only.md','总部办公地址为张江A座。')
        self.mem.record_assertions(self.owner,self.project_a,source,
            [{'subject':'总部办公地址','relation':'address','value':'张江A座','quote':'总部办公地址为张江A座。'}])
        def recall(payload):
            self.assertTrue(payload.get('memory_context'))
            self._recall_source(source)
            e=payload.get('evidence') or []
            return {'status':'answered','answer':'总部办公地址为张江A座。','citation_ids':[r['id'] for r in e[:1]]},{}
        self.model.answer_handler=recall
        with patch.dict(os.environ,{'HARNESS_CHAT_MEMORY_CONTEXT':'1'}):
            self.call('POST','/answers',self.member,{'question':'总部办公地址？',
                'scope':{'kind':'projects','project_ids':[self.project_a]}},expected_status=404)
        with self.store.database.connect() as conn:self.assertEqual(conn.execute('SELECT count(*) FROM qa_runs').fetchone()[0],0)

    def test_extraction_allows_null_object_type_only_when_object_is_null(self):
        from pydantic import ValidationError
        from harness.operating_memory.extractor import parse_extraction_output

        # object=None & object_type=None -> accepted and normalized to "other"
        ok = parse_extraction_output({
            "assertions": [
                {
                    "subject": "总部办公地址",
                    "subject_type": "location",
                    "subject_aliases": ["总部地址", "公司地址"],
                    "relation": "current_address",
                    "object": None,
                    "object_type": None,
                    "value": "张江A座3楼",
                    "condition": "",
                    "fact": "总部办公地址为张江A座3楼。",
                    "quote": "总部办公地址为张江A座3楼。",
                }
            ],
            "role_memories": [],
        })
        self.assertEqual(len(ok.assertions), 1)
        self.assertIsNone(ok.assertions[0].object)
        self.assertEqual(ok.assertions[0].object_type, "other")
        self.assertEqual(ok.assertions[0].subject_aliases, ["总部地址", "公司地址"])

        # Non-empty object with object_type=None MUST fail strict validation!
        with self.assertRaises(ValidationError):
            parse_extraction_output({
                "assertions": [
                    {
                        "subject": "快递收货地址",
                        "subject_type": "policy",
                        "relation": "depends_on",
                        "object": "总部办公地址",
                        "object_type": None,
                        "value": "寄送至总部办公地址",
                        "quote": "快递收货地址默认寄送至总部办公地址。",
                    }
                ],
                "role_memories": [],
            })

        # Non-empty object with invalid enum MUST fail strict validation!
        with self.assertRaises(ValidationError):
            parse_extraction_output({
                "assertions": [
                    {
                        "subject": "快递收货地址",
                        "subject_type": "policy",
                        "relation": "depends_on",
                        "object": "总部办公地址",
                        "object_type": "invalid_type",
                        "value": "寄送至总部办公地址",
                        "quote": "快递收货地址默认寄送至总部办公地址。",
                    }
                ],
                "role_memories": [],
            })

    def test_non_dependency_relations_do_not_trigger_false_dependency_impacts(self):
        s_dept = self._add_source(self.project_a, "部门编制v1.md", "研发部当前编制30人。")
        s_member = self._add_source(self.project_a, "人员花名册.md", "老王属于研发部。")
        s_budget = self._add_source(self.project_a, "预算公式.md", "部门团建预算公式依赖研发部编制。")
        s_dept_v2 = self._add_source(self.project_a, "部门编制v2.md", "研发部最新编制扩充为45人。")

        self.mem.record_assertions(
            self.owner, self.project_a, s_dept,
            [{"subject": "研发部", "subject_type": "organization", "relation": "headcount", "value": "30人", "quote": "研发部当前编制30人。"}],
        )
        self.mem.record_assertions(
            self.owner, self.project_a, s_member,
            [{"subject": "老王", "subject_type": "person", "relation": "belongs_to", "object": "研发部", "object_type": "organization", "value": "研发部成员", "quote": "老王属于研发部。"}],
        )
        self.mem.record_assertions(
            self.owner, self.project_a, s_budget,
            [{"subject": "部门团建预算公式", "subject_type": "policy", "relation": "depends_on", "object": "研发部", "object_type": "organization", "value": "依赖研发部编制", "quote": "部门团建预算公式依赖研发部编制。"}],
        )

        self.mem.record_assertions(
            self.owner, self.project_a, s_dept_v2,
            [{"subject": "研发部", "subject_type": "organization", "relation": "headcount", "value": "45人", "quote": "研发部最新编制扩充为45人。"}],
        )
        conflicts = self.call("GET", f"/projects/{self.project_a}/operating-memory/conflicts", self.member)["items"]
        dep_conflicts = [c for c in conflicts if c["conflict_kind"] == "dependency_impact"]
        # ONLY the genuine depends_on edge (s_budget) is alerted; ordinary belongs_to (s_member) MUST NOT alarm!
        self.assertEqual([c["affected_source_id"] for c in dep_conflicts], [s_budget])

    def test_unique_alias_matching_connects_renamed_entities_and_respects_partitions(self):
        s_office = self._add_source(self.project_a, "办公指南.md", "总部办公地址（简称总部地址、公司地址）位于张江A座3楼。")
        s_ship = self._add_source(self.project_a, "收货规则.md", "快递收货地址默认寄送至总部地址。")
        s_move = self._add_source(self.project_a, "搬家公告.md", "公司地址已搬迁至漕河泾B座8楼。")
        s_owners_alias = self._add_source(self.project_a, "高管地址.md", "总部地址对应租约代号A1。", visibility="owners")

        e1 = self.mem.record_assertions(
            self.owner, self.project_a, s_office,
            [{
                "subject": "总部办公地址",
                "subject_type": "location",
                "subject_aliases": ["总部地址", "公司地址"],
                "relation": "current_address",
                "value": "张江A座3楼",
                "quote": "总部办公地址（简称总部地址、公司地址）位于张江A座3楼。",
            }],
        )["created_edge_ids"][0]
        # Doc 2 references alias "总部地址" -> must resolve to canonical "总部办公地址"!
        self.mem.record_assertions(
            self.owner, self.project_a, s_ship,
            [{
                "subject": "快递收货地址",
                "subject_type": "policy",
                "relation": "depends_on",
                "object": "总部地址",
                "object_type": "location",
                "value": "默认寄送至总部地址",
                "quote": "快递收货地址默认寄送至总部地址。",
            }],
        )
        # Doc 3 updates via alias "公司地址" -> must supersede e1 AND trigger hop-1 dependency_impact on s_ship!
        res3 = self.mem.record_assertions(
            self.owner, self.project_a, s_move,
            [{
                "subject": "公司地址",
                "subject_type": "location",
                "relation": "current_address",
                "value": "漕河泾B座8楼",
                "quote": "公司地址已搬迁至漕河泾B座8楼。",
            }],
        )
        self.assertEqual(res3["superseded_edge_ids"], [e1])
        conflicts = self.call("GET", f"/projects/{self.project_a}/operating-memory/conflicts", self.member)["items"]
        kinds = {(c["conflict_kind"], c["affected_source_id"]) for c in conflicts}
        self.assertIn(("direct_override", s_office), kinds)
        self.assertIn(("dependency_impact", s_ship), kinds)

        # Owners partition MUST create its own separate entity and never cross-merge with project visibility!
        self.mem.record_assertions(
            self.owner, self.project_a, s_owners_alias,
            [{
                "subject": "总部地址",
                "subject_type": "location",
                "relation": "lease_code",
                "value": "A1",
                "quote": "总部地址对应租约代号A1。",
            }],
        )
        with self.store.database.connect() as conn:
            ents = conn.execute(
                "SELECT visibility, canonical_key FROM memory_entities WHERE project_id = ? AND (canonical_key = '总部办公地址' OR canonical_key = '总部地址')",
                (self.project_a,),
            ).fetchall()
        self.assertEqual({(r["visibility"], r["canonical_key"]) for r in ents}, {("project", "总部办公地址"), ("owners", "总部地址")})

    def test_provider_emits_source_backed_role_memory_and_hides_superseded_role_after_correction(self):
        s_roles = self._add_source(self.project_a, "职责分工.md", "成员甲负责财务采购初审，并跟进供应商对账。")
        s_owner_role = self._add_source(self.project_a, "高管分工.md", "负责人审批财务采购机密底线。", visibility="owners")
        self.mem.record_role_memories(
            self.owner, self.project_a, s_roles,
            [{
                "user_id": self.member["id"],
                "facet": "tasks",
                "domain": "财务采购",
                "summary": "成员甲负责财务采购初审",
                "quote": "成员甲负责财务采购初审",
            }],
        )
        self.mem.record_role_memories(
            self.owner, self.project_a, s_owner_role,
            [{
                "user_id": self.owner["id"],
                "facet": "role",
                "domain": "财务采购机密",
                "summary": "负责人审批财务采购机密底线",
                "quote": "负责人审批财务采购机密底线。",
            }],
        )
        with self.store.database.connect() as conn:
            rev = self.store.database.revision(conn)
        provider = self.app.state.qa.memory_provider
        # Member receives project-visible role memory, NEVER owners role memory!
        items = provider.fetch_context(self.member, [self.project_a], "谁负责财务采购？", snapshot=(rev, self.now + 100.0))
        self.assertTrue(any(i.id.startswith("role:") and "财务采购初审" in i.summary for i in items))
        self.assertFalse(any("机密底线" in i.summary for i in items))

        # Owner corrects the role -> stale extracted role is immediately excluded from Chat memory_context!
        self.mem.correct_role_memory(
            self.owner, self.project_a, self.member["id"],
            facet="tasks", domain="财务采购", summary="改为负责财务采购终审",
        )
        with self.store.database.connect() as conn:
            rev2 = self.store.database.revision(conn)
        items_after = provider.fetch_context(self.member, [self.project_a], "谁负责财务采购？", snapshot=(rev2, self.now + 200.0))
        self.assertFalse(any("财务采购初审" in i.summary for i in items_after))

    def test_extractor_passes_only_live_entity_relations_and_active_states(self):
        s_live = self._add_source(self.project_a, "现行额度.md", "采购免审额度800元，外包除外。")
        s_recalled = self._add_source(self.project_a, "撤回额度.md", "采购免审额度旧版草稿。")
        s_owners = self._add_source(self.project_a, "高管机密额度.md", "采购免审额度机密底线2000元。", visibility="owners")
        s_next = self._add_source(self.project_a, "新修订.md", "采购免审额度800元，外包也适用。")
        self.mem.record_assertions(
            self.owner, self.project_a, s_live,
            [{
                "subject": "采购免审额度",
                "relation": "threshold",
                "value": "800元",
                "condition": "外包除外",
                "quote": "采购免审额度800元，外包除外。",
            }],
        )
        self.mem.record_assertions(
            self.owner, self.project_a, s_recalled,
            [{"subject": "采购免审额度", "relation": "stale_rel", "value": "旧版草稿", "quote": "采购免审额度旧版草稿。"}],
        )
        self.mem.record_assertions(
            self.owner, self.project_a, s_owners,
            [{"subject": "采购免审额度", "relation": "secret_cap", "value": "2000元", "quote": "采购免审额度机密底线2000元。"}],
        )
        self._recall_source(s_recalled)
        seen = []
        self.model.extract_handler = lambda payload: (seen.append(payload["existing_entities"]) or {"assertions": []}, {})
        self.extractor.enqueue_manual(self.owner, self.project_a, s_next)
        self.extractor.process_next()
        self.assertEqual(len(seen), 1)
        by_name = {e["name"]: e for e in seen[0]}
        self.assertEqual(by_name["采购免审额度"]["relations"], ["threshold"])
        self.assertEqual(
            by_name["采购免审额度"]["active_states"],
            [{"relation": "threshold", "value": "800元", "condition": "外包除外"}],
        )

    def test_extractor_operation_keep_unchanged_and_schema_contract(self):
        from pydantic import ValidationError
        from harness.operating_memory.extractor import parse_extraction_output

        # Schema contract: keep_unchanged allows null/empty value; upsert requires non-empty value.
        parsed_keep = parse_extraction_output({
            "assertions": [
                {
                    "operation": "keep_unchanged",
                    "subject": "年假基数",
                    "subject_type": "policy",
                    "relation": "days",
                    "value": None,
                    "quote": "年假基数按现行口径继续执行。",
                }
            ],
            "role_memories": [],
        })
        self.assertEqual(parsed_keep.assertions[0].operation, "keep_unchanged")
        self.assertEqual(parsed_keep.assertions[0].value, "")

        parsed_null_op = parse_extraction_output({
            "assertions": [
                {
                    "operation": None,
                    "subject": "年假基数",
                    "subject_type": "policy",
                    "relation": "days",
                    "value": "12天",
                    "quote": "年假基数调整为12天。",
                }
            ],
            "role_memories": [],
        })
        self.assertEqual(parsed_null_op.assertions[0].operation, "upsert")
        self.assertEqual(parsed_null_op.assertions[0].value, "12天")

        with self.assertRaises(ValidationError):
            parse_extraction_output({
                "assertions": [
                    {
                        "operation": "upsert",
                        "subject": "年假基数",
                        "subject_type": "policy",
                        "relation": "days",
                        "value": "   ",
                        "quote": "年假基数调整。",
                    }
                ],
                "role_memories": [],
            })

        s_old = self._add_source(
            self.project_a,
            "人才政策v1.md",
            "新员工试用期为6个月。年假基数为10天。交通补贴标准为每月300元。",
        )
        e_ids = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_old,
            [
                {"subject": "新员工试用期", "relation": "duration", "value": "6个月", "quote": "新员工试用期为6个月。"},
                {"subject": "年假基数", "relation": "days", "value": "10天", "quote": "年假基数为10天。"},
                {"subject": "交通补贴标准", "relation": "amount", "value": "每月300元", "quote": "交通补贴标准为每月300元。"},
            ],
        )["created_edge_ids"]

        s_rev = self._add_source(
            self.project_a,
            "人才政策修订通知.md",
            "本次修订：交通补贴标准调整为每月500元；新员工试用期不作调整。年假基数按现行口径继续执行。",
        )
        seen_entities: list[list[dict]] = []

        def handle_rev(payload):
            seen_entities.append(payload["existing_entities"])
            return (
                {
                    "assertions": [
                        {
                            "operation": "keep_unchanged",
                            "subject": "新员工试用期",
                            "subject_type": "policy",
                            "relation": "duration",
                            "value": None,
                            "quote": "新员工试用期不作调整。",
                        },
                        {
                            "operation": "keep_unchanged",
                            "subject": "年假基数",
                            "subject_type": "policy",
                            "relation": "days",
                            "value": "继续按现行口径执行",
                            "quote": "年假基数按现行口径继续执行。",
                        },
                        {
                            "operation": "upsert",
                            "subject": "交通补贴标准",
                            "subject_type": "policy",
                            "relation": "amount",
                            "value": "每月500元",
                            "quote": "交通补贴标准调整为每月500元",
                        },
                    ],
                    "role_memories": [],
                },
                {"prompt_tokens": 80, "completion_tokens": 40, "total_tokens": 120},
            )

        self.model.extract_handler = handle_rev
        self.extractor.enqueue_manual(self.owner, self.project_a, s_rev)
        self.assertTrue(self.extractor.process_next())

        # Extractor MUST pass existing active_states so the model sees current values before deciding.
        by_ent = {e["name"]: e for e in seen_entities[0]}
        self.assertEqual(by_ent["新员工试用期"]["active_states"], [{"relation": "duration", "value": "6个月"}])
        self.assertEqual(by_ent["年假基数"]["active_states"], [{"relation": "days", "value": "10天"}])
        self.assertEqual(by_ent["交通补贴标准"]["active_states"], [{"relation": "amount", "value": "每月300元"}])

        idx = self.call("GET", f"/projects/{self.project_a}/operating-memory/index", self.member)
        by_subj = {s["subject"]: s["value"] for s in idx["states"]}
        # keep_unchanged clauses MUST leave active edges untouched and create NO spurious conflicts!
        self.assertEqual(by_subj["新员工试用期"], "6个月")
        self.assertEqual(by_subj["年假基数"], "10天")
        # Real upsert MUST update and emit exactly 1 direct_override conflict.
        self.assertEqual(by_subj["交通补贴标准"], "每月500元")
        self.assertEqual(len(idx["conflicts"]), 1)
        self.assertEqual(idx["conflicts"][0]["conflict_kind"], "direct_override")
        self.assertEqual(idx["conflicts"][0]["affected_edge_id"], e_ids[2])

        # Direct service API also honors keep_unchanged as a no-op and rejects unknown operations.
        noop_res = self.mem.record_assertions(
            self.owner,
            self.project_a,
            s_rev,
            [{"operation": "keep_unchanged", "subject": "年假基数", "relation": "days", "quote": "年假基数按现行口径继续执行。"}],
        )
        self.assertEqual(noop_res["created_edge_ids"], [])
        self.assertEqual(noop_res["superseded_edge_ids"], [])
        with self.assertRaises(StoreError) as bad_op:
            self.mem.record_assertions(
                self.owner,
                self.project_a,
                s_rev,
                [{"operation": "delete_all", "subject": "年假基数", "relation": "days", "value": "x", "quote": "年假基数按现行口径继续执行。"}],
            )
        self.assertEqual(bad_op.exception.status, 422)

    def test_extractor_uses_expanded_max_tokens_budget_for_long_handbooks(self):
        from harness.operating_memory.extractor import EXTRACT_MAX_TOKENS

        s_handbook = self._add_source(self.project_a, "综合制度手册.md", "季度复盘截止日为每季末最后一周周五。")
        self.extractor.enqueue_manual(self.owner, self.project_a, s_handbook)
        self.assertTrue(self.extractor.process_next())
        extract_kwargs = [kw for task, kw in self.model.call_kwargs if task == "extract_operating_memory"]
        self.assertEqual(len(extract_kwargs), 1)
        self.assertGreaterEqual(extract_kwargs[0].get("max_tokens", 0), 2800)
        self.assertEqual(extract_kwargs[0].get("max_tokens"), EXTRACT_MAX_TOKENS)

if __name__ == "__main__":
    unittest.main()
