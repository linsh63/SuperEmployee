"""Permanent regression gates for verified write-side P0 fixes (no live LLM/network)."""

from __future__ import annotations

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
from harness.backend.feishu_recalls import accept_recall
from harness.channels import FeishuAdapter
from harness.qa.providers import ChatModel
from harness.schedule.windows import ChatWindows


class TrackingEmbedder:
    name = "p0-tracking-embedder"

    def __init__(self):
        self.calls: list[list[str]] = []

    def embed(self, texts):
        batch = list(texts)
        self.calls.append(batch)
        return [[1.0, 1.0] for _ in batch]


class OfflineModel:
    name = "p0-offline-model"

    def __init__(self):
        self.calls = []
        self.handler = None

    def complete_json(self, task, prompt, payload, **kwargs):
        self.calls.append((task, payload))
        if self.handler is not None:
            return self.handler(task, payload), {}
        if task == "attribute_segments":
            bound = payload.get("bound_project_id")
            project_ids = [bound] if bound else [p["id"] for p in payload.get("projects", [])][:1]
            return {
                "results": [
                    {
                        "id": u["id"],
                        "parts": [{"quote": None, "kind": "fact", "project_ids": project_ids}],
                    }
                    for u in payload.get("units", [])
                ]
            }, {}
        return {
            "summary": "同步规则变更",
            "proposed_content": payload["original_content"].replace("7天", "14天"),
            "applied_edge_ids": [u["edge_id"] for u in payload.get("updates", [])],
        }, {}


class WriteSideP0GatesTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(TemporaryDirectory())
        self.embedder = TrackingEmbedder()
        self.model = OfflineModel()
        self.app = create_app(Path(self.temp), qa_model=self.model, embedder=self.embedder, rate_limit=10000)
        self.client = self.enterContext(TestClient(self.app))
        self.store = self.app.state.store
        self.mem = self.app.state.operating_memory
        self.live_docs = self.app.state.live_docs
        self.catalog = self.live_docs.catalog
        self.gate = self.app.state.autonomy_gate
        self.owner = self.store.create_user("owner@p0.test", "fixture-password")
        self.member = self.store.create_user("member@p0.test", "fixture-password")
        self.tokens = {
            u["id"]: self.store.login(u["email"], "fixture-password")
            for u in (self.owner, self.member)
        }
        team = self.call("POST", "/teams", self.owner, {"name": "P0校验团队"}, 201)
        self.team = team["id"]
        self.project = team["sharedProjectId"]
        self.call("POST", "/teams/join", self.member, {"invite_code": team["inviteCode"]})

    def call(self, method, path, actor=None, body=None, expected=200, request_id=None):
        headers = {"Authorization": "Bearer " + self.tokens[(actor or self.owner)["id"]]}
        if request_id:
            headers["Idempotency-Key"] = request_id
        response = self.client.request(method, "/api/v1" + path, headers=headers, json=body)
        self.assertEqual(response.status_code, expected, response.text)
        return response.json() if response.content else None

    def drain(self):
        while self.store.process_next():
            pass
        while self.app.state.qa.retriever.index_next():
            pass

    def import_source(self, text, *, project_id=None, visibility="project", actor=None):
        sid = self.store.queue_import(
            actor or self.owner,
            project_id or self.project,
            uuid4().hex + ".md",
            text,
            [],
            visibility,
            uuid4().hex,
        )["id"]
        self.drain()
        return sid

    def _create_room(self, name, project_id):
        with self.store.database.connect(write=True) as conn:
            room_id = self.app.state.mixed._enqueue(
                conn,
                self.owner,
                name + ".json",
                "chat",
                self.store.blobs.put(b'{"messages":[]}'),
                uuid4().hex,
                [project_id],
                [self.owner["id"], self.member["id"]],
                {project_id: []},
                {},
                uuid4().hex,
            )
            conn.execute("UPDATE containers SET status = 'classified' WHERE id = ?", (room_id,))
            self.app.state.group_answers._save_audience(
                conn, room_id, [self.owner["id"], self.member["id"]], True
            )
        return room_id

    def test_rollback_restores_prior_project_scopes_without_cross_project_leak(self):
        project_b = self.call(
            "POST",
            f"/teams/{self.team}/projects",
            body={
                "name": "项目B",
                "bound_group_ids": ["grp-b"],
                "new_external_groups": [
                    {
                        "id": "grp-b",
                        "platform": "internal",
                        "platformLabel": "内部",
                        "groupName": "项目B群",
                        "isMultiProject": False,
                    }
                ],
            },
            expected=201,
        )["id"]
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT OR IGNORE INTO memberships VALUES (?, ?, 'owner')", (self.owner["id"], project_b))

        item = self.call(
            "POST",
            "/space/documents",
            body={"team_id": self.team, "title": "保密方案", "content": "仅项目A可见的v1内容。", "tags": ["通用"]},
            expected=201,
        )
        self.drain()
        # Expand scope to [通用, 项目B] in v2.
        self.call(
            "PATCH",
            f"/space/items/{item['id']}/tags",
            body={"tags": ["通用", "项目B"]},
            expected=204,
        )
        self.drain()
        with self.store.database.connect() as conn:
            v2_scopes = set(json.loads(conn.execute(
                "SELECT project_ids FROM space_items WHERE id = ?", (item["id"],)
            ).fetchone()[0]))
        self.assertEqual(v2_scopes, {self.project, project_b})

        # Roll back to v1: MUST restore v1's narrow scope [通用] and MUST NOT leak v1 into Project B.
        rb = self.call(
            "POST",
            f"/space/items/{item['id']}/rollback",
            body={"target_version": 1, "expected_revision": 2},
            request_id="rb-scope-1",
        )
        self.drain()
        with self.store.database.connect() as conn:
            current_scopes = json.loads(conn.execute(
                "SELECT project_ids FROM space_items WHERE id = ?", (item["id"],)
            ).fetchone()[0])
            rb_projects = [
                r[0]
                for r in conn.execute(
                    """
                    SELECT s.project_id FROM space_sources x
                    JOIN sources s ON s.id = x.source_id
                    WHERE x.item_id = ? AND x.version = ?
                    """,
                    (item["id"], rb["version"]),
                ).fetchall()
            ]
        self.assertEqual(current_scopes, [self.project])
        self.assertEqual(rb_projects, [self.project])
        self.assertNotIn(project_b, rb_projects)

    def test_space_auto_extract_waits_for_activation_and_skips_non_owner_and_rollback(self):
        with patch.dict(os.environ, {"HARNESS_OPERATING_MEMORY_AUTO_EXTRACT": "1"}):
            # 1. Owner Space doc: store.process_next() alone must NOT race ahead of active_version.
            item = self.call(
                "POST",
                "/space/documents",
                body={"team_id": self.team, "title": "归档规范", "content": "档案保留7天。", "tags": ["通用"]},
                expected=201,
            )
            while self.store.process_next():
                pass
            with self.store.database.connect() as conn:
                v1_sid = conn.execute(
                    "SELECT source_id FROM space_sources WHERE item_id = ? AND version = 1",
                    (item["id"],),
                ).fetchone()[0]
                before_index = conn.execute(
                    "SELECT count(*) FROM memory_extract_jobs WHERE source_id = ?",
                    (v1_sid,),
                ).fetchone()[0]
            self.assertEqual(before_index, 0)

            while self.app.state.qa.retriever.index_next():
                pass
            with self.store.database.connect() as conn:
                after_index = conn.execute(
                    "SELECT count(*) FROM memory_extract_jobs WHERE source_id = ? AND trigger_kind = 'document_ready'",
                    (v1_sid,),
                ).fetchone()[0]
                active_ver = conn.execute(
                    "SELECT active_version FROM space_items WHERE id = ?",
                    (item["id"],),
                ).fetchone()[0]
            self.assertEqual(active_ver, 1)
            self.assertEqual(after_index, 1)

            # 2. Non-owner member Space edit must NOT silently enqueue owner-elevated approved extraction.
            member_item = self.call(
                "POST",
                "/space/documents",
                actor=self.member,
                body={"team_id": self.team, "title": "成员草稿", "content": "成员私自建议报销限额9999元。", "tags": ["通用"]},
                expected=201,
            )
            self.drain()
            with self.store.database.connect() as conn:
                member_sid = conn.execute(
                    "SELECT source_id FROM space_sources WHERE item_id = ? AND version = 1",
                    (member_item["id"],),
                ).fetchone()[0]
                member_extracts = conn.execute(
                    "SELECT count(*) FROM memory_extract_jobs WHERE source_id = ?",
                    (member_sid,),
                ).fetchone()[0]
            self.assertEqual(member_extracts, 0)

            # 3. governance_apply must NOT create write_intakes (Loop A) and SHOULD enqueue document_ready after activation.
            self.mem.record_assertions(
                self.owner,
                self.project,
                v1_sid,
                [{"subject": "档案保留", "relation": "retention", "value": "7天", "quote": "档案保留7天。"}],
            )
            newer = self.import_source("档案保留14天。")
            self.mem.record_assertions(
                self.owner,
                self.project,
                newer,
                [{"subject": "档案保留", "relation": "retention", "value": "14天", "quote": "档案保留14天。"}],
            )
            draft = self.call("POST", f"/space/items/{item['id']}/revision-drafts", expected=201)
            self.call(
                "POST",
                f"/space/revision-drafts/{draft['id']}/apply",
                body={"expected_base_version": 1},
                request_id="apply-no-loop",
            )
            self.drain()
            with self.store.database.connect() as conn:
                v2_sid = conn.execute(
                    "SELECT source_id FROM space_sources WHERE item_id = ? AND version = 2",
                    (item["id"],),
                ).fetchone()[0]
                v2_intakes = conn.execute(
                    "SELECT count(*) FROM write_intakes WHERE source_id = ?",
                    (v2_sid,),
                ).fetchone()[0]
                v2_extracts = conn.execute(
                    "SELECT count(*) FROM memory_extract_jobs WHERE source_id = ? AND trigger_kind = 'document_ready'",
                    (v2_sid,),
                ).fetchone()[0]
            self.assertEqual(v2_intakes, 0)
            self.assertEqual(v2_extracts, 1)

            # 4. Rollback to v1 must create NEITHER write_intakes (Loop A) NOR memory_extract_jobs (Loop B).
            rb = self.call(
                "POST",
                f"/space/items/{item['id']}/rollback",
                body={"target_version": 1, "expected_revision": 2},
                request_id="rb-no-loop",
            )
            self.drain()
            with self.store.database.connect() as conn:
                v3_sid = conn.execute(
                    "SELECT source_id FROM space_sources WHERE item_id = ? AND version = ?",
                    (item["id"], rb["version"]),
                ).fetchone()[0]
                v3_intakes = conn.execute(
                    "SELECT count(*) FROM write_intakes WHERE source_id = ?",
                    (v3_sid,),
                ).fetchone()[0]
                v3_extracts = conn.execute(
                    "SELECT count(*) FROM memory_extract_jobs WHERE source_id = ?",
                    (v3_sid,),
                ).fetchone()[0]
            self.assertEqual(v3_intakes, 0)
            self.assertEqual(v3_extracts, 0)

    def test_space_delete_cancels_queued_tasks_and_never_sends_deleted_text_to_embedder(self):
        secret_text = "DELETED_SENTINEL_NEVER_EMBED 档案保留7天。"
        item = self.call(
            "POST",
            "/space/documents",
            body={"team_id": self.team, "title": "待删文档", "content": secret_text, "tags": ["通用"]},
            expected=201,
        )
        # Process FTS job so source is ready, enqueue memory extraction, but DO NOT index yet.
        while self.store.process_next():
            pass
        with self.store.database.connect(write=True) as conn:
            sid = conn.execute(
                "SELECT source_id FROM space_sources WHERE item_id = ? AND version = 1",
                (item["id"],),
            ).fetchone()[0]
            conn.execute(
                """
                INSERT INTO memory_extract_jobs (
                    id, team_id, project_id, visibility, trigger_kind,
                    source_id, source_digest, actor_id, status, attempts, queued_at
                ) VALUES (?, ?, ?, 'project', 'document_ready', ?, 'd', ?, 'queued', 0, ?)
                """,
                (uuid4().hex, self.team, self.project, sid, self.owner["id"], time()),
            )
        self.call("DELETE", f"/space/items/{item['id']}", expected=204)
        self.embedder.calls.clear()
        self.drain()

        embedded_flat = "\n".join(text for batch in self.embedder.calls for text in batch)
        self.assertNotIn("DELETED_SENTINEL_NEVER_EMBED", embedded_flat)
        with self.store.database.connect() as conn:
            intake_status = conn.execute(
                "SELECT status, error FROM write_intakes WHERE source_id = ?",
                (sid,),
            ).fetchone()
            extract_status = conn.execute(
                "SELECT status, error FROM memory_extract_jobs WHERE source_id = ?",
                (sid,),
            ).fetchone()
        self.assertEqual(tuple(intake_status), ("failed", "space_item_deleted"))
        self.assertEqual(tuple(extract_status), ("skipped", "space_item_deleted"))

    def test_recalled_feishu_source_never_fts_indexed_or_sent_to_embedder(self):
        # Create a Feishu room + two messages: one recalled while job is queued, one recalled after ready before index.
        room_id = self._create_room("飞书测试群", self.project)
        with self.store.database.connect(write=True) as conn:
            conn.execute(
                "INSERT INTO feishu_rooms VALUES (?, ?, ?, ?, ?)",
                ("app-p0", "tenant-p0", "chat-p0", room_id, self.project),
            )
        msg_queued = "RECALLED_QUEUED_SENTINEL 保密信息一"
        msg_ready = "RECALLED_READY_SENTINEL 保密信息二"
        self.app.state.group_answers.post_message(
            self.owner, room_id, "om_queued", msg_queued, "req-q"
        )
        self.app.state.group_answers.post_message(
            self.owner, room_id, "om_ready", msg_ready, "req-r"
        )
        while self.app.state.mixed.process_next():
            pass

        with self.store.database.connect() as conn:
            rows = {
                r["event_id"]: r["source_id"]
                for r in conn.execute(
                    """
                    SELECT m.event_id, p.source_id FROM room_messages m
                    JOIN segments g ON g.container_id = m.container_id
                    JOIN source_projections p ON p.segment_id = g.id
                    WHERE m.room_id = ?
                    """,
                    (room_id,),
                ).fetchall()
            }
        sid_queued = rows["om_queued"]
        sid_ready = rows["om_ready"]

        # Process ONLY sid_ready into FTS (leaving sid_queued queued in jobs), then recall BOTH before index_next().
        with self.store.database.connect(write=True) as conn:
            # Make sid_ready claim first by bumping sid_queued's queued_at if needed, or just process one job after recalling sid_queued.
            pass
        adapter = FeishuAdapter(workspace_id="tenant-p0", application_id="app-p0", verify_ingress=lambda *_: True)

        def recall(message_id):
            (ev,) = adapter.parse_inbound(
                json.dumps(
                    {
                        "header": {
                            "event_type": "im.message.recalled_v1",
                            "event_id": uuid4().hex,
                            "app_id": "app-p0",
                            "tenant_key": "tenant-p0",
                        },
                        "event": {"chat_id": "chat-p0", "message_id": message_id},
                    }
                ).encode()
            )
            self.assertTrue(accept_recall(self.store, ev))

        # Recall om_queued BEFORE store.process_next().
        recall("om_queued")
        with self.store.database.connect() as conn:
            j_row = conn.execute("SELECT status, error FROM jobs WHERE source_id = ?", (sid_queued,)).fetchone()
            s_row = conn.execute("SELECT status FROM sources WHERE id = ?", (sid_queued,)).fetchone()
        self.assertEqual(tuple(j_row), ("failed", "feishu_message_recalled"))
        self.assertEqual(s_row["status"], "failed")

        # Process om_ready into source_fts (ready), then recall om_ready BEFORE index_next().
        while self.store.process_next():
            pass
        recall("om_ready")
        self.embedder.calls.clear()
        while self.app.state.qa.retriever.index_next():
            pass

        embedded_flat = "\n".join(text for batch in self.embedder.calls for text in batch)
        self.assertNotIn("RECALLED_QUEUED_SENTINEL", embedded_flat)
        self.assertNotIn("RECALLED_READY_SENTINEL", embedded_flat)
        with self.store.database.connect() as conn:
            self.assertIsNone(
                conn.execute("SELECT 1 FROM source_fts WHERE source_id = ?", (sid_queued,)).fetchone()
            )
            self.assertIsNone(
                conn.execute("SELECT 1 FROM qa_index WHERE source_id = ?", (sid_ready,)).fetchone()
            )

    def test_deprecated_entity_excluded_from_catalog_search_entities(self):
        src = self.import_source("采购免签额度为800元。")
        res = self.mem.record_assertions(
            self.owner,
            self.project,
            src,
            [
                {
                    "subject": "采购免签额度",
                    "subject_aliases": ["免签阈值"],
                    "relation": "threshold",
                    "value": "800元",
                    "quote": "采购免签额度为800元。",
                }
            ],
        )
        with self.store.database.connect(write=True) as conn:
            ent_id = conn.execute(
                "SELECT subject_entity_id FROM memory_edges WHERE id = ?",
                (res["created_edge_ids"][0],),
            ).fetchone()[0]
            conn.execute(
                "UPDATE memory_entities SET lifecycle_status = 'deprecated' WHERE id = ?",
                (ent_id,),
            )
        with self.store.database.connect() as conn:
            for query in ("采购免签额度", "免签阈值", ""):
                found = self.catalog.search_entities(
                    conn, self.owner, self.project, "project", query, embedder=self.embedder
                )
                self.assertNotIn(ent_id, [item["id"] for item in found])

    def test_two_docs_depending_on_same_entity_both_marked_stale_recheck(self):
        base = self.import_source("总部办公地址为A座。")
        self.mem.record_assertions(
            self.owner,
            self.project,
            base,
            [{"subject": "总部办公地址", "relation": "current_address", "value": "A座", "quote": "总部办公地址为A座。"}],
        )
        doc1 = self.import_source("北京区快递收货地址按总部办公地址执行（指南1）。")
        doc2 = self.import_source("上海区快递收货地址同步使用总部办公地址（指南2）。")
        e1 = self.mem.record_assertions(
            self.owner,
            self.project,
            doc1,
            [
                {
                    "subject": "快递收货地址",
                    "relation": "depends_on",
                    "predicate_kind": "depends_on",
                    "object": "总部办公地址",
                    "value": "按指南1沿用总部办公地址",
                    "condition": "北京区",
                    "quote": "北京区快递收货地址按总部办公地址执行（指南1）。",
                }
            ],
        )["created_edge_ids"][0]
        e2 = self.mem.record_assertions(
            self.owner,
            self.project,
            doc2,
            [
                {
                    "subject": "快递收货地址",
                    "relation": "depends_on",
                    "predicate_kind": "depends_on",
                    "object": "总部办公地址",
                    "value": "按指南2沿用总部办公地址",
                    "condition": "上海区",
                    "quote": "上海区快递收货地址同步使用总部办公地址（指南2）。",
                }
            ],
        )["created_edge_ids"][0]
        # 2-hop: two documents depending on 快递收货地址 under same subject 供应商模板.
        doc3 = self.import_source("华北区供应商模板A引用快递收货地址。")
        doc4 = self.import_source("华东区供应商模板B也引用快递收货地址。")
        e3 = self.mem.record_assertions(
            self.owner,
            self.project,
            doc3,
            [
                {
                    "subject": "供应商模板",
                    "relation": "depends_on",
                    "predicate_kind": "depends_on",
                    "object": "快递收货地址",
                    "value": "模板A沿用快递收货地址",
                    "condition": "华北区",
                    "quote": "华北区供应商模板A引用快递收货地址。",
                }
            ],
        )["created_edge_ids"][0]
        e4 = self.mem.record_assertions(
            self.owner,
            self.project,
            doc4,
            [
                {
                    "subject": "供应商模板",
                    "relation": "depends_on",
                    "predicate_kind": "depends_on",
                    "object": "快递收货地址",
                    "value": "模板B沿用快递收货地址",
                    "condition": "华东区",
                    "quote": "华东区供应商模板B也引用快递收货地址。",
                }
            ],
        )["created_edge_ids"][0]

        update_src = self.import_source("总部办公地址已搬迁至B座。")
        self.mem.record_assertions(
            self.owner,
            self.project,
            update_src,
            [{"subject": "总部办公地址", "relation": "current_address", "value": "B座", "quote": "总部办公地址已搬迁至B座。"}],
        )
        with self.store.database.connect() as conn:
            states = {
                r["id"]: r["dependency_state"]
                for r in conn.execute(
                    "SELECT id, dependency_state FROM memory_edges WHERE id IN (?, ?, ?, ?)",
                    (e1, e2, e3, e4),
                ).fetchall()
            }
        self.assertEqual(states, {e1: "stale_recheck", e2: "stale_recheck", e3: "stale_recheck", e4: "stale_recheck"})

    def test_agreeing_proposed_edge_does_not_create_pending_contradiction(self):
        approved_src = self.import_source("档案保留14天。")
        self.mem.record_assertions(
            self.owner,
            self.project,
            approved_src,
            [{"subject": "档案保留", "relation": "retention", "value": "14天", "quote": "档案保留14天。"}],
        )
        agree_src = self.import_source("群里复述建议：档案保留14天。")
        self.mem.record_assertions(
            self.owner,
            self.project,
            agree_src,
            [
                {
                    "subject": "档案保留",
                    "relation": "retention",
                    "value": "14天",
                    "quote": "群里复述建议：档案保留14天。",
                    "authority_status": "proposed",
                }
            ],
        )
        with self.store.database.connect() as conn:
            agree_conflicts = conn.execute(
                "SELECT count(*) FROM memory_conflicts WHERE conflict_kind = 'pending_contradiction'"
            ).fetchone()[0]
        self.assertEqual(agree_conflicts, 0)

        conflict_src = self.import_source("有人提议改成档案保留21天。")
        self.mem.record_assertions(
            self.owner,
            self.project,
            conflict_src,
            [
                {
                    "subject": "档案保留",
                    "relation": "retention",
                    "value": "21天",
                    "quote": "有人提议改成档案保留21天。",
                    "authority_status": "proposed",
                }
            ],
        )
        with self.store.database.connect() as conn:
            real_conflicts = conn.execute(
                "SELECT count(*) FROM memory_conflicts WHERE conflict_kind = 'pending_contradiction'"
            ).fetchone()[0]
        self.assertEqual(real_conflicts, 1)

    def test_retracted_extracted_role_memory_is_not_resurrected(self):
        src1 = self.import_source("member 负责发布流水线运维。")
        self.mem.record_role_memories(
            self.owner,
            self.project,
            src1,
            [
                {
                    "user_id": self.member["id"],
                    "facet": "role",
                    "domain": "发版运维",
                    "summary": "负责发布流水线运维",
                    "quote": "member 负责发布流水线运维。",
                    "origin": "extracted",
                }
            ],
        )
        retracted = self.mem.correct_role_memory(
            self.owner,
            self.project,
            self.member["id"],
            facet="role",
            domain="发版运维",
            retract=True,
        )
        self.assertTrue(retracted["retracted"])

        src2 = self.import_source("纪要提到 member 负责发版运维工作。")
        second = self.mem.record_role_memories(
            self.owner,
            self.project,
            src2,
            [
                {
                    "user_id": self.member["id"],
                    "facet": "role",
                    "domain": "发版运维",
                    "summary": "负责发版运维工作",
                    "quote": "纪要提到 member 负责发版运维工作。",
                    "origin": "extracted",
                }
            ],
        )
        self.assertEqual(second["created_role_ids"], [])
        self.assertEqual(len(second["skipped_user_override_ids"]), 1)
        with self.store.database.connect() as conn:
            active_count = conn.execute(
                "SELECT count(*) FROM project_role_memories WHERE user_id = ? AND status = 'active'",
                (self.member["id"],),
            ).fetchone()[0]
        self.assertEqual(active_count, 0)

    def test_blast_radius_excludes_expired_ttl_and_includes_depends_on_predicate_kind(self):
        base = self.import_source("总部办公地址为A座。")
        self.mem.record_assertions(
            self.owner,
            self.project,
            base,
            [{"subject": "总部办公地址", "relation": "current_address", "value": "A座", "quote": "总部办公地址为A座。"}],
        )
        expired_dep = self.import_source("临时展会指南依赖总部办公地址。")
        self.mem.record_assertions(
            self.owner,
            self.project,
            expired_dep,
            [
                {
                    "subject": "临时展会指南",
                    "relation": "depends_on",
                    "predicate_kind": "depends_on",
                    "object": "总部办公地址",
                    "value": "沿用总部办公地址",
                    "quote": "临时展会指南依赖总部办公地址。",
                    "valid_until": time() - 60,
                }
            ],
            valid_at=time() - 3600,
        )
        live_custom_rel_dep = self.import_source("供应商寄件规则引用总部办公地址。")
        self.mem.record_assertions(
            self.owner,
            self.project,
            live_custom_rel_dep,
            [
                {
                    "subject": "供应商寄件规则",
                    "relation": "references_policy",
                    "predicate_kind": "depends_on",
                    "object": "总部办公地址",
                    "value": "引用总部办公地址",
                    "quote": "供应商寄件规则引用总部办公地址。",
                }
            ],
        )
        with self.store.database.connect() as conn:
            impacts = self.gate.find_blast_radius_in_transaction(
                conn, self.owner, self.project, "project", "总部办公地址", "总部办公地址搬迁至B座。"
            )
        impact_ids = {row["source_id"] for row in impacts}
        self.assertNotIn(expired_dep, impact_ids)
        self.assertIn(live_custom_rel_dep, impact_ids)

    def test_idle_auto_approval_and_live_doc_polling_avoid_write_locks_when_clean(self):
        self.app.state.bot_settings.update(self.owner, self.team, autonomy_level="full_access")
        self.call(
            "POST",
            "/space/documents",
            body={"team_id": self.team, "title": "干净文档", "content": "无需治理的干净文档。", "tags": ["通用"]},
            expected=201,
        )
        self.drain()

        write_calls = []
        orig_connect = self.store.database.connect

        def spy_connect(*, write=False):
            if write:
                write_calls.append(True)
            return orig_connect(write=write)

        with patch.dict(
            os.environ,
            {"HARNESS_BOT_AUTOMATION_ENABLED": "1", "HARNESS_LIVE_DOC_AUTO_ENABLED": "1"},
        ):
            with patch.object(self.store.database, "connect", side_effect=spy_connect):
                self.assertFalse(self.gate.execute_auto_approvals_next())
                self.assertFalse(self.live_docs.process_idle_next())
        self.assertEqual(write_calls, [])

    def test_live_doc_auto_apply_guards_partial_coverage_and_destructive_truncation(self):
        long_body = (
            "档案保留7天。设备检查每3天一次。\n\n"
            + ("本章节详细说明了企业归档与设备巡检的操作规程、责任分工与验收标准，不得随意删减。\n" * 12)
        )
        self.assertGreaterEqual(len(long_body), 300)
        item = self.call(
            "POST",
            "/space/documents",
            body={"team_id": self.team, "title": "长篇SOP", "content": long_body, "tags": ["通用"]},
            expected=201,
        )
        self.drain()
        v1_sid = self.call("GET", f"/space/items/{item['id']}")["sourceIds"][0]
        self.mem.record_assertions(
            self.owner,
            self.project,
            v1_sid,
            [
                {"subject": "档案保留", "relation": "retention", "value": "7天", "quote": "档案保留7天。"},
                {"subject": "设备检查", "relation": "interval", "value": "3天", "quote": "设备检查每3天一次。"},
            ],
        )
        upd = self.import_source("档案保留14天。设备检查每5天一次。")
        self.mem.record_assertions(
            self.owner,
            self.project,
            upd,
            [
                {"subject": "档案保留", "relation": "retention", "value": "14天", "quote": "档案保留14天。"},
                {"subject": "设备检查", "relation": "interval", "value": "5天", "quote": "设备检查每5天一次。"},
            ],
        )
        self.app.state.bot_settings.update(self.owner, self.team, autonomy_level="full_access")

        # Case A: Partial superseded-edge coverage (only 1 of 2 edges applied) -> MUST fall back to auto_draft.
        self.model.handler = lambda _t, payload: {
            "summary": "仅同步第一条",
            "proposed_content": payload["original_content"].replace("7天", "14天"),
            "applied_edge_ids": [payload["updates"][0]["edge_id"]],
        }
        with patch.dict(
            os.environ,
            {"HARNESS_BOT_AUTOMATION_ENABLED": "1", "HARNESS_LIVE_DOC_AUTO_ENABLED": "1"},
        ):
            self.assertTrue(self.live_docs.process_idle_next())
        with self.store.database.connect() as conn:
            row = conn.execute("SELECT origin_mode, status FROM space_revision_drafts WHERE item_id = ?", (item["id"],)).fetchone()
        self.assertEqual(tuple(row), ("auto_draft", "draft"))

        # Clear draft to test Case B: All edges claimed, but long SOP truncated below 40% length -> MUST fall back to auto_draft.
        with self.store.database.connect(write=True) as conn:
            conn.execute("DELETE FROM space_revision_drafts WHERE item_id = ?", (item["id"],))
            conn.execute("DELETE FROM governance_doc_leases WHERE item_id = ?", (item["id"],))
        self.model.handler = lambda _t, payload: {
            "summary": "精简重写",
            "proposed_content": "档案保留14天，设备检查每5天一次。",
            "applied_edge_ids": [u["edge_id"] for u in payload["updates"]],
        }
        with patch.dict(
            os.environ,
            {"HARNESS_BOT_AUTOMATION_ENABLED": "1", "HARNESS_LIVE_DOC_AUTO_ENABLED": "1"},
        ):
            self.assertTrue(self.live_docs.process_idle_next())
        with self.store.database.connect() as conn:
            row2 = conn.execute("SELECT origin_mode, status FROM space_revision_drafts WHERE item_id = ?", (item["id"],)).fetchone()
        self.assertEqual(tuple(row2), ("auto_draft", "draft"))

    def test_chat_window_expire_unblocks_retired_projection_retry(self):
        room_id = self._create_room("重试解死锁群", self.project)
        self.app.state.group_answers.post_message(self.owner, room_id, "om_retire", "讨论预算口径。", "req-retire")
        while self.app.state.mixed.process_next():
            pass
        self.drain()

        with self.store.database.connect(write=True) as conn:
            row = conn.execute(
                """
                SELECT p.source_id, s.digest, w.attempts FROM room_messages m
                JOIN segments g ON g.container_id = m.container_id
                JOIN source_projections p ON p.segment_id = g.id
                JOIN sources s ON s.id = p.source_id
                JOIN write_intakes w ON w.source_id = p.source_id
                WHERE m.room_id = ?
                """,
                (room_id,),
            ).fetchone()
            win_id = uuid4().hex
            now = time()
            conn.execute(
                """
                INSERT INTO chat_topic_attempts
                (id, scope_key, team_id, project_id, room_id, visibility, sources_json, status, lease_token, started_at)
                VALUES (?, ?, ?, ?, ?, 'project', ?, 'failed', 'tok', ?)
                """,
                (
                    win_id,
                    f"{self.team}:{self.project}:{room_id}:project",
                    self.team,
                    self.project,
                    room_id,
                    json.dumps([{"source_id": row["source_id"], "source_digest": row["digest"], "attempts": row["attempts"]}]),
                    now - 10,
                ),
            )
            conn.execute(
                "INSERT INTO chat_window_retries(window_id, requested_by, requested_at, status) VALUES (?, ?, ?, 'queued')",
                (win_id, self.owner["id"], now - 5),
            )
            # Retire the projection while the retry reservation is queued.
            conn.execute("UPDATE source_projections SET retired = 1 WHERE source_id = ?", (row["source_id"],))

            windows = ChatWindows(self.store, self.app.state.reviews, time)
            expired_count = windows.expire(conn)
            retry_state = conn.execute(
                "SELECT status, error FROM chat_window_retries WHERE window_id = ?",
                (win_id,),
            ).fetchone()
            intake_state = conn.execute(
                "SELECT status, error FROM write_intakes WHERE source_id = ?",
                (row["source_id"],),
            ).fetchone()

        self.assertEqual(expired_count, 1)
        self.assertEqual(tuple(retry_state), ("failed", "write_retry_input_changed"))
        self.assertEqual(tuple(intake_state), ("failed", "write_retry_input_changed"))

    def test_parse_json_text_strips_deepseek_json_object_echo(self):
        self.assertEqual(
            ChatModel._parse_json_text('{"type": "json_object", "action": "review", "claims": []}'),
            {"action": "review", "claims": []},
        )
        # Preserve bare echo so downstream schema validators reject empty responses.
        self.assertEqual(ChatModel._parse_json_text('{"type": "json_object"}'), {"type": "json_object"})
        # Preserve legitimate non-echo "type" fields.
        self.assertEqual(
            ChatModel._parse_json_text('{"type": "policy", "value": "14天"}'),
            {"type": "policy", "value": "14天"},
        )


if __name__ == "__main__":
    unittest.main()
