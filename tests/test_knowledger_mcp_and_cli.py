"""TDD suite for Knowledger: Scoped Tokens, Split-Flow Device Auth, 4 MCP tools, and stateless CLI."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
from time import time
import unittest
from uuid import uuid4

from fastapi.testclient import TestClient

from harness.backend import create_app
from harness.qa.providers import ToolCallItem, ToolTurnResult


class _KeywordEmbedder:
    name = "knowledger-fixture-bge"
    _VOCAB = (
        ("618", "上线", "日期", "排期", "2026-01-05", "2026-01-15"),
        ("预算", "上限", "50万", "80万", "金额"),
        ("底价", "机密", "7777", "成本"),
        ("并购", "估值", "99999", "beta"),
        ("发版", "运维", "李明", "负责"),
    )

    def embed(self, texts):
        out = []
        for text in texts:
            low = (text or "").casefold()
            vec = [0.05] * len(self._VOCAB)
            for idx, group in enumerate(self._VOCAB):
                vec[idx] += float(sum(1 for tok in group if tok in low))
            out.append(vec)
        return out


class _StubQAModel:
    name = "knowledger-stub-qa-model"

    def __init__(self) -> None:
        self.default_project_id: str = ""

    def complete(self, task, payload, **kwargs):
        out, _ = self.complete_json(task, "", payload, **kwargs)
        return out

    def complete_json(self, task, instructions, data, **kwargs):
        if task == "compile_space_revision":
            updates = data.get("updates") or []
            applied = [u["edge_id"] for u in updates if u.get("edge_id")]
            return {
                "summary": "同步最新决议：上线日期更新为 2026-01-15，预算上限更新为 80万。",
                "proposed_content": "618上线日期为 2026-01-15，预算上限为 80万。发版运维由李明负责。",
                "applied_edge_ids": applied,
            }, {"total_tokens": 60}
        if task in ("route", "interpret"):
            pids = data.get("selected_project_ids") or [p["id"] for p in data.get("project_catalog", [])]
            return {"action": "search", "project_ids": pids, "query": data.get("question", "")}, {"total_tokens": 20}
        if task == "respond":
            evidence = data.get("evidence") or []
            if not evidence:
                return {
                    "status": "insufficient_evidence",
                    "answer": "当前授权范围内未找到足够依据。",
                    "citation_ids": [],
                    "core_answer_supported": False,
                }, {"total_tokens": 30}
            first = evidence[0]
            return {
                "status": "answered",
                "answer": "根据最新资料，618上线日期为 2026-01-15，预算上限为 80万。",
                "citation_ids": [first["id"]],
                "core_answer_supported": True,
            }, {"total_tokens": 50}
        return {}, {"total_tokens": 10}

    def complete_with_tools(self, task, messages, tools=None, **kwargs):
        # Grounded two-step tool loop stub when HARNESS_AGENT_LOOP=1 is active.
        has_tool_obs = any(m.get("role") == "tool" for m in (messages or []))
        if not has_tool_obs and self.default_project_id:
            return ToolTurnResult(
                content="",
                tool_calls=(
                    ToolCallItem(
                        id="tc_knw_1",
                        name="search_knowledge",
                        arguments=json.dumps(
                            {"query": "618上线日期 预算上限", "project_ids": [self.default_project_id]},
                            ensure_ascii=False,
                        ),
                    ),
                ),
                finish_reason="tool_calls",
                usage={"prompt_tokens": 30, "completion_tokens": 15, "total_tokens": 45},
            )
        return ToolTurnResult(
            content="根据最新决议，618上线日期为 2026-01-15，预算上限为 80万 [E1]。",
            tool_calls=(),
            finish_reason="stop",
            usage={"prompt_tokens": 40, "completion_tokens": 25, "total_tokens": 65},
        )


class KnowledgerMCPAndCLITDDTests(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.now = time() - 3600.0
        self.qa_model = _StubQAModel()
        self.app = create_app(self.root, qa_model=self.qa_model, embedder=_KeywordEmbedder(), rate_limit=10000)
        self.client = self.enterContext(TestClient(self.app))
        self.store = self.app.state.store
        self.qa = self.app.state.qa
        self.mem = self.app.state.operating_memory
        self.mem.clock = self._clock

        self.owner = self.store.bootstrap_admin("owner@knw.test", "StrongPass123!")
        self.member = self.store.create_user("member@knw.test", "StrongPass123!")
        self.outsider = self.store.create_user("outsider@knw.test", "StrongPass123!")
        self.owner_session = self.store.login("owner@knw.test", "StrongPass123!")
        self.member_session = self.store.login("member@knw.test", "StrongPass123!")
        self.outsider_session = self.store.login("outsider@knw.test", "StrongPass123!")

        team_res = self.client.post(
            "/api/v1/teams",
            headers={"Authorization": f"Bearer {self.owner_session}"},
            json={"name": "Knowledger 测试团队"},
        )
        self.assertEqual(team_res.status_code, 201)
        self.team = team_res.json()
        self.team_id = self.team["id"]
        self.client.post(
            "/api/v1/teams/join",
            headers={"Authorization": f"Bearer {self.member_session}"},
            json={"invite_code": self.team["inviteCode"]},
        )

        proj_a = self.client.post(
            f"/api/v1/teams/{self.team_id}/projects",
            headers={"Authorization": f"Bearer {self.owner_session}"},
            json={
                "name": "618大促上线",
                "bound_group_ids": ["grp_618"],
                "new_external_groups": [{
                    "id": "grp_618", "platform": "internal", "platformLabel": "内部",
                    "groupName": "618群", "isMultiProject": False,
                }],
            },
        ).json()
        proj_b = self.client.post(
            f"/api/v1/teams/{self.team_id}/projects",
            headers={"Authorization": f"Bearer {self.owner_session}"},
            json={
                "name": "机密并购项目",
                "bound_group_ids": ["grp_secret"],
                "new_external_groups": [{
                    "id": "grp_secret", "platform": "internal", "platformLabel": "内部",
                    "groupName": "并购群", "isMultiProject": False,
                }],
            },
        ).json()
        self.proj_a = proj_a["id"]
        self.proj_b = proj_b["id"]
        self.qa_model.default_project_id = self.proj_a
        self.proj_names = {self.proj_a: "618大促上线", self.proj_b: "机密并购项目"}

        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'owner')", (self.owner["id"], self.proj_a))
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'member')", (self.member["id"], self.proj_a))
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'owner')", (self.owner["id"], self.proj_b))
        self.store.cache.invalidate()

        # Seed Space documents and bi-temporal superseding rules + role memory.
        self.src_old = self._add_space_doc(
            self.proj_a,
            "618方案.md",
            "618上线日期为 2026-01-05，预算上限为 50万。发版运维由李明负责。",
        )
        self.mem.record_assertions(
            self.owner,
            self.proj_a,
            self.src_old["source_id"],
            [
                {
                    "subject": "618上线日期",
                    "subject_type": "schedule",
                    "relation": "launch_date",
                    "value": "2026-01-05",
                    "quote": "618上线日期为 2026-01-05",
                },
                {
                    "subject": "618预算上限",
                    "subject_type": "metric",
                    "relation": "budget_cap",
                    "value": "50万",
                    "quote": "预算上限为 50万",
                },
            ],
        )
        self.mem.record_role_memories(
            self.owner,
            self.proj_a,
            self.src_old["source_id"],
            [
                {
                    "user_id": self.member["id"],
                    "facet": "role",
                    "domain": "发版运维",
                    "summary": "李明负责618发版窗口与回滚预案。",
                    "quote": "发版运维由李明负责。",
                }
            ],
        )

        self.now += 120.0
        self.src_new = self._add_space_doc(
            self.proj_a,
            "周会决议.md",
            "最新决议：618上线日期已调整为 2026-01-15，预算上限调整为 80万。",
        )
        self.mem.record_assertions(
            self.owner,
            self.proj_a,
            self.src_new["source_id"],
            [
                {
                    "subject": "618上线日期",
                    "subject_type": "schedule",
                    "relation": "launch_date",
                    "value": "2026-01-15",
                    "quote": "618上线日期已调整为 2026-01-15",
                },
                {
                    "subject": "618预算上限",
                    "subject_type": "metric",
                    "relation": "budget_cap",
                    "value": "80万",
                    "quote": "预算上限调整为 80万",
                },
            ],
        )

        # Owners-only confidential source in proj_a + separate project proj_b doc.
        self.src_owners = self.store.queue_import(
            self.owner, self.proj_a, "底价机密.md", "内部底价 7777 元，仅 Owner 可见。", [], "owners", uuid4().hex
        )
        self.src_b = self._add_space_doc(self.proj_b, "并购报价.md", "机密并购估值 99999 万。")
        while self.store.process_next():
            pass
        while self.qa.retriever.index_next():
            pass

    def _clock(self) -> float:
        return self.now

    def _add_space_doc(self, project_id: str, title: str, content: str) -> dict:
        res = self.client.post(
            "/api/v1/space/documents",
            headers={"Authorization": f"Bearer {self.owner_session}"},
            json={
                "team_id": self.team_id,
                "title": title,
                "content": content,
                "tags": [self.proj_names[project_id]],
            },
        )
        self.assertIn(res.status_code, (200, 201), res.text)
        item = res.json()
        while self.store.process_next():
            pass
        while self.qa.retriever.index_next():
            pass
        with self.store.database.connect() as conn:
            row = conn.execute(
                "SELECT source_id FROM space_sources WHERE item_id = ? ORDER BY version DESC LIMIT 1",
                (item["id"],),
            ).fetchone()
        return {"item_id": item["id"], "source_id": row["source_id"], "title": title}

    def test_split_flow_device_auth_and_scoped_token_lifecycle(self):
        # Step 1: Split-Flow start (unauthenticated CLI initiates device code).
        start = self.client.post(
            "/api/v1/knowledger/auth/device/start",
            json={"domain": "all", "label": "ppt-agent-cli"},
        )
        self.assertEqual(start.status_code, 200, start.text)
        body = start.json()
        self.assertTrue(body["ok"])
        data = body["data"]
        device_code = data["device_code"]
        user_code = data["user_code"]
        self.assertTrue(device_code)
        self.assertTrue(user_code)
        self.assertIn("verification_url", data)
        self.assertEqual(set(data["scopes"]), {"qa:read", "brief:read", "space:read", "governance:read"})

        # Step 2: Polling before approval returns non-blocking authorization_pending.
        pending = self.client.post(
            "/api/v1/knowledger/auth/device/token",
            json={"device_code": device_code},
        )
        self.assertEqual(pending.status_code, 202, pending.text)
        self.assertEqual(pending.json()["data"]["status"], "authorization_pending")

        # Step 3: Member approves device code via authenticated session, restricting scope to proj_a.
        approve = self.client.post(
            "/api/v1/knowledger/auth/device/approve",
            headers={"Authorization": f"Bearer {self.member_session}"},
            json={"user_code": user_code, "team_id": self.team_id, "project_ids": [self.proj_a]},
        )
        self.assertEqual(approve.status_code, 200, approve.text)
        self.assertTrue(approve.json()["ok"])

        # Step 4: Exchange device_code -> issues knw_ scoped token once.
        exchanged = self.client.post(
            "/api/v1/knowledger/auth/device/token",
            json={"device_code": device_code},
        )
        self.assertEqual(exchanged.status_code, 200, exchanged.text)
        ex_data = exchanged.json()["data"]
        self.assertEqual(ex_data["status"], "approved")
        token = ex_data["access_token"]
        self.assertTrue(token.startswith("knw_"))

        # Replay of consumed device_code MUST fail.
        replay = self.client.post(
            "/api/v1/knowledger/auth/device/token",
            json={"device_code": device_code},
        )
        self.assertEqual(replay.status_code, 400)

        # Plaintext token MUST NEVER be stored in SQLite.
        with self.store.database.connect() as conn:
            rows = conn.execute("SELECT * FROM knowledger_tokens").fetchall()
        self.assertEqual(len(rows), 1)
        for col in rows[0].keys():
            self.assertNotEqual(str(rows[0][col]), token)

        # whoami verifies identity, scopes, and live effective projects.
        who = self.client.get(
            "/api/v1/knowledger/auth/whoami",
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(who.status_code, 200, who.text)
        who_data = who.json()["data"]
        self.assertTrue(who_data["verified"])
        self.assertEqual(who_data["identity"], "user")
        self.assertEqual(who_data["user"]["email"], "member@knw.test")
        self.assertEqual(who_data["effective_project_ids"], [self.proj_a])

        # Logout revokes token immediately.
        out = self.client.post(
            "/api/v1/knowledger/auth/logout",
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(out.status_code, 200, out.text)
        self.assertTrue(out.json()["data"]["loggedOut"])
        self.assertEqual(
            self.client.get(
                "/api/v1/knowledger/auth/whoami",
                headers={"Authorization": f"Bearer {token}"},
            ).status_code,
            401,
        )

    def test_dynamic_acl_intersection_and_instant_revocation_for_scoped_tokens(self):
        # Member cannot mint token for unauthorized proj_b.
        forged = self.client.post(
            "/api/v1/knowledger/auth/tokens",
            headers={"Authorization": f"Bearer {self.member_session}"},
            json={"label": "forged", "scopes": ["space:read"], "project_ids": [self.proj_b]},
        )
        self.assertIn(forged.status_code, (403, 404))

        # Owner mints token explicitly narrowed to [proj_a] only (even though owner can access proj_b!).
        narrow = self.client.post(
            "/api/v1/knowledger/auth/tokens",
            headers={"Authorization": f"Bearer {self.owner_session}"},
            json={"label": "alpha-only-ppt", "scopes": ["space:read", "brief:read"], "project_ids": [self.proj_a]},
        )
        self.assertEqual(narrow.status_code, 201, narrow.text)
        narrow_tok = narrow.json()["data"]["access_token"]

        files_res = self.client.get(
            "/api/v1/knowledger/space/files",
            headers={"Authorization": f"Bearer {narrow_tok}"},
        )
        self.assertEqual(files_res.status_code, 200, files_res.text)
        titles = {f["title"] for f in files_res.json()["data"]["files"]}
        self.assertIn("618方案.md", titles)
        self.assertNotIn("并购报价.md", titles)

        # Direct read of proj_b file with alpha-only token MUST be blocked (404 zero leak).
        blocked_b = self.client.get(
            f"/api/v1/knowledger/space/files/{self.src_b['item_id']}",
            headers={"Authorization": f"Bearer {narrow_tok}"},
        )
        self.assertEqual(blocked_b.status_code, 404)

        # Member mints token for [proj_a], then loses proj_a membership (Feishu group removal) -> 0-latency revocation!
        mem_tok_res = self.client.post(
            "/api/v1/knowledger/auth/tokens",
            headers={"Authorization": f"Bearer {self.member_session}"},
            json={"label": "member-ppt", "scopes": ["space:read", "brief:read"], "project_ids": [self.proj_a]},
        )
        self.assertEqual(mem_tok_res.status_code, 201, mem_tok_res.text)
        mem_tok = mem_tok_res.json()["data"]["access_token"]

        ok_read = self.client.get(
            f"/api/v1/knowledger/space/files/{self.src_new['item_id']}",
            headers={"Authorization": f"Bearer {mem_tok}"},
        )
        self.assertEqual(ok_read.status_code, 200, ok_read.text)

        # Revoke membership in live DB.
        with self.store.database.connect(write=True) as conn:
            conn.execute("DELETE FROM memberships WHERE user_id = ? AND project_id = ?", (self.member["id"], self.proj_a))
        self.store.cache.invalidate()

        revoked_read = self.client.get(
            f"/api/v1/knowledger/space/files/{self.src_new['item_id']}",
            headers={"Authorization": f"Bearer {mem_tok}"},
        )
        self.assertEqual(revoked_read.status_code, 404)
        revoked_list = self.client.get(
            "/api/v1/knowledger/space/files",
            headers={"Authorization": f"Bearer {mem_tok}"},
        )
        self.assertEqual(revoked_list.status_code, 200)
        self.assertEqual(revoked_list.json()["data"]["files"], [])

    def test_missing_scope_returns_lark_style_hint_on_rest_and_mcp(self):
        qa_only_res = self.client.post(
            "/api/v1/knowledger/auth/tokens",
            headers={"Authorization": f"Bearer {self.member_session}"},
            json={"label": "qa-only", "scopes": ["qa:read"], "project_ids": [self.proj_a]},
        )
        self.assertEqual(qa_only_res.status_code, 201, qa_only_res.text)
        qa_tok = qa_only_res.json()["data"]["access_token"]

        # REST missing scope contract.
        rest_denied = self.client.get(
            "/api/v1/knowledger/space/files",
            headers={"Authorization": f"Bearer {qa_tok}"},
        )
        self.assertEqual(rest_denied.status_code, 403, rest_denied.text)
        err = rest_denied.json()["error"]
        self.assertEqual(err["code"], "missing_scope")
        self.assertEqual(err["missing_scopes"], ["space:read"])
        self.assertIn("knowledger auth login --scope space:read", err["hint"])

        # MCP tools/list hides space tools when token lacks space:read.
        listed = self.client.post(
            "/api/v1/mcp",
            headers={"Authorization": f"Bearer {qa_tok}"},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
        self.assertEqual(listed.status_code, 200, listed.text)
        tool_names = {t["name"] for t in listed.json()["result"]["tools"]}
        self.assertIn("ask_verified_knowledge", tool_names)
        self.assertNotIn("list_space_files", tool_names)
        self.assertNotIn("get_verified_brief", tool_names)

        # Direct MCP tools/call returns structured missing_scope + hint.
        called = self.client.post(
            "/api/v1/mcp",
            headers={"Authorization": f"Bearer {qa_tok}"},
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "list_space_files", "arguments": {}},
            },
        )
        self.assertEqual(called.status_code, 200, called.text)
        res = called.json()["result"]
        self.assertTrue(res["isError"])
        sc = res["structuredContent"]
        self.assertEqual(sc["error_code"], "missing_scope")
        self.assertEqual(sc["missing_scopes"], ["space:read"])
        self.assertIn("knowledger auth login --scope space:read", sc["hint"])

    def test_mcp_four_knowledger_tools_verified_brief_space_freshness_qa_and_audit(self):
        tok = self.client.post(
            "/api/v1/knowledger/auth/tokens",
            headers={"Authorization": f"Bearer {self.member_session}"},
            json={
                "label": "member-ppt-agent",
                "scopes": ["qa:read", "brief:read", "space:read", "governance:read"],
                "project_ids": [self.proj_a],
            },
        ).json()["data"]["access_token"]

        # 1. MCP tools/list exposes all 4 Knowledger capabilities.
        listed = self.client.post(
            "/api/v1/mcp",
            headers={"Authorization": f"Bearer {tok}"},
            json={"jsonrpc": "2.0", "id": 10, "method": "tools/list"},
        ).json()["result"]["tools"]
        names = {t["name"] for t in listed}
        for required in ("ask_verified_knowledge", "get_verified_brief", "list_space_files", "read_space_file"):
            self.assertIn(required, names)

        # 2. get_verified_brief returns active facts + superseded_traps + stakeholders, ZERO owners/proj_b leak!
        brief_call = self.client.post(
            "/api/v1/mcp",
            headers={"Authorization": f"Bearer {tok}"},
            json={
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {"name": "get_verified_brief", "arguments": {"topic": "618上线日期与预算上限", "project_ids": [self.proj_a]}},
            },
        ).json()["result"]
        self.assertFalse(brief_call["isError"], brief_call)
        brief = brief_call["structuredContent"]
        self.assertEqual(brief["status"], "ready")
        raw_dump = json.dumps(brief, ensure_ascii=False)
        self.assertIn("2026-01-15", raw_dump)
        self.assertIn("80万", raw_dump)
        self.assertNotIn("7777", raw_dump)
        self.assertNotIn("99999", raw_dump)
        self.assertTrue(brief["superseded_traps"], f"Expected superseded_traps in {brief}")
        traps_dump = json.dumps(brief["superseded_traps"], ensure_ascii=False)
        self.assertIn("2026-01-05", traps_dump)
        self.assertTrue(any(s["domain"] == "发版运维" for s in brief["stakeholders"]))
        self.assertTrue(brief["evidence_catalog"])

        # 3. list_space_files tags old doc as superseded and new doc as fresh.
        list_call = self.client.post(
            "/api/v1/mcp",
            headers={"Authorization": f"Bearer {tok}"},
            json={
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {"name": "list_space_files", "arguments": {"project_ids": [self.proj_a]}},
            },
        ).json()["result"]
        self.assertFalse(list_call["isError"], list_call)
        by_title = {f["title"]: f for f in list_call["structuredContent"]["files"]}
        self.assertEqual(by_title["618方案.md"]["governance_status"], "superseded")
        self.assertEqual(by_title["周会决议.md"]["governance_status"], "fresh")
        self.assertNotIn("底价机密.md", by_title)
        self.assertNotIn("并购报价.md", by_title)

        # 4. read_space_file returns content + governance_warnings for superseded doc.
        read_call = self.client.post(
            "/api/v1/mcp",
            headers={"Authorization": f"Bearer {tok}"},
            json={
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {"name": "read_space_file", "arguments": {"item_id": self.src_old["item_id"], "max_chars": 500}},
            },
        ).json()["result"]
        self.assertFalse(read_call["isError"], read_call)
        doc_payload = read_call["structuredContent"]
        self.assertIn("2026-01-05", doc_payload["content"])
        self.assertEqual(doc_payload["governance_status"], "superseded")
        self.assertTrue(doc_payload["governance_warnings"])

        # 5. ask_verified_knowledge succeeds and records audit trail.
        ask_call = self.client.post(
            "/api/v1/mcp",
            headers={"Authorization": f"Bearer {tok}"},
            json={
                "jsonrpc": "2.0",
                "id": 14,
                "method": "tools/call",
                "params": {"name": "ask_verified_knowledge", "arguments": {"question": "618上线日期和预算是多少？", "project_ids": [self.proj_a]}},
            },
        ).json()["result"]
        self.assertFalse(ask_call["isError"], ask_call)
        self.assertIn("2026-01-15", ask_call["structuredContent"]["answer"])

        # 6. Audit logs record external agent calls cleanly with zero secret leak.
        audit_res = self.client.get(
            "/api/v1/knowledger/audit",
            headers={"Authorization": f"Bearer {self.member_session}"},
        )
        self.assertEqual(audit_res.status_code, 200, audit_res.text)
        logs = audit_res.json()["data"]["logs"]
        logged_tools = {entry["tool_name"] for entry in logs}
        self.assertTrue({"get_verified_brief", "list_space_files", "read_space_file", "ask_verified_knowledge"}.issubset(logged_tools))
        self.assertNotIn(tok, json.dumps(logs))

    def test_knowledger_cli_split_flow_zero_local_db_and_0600_creds(self):
        from knowledger_cli.cli import main as cli_main

        cfg_dir = self.root / "cli-home"

        def _run_cli(argv: list[str]) -> tuple[int, dict]:
            out = io.StringIO()
            err = io.StringIO()
            prev = os.environ.get("KNOWLEDGER_CONFIG_DIR")
            os.environ["KNOWLEDGER_CONFIG_DIR"] = str(cfg_dir)
            try:
                rc = cli_main(argv, http_client=self.client, stdout=out, stderr=err)
            finally:
                if prev is None:
                    os.environ.pop("KNOWLEDGER_CONFIG_DIR", None)
                else:
                    os.environ["KNOWLEDGER_CONFIG_DIR"] = prev
            raw = out.getvalue().strip()
            self.assertTrue(raw, f"Empty CLI stdout (rc={rc}, stderr={err.getvalue()})")
            return rc, json.loads(raw)

        # 1. Split-Flow login step 1 (--no-wait --json).
        rc1, res1 = _run_cli(["auth", "login", "--server", "http://testserver", "--domain", "all", "--no-wait", "--json"])
        self.assertEqual(rc1, 0, res1)
        self.assertTrue(res1["ok"])
        dev_code = res1["data"]["device_code"]
        user_code = res1["data"]["user_code"]

        # Approve on backend as member.
        ap = self.client.post(
            "/api/v1/knowledger/auth/device/approve",
            headers={"Authorization": f"Bearer {self.member_session}"},
            json={"user_code": user_code, "team_id": self.team_id, "project_ids": [self.proj_a]},
        )
        self.assertEqual(ap.status_code, 200)

        # 2. Split-Flow login step 2 (--device-code).
        rc2, res2 = _run_cli(["auth", "login", "--server", "http://testserver", "--device-code", dev_code, "--json"])
        self.assertEqual(rc2, 0, res2)
        self.assertTrue(res2["ok"])
        # Raw access token MUST NEVER be echoed to CLI stdout!
        self.assertNotIn("knw_", json.dumps(res2))

        creds_path = cfg_dir / "credentials.json"
        self.assertTrue(creds_path.exists())
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE(creds_path.stat().st_mode), 0o600)

        # 3. whoami / auth status / brief / space list / space read / ask.
        rc3, who = _run_cli(["whoami", "--json"])
        self.assertEqual(rc3, 0, who)
        self.assertEqual(who["data"]["user"]["email"], "member@knw.test")

        rc4, br = _run_cli(["brief", "618上线日期与预算", "--project", self.proj_a, "--json"])
        self.assertEqual(rc4, 0, br)
        self.assertIn("2026-01-15", json.dumps(br, ensure_ascii=False))
        self.assertTrue(br["data"]["superseded_traps"])

        rc5, fl = _run_cli(["space", "list", "--project", self.proj_a, "--json"])
        self.assertEqual(rc5, 0, fl)
        self.assertTrue(any(f["title"] == "618方案.md" for f in fl["data"]["files"]))

        rc6, rd = _run_cli(["space", "read", self.src_old["item_id"], "--max-chars", "400", "--json"])
        self.assertEqual(rc6, 0, rd)
        self.assertEqual(rd["data"]["governance_status"], "superseded")

        # Verify ZERO local SQLite/business DB files created in CLI config dir!
        self.assertEqual(list(cfg_dir.rglob("*.sqlite*")), [])

        # 4. Logout deletes credentials and revokes server token.
        rc7, lo = _run_cli(["auth", "logout", "--json"])
        self.assertEqual(rc7, 0, lo)
        self.assertTrue(lo["data"]["loggedOut"])
        self.assertFalse(creds_path.exists())

    def test_knowledger_skill_pack_exists_and_enforces_security_contracts(self):
        root = Path(__file__).resolve().parent.parent / "skills" / "knowledger"
        expected = {
            "knowledger": ("knowledger", "auth login", "superseded_traps", "纯只读"),
            "knowledger-shared": ("knowledger", "auth login", "纯只读"),
            "knowledger-qa": ("knowledger ask", "[E"),
            "knowledger-brief": ("knowledger brief", "superseded_traps"),
            "knowledger-space": ("knowledger space", "governance_status"),
        }
        for folder, keywords in expected.items():
            skill_file = root / folder / "SKILL.md"
            self.assertTrue(skill_file.is_file(), f"Missing skill file: {skill_file}")
            text = skill_file.read_text(encoding="utf-8")
            self.assertTrue(text.startswith("---\n"), f"Missing YAML frontmatter in {skill_file}")
            self.assertIn(f"name: {folder}", text)
            for kw in keywords:
                self.assertIn(kw, text, f"Missing '{kw}' in {skill_file}")

    def test_knowledger_mcp_alias_cli_pat_ask_stale_audit_and_loop_isolation(self):
        from harness.agent.tools import ToolContext, build_default_tool_registry
        from knowledger_cli.cli import main as cli_main

        # 1. Internal AgentLoop list_specs MUST NOT expose the 4 Knowledger MCP-only tools.
        reg = build_default_tool_registry()
        with self.store.database.connect() as conn:
            rev = self.store.database.revision(conn)
        loop_ctx = ToolContext(store=self.store, retriever=self.qa.retriever, actor=self.member, snapshot=(rev, self.now))
        loop_names = {s.name for s in reg.list_specs(loop_ctx)}
        for mcp_only in ("ask_verified_knowledge", "get_verified_brief", "list_space_files", "read_space_file"):
            self.assertNotIn(mcp_only, loop_names)

        # 2. Mint scoped PAT & verify /api/v1/knowledger/mcp alias works identically to /api/v1/mcp.
        tok = self.client.post(
            "/api/v1/knowledger/auth/tokens",
            headers={"Authorization": f"Bearer {self.member_session}"},
            json={
                "label": "pat-alias-test",
                "domain": "all",
                "project_ids": [self.proj_a],
            },
        ).json()["data"]["access_token"]

        alias_init = self.client.post(
            "/api/v1/knowledger/mcp",
            headers={"Authorization": f"Bearer {tok}"},
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
        )
        self.assertEqual(alias_init.status_code, 200, alias_init.text)
        alias_brief = self.client.post(
            "/api/v1/knowledger/mcp",
            headers={"Authorization": f"Bearer {tok}"},
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "get_verified_brief", "arguments": {"topic": "618上线日期"}},
            },
        )
        self.assertEqual(alias_brief.status_code, 200, alias_brief.text)
        self.assertFalse(alias_brief.json()["result"]["isError"])

        # 3. Direct PAT import + ask + governance stale + auth status --verify + audit via CLI.
        cfg_dir = self.root / "cli-pat"

        def _run_cli(argv: list[str]) -> tuple[int, dict]:
            out = io.StringIO()
            err = io.StringIO()
            prev = os.environ.get("KNOWLEDGER_CONFIG_DIR")
            os.environ["KNOWLEDGER_CONFIG_DIR"] = str(cfg_dir)
            try:
                rc = cli_main(argv, http_client=self.client, stdout=out, stderr=err)
            finally:
                if prev is None:
                    os.environ.pop("KNOWLEDGER_CONFIG_DIR", None)
                else:
                    os.environ["KNOWLEDGER_CONFIG_DIR"] = prev
            return rc, json.loads(out.getvalue().strip())

        rc_in, res_in = _run_cli(["auth", "login", "--server", "http://testserver", "--token", tok, "--json"])
        self.assertEqual(rc_in, 0, res_in)
        self.assertNotIn("knw_", json.dumps(res_in))

        rc_st, res_st = _run_cli(["auth", "status", "--verify", "--json"])
        self.assertEqual(rc_st, 0, res_st)
        self.assertTrue(res_st["data"]["verified"])
        self.assertNotIn("knw_", json.dumps(res_st))

        rc_ask, res_ask = _run_cli(["ask", "618上线日期和预算是多少？", "--project", self.proj_a, "--json"])
        self.assertEqual(rc_ask, 0, res_ask)
        self.assertIn("2026-01-15", res_ask["data"]["answer"])

        rc_stale, res_stale = _run_cli(["governance", "stale", "--project", self.proj_a, "--json"])
        self.assertEqual(rc_stale, 0, res_stale)
        self.assertTrue(any(d["title"] == "618方案.md" for d in res_stale["data"]["documents"]))

        rc_audit, res_audit = _run_cli(["audit", "--limit", "20", "--json"])
        self.assertEqual(rc_audit, 0, res_audit)
        self.assertGreaterEqual(len(res_audit["data"]["logs"]), 2)
        self.assertNotIn(tok, json.dumps(res_audit))

    def test_device_verify_browser_page_and_device_info_preview(self):
        start = self.client.post(
            "/api/v1/knowledger/auth/device/start",
            json={"domain": "all", "label": "codex-demo-cli"},
        )
        self.assertEqual(start.status_code, 200, start.text)
        data = start.json()["data"]
        user_code = data["user_code"]
        device_code = data["device_code"]
        self.assertIn(f"/api/v1/knowledger/auth/verify?code={user_code}", data["verification_url"])

        # Built-in browser confirmation page renders cleanly and never leaks device_code.
        page = self.client.get(f"/api/v1/knowledger/auth/verify?code={user_code}")
        self.assertEqual(page.status_code, 200)
        self.assertIn("text/html", page.headers.get("content-type", ""))
        self.assertIn("Knowledger", page.text)
        self.assertIn("/api/v1/knowledger/auth/device/approve", page.text)
        self.assertNotIn(device_code, page.text)

        # Public preview endpoint shows pending status, label, scopes (no secret device_code).
        info = self.client.get(f"/api/v1/knowledger/auth/device/info?user_code={user_code}")
        self.assertEqual(info.status_code, 200, info.text)
        info_data = info.json()["data"]
        self.assertEqual(info_data["status"], "pending")
        self.assertEqual(info_data["label"], "codex-demo-cli")
        self.assertIn("qa:read", info_data["scopes"])
        self.assertNotIn(device_code, json.dumps(info_data))

        # After browser/session approval, preview reflects approved.
        ap = self.client.post(
            "/api/v1/knowledger/auth/device/approve",
            headers={"Authorization": f"Bearer {self.member_session}"},
            json={"user_code": user_code, "project_ids": [self.proj_a], "approve": True},
        )
        self.assertEqual(ap.status_code, 200, ap.text)
        info2 = self.client.get(f"/api/v1/knowledger/auth/device/info?user_code={user_code}")
        self.assertEqual(info2.status_code, 200)
        self.assertEqual(info2.json()["data"]["status"], "approved")

    def test_external_knowledger_and_mcp_are_strictly_read_only(self):
        from unittest.mock import patch

        # 1. proposal:write scope is rejected on both scoped token issuance and device auth start.
        bad_tok = self.client.post(
            "/api/v1/knowledger/auth/tokens",
            headers={"Authorization": f"Bearer {self.owner_session}"},
            json={"label": "write-attempt", "scopes": ["proposal:write"], "project_ids": [self.proj_a]},
        )
        self.assertEqual(bad_tok.status_code, 422, bad_tok.text)
        self.assertEqual(bad_tok.json()["error"]["code"], "invalid_scope")

        bad_dev = self.client.post(
            "/api/v1/knowledger/auth/device/start",
            json={"scopes": ["proposal:write"], "label": "write-dev"},
        )
        self.assertEqual(bad_dev.status_code, 422, bad_dev.text)
        self.assertEqual(bad_dev.json()["error"]["code"], "invalid_scope")

        # 2. No external governance/propose write endpoint exists.
        owner_tok = self.client.post(
            "/api/v1/knowledger/auth/tokens",
            headers={"Authorization": f"Bearer {self.owner_session}"},
            json={"label": "owner-ro", "domain": "all", "project_ids": [self.proj_a]},
        ).json()["data"]["access_token"]
        gone = self.client.post(
            "/api/v1/knowledger/governance/propose",
            headers={"Authorization": f"Bearer {owner_tok}"},
            json={"item_id": self.src_old["item_id"], "reason": "should-not-exist"},
        )
        self.assertEqual(gone.status_code, 404)

        # 3. External MCP NEVER exposes write tools even for Owner with env/header opt-ins.
        with patch.dict(os.environ, {"HARNESS_MCP_WRITE_TOOLS": "1"}):
            for endpoint in ("/api/v1/mcp", "/api/v1/knowledger/mcp"):
                listed = self.client.post(
                    endpoint,
                    headers={
                        "Authorization": f"Bearer {owner_tok}",
                        "X-MCP-Allow-Write": "true",
                    },
                    json={"jsonrpc": "2.0", "id": 31, "method": "tools/list"},
                ).json()["result"]["tools"]
                names = {t["name"] for t in listed}
                self.assertNotIn("propose_doc_revision", names)
                self.assertTrue(all(t["annotations"]["readOnlyHint"] is True for t in listed))

                blocked_call = self.client.post(
                    endpoint,
                    headers={
                        "Authorization": f"Bearer {owner_tok}",
                        "X-MCP-Allow-Write": "true",
                    },
                    json={
                        "jsonrpc": "2.0",
                        "id": 32,
                        "method": "tools/call",
                        "params": {"name": "propose_doc_revision", "arguments": {"item_id": self.src_old["item_id"]}},
                    },
                ).json()["result"]
                self.assertTrue(blocked_call["isError"])
                self.assertEqual(blocked_call["structuredContent"]["error_code"], "unknown_tool")

    def test_get_verified_brief_relevance_ranking_1hop_bridge_and_non_empty_titles(self):
        # Seed a 2-hop chain: 618大促网关 -> 负责组(增长中台组) -> 审批阈值(200万)
        # Plus 30 newer unrelated noise assertions that MUST NOT crowd out the target facts!
        self.now += 60.0
        src_hop = self._add_space_doc(
            self.proj_a,
            "618网关架构.md",
            "618大促网关由增长中台组负责维护。增长中台组的灰度审批阈值为 200万。",
        )
        self.mem.record_assertions(
            self.owner,
            self.proj_a,
            src_hop["source_id"],
            [
                {
                    "subject": "618大促网关",
                    "subject_type": "resource",
                    "relation": "owned_by",
                    "value": "增长中台组",
                    "object_name": "增长中台组",
                    "object_type": "organization",
                    "quote": "618大促网关由增长中台组负责维护",
                },
                {
                    "subject": "增长中台组",
                    "subject_type": "organization",
                    "relation": "approval_threshold",
                    "value": "200万",
                    "quote": "增长中台组的灰度审批阈值为 200万",
                },
            ],
        )
        # Add 28 newer unrelated edges so naive ORDER BY valid_at DESC LIMIT 24 would evict 618大促网关 & 增长中台组!
        self.now += 600.0
        noise_lines = "\n".join(f"无关巡检项{i:02d}状态为正常{i:02d}。" for i in range(28))
        src_noise = self._add_space_doc(self.proj_a, "每日巡检日志.md", noise_lines)
        self.mem.record_assertions(
            self.owner,
            self.proj_a,
            src_noise["source_id"],
            [
                {
                    "subject": f"无关巡检项{i:02d}",
                    "subject_type": "other",
                    "relation": "status",
                    "value": f"正常{i:02d}",
                    "quote": f"无关巡检项{i:02d}状态为正常{i:02d}。",
                }
                for i in range(28)
            ],
        )

        tok = self.client.post(
            "/api/v1/knowledger/auth/tokens",
            headers={"Authorization": f"Bearer {self.member_session}"},
            json={"label": "brief-rank-test", "domain": "all", "project_ids": [self.proj_a]},
        ).json()["data"]["access_token"]

        res = self.client.post(
            "/api/v1/knowledger/brief",
            headers={"Authorization": f"Bearer {tok}"},
            json={"topic": "618大促网关的灰度审批阈值是多少？", "project_ids": [self.proj_a]},
        )
        self.assertEqual(res.status_code, 200, res.text)
        brief = res.json()["data"]

        # 1. Every evidence_catalog entry MUST have a non-empty title.
        self.assertTrue(brief["evidence_catalog"])
        self.assertTrue(all(bool(e.get("title")) for e in brief["evidence_catalog"]), brief["evidence_catalog"])

        # 2. Both hop-0 (618大促网关 -> 增长中台组) AND hop-1 (增长中台组 -> 200万) MUST appear in verified_facts
        #    and MUST NOT be crowded out by the 28 newer unrelated edges!
        facts_dump = json.dumps(brief["verified_facts"], ensure_ascii=False)
        self.assertIn("增长中台组", facts_dump)
        self.assertIn("200万", facts_dump)
        self.assertTrue(all("fact" in f for f in brief["verified_facts"]))


if __name__ == "__main__":
    unittest.main()
