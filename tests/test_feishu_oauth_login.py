"""TDD suite for unified Feishu-only Device OAuth login (Web session + Knowledger CLI/MCP)."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import unittest

from fastapi.testclient import TestClient

from harness.backend import create_app


class _StubEmbedder:
    name = "feishu-oauth-stub-bge"

    def embed(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]


class _FakeFeishuOAuthTransport:
    """Deterministic stub mimicking Feishu RFC 8628 device_authorization + authen/v2/oauth/token + user_info."""

    def __init__(self) -> None:
        self.seq = 0
        self.devices: dict[str, dict] = {}
        self.tokens: dict[str, dict] = {}
        self.requests: list[tuple[str, str]] = []

    def approve(self, feishu_device_code: str, *, open_id: str, tenant_key: str, name: str = "飞书成员", email: str = "") -> None:
        tok = f"u-feishu-{feishu_device_code}"
        self.devices[feishu_device_code]["state"] = "approved"
        self.devices[feishu_device_code]["access_token"] = tok
        self.tokens[tok] = {
            "open_id": open_id,
            "union_id": f"on_{open_id}",
            "name": name,
            "email": email,
            "tenant_key": tenant_key,
        }

    def deny(self, feishu_device_code: str) -> None:
        self.devices[feishu_device_code]["state"] = "denied"

    def set_slow_down_once(self, feishu_device_code: str) -> None:
        self.devices[feishu_device_code]["slow_down_once"] = True

    def __call__(self, method: str, url: str, *, headers: dict[str, str], body: bytes | None) -> tuple[int, dict]:
        self.requests.append((method, url))
        if url.endswith("/oauth/v1/device_authorization"):
            self.seq += 1
            fcode = f"fdev_{self.seq:04d}"
            ucode = f"FEI-{self.seq:04d}"
            self.devices[fcode] = {"state": "pending", "user_code": ucode, "polls": 0}
            return 200, {
                "device_code": fcode,
                "user_code": ucode,
                "verification_uri": "https://accounts.feishu.cn/oauth/v1/device/verify",
                "verification_uri_complete": f"https://accounts.feishu.cn/oauth/v1/device/verify?user_code={ucode}",
                "expires_in": 600,
                "interval": 1,
            }
        if url.endswith("/open-apis/authen/v2/oauth/token"):
            import urllib.parse
            parsed = urllib.parse.parse_qs((body or b"").decode("utf-8"))
            fcode = (parsed.get("device_code") or [""])[0]
            dev = self.devices.get(fcode)
            if dev is None:
                return 400, {"error": "invalid_grant", "error_description": "invalid device_code"}
            dev["polls"] += 1
            if dev.pop("slow_down_once", False):
                return 400, {"error": "slow_down", "error_description": "slow down", "code": 20095}
            if dev["state"] == "pending":
                return 400, {"error": "authorization_pending", "error_description": "waiting"}
            if dev["state"] == "denied":
                return 400, {"error": "access_denied", "error_description": "user denied"}
            return 200, {
                "access_token": dev["access_token"],
                "token_type": "Bearer",
                "expires_in": 7200,
            }
        if url.endswith("/open-apis/authen/v1/user_info"):
            auth = headers.get("Authorization", "")
            tok = auth.removeprefix("Bearer ").strip()
            info = self.tokens.get(tok)
            if info is None:
                return 401, {"code": 99991663, "msg": "invalid access token"}
            return 200, {"code": 0, "msg": "ok", "data": info}
        return 404, {"error": "not_found"}


class FeishuOnlyAuthMigrationTDDTests(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        from harness.knowledger.feishu_oauth import FeishuDeviceOAuthClient

        self.transport = _FakeFeishuOAuthTransport()
        self.feishu_oauth = FeishuDeviceOAuthClient(
            app_id="cli_test_app",
            app_secret="sec_test_secret",
            tenant_id="tenant_demo",
            transport=self.transport,
        )
        self.app = create_app(
            self.root,
            qa_model=None,
            embedder=_StubEmbedder(),
            rate_limit=10000,
            feishu_oauth=self.feishu_oauth,
        )
        self.client = self.enterContext(TestClient(self.app))
        self.store = self.app.state.store

        # Seed internal user records + team + Feishu identity bindings (mirroring final-demo-team-v1).
        self.owner = self.store.bootstrap_admin("owner@example.com", "UnusedInternalPass123!")
        self.member = self.store.create_user("member@example.com", "UnusedInternalPass123!")
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT INTO projects VALUES ('proj_shared', '演示团队 · 通用')")
            conn.execute("INSERT INTO projects VALUES ('proj_a', '618大促上线')")
            conn.execute("INSERT INTO projects VALUES ('proj_b', '机密并购项目')")
            conn.execute(
                "INSERT INTO teams(id, name, description, shared_project_id, invite_code, created_at) "
                "VALUES ('team_demo', '飞书协作演示', '', 'proj_shared', 'INV-DEMO', 1.0)"
            )
            conn.execute("INSERT INTO team_members VALUES ('team_demo', ?, 'owner', 1.0)", (self.owner["id"],))
            conn.execute("INSERT INTO team_members VALUES ('team_demo', ?, 'member', 1.0)", (self.member["id"],))
            conn.execute(
                "INSERT INTO team_groups VALUES ('oc_grp_a', 'team_demo', 'feishu', '飞书', '618群', 0)"
            )
            conn.execute(
                "INSERT INTO team_groups VALUES ('oc_grp_b', 'team_demo', 'feishu', '飞书', '并购群', 0)"
            )
            conn.execute(
                "INSERT INTO team_projects(project_id, team_id, main_group_id, description, data_sources, created_at) "
                "VALUES ('proj_a', 'team_demo', 'oc_grp_a', '', '[]', 1.0)"
            )
            conn.execute(
                "INSERT INTO team_projects(project_id, team_id, main_group_id, description, data_sources, created_at) "
                "VALUES ('proj_b', 'team_demo', 'oc_grp_b', '', '[]', 1.0)"
            )
            conn.execute("INSERT INTO memberships VALUES (?, 'proj_a', 'owner')", (self.owner["id"],))
            conn.execute("INSERT INTO memberships VALUES (?, 'proj_b', 'owner')", (self.owner["id"],))
            conn.execute("INSERT INTO memberships VALUES (?, 'proj_a', 'member')", (self.member["id"],))
            conn.execute(
                "INSERT INTO team_feishu_identities(team_id, user_id, app_id, tenant_id, open_id) "
                "VALUES ('team_demo', ?, 'cli_test_app', 'tenant_demo', 'ou_owner_real')",
                (self.owner["id"],),
            )
            conn.execute(
                "INSERT INTO team_feishu_identities(team_id, user_id, app_id, tenant_id, open_id) "
                "VALUES ('team_demo', ?, 'cli_test_app', 'tenant_demo', 'ou_member_real')",
                (self.member["id"],),
            )
        self.store.cache.invalidate()

        self.store.queue_import(self.owner, "proj_a", "618口径.md", "618预算上限 50000 元。", [], "project", "req-1")
        self.store.queue_import(self.owner, "proj_b", "并购机密.md", "并购报价 99999 万。", [], "project", "req-2")
        while self.store.process_next():
            pass
        while self.app.state.qa.retriever.index_next():
            pass

    def test_auth_config_and_password_endpoints_disabled_in_feishu_mode(self):
        cfg = self.client.get("/api/v1/auth/config")
        self.assertEqual(cfg.status_code, 200, cfg.text)
        data = cfg.json()
        self.assertEqual(data["auth_mode"], "feishu")
        self.assertTrue(data["feishu_enabled"])
        self.assertFalse(data["password_login_enabled"])
        self.assertEqual(data["feishu_app_id"], "cli_test_app")

        # Password login & self-registration MUST be blocked (403).
        pw_login = self.client.post(
            "/api/v1/auth/login",
            json={"email": "owner@example.com", "password": "UnusedInternalPass123!"},
        )
        self.assertEqual(pw_login.status_code, 403, pw_login.text)
        self.assertEqual(pw_login.json()["code"], "password_auth_disabled")

        pw_reg = self.client.post(
            "/api/v1/auth/register",
            json={"email": "new@example.com", "password": "StrongPassword123!"},
        )
        self.assertEqual(pw_reg.status_code, 403, pw_reg.text)
        self.assertEqual(pw_reg.json()["code"], "password_auth_disabled")

    def test_web_feishu_device_login_maps_bound_open_id_and_blocks_unbound_or_wrong_tenant(self):
        # 1. Start Web Feishu Device Flow.
        st = self.client.post("/api/v1/auth/feishu/device/start", json={"label": "web-workbench"})
        self.assertEqual(st.status_code, 200, st.text)
        sdata = st.json()["data"]
        self.assertEqual(sdata["provider"], "feishu")
        self.assertTrue(sdata["verification_url"].startswith("https://accounts.feishu.cn/oauth/v1/device/verify"))
        dev_code = sdata["device_code"]

        # 2. Pending & slow_down return non-blocking 202.
        self.transport.set_slow_down_once("fdev_0001")
        p1 = self.client.post("/api/v1/auth/feishu/device/token", json={"device_code": dev_code})
        self.assertEqual(p1.status_code, 202, p1.text)
        self.assertEqual(p1.json()["data"]["status"], "authorization_pending")

        # 3. Approve in Feishu as bound owner -> issues standard Web session token.
        self.transport.approve("fdev_0001", open_id="ou_owner_real", tenant_key="tenant_demo", name="林Owner")
        ex = self.client.post("/api/v1/auth/feishu/device/token", json={"device_code": dev_code})
        self.assertEqual(ex.status_code, 200, ex.text)
        ex_data = ex.json()["data"]
        self.assertEqual(ex_data["status"], "approved")
        sess_token = ex_data["access_token"]
        self.assertEqual(ex_data["user"]["email"], "owner@example.com")
        self.assertEqual(ex_data["user"]["open_id"], "ou_owner_real")

        me = self.client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {sess_token}"})
        self.assertEqual(me.status_code, 200, me.text)
        self.assertEqual(me.json()["id"], self.owner["id"])

        # Replay MUST fail and feishu_device_code MUST be wiped in SQLite.
        rep = self.client.post("/api/v1/auth/feishu/device/token", json={"device_code": dev_code})
        self.assertEqual(rep.status_code, 400)
        with self.store.database.connect() as conn:
            row = conn.execute("SELECT status, feishu_device_code FROM knowledger_device_codes WHERE user_code = 'FEI-0001'").fetchone()
        self.assertEqual(row["status"], "consumed")
        self.assertIsNone(row["feishu_device_code"])

        # 4. Security: Unbound Feishu stranger MUST fail closed (403).
        st2 = self.client.post("/api/v1/auth/feishu/device/start", json={}).json()["data"]
        self.transport.approve("fdev_0002", open_id="ou_stranger", tenant_key="tenant_demo")
        denied_stranger = self.client.post("/api/v1/auth/feishu/device/token", json={"device_code": st2["device_code"]})
        self.assertEqual(denied_stranger.status_code, 403, denied_stranger.text)
        self.assertEqual(denied_stranger.json()["error"]["code"], "feishu_user_not_bound")

        # 5. Security: Foreign tenant MUST fail closed (403) even with matching open_id!
        st3 = self.client.post("/api/v1/auth/feishu/device/start", json={}).json()["data"]
        self.transport.approve("fdev_0003", open_id="ou_owner_real", tenant_key="tenant_foreign")
        denied_tenant = self.client.post("/api/v1/auth/feishu/device/token", json={"device_code": st3["device_code"]})
        self.assertEqual(denied_tenant.status_code, 403, denied_tenant.text)
        self.assertEqual(denied_tenant.json()["error"]["code"], "feishu_tenant_mismatch")

    def test_knowledger_cli_feishu_device_login_split_flow_and_blocking_wait_mode(self):
        from knowledger_cli.cli import main as cli_main

        cfg_dir = self.root / "cli-feishu"

        def _run_cli(argv: list[str]) -> tuple[int, dict, str]:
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
            return rc, json.loads(out.getvalue().strip()), err.getvalue()

        # 1. Split-Flow step 1 (--no-wait --json) automatically uses Feishu official verification URL!
        rc1, res1, _ = _run_cli(["auth", "login", "--server", "http://testserver", "--domain", "all", "--no-wait", "--json"])
        self.assertEqual(rc1, 0, res1)
        self.assertEqual(res1["data"]["provider"], "feishu")
        self.assertTrue(res1["data"]["verification_url"].startswith("https://accounts.feishu.cn/oauth/v1/device/verify"))
        dev_code = res1["data"]["device_code"]

        # Approve in Feishu as member (authorized ONLY on proj_a, NOT proj_b!).
        self.transport.approve("fdev_0001", open_id="ou_member_real", tenant_key="tenant_demo", name="飞书成员")

        # 2. Split-Flow step 2 (--device-code) issues knw_ scoped read-only token, NEVER printing knw_ or Feishu token!
        rc2, res2, _ = _run_cli(["auth", "login", "--server", "http://testserver", "--device-code", dev_code, "--json"])
        self.assertEqual(rc2, 0, res2)
        self.assertTrue(res2["data"]["logged_in"])
        self.assertNotIn("knw_", json.dumps(res2))
        self.assertNotIn("u-feishu-", json.dumps(res2))

        creds_path = cfg_dir / "credentials.json"
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE(creds_path.stat().st_mode), 0o600)

        # 3. whoami & brief enforce live member ACL (proj_a visible, proj_b zero-leak).
        rc3, who, _ = _run_cli(["whoami", "--json"])
        self.assertEqual(rc3, 0, who)
        self.assertEqual(who["data"]["user"]["email"], "member@example.com")
        self.assertEqual(who["data"]["effective_project_ids"], ["proj_a"])

        rc4, brief, _ = _run_cli(["brief", "618 预算 并购", "--json"])
        self.assertEqual(rc4, 0, brief)
        dump = json.dumps(brief, ensure_ascii=False)
        self.assertIn("50000", dump)
        self.assertNotIn("99999", dump)

        # 4. Interactive wait mode (no --no-wait): polls once pending, then approves automatically!
        original_call = self.transport.__call__

        def _approve_on_second_poll(method, url, *, headers, body):
            if url.endswith("/open-apis/authen/v2/oauth/token") and self.transport.devices.get("fdev_0002", {}).get("polls", 0) >= 1:
                self.transport.approve("fdev_0002", open_id="ou_owner_real", tenant_key="tenant_demo", name="林Owner")
            return original_call(method, url, headers=headers, body=body)

        self.feishu_oauth.transport = _approve_on_second_poll
        rc5, res5, err5 = _run_cli(["auth", "login", "--server", "http://testserver", "--domain", "all", "--poll-interval", "0.01", "--json"])
        self.assertEqual(rc5, 0, (res5, err5))
        self.assertTrue(res5["data"]["logged_in"])
        self.assertIn("https://accounts.feishu.cn/oauth/v1/device/verify", err5)
        self.assertEqual(res5["data"]["user"]["email"], "owner@example.com")


if __name__ == "__main__":
    unittest.main()
