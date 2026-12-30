"""TDD suite for Knowledger A2A Gateway (Agent Card, tasks/send, tasks/get, tasks/cancel, ACL & scope isolation)."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
import unittest
from uuid import uuid4

from fastapi.testclient import TestClient

from harness.backend import create_app
from tests.test_knowledger_mcp_and_cli import _KeywordEmbedder, _StubQAModel


class KnowledgerA2AGatewayTests(unittest.TestCase):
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

        self.owner = self.store.bootstrap_admin("a2a-owner@example.com", "StrongPass123!")
        self.member = self.store.create_user("a2a-member@example.com", "StrongPass123!")
        self.owner_session = self.store.login("a2a-owner@example.com", "StrongPass123!")
        self.member_session = self.store.login("a2a-member@example.com", "StrongPass123!")

        team = self.client.post(
            "/api/v1/teams",
            headers={"Authorization": f"Bearer {self.owner_session}"},
            json={"name": "A2A 测试团队"},
        ).json()
        self.team_id = team["id"]
        self.client.post(
            "/api/v1/teams/join",
            headers={"Authorization": f"Bearer {self.member_session}"},
            json={"invite_code": team["inviteCode"]},
        )

        proj = self.client.post(
            f"/api/v1/teams/{self.team_id}/projects",
            headers={"Authorization": f"Bearer {self.owner_session}"},
            json={
                "name": "618大促上线",
                "bound_group_ids": ["grp_618_a2a"],
                "new_external_groups": [{
                    "id": "grp_618_a2a", "platform": "internal", "platformLabel": "内部",
                    "groupName": "618群", "isMultiProject": False,
                }],
            },
        ).json()
        self.proj_id = proj["id"]
        self.qa_model.default_project_id = self.proj_id

        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'owner')", (self.owner["id"], self.proj_id))
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'member')", (self.member["id"], self.proj_id))
        self.store.cache.invalidate()

        # Seed old doc + newer superseding doc + owners-only secret doc
        self.src_old = self._add_space_doc(
            "618方案.md",
            "618上线日期原定为 2026-01-05，预算上限为 50万。发版运维由李明负责。",
        )
        self.mem.record_assertions(
            self.owner,
            self.proj_id,
            self.src_old["source_id"],
            [
                {
                    "subject": "618上线日期",
                    "subject_type": "schedule",
                    "relation": "launch_date",
                    "value": "2026-01-05",
                    "quote": "618上线日期原定为 2026-01-05",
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

        self.now += 180.0
        self.src_new = self._add_space_doc(
            "周会决议.md",
            "最新决议：618上线日期调整为 2026-01-15，预算上限调整为 80万。",
        )
        self.mem.record_assertions(
            self.owner,
            self.proj_id,
            self.src_new["source_id"],
            [
                {
                    "subject": "618上线日期",
                    "subject_type": "schedule",
                    "relation": "launch_date",
                    "value": "2026-01-15",
                    "quote": "618上线日期调整为 2026-01-15",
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

        self.src_owners = self.store.queue_import(
            self.owner,
            self.proj_id,
            "底价机密.md",
            "内部底价为 7777 元，仅 Owner 可见。",
            [],
            "owners",
            uuid4().hex,
        )
        while self.store.process_next():
            pass
        while self.qa.retriever.index_next():
            pass
        owner_src_id = self.src_owners.get("source_id") or self.src_owners.get("id")
        if not owner_src_id:
            with self.store.database.connect() as conn:
                owner_src_id = conn.execute(
                    "SELECT id FROM sources WHERE project_id = ? AND visibility = 'owners' LIMIT 1",
                    (self.proj_id,),
                ).fetchone()["id"]
        self.mem.record_assertions(
            self.owner,
            self.proj_id,
            owner_src_id,
            [
                {
                    "subject": "618内部底价",
                    "subject_type": "metric",
                    "relation": "floor_price",
                    "value": "7777元",
                    "quote": "内部底价为 7777 元",
                }
            ],
        )

        self.owner_tok = self._issue_pat(self.owner_session, domain="all")
        self.member_tok = self._issue_pat(self.member_session, domain="all")
        self.member_qa_only_tok = self._issue_pat(self.member_session, scopes=["qa:read"])

    def _clock(self) -> float:
        return self.now

    def _add_space_doc(self, title: str, content: str) -> dict:
        res = self.client.post(
            "/api/v1/space/documents",
            headers={"Authorization": f"Bearer {self.owner_session}"},
            json={
                "team_id": self.team_id,
                "title": title,
                "content": content,
                "tags": ["618大促上线"],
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

    def _issue_pat(self, session_token: str, *, domain: str | None = None, scopes: list[str] | None = None) -> str:
        body: dict = {"label": "a2a-test"}
        if domain:
            body["domain"] = domain
        if scopes:
            body["scopes"] = scopes
        r = self.client.post(
            "/api/v1/knowledger/auth/tokens",
            headers={"Authorization": f"Bearer {session_token}"},
            json=body,
        )
        self.assertEqual(r.status_code, 201, r.text)
        d = r.json()["data"]
        return d.get("access_token") or d["token"]

    def _rpc(self, token: str | None, method: str, params: dict, *, req_id: str = "1"):
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        return self.client.post(
            "/api/v1/a2a",
            headers=headers,
            json={"jsonrpc": "2.0", "id": req_id, "method": method, "params": params},
        )

    def test_agent_card_discovery_is_public_and_read_only(self):
        for path in ("/.well-known/agent.json", "/api/v1/knowledger/agent.json"):
            r = self.client.get(path)
            self.assertEqual(r.status_code, 200, path)
            card = r.json()
            self.assertEqual(card["name"], "Knowledger")
            self.assertTrue(card["url"].endswith("/api/v1/a2a"))
            self.assertEqual(card["authentication"]["schemes"], ["Bearer"])
            skill_ids = [s["id"] for s in card["skills"]]
            self.assertEqual(skill_ids, ["verified-brief", "verified-qa", "space-files", "stale-audit"])
            for skill in card["skills"]:
                self.assertIn("read-only", skill["tags"])

    def test_auth_required_and_scope_enforcement_with_audit(self):
        r_unauth = self._rpc(
            None, "tasks/send", {"message": {"role": "user", "parts": [{"type": "text", "text": "618"}]}}
        )
        self.assertEqual(r_unauth.status_code, 401)

        r_scope = self._rpc(
            self.member_qa_only_tok,
            "tasks/send",
            {
                "id": "task-scope-test",
                "metadata": {"skill": "verified-brief"},
                "message": {"role": "user", "parts": [{"type": "data", "data": {"topic": "618上线日期"}}]},
            },
        )
        self.assertEqual(r_scope.status_code, 200)
        body = r_scope.json()
        self.assertIn("error", body)
        self.assertEqual(body["error"]["code"], -32002)
        self.assertEqual(body["error"]["data"]["missing_scopes"], ["brief:read"])
        self.assertIn("knowledger auth login", body["error"]["data"]["hint"])

        audits = self.client.get(
            "/api/v1/knowledger/audit",
            headers={"Authorization": f"Bearer {self.member_tok}"},
        ).json()["data"]["logs"]
        self.assertTrue(any(a["channel"] == "a2a" and a["error_code"] == "missing_scope" for a in audits))

    def test_verified_brief_enforces_owner_vs_member_acl_and_task_isolation(self):
        r_owner = self._rpc(
            self.owner_tok,
            "tasks/send",
            {
                "id": "task-owner-brief",
                "metadata": {"skill": "verified-brief"},
                "message": {
                    "role": "user",
                    "parts": [{"type": "data", "data": {"topic": "618上线日期 内部底价", "project_ids": [self.proj_id]}}],
                },
            },
        )
        self.assertEqual(r_owner.status_code, 200)
        res_owner = r_owner.json()["result"]
        self.assertEqual(res_owner["status"]["state"], "completed")
        brief_owner = res_owner["artifacts"][0]["parts"][0]["data"]
        self.assertIn("2026-01-15", str(brief_owner))
        self.assertIn("7777", str(brief_owner))
        self.assertTrue(any("2026-01-05" in str(t) for t in brief_owner["superseded_traps"]))

        r_member = self._rpc(
            self.member_tok,
            "tasks/send",
            {
                "id": "task-member-brief",
                "metadata": {"skill": "verified-brief"},
                "message": {
                    "role": "user",
                    "parts": [{"type": "data", "data": {"topic": "618上线日期 内部底价", "project_ids": [self.proj_id]}}],
                },
            },
        )
        self.assertEqual(r_member.status_code, 200)
        brief_member = r_member.json()["result"]["artifacts"][0]["parts"][0]["data"]
        self.assertIn("2026-01-15", str(brief_member))
        self.assertNotIn("7777", str(brief_member))

        # Owner can tasks/get their own task; Member CANNOT read or cancel Owner's task
        r_get_own = self._rpc(self.owner_tok, "tasks/get", {"id": "task-owner-brief"})
        self.assertEqual(r_get_own.json()["result"]["id"], "task-owner-brief")

        r_get_other = self._rpc(self.member_tok, "tasks/get", {"id": "task-owner-brief"})
        self.assertEqual(r_get_other.json()["error"]["code"], -32004)

        r_cancel_other = self._rpc(self.member_tok, "tasks/cancel", {"id": "task-owner-brief"})
        self.assertEqual(r_cancel_other.json()["error"]["code"], -32004)

    def test_input_required_conflict_pause_resume_and_cancel(self):
        # 1) Pause on open_conflicts when require_conflict_confirmation=True
        r_pause = self._rpc(
            self.owner_tok,
            "tasks/send",
            {
                "id": "task-conflict-flow",
                "metadata": {"skill": "verified-brief", "require_conflict_confirmation": True},
                "message": {
                    "role": "user",
                    "parts": [{"type": "data", "data": {"topic": "618上线日期 预算上限", "project_ids": [self.proj_id]}}],
                },
            },
        )
        res_pause = r_pause.json()["result"]
        self.assertEqual(res_pause["status"]["state"], "input-required")
        self.assertTrue(res_pause["artifacts"][0]["parts"][0]["data"]["open_conflicts"])

        # 2) Resume same taskId with conflict_policy -> completed
        r_resume = self._rpc(
            self.owner_tok,
            "tasks/send",
            {
                "id": "task-conflict-flow",
                "message": {"role": "user", "parts": [{"type": "data", "data": {"conflict_policy": "conservative"}}]},
            },
        )
        res_resume = r_resume.json()["result"]
        self.assertEqual(res_resume["status"]["state"], "completed")
        self.assertEqual(res_resume["artifacts"][0]["parts"][0]["data"]["conflict_policy"], "conservative")

        # 3) Cancel a paused task cleanly & prevent resuming canceled task
        r_pause2 = self._rpc(
            self.owner_tok,
            "tasks/send",
            {
                "id": "task-cancel-me",
                "metadata": {"skill": "verified-brief", "require_conflict_confirmation": True},
                "message": {
                    "role": "user",
                    "parts": [{"type": "data", "data": {"topic": "618上线日期 预算上限", "project_ids": [self.proj_id]}}],
                },
            },
        )
        self.assertEqual(r_pause2.json()["result"]["status"]["state"], "input-required")
        r_cancel = self._rpc(self.owner_tok, "tasks/cancel", {"id": "task-cancel-me"})
        self.assertEqual(r_cancel.json()["result"]["status"]["state"], "canceled")
        r_after = self._rpc(
            self.owner_tok,
            "tasks/send",
            {"id": "task-cancel-me", "message": {"role": "user", "parts": [{"type": "text", "text": "conservative"}]}},
        )
        self.assertEqual(r_after.json()["error"]["code"], -32005)

    def test_verified_qa_and_space_files_and_stale_audit_via_a2a(self):
        r_qa = self._rpc(
            self.member_tok,
            "tasks/send",
            {
                "metadata": {"skill": "verified-qa", "project_ids": [self.proj_id]},
                "message": {"role": "user", "parts": [{"type": "text", "text": "618上线日期和预算上限是多少？"}]},
            },
        )
        res_qa = r_qa.json()["result"]
        self.assertEqual(res_qa["status"]["state"], "completed")
        self.assertIn("2026-01-15", str(res_qa["artifacts"][0]["parts"][0]["data"]))

        r_space = self._rpc(
            self.member_tok,
            "tasks/send",
            {
                "metadata": {"skill": "space-files"},
                "message": {"role": "user", "parts": [{"type": "data", "data": {"project_ids": [self.proj_id]}}]},
            },
        )
        space_data = r_space.json()["result"]["artifacts"][0]["parts"][0]["data"]
        self.assertGreaterEqual(space_data["total"], 2)

        first_item = space_data["files"][0]["item_id"]
        r_read = self._rpc(
            self.member_tok,
            "tasks/send",
            {
                "metadata": {"skill": "space-files"},
                "message": {"role": "user", "parts": [{"type": "data", "data": {"item_id": first_item}}]},
            },
        )
        self.assertEqual(r_read.json()["result"]["status"]["state"], "completed")
        self.assertIn("content", r_read.json()["result"]["artifacts"][0]["parts"][0]["data"])

        r_stale = self._rpc(
            self.member_tok,
            "tasks/send",
            {
                "metadata": {"skill": "stale-audit"},
                "message": {"role": "user", "parts": [{"type": "data", "data": {"project_ids": [self.proj_id]}}]},
            },
        )
        self.assertEqual(r_stale.json()["result"]["status"]["state"], "completed")


if __name__ == "__main__":
    unittest.main()
