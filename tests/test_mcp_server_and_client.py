import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from harness.agent.executor import ToolExecutor
from harness.agent.tools import ToolContext, ToolRegistry
from harness.backend import create_app
from harness.mcp.client import HttpMCPTransport, MCPClient, StdioMCPTransport, register_mcp_tools
from harness.qa.providers import ToolCallItem


class _StubEmbedder:
    name = "mcp-fixture-bge"

    def embed(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]


class MCPServerAndClientTests(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.app = create_app(self.root, qa_model=None, embedder=_StubEmbedder())
        self.client = self.enterContext(TestClient(self.app))
        self.store = self.app.state.store
        self.qa = self.app.state.qa

        self.owner = self.store.bootstrap_admin("owner@mcp.test", "StrongPass123!")
        self.member = self.store.create_user("member@mcp.test", "StrongPass123!")
        self.outsider = self.store.create_user("outsider@mcp.test", "StrongPass123!")
        self.owner_token = self.store.login("owner@mcp.test", "StrongPass123!")
        self.member_token = self.store.login("member@mcp.test", "StrongPass123!")
        self.outsider_token = self.store.login("outsider@mcp.test", "StrongPass123!")

        team_res = self.client.post(
            "/api/v1/teams",
            headers={"Authorization": f"Bearer {self.owner_token}"},
            json={"name": "MCP 测试团队"},
        )
        self.assertEqual(team_res.status_code, 201)
        self.team = team_res.json()
        self.team_id = self.team["id"]
        self.client.post(
            "/api/v1/teams/join",
            headers={"Authorization": f"Bearer {self.member_token}"},
            json={"invite_code": self.team["inviteCode"]},
        )

        proj_a = self.client.post(
            f"/api/v1/teams/{self.team_id}/projects",
            headers={"Authorization": f"Bearer {self.owner_token}"},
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
            headers={"Authorization": f"Bearer {self.owner_token}"},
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

        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'owner')", (self.owner["id"], self.proj_a))
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'member')", (self.member["id"], self.proj_a))
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'owner')", (self.owner["id"], self.proj_b))
        self.store.cache.invalidate()

        self.src_public = self.store.queue_import(
            self.owner, self.proj_a, "618方案.md", "2025年618总预算为 10000 元。", [], "project", "req-pub"
        )
        self.src_owners = self.store.queue_import(
            self.owner, self.proj_a, "底价机密.md", "内部底价 7777 元，仅 Owner 可见。", [], "owners", "req-own"
        )
        self.src_b = self.store.queue_import(
            self.owner, self.proj_b, "并购报价.md", "并购估值 99999 万。", [], "project", "req-b"
        )
        while self.store.process_next():
            pass
        while self.qa.retriever.index_next():
            pass

    def _post_mcp(self, token, body, *, headers=None, team_id=None):
        hdrs = {"Authorization": f"Bearer {token}", **(headers or {})}
        url = "/api/v1/mcp" + (f"?team_id={team_id}" if team_id else "")
        return self.client.post(url, headers=hdrs, json=body)

    def test_streamable_http_handshake_acl_filtering_and_error_semantics(self):
        # 1. Unauthenticated request blocked with 401.
        self.assertEqual(self.client.post("/api/v1/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"}).status_code, 401)

        # 2. Initialize handshake + notification 202.
        init = self._post_mcp(self.member_token, {
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-03-26", "clientInfo": {"name": "claude-code", "version": "1.0"}},
        })
        self.assertEqual(init.status_code, 200)
        self.assertEqual(init.headers.get("MCP-Protocol-Version"), "2025-03-26")
        init_res = init.json()["result"]
        self.assertEqual(init_res["protocolVersion"], "2025-03-26")
        self.assertEqual(init_res["serverInfo"]["name"], "super-employee-knowledge-mcp")

        notif = self._post_mcp(self.member_token, {"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.assertEqual(notif.status_code, 202)

        # 3. tools/list enforces Layer 1 ACL: member never sees owner write tool even with opt-in headers.
        with patch.dict(os.environ, {"HARNESS_MCP_WRITE_TOOLS": "1"}):
            mem_tools = self._post_mcp(
                self.member_token,
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                headers={"X-MCP-Allow-Write": "true"},
                team_id=self.team_id,
            ).json()["result"]["tools"]
            owner_tools = self._post_mcp(
                self.owner_token,
                {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
                headers={"X-MCP-Allow-Write": "true"},
                team_id=self.team_id,
            ).json()["result"]["tools"]

        mem_names = {t["name"] for t in mem_tools}
        owner_names = {t["name"] for t in owner_tools}
        self.assertIn("search_knowledge", mem_names)
        self.assertNotIn("propose_doc_revision", mem_names)
        for internal_ctrl in (
            "ask_clarification",
            "reply_conversational",
            "report_insufficient_evidence",
            "report_pending_confirmation",
            "load_skill",
        ):
            self.assertNotIn(internal_ctrl, mem_names)
            self.assertNotIn(internal_ctrl, owner_names)
        self.assertIn("propose_doc_revision", owner_names)
        self.assertTrue(next(t for t in mem_tools if t["name"] == "search_knowledge")["annotations"]["readOnlyHint"])
        self.assertFalse(next(t for t in owner_tools if t["name"] == "propose_doc_revision")["annotations"]["readOnlyHint"])

        # 4. Member search succeeds on proj_a (never leaks owners-only doc) and fails cleanly on proj_b.
        ok_call = self._post_mcp(
            self.member_token,
            {
                "jsonrpc": "2.0", "id": 4, "method": "tools/call",
                "params": {"name": "search_knowledge", "arguments": {"query": "总预算 底价", "project_ids": [self.proj_a]}},
            },
            team_id=self.team_id,
        ).json()["result"]
        self.assertFalse(ok_call["isError"])
        srcs = {ev["source_id"] for ev in ok_call["structuredContent"]["evidence"]}
        self.assertIn(self.src_public["id"], srcs)
        self.assertNotIn(self.src_owners["id"], srcs)

        denied_call = self._post_mcp(
            self.member_token,
            {
                "jsonrpc": "2.0", "id": 5, "method": "tools/call",
                "params": {"name": "search_knowledge", "arguments": {"query": "并购估值", "project_ids": [self.proj_b]}},
            },
            team_id=self.team_id,
        ).json()["result"]
        self.assertTrue(denied_call["isError"])
        self.assertEqual(denied_call["structuredContent"]["error_code"], "permission_denied")

        # 5. Invalid arguments return structured isError (not 500); unknown method returns -32601; batch works.
        bad_args = self._post_mcp(
            self.member_token,
            {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "search_knowledge", "arguments": {"query": ""}}},
        ).json()["result"]
        self.assertTrue(bad_args["isError"])
        self.assertEqual(bad_args["structuredContent"]["error_code"], "invalid_arguments")

        unknown = self._post_mcp(self.member_token, {"jsonrpc": "2.0", "id": 7, "method": "resources/nonexistent"}).json()
        self.assertEqual(unknown["error"]["code"], -32601)

        batch = self._post_mcp(self.member_token, [
            {"jsonrpc": "2.0", "id": "b1", "method": "ping"},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": "b2", "method": "tools/list"},
        ]).json()
        self.assertEqual([r["id"] for r in batch], ["b1", "b2"])

    def test_http_client_adapter_registers_remote_mcp_tools_into_agent_executor(self):
        with patch.dict(os.environ, {"HARNESS_MCP_WRITE_TOOLS": "1"}):
            transport = HttpMCPTransport(
                "/api/v1/mcp",
                headers={
                    "Authorization": f"Bearer {self.owner_token}",
                    "X-Team-Id": self.team_id,
                    "X-MCP-Allow-Write": "true",
                },
                client=self.client,
            )
            mcp_client = MCPClient(transport)
            init = mcp_client.initialize()
            self.assertEqual(init["serverInfo"]["name"], "super-employee-knowledge-mcp")

            # Register remote MCP tools into a fresh ToolRegistry (read_only_only=True filters out write tool!).
            local_registry = ToolRegistry()
            names = register_mcp_tools(local_registry, mcp_client, namespace="corp", read_only_only=True)
            self.assertIn("mcp_corp__search_knowledge", names)
            self.assertNotIn("mcp_corp__propose_doc_revision", names)

            # Verify schema preserved & ToolExecutor can invoke the remote MCP tool seamlessly.
            spec = local_registry.get("mcp_corp__search_knowledge")
            self.assertIsNotNone(spec)
            openai_schema = spec.to_openai_tool()
            self.assertIn("query", openai_schema["function"]["parameters"]["properties"])

            with self.store.database.connect() as conn:
                rev = self.store.database.revision(conn)
            ctx = ToolContext(store=self.store, retriever=self.qa.retriever, actor=self.owner, snapshot=(rev, time.time()))
            executor = ToolExecutor(local_registry)
            rec = executor.execute_batch([
                ToolCallItem(
                    id="remote_1",
                    name="mcp_corp__search_knowledge",
                    arguments=json.dumps({"query": "618 总预算", "project_ids": [self.proj_a]}),
                )
            ], ctx)[0]
            self.assertTrue(rec.ok)
            obs = json.loads(rec.observation_text)
            self.assertGreaterEqual(obs["count"], 1)
            self.assertIn("10000", obs["evidence"][0]["text"])

    def test_real_stdio_subprocess_mcp_server_roundtrip(self):
        repo_root = Path(__file__).resolve().parent.parent
        env = {**os.environ, "PYTHONPATH": str(repo_root)}
        transport = StdioMCPTransport(
            [
                sys.executable, "-B", "-m", "harness.mcp",
                "--data-dir", str(self.root),
                "--user", "member@mcp.test",
                "--team-id", self.team_id,
            ],
            env=env,
            cwd=str(repo_root),
        )
        mcp_client = MCPClient(transport)
        try:
            init = mcp_client.initialize()
            self.assertEqual(init["serverInfo"]["name"], "super-employee-knowledge-mcp")
            tools = mcp_client.list_tools()
            names = {t["name"] for t in tools}
            self.assertIn("list_authorized_projects", names)
            self.assertNotIn("propose_doc_revision", names)

            res = mcp_client.call_tool("list_authorized_projects", {"keyword": "618"})
            self.assertFalse(res["isError"])
            projects = res["structuredContent"]["projects"]
            self.assertEqual(len(projects), 1)
            self.assertEqual(projects[0]["id"], self.proj_a)
        finally:
            mcp_client.close()


if __name__ == "__main__":
    unittest.main()
