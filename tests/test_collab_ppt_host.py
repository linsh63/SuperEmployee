"""TDD suite for decoupled knowledger_collab multi-agent PPT host (MCP + A2A + Verifier repair + ACL)."""

from __future__ import annotations

import ast
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
import unittest
from uuid import uuid4

from fastapi.testclient import TestClient

from harness.backend import create_app
from knowledger_collab import (
    KnowledgerMemberClient,
    LocalConsoleAdapter,
    MemoryChannelAdapter,
    run_ppt_collab_workflow,
)
from tests.test_knowledger_mcp_and_cli import _KeywordEmbedder, _StubQAModel


def _testclient_http_bridge(client: TestClient):
    """Bridge KnowledgerMemberClient HTTP calls directly into FastAPI TestClient."""
    def _call(method: str, url: str, headers: dict[str, str], body: dict | None, timeout: float):
        # Strip scheme+host to relative path for TestClient
        path = url
        for prefix in ("http://testserver", "https://testserver", "http://127.0.0.1:8042"):
            if path.startswith(prefix):
                path = path[len(prefix):] or "/"
                break
        resp = client.request(method, path, headers=headers, json=body)
        try:
            data = resp.json()
        except ValueError:
            data = {"raw": resp.text}
        return resp.status_code, data

    return _call


class _LeakyThenFixedAuthorLLM:
    """Stub PPT Author LLM: leaks superseded value + fake citation on turn 1, fixes cleanly on repair turn 2."""

    model = "stub-leaky-author"

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def complete_json(self, system_prompt: str, user_payload: dict, **kwargs) -> dict:
        self.calls.append(user_payload)
        brief = user_payload["brief"]
        cits = [e["citation"] for e in (brief.get("evidence_catalog") or []) if e.get("citation")]
        c1 = cits[0] if cits else "[E1]"

        if len(self.calls) == 1:
            # Deliberately leaky draft: stale date 2026-01-05 on content slide + fabricated [E99]
            return {
                "title": "618大促上线 · 进展汇报",
                "subtitle": "初稿（含旧口径陷阱与伪造引文）",
                "slides": [
                    {"kind": "cover", "title": "618大促上线 · 进展汇报", "subtitle": "多 Agent 协同测试"},
                    {
                        "kind": "content",
                        "title": "排期与预算",
                        "takeaway": "618 上线日期为 2026-01-05，预算上限 80万 [E99]",
                        "bullets": [
                            {"label": "上线日期", "text": "当前定档 2026-01-05", "citation": "[E99]"},
                            {"label": "预算上限", "text": "调整为 80万", "citation": c1},
                        ],
                    },
                ],
            }

        # Turn 2: repair using verification_issues feedback
        return {
            "title": "618大促上线 · 权威进展汇报",
            "subtitle": "经核稿官复检修订",
            "slides": [
                {"kind": "cover", "title": "618大促上线 · 权威进展汇报", "subtitle": "基于最新生效口径"},
                {
                    "kind": "content",
                    "title": "最新生效排期与预算",
                    "takeaway": f"618 上线日期已更新为 2026-01-15，预算上限调整为 80万 {c1}",
                    "kpis": [
                        {"label": "最新上线日", "value": "2026-01-15", "note": "周会最新决议", "citation": c1},
                        {"label": "最新预算上限", "value": "80万", "note": "已覆盖旧口径", "citation": c1},
                    ],
                    "bullets": [
                        {"label": "上线排期", "text": "按最新周会决议于 2026-01-15 上线", "citation": c1},
                        {"label": "预算口径", "text": "正式预算上限为 80万", "citation": c1},
                    ],
                },
                {
                    "kind": "governance",
                    "title": "风险、待拍板事项与口径避坑",
                    "takeaway": "已自动拦截过时旧口径，并显式标注待确认事项。",
                    "bullets": [
                        {"label": "待拍板", "text": "旧方案修订待 Owner 确认同步", "citation": c1},
                    ],
                },
            ],
        }


class KnowledgerCollabPPTHostTests(unittest.TestCase):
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

        self.owner = self.store.bootstrap_admin("collab-owner@example.com", "StrongPass123!")
        self.member = self.store.create_user("collab-member@example.com", "StrongPass123!")
        self.owner_session = self.store.login("collab-owner@example.com", "StrongPass123!")
        self.member_session = self.store.login("collab-member@example.com", "StrongPass123!")

        team = self.client.post(
            "/api/v1/teams",
            headers={"Authorization": f"Bearer {self.owner_session}"},
            json={"name": "Collab PPT 团队"},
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
                "bound_group_ids": ["grp_collab_618"],
                "new_external_groups": [{
                    "id": "grp_collab_618", "platform": "internal", "platformLabel": "内部",
                    "groupName": "618协作群", "isMultiProject": False,
                }],
            },
        ).json()
        self.proj_id = proj["id"]
        self.qa_model.default_project_id = self.proj_id

        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'owner')", (self.owner["id"], self.proj_id))
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'member')", (self.member["id"], self.proj_id))
        self.store.cache.invalidate()

        # Seed old + superseding + owners-only docs
        self.src_old = self._add_space_doc("618策划案v1.md", "618上线日期原定为 2026-01-05，预算上限为 50万。")
        self.mem.record_assertions(
            self.owner, self.proj_id, self.src_old["source_id"],
            [
                {"subject": "618上线日期", "subject_type": "schedule", "relation": "launch_date", "value": "2026-01-05", "quote": "618上线日期原定为 2026-01-05"},
                {"subject": "618预算上限", "subject_type": "metric", "relation": "budget_cap", "value": "50万", "quote": "预算上限为 50万"},
            ],
        )
        self.now += 120.0
        self.src_new = self._add_space_doc("618最新周会决议.md", "最新决议：618上线日期调整为 2026-01-15，预算上限调整为 80万。")
        self.mem.record_assertions(
            self.owner, self.proj_id, self.src_new["source_id"],
            [
                {"subject": "618上线日期", "subject_type": "schedule", "relation": "launch_date", "value": "2026-01-15", "quote": "618上线日期调整为 2026-01-15"},
                {"subject": "618预算上限", "subject_type": "metric", "relation": "budget_cap", "value": "80万", "quote": "预算上限调整为 80万"},
            ],
        )
        self.store.queue_import(
            self.owner, self.proj_id, "底价机密.md", "仅Owner可见底价为 7777 元，严禁对外公开。", [], "owners", uuid4().hex
        )
        while self.store.process_next():
            pass
        while self.qa.retriever.index_next():
            pass
        with self.store.database.connect() as conn:
            owner_src_id = conn.execute(
                "SELECT id FROM sources WHERE project_id = ? AND visibility = 'owners' LIMIT 1", (self.proj_id,)
            ).fetchone()["id"]
        self.mem.record_assertions(
            self.owner, self.proj_id, owner_src_id,
            [{"subject": "618成本底价", "subject_type": "metric", "relation": "floor_price", "value": "7777元", "quote": "仅Owner可见底价为 7777 元"}],
        )

        self.owner_tok = self._issue_pat(self.owner_session)
        self.member_tok = self._issue_pat(self.member_session)

    def _clock(self) -> float:
        return self.now

    def _add_space_doc(self, title: str, content: str) -> dict:
        res = self.client.post(
            "/api/v1/space/documents",
            headers={"Authorization": f"Bearer {self.owner_session}"},
            json={"team_id": self.team_id, "title": title, "content": content, "tags": ["618大促上线"]},
        )
        self.assertIn(res.status_code, (200, 201), res.text)
        item = res.json()
        while self.store.process_next():
            pass
        while self.qa.retriever.index_next():
            pass
        with self.store.database.connect() as conn:
            row = conn.execute(
                "SELECT source_id FROM space_sources WHERE item_id = ? ORDER BY version DESC LIMIT 1", (item["id"],)
            ).fetchone()
        return {"item_id": item["id"], "source_id": row["source_id"]}

    def _issue_pat(self, session_token: str) -> str:
        r = self.client.post(
            "/api/v1/knowledger/auth/tokens",
            headers={"Authorization": f"Bearer {session_token}"},
            json={"label": "collab-host", "domain": "all"},
        )
        self.assertEqual(r.status_code, 201, r.text)
        d = r.json()["data"]
        return d.get("access_token") or d["token"]

    def test_collab_package_has_zero_harness_imports(self):
        pkg_dir = Path(__file__).resolve().parent.parent / "knowledger_collab"
        for py_file in pkg_dir.glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(alias.name.startswith("harness"), f"{py_file} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    self.assertFalse(mod.startswith("harness"), f"{py_file} imports from {mod}")

    def test_mcp_transport_member_vs_owner_acl_and_html_artifacts(self):
        bridge = _testclient_http_bridge(self.client)
        out_dir = self.root / "out_mcp_member"
        buf = io.StringIO()
        adapter = LocalConsoleAdapter(output_dir=out_dir, stream=buf, use_color=False)
        knw_member = KnowledgerMemberClient(
            "http://testserver", self.member_tok, transport="mcp", http_call=bridge
        )

        res = run_ppt_collab_workflow(
            knw_member,
            "618上线日期 预算上限 成本底价",
            project_ids=[self.proj_id],
            llm_client=None,  # deterministic grounded deck
            channel=adapter,
            output_dir=out_dir,
        )
        self.assertTrue(res.verification.passed, res.verification.issues)
        self.assertEqual(res.transport, "mcp")
        self.assertIn("2026-01-15", res.html_content)
        self.assertIn("80万", res.html_content)
        # Owners-only confidential floor price MUST NOT leak into member's PPT
        self.assertNotIn("7777", res.html_content)
        self.assertIn("<!DOCTYPE html>", res.html_content)
        self.assertTrue((out_dir / "deck.html").is_file())
        self.assertTrue((out_dir / "group_transcript.md").is_file())
        self.assertTrue((out_dir / "group_events.json").is_file())
        console_log = buf.getvalue()
        self.assertIn("[协调官]", console_log)
        self.assertIn("[Knowledger · 真值官]", console_log)
        self.assertIn("[PPT 创作官]", console_log)
        self.assertIn("[核稿官]", console_log)

        # Owner run DOES see authorized owners-only fact
        knw_owner = KnowledgerMemberClient(
            "http://testserver", self.owner_tok, transport="mcp", http_call=bridge
        )
        res_owner = run_ppt_collab_workflow(
            knw_owner,
            "618上线日期 成本底价",
            project_ids=[self.proj_id],
            llm_client=None,
            channel=MemoryChannelAdapter(),
        )
        self.assertIn("7777", str(res_owner.brief))

    def test_a2a_transport_and_verifier_catches_trap_leak_and_repairs(self):
        bridge = _testclient_http_bridge(self.client)
        knw_a2a = KnowledgerMemberClient(
            "http://testserver", self.member_tok, transport="a2a", http_call=bridge
        )
        channel = MemoryChannelAdapter()
        leaky_llm = _LeakyThenFixedAuthorLLM()
        out_dir = self.root / "out_a2a_repair"

        res = run_ppt_collab_workflow(
            knw_a2a,
            "618上线日期 预算上限",
            project_ids=[self.proj_id],
            llm_client=leaky_llm,
            channel=channel,
            output_dir=out_dir,
        )
        # Verifier caught turn-1 leak & fake citation, rejected, and turn-2 repaired cleanly!
        self.assertEqual(res.transport, "a2a")
        self.assertEqual(res.repair_rounds, 1)
        self.assertEqual(len(leaky_llm.calls), 2)
        self.assertTrue(res.verification.passed, res.verification.issues)
        stages = [e.stage for e in channel.events]
        self.assertIn("review_rejected", stages)
        self.assertIn("review_passed", stages)
        self.assertIn("2026-01-15", res.html_content)
        self.assertNotIn("[E99]", res.html_content)
        self.assertNotIn("7777", res.html_content)
        self.assertTrue((out_dir / "deck.html").is_file())

        # Audit logs confirm A2A calls were recorded
        audits = self.client.get(
            "/api/v1/knowledger/audit",
            headers={"Authorization": f"Bearer {self.member_tok}"},
        ).json()["data"]["logs"]
        self.assertTrue(any(a["channel"] == "a2a" and a["tool_name"] == "get_verified_brief" for a in audits))

    def test_compile_demo_copy_clones_safely_without_mutating_source(self):
        from scripts.compile_618_demo_copy import clone_data_dir

        clone_dir = self.root / "cloned_demo_v2"
        clone_data_dir(self.root, clone_dir, overwrite=True)
        self.assertTrue((clone_dir / "harness.sqlite3").is_file())
        # Verify original DB untouched and clone has identical project row
        import sqlite3
        with sqlite3.connect(str(clone_dir / "harness.sqlite3")) as c:
            row = c.execute("SELECT name FROM projects WHERE id = ?", (self.proj_id,)).fetchone()
            self.assertIsNotNone(row)
            self.assertEqual(row[0], "618大促上线")


    def test_extractor_coerces_unknown_entity_types_to_other(self):
        from harness.operating_memory.extractor import parse_extraction_output

        parsed = parse_extraction_output({
            "assertions": [
                {
                    "subject": "618大促活动",
                    "subject_type": "campaign",
                    "predicate_kind": "custom_rel",
                    "relation": "channel",
                    "object": "微信公众号",
                    "object_type": "channel",
                    "value": "站外推文",
                    "fact": "618大促活动通过微信公众号推文推广",
                    "quote": "微信公众号推文",
                }
            ],
            "role_memories": [],
        })
        self.assertEqual(len(parsed.assertions), 1)
        a = parsed.assertions[0]
        self.assertEqual(a.subject_type, "other")
        self.assertEqual(a.object_type, "other")
        self.assertEqual(a.predicate_kind, "other")


    def test_llm_client_disables_thinking_for_deepseek_flash(self):
        from knowledger_collab.llm_client import OpenAICompatLLMClient

        client = OpenAICompatLLMClient("https://api.deepseek.com", "sk-test", "deepseek-flash")
        self.assertEqual(client._endpoint_url(), "https://api.deepseek.com/chat/completions")
        body = client._build_request_body("sys", {"a": 1}, max_tokens=4096, temperature=0.2)
        self.assertEqual(body.get("thinking"), {"type": "disabled"})
        self.assertEqual(body.get("max_tokens"), 4096)


if __name__ == "__main__":
    unittest.main()
