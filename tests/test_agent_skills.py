import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from harness.agent.loop import AgentLoopConfig, BoundedAgentLoop, _build_system_prompt
from harness.agent.skills import SkillRegistry, build_default_skill_registry
from harness.agent.tools import ToolContext, build_default_tool_registry
from harness.backend import create_app
from harness.backend.chat import Chat
from harness.qa.providers import ToolCallItem, ToolTurnResult


class _StubEmbedder:
    name = "skills-fixture"

    def embed(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]


class _ScriptedModel:
    name = "scripted-skills-model"

    def __init__(self, fn):
        self._fn = fn
        self.calls = []

    def complete_with_tools(
        self,
        task,
        messages,
        tools=None,
        *,
        tool_choice="auto",
        max_tokens=1800,
        on_delta=None,
        cancel_token=None,
        client=None,
        stream=True,
    ) -> ToolTurnResult:
        idx = len(self.calls)
        self.calls.append({"task": task, "messages": list(messages), "tools": tools, "tool_choice": tool_choice})
        return self._fn(idx, task, messages, tools, tool_choice)


class SkillProgressiveDisclosureTests(unittest.TestCase):
    def test_builtin_skills_load_and_l1_compresses_system_prompt_significantly(self):
        reg = build_default_skill_registry()
        names = {m.name for m in reg.list_metadata()}
        self.assertEqual(
            names,
            {"cross-project-compare", "conflict-audit", "table-evidence-verify", "live-doc-governance"},
        )

        # Measure L1 compact progressive prompt vs eager inline monolithic prompt.
        catalog = [{"id": "p1", "name": "618大促上线", "role": "member"}]
        prompt_l1 = _build_system_prompt(
            catalog=catalog,
            server_time_cst="2026-12-27T17:00:00+08:00",
            knowledge_at_cst=None,
            skill_registry=reg,
        )
        prompt_inline = _build_system_prompt(
            catalog=catalog,
            server_time_cst="2026-12-27T17:00:00+08:00",
            knowledge_at_cst=None,
            skill_registry=None,
        )
        # Progressive L1 prompt MUST be substantially smaller than full inline SOPs.
        self.assertLess(len(prompt_l1), len(prompt_inline) * 0.65)
        self.assertIn("load_skill", prompt_l1)
        self.assertNotIn("严禁盲目加总多行记录", prompt_l1)
        self.assertIn("严禁盲目加总多行记录", prompt_inline)

    def test_l3_priority_arbitration_malformed_silent_fallback_and_escape_block(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            builtin_dir = root / "builtin"
            team_dir = root / "team"
            project_dir = root / "project"

            (builtin_dir / "conflict-audit").mkdir(parents=True)
            (builtin_dir / "conflict-audit" / "SKILL.md").write_text(
                "---\nname: conflict-audit\ndescription: builtin desc\npriority: 90\n---\nBUILTIN BODY",
                encoding="utf-8",
            )
            (team_dir / "conflict-audit").mkdir(parents=True)
            (team_dir / "conflict-audit" / "SKILL.md").write_text(
                "---\nname: conflict-audit\ndescription: team override\npriority: 10\n---\nTEAM BODY",
                encoding="utf-8",
            )
            (project_dir / "conflict-audit").mkdir(parents=True)
            (project_dir / "conflict-audit" / "SKILL.md").write_text(
                "---\nname: conflict-audit\ndescription: project override\npriority: 5\n---\nPROJECT BODY",
                encoding="utf-8",
            )
            # Malformed skill (missing frontmatter closing) -> must silently skip, never crash.
            (team_dir / "broken-skill").mkdir(parents=True)
            (team_dir / "broken-skill" / "SKILL.md").write_text(
                "---\nname: broken-skill\nno closing fence",
                encoding="utf-8",
            )

            reg = SkillRegistry()
            reg.register_directory(builtin_dir, source_tier="builtin")
            reg.register_directory(team_dir, source_tier="team")
            reg.register_directory(project_dir, source_tier="project")

            doc = reg.load("conflict-audit")
            self.assertIsNotNone(doc)
            self.assertEqual(doc.metadata.source_tier, "project")
            self.assertEqual(doc.body, "PROJECT BODY")
            self.assertIsNone(reg.load("broken-skill"))
            self.assertIsNone(reg.load("nonexistent-skill"))

    def test_e2e_load_skill_grounding_invariant_parallel_load_dedup_and_cap(self):
        with TemporaryDirectory() as tmp:
            model = _ScriptedModel(lambda *a: ToolTurnResult("ok", (), "stop", {"total_tokens": 10}))
            app = create_app(Path(tmp), qa_model=model, embedder=_StubEmbedder())
            with TestClient(app) as client:
                store = app.state.store
                qa = app.state.qa
                chat = Chat(store, qa)

                owner = store.bootstrap_admin("owner@skill.test", "StrongPass123!")
                member = store.create_user("member@skill.test", "StrongPass123!")
                owner_tok = store.login("owner@skill.test", "StrongPass123!")
                member_tok = store.login("member@skill.test", "StrongPass123!")

                team = client.post(
                    "/api/v1/teams",
                    headers={"Authorization": f"Bearer {owner_tok}"},
                    json={"name": "Skill团队"},
                ).json()
                client.post(
                    "/api/v1/teams/join",
                    headers={"Authorization": f"Bearer {member_tok}"},
                    json={"invite_code": team["inviteCode"]},
                )
                proj = client.post(
                    f"/api/v1/teams/{team['id']}/projects",
                    headers={"Authorization": f"Bearer {owner_tok}"},
                    json={
                        "name": "财务预算专项",
                        "bound_group_ids": ["grp_fin"],
                        "new_external_groups": [{
                            "id": "grp_fin", "platform": "internal", "platformLabel": "内部",
                            "groupName": "财务群", "isMultiProject": False,
                        }],
                    },
                ).json()
                proj_id = proj["id"]
                with store.database.connect(write=True) as conn:
                    conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'owner')", (owner["id"], proj_id))
                    conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'member')", (member["id"], proj_id))
                store.cache.invalidate()
                store.queue_import(
                    owner, proj_id, "预算台账.md",
                    "| 编号 | 类型 | 总额 |\n| --- | --- | --- |\n| BG-01 | special | 50000 |\n",
                    [], "project", "req-fin",
                )
                while store.process_next():
                    pass
                while qa.retriever.index_next():
                    pass

                # 1. Step 1 calls ONLY load_skill -> satisfies_grounding=False keeps tool_choice='required' on Step 2!
                #    Step 2 calls search_knowledge + duplicate load_skill (dedup) + unknown skill (silent fallback).
                #    Step 3 emits grounded answer.
                step = {"n": 0}

                def script(idx, task, messages, tools, tool_choice):
                    n = step["n"]
                    step["n"] += 1
                    if n == 0:
                        return ToolTurnResult(
                            "",
                            (ToolCallItem("sk_1", "load_skill", json.dumps({"name": "table-evidence-verify"})),),
                            "tool_calls",
                            {"total_tokens": 40},
                        )
                    if n == 1:
                        # Step 2 MUST still enforce tool_choice='required' because no grounding tool ran yet!
                        self.assertEqual(tool_choice, "required")
                        obs1 = json.loads(messages[-1]["content"])
                        self.assertTrue(obs1["ok"])
                        self.assertIn("严禁盲目加总多行记录", obs1["instructions"])
                        return ToolTurnResult(
                            "",
                            (
                                ToolCallItem("sk_dup", "load_skill", json.dumps({"name": "table-evidence-verify"})),
                                ToolCallItem("sk_miss", "load_skill", json.dumps({"name": "nonexistent-skill"})),
                                ToolCallItem("sk_s", "search_knowledge", json.dumps({"query": "BG-01 总额", "project_ids": [proj_id]})),
                            ),
                            "tool_calls",
                            {"total_tokens": 60},
                        )
                    # Verify dedup & silent fallback observations!
                    obs_dup = json.loads(messages[-3]["content"])
                    obs_miss = json.loads(messages[-2]["content"])
                    self.assertTrue(obs_dup["already_loaded"])
                    self.assertFalse(obs_miss["ok"])
                    self.assertEqual(obs_miss["error_code"], "skill_not_found")
                    return ToolTurnResult("BG-01 专项预算总额为 50000 [E1]。", (), "stop", {"total_tokens": 30})

                model._fn = script
                with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1", "HARNESS_AGENT_SKILLS": "1"}):
                    reply = chat.ask(member, team["id"], "sess-skill", "BG-01预算总额是多少？", "req-sk-1")
                self.assertEqual(reply["status"], "answered")
                self.assertIn("50000", reply["answer"])
                rec = qa.run(member, reply["run_id"])
                self.assertEqual(rec["loaded_skills"], ["table-evidence-verify"])

                # 2. Verify HARNESS_AGENT_SKILLS=0 hides load_skill completely and injects inline SOPs.
                seen_ablation = {}

                def script_off(idx, task, messages, tools, tool_choice):
                    if idx == 0:
                        seen_ablation["sys"] = messages[0]["content"]
                        seen_ablation["tool_names"] = {t["function"]["name"] for t in (tools or ())}
                        return ToolTurnResult(
                            "",
                            (ToolCallItem("off_1", "search_knowledge", json.dumps({"query": "BG-01", "project_ids": [proj_id]})),),
                            "tool_calls",
                            {"total_tokens": 50},
                        )
                    return ToolTurnResult("BG-01 预算总额为 50000 [E1]。", (), "stop", {"total_tokens": 25})

                model._fn = script_off
                model.calls.clear()
                with patch.dict(os.environ, {"HARNESS_AGENT_LOOP": "1", "HARNESS_AGENT_SKILLS": "0"}):
                    reply_off = chat.ask(member, team["id"], "sess-skill-off", "BG-01总额多少？", "req-sk-2")
                self.assertEqual(reply_off["status"], "answered")
                self.assertNotIn("load_skill", seen_ablation["tool_names"])
                self.assertIn("严禁盲目加总多行记录", seen_ablation["sys"])

    def test_static_first_prompt_prefix_stability_and_team_skill_auto_discovery(self):
        from harness.agent.loop import _build_system_prompt
        from harness.agent.skills import build_default_skill_registry

        with TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "workspace"
            team_skill = data_dir / "skills" / "conflict-audit"
            team_skill.mkdir(parents=True)
            (team_skill / "SKILL.md").write_text(
                "---\nname: conflict-audit\ndescription: 团队定制冲突审计规程\npriority: 10\n---\n优先核对团队财务口径。",
                encoding="utf-8",
            )
            env_dir = Path(tmp) / "env-skills" / "release-playbook"
            env_dir.mkdir(parents=True)
            (env_dir / "SKILL.md").write_text(
                "---\nname: release-playbook\ndescription: 团队发版SOP\npriority: 60\n---\n发版前必须完成灰度核对。",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"HARNESS_TEAM_SKILLS_DIR": str(Path(tmp) / "env-skills")}):
                reg = build_default_skill_registry(data_dir=data_dir)
            doc = reg.load("conflict-audit")
            self.assertIsNotNone(doc)
            self.assertEqual(doc.metadata.source_tier, "team")
            self.assertIn("团队财务口径", doc.body)
            self.assertIsNotNone(reg.load("release-playbook"))

            # Static-First Prefix Cache invariant: changing server_time_cst, catalog, and recent_turns
            # MUST preserve an identical long static prefix containing all core rules & L1 Skill index.
            p1 = _build_system_prompt(
                catalog=[{"id": "p1", "name": "项目A", "role": "member"}],
                server_time_cst="2026-12-29 10:00:01 CST",
                knowledge_at_cst=None,
                recent_turns=[{"question": "旧问题1", "answer": "旧答复1", "project_ids": ["p1"], "status": "answered"}],
                skill_registry=reg,
            )
            p2 = _build_system_prompt(
                catalog=[{"id": "p2", "name": "项目B", "role": "owner"}],
                server_time_cst="2026-12-29 11:30:45 CST",
                knowledge_at_cst="2026-12-01 CST",
                recent_turns=[{"question": "旧问题2", "answer": "旧答复2", "project_ids": ["p2"], "status": "answered"}],
                skill_registry=reg,
            )
            marker = "\n\n当前时间（CST）："
            self.assertIn(marker, p1)
            self.assertIn(marker, p2)
            prefix1 = p1.split(marker, 1)[0]
            prefix2 = p2.split(marker, 1)[0]
            self.assertEqual(prefix1, prefix2)
            self.assertIn("【核心规则与显式终态协议】", prefix1)
            self.assertIn("【按需专业 Skill 目录（L1 渐进披露）】", prefix1)
            self.assertIn("release-playbook", prefix1)


if __name__ == "__main__":
    unittest.main()
