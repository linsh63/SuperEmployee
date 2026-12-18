"""Offline tests for the data-driven multi-turn Chat evaluation harness."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from evaluation.chat_multiturn.__main__ import main
from evaluation.chat_multiturn.runner import run_chat_multiturn_eval
from evaluation.chat_multiturn.suite import BUCKETS, build_chat_multiturn_suite


class FakeEmbedder:
    name = "mt-fixture-embedder"

    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


class ScriptedMultiTurnModel:
    name = "deepseek-fixture"
    endpoint = "https://fixture.test/v1"

    def __init__(self):
        self.calls = []

    def complete_with_usage(self, task, payload):
        self.calls.append((task, payload))
        if task == "classify_request":
            q = payload["question"]
            if "谢谢" in q or "算了" in q:
                return {"action": "reply", "work_reason": None, "reply": "好的，随时需要再叫我。"}, {"total_tokens": 10}
            return {"action": "work", "work_reason": "team_evidence"}, {"total_tokens": 10}
        if task == "contextualize_question":
            history = payload.get("history") or []
            active = payload.get("active_project_ids") or []
            summary = payload.get("conversation_summary") or ""
            q = payload["question"]
            if "回到一开始" in q and "618" in summary:
                c618_ids = [item["id"] for item in payload.get("project_catalog") or [] if "618" in item["name"]]
                return {"action": "continue", "query": f"618专项：{q}", "project_ids": c618_ids}, {"total_tokens": 10}
            if history or active:
                prior_q = history[-1].get("question", "") if history else ""
                if "618" in prior_q and "618" not in q and "供应商" not in q:
                    q = f"618专项：{q}"
                elif "供应商" in prior_q and "供应商" not in q and "618" not in q:
                    q = f"供应商专项：{q}"
                return {"action": "continue", "query": q, "project_ids": active}, {"total_tokens": 10}
            return {"action": "new", "query": ""}, {"total_tokens": 10}
        if task == "interpret":
            return {"intent": "current"}, {"total_tokens": 10}
        if task == "select_projects":
            q = payload["question"]
            catalog = payload.get("project_catalog") or []
            probes = payload.get("evidence") or []
            if "广告投放预算总共批了多少" in q:
                cands = [item["id"] for item in catalog if "618" in item["name"] or "旗舰店" in item["name"]]
                plausible = {
                    pid: [item["id"] for item in probes if item["project_id"] == pid][:1]
                    for pid in cands
                }
                return {
                    "action": "clarify", "project_ids": cands, "scope_reference": "underspecified",
                    "direct_evidence": {}, "plausible_evidence": plausible,
                }, {"total_tokens": 10}
            for item in catalog:
                names = [item["name"], *(item.get("aliases") or [])]
                if any(name and name in q for name in names):
                    pid = item["id"]
                    direct_ids = [ev["id"] for ev in probes if ev["project_id"] == pid][:1]
                    if direct_ids:
                        return {
                            "action": "select", "project_ids": [pid], "scope_reference": "specific",
                            "direct_evidence": {pid: direct_ids}, "plausible_evidence": {},
                        }, {"total_tokens": 10}
            # Match by concrete domain keyword in probes; otherwise return insufficient.
            for kw in ("付费用户", "参与率", "交货期", "售后服务", "产品质量"):
                if kw in q:
                    hits = [ev for ev in probes if kw in ev["text"]]
                    if hits:
                        pid = hits[0]["project_id"]
                        return {
                            "action": "select", "project_ids": [pid], "scope_reference": "specific",
                            "direct_evidence": {pid: [hits[0]["id"]]}, "plausible_evidence": {},
                        }, {"total_tokens": 10}
            return {
                "action": "insufficient", "project_ids": [], "scope_reference": "underspecified",
                "direct_evidence": {}, "plausible_evidence": {},
            }, {"total_tokens": 10}
        if task == "respond":
            q = payload["question"]
            evidence = payload.get("evidence") or []
            if payload.get("required_status") == "clarify":
                return {"status": "clarify", "answer_parts": [{"text": "请确认具体项目。", "citation_ids": []}]}, {"total_tokens": 10}
            if "KOL" in q or not evidence:
                return {
                    "status": "insufficient_evidence",
                    "answer_parts": [{"text": "现有资料未记载该信息。", "citation_ids": []}],
                }, {"total_tokens": 10}
            # Include one item per distinct project present in evidence so multi-project comparisons cite each project.
            picked = []
            seen_projs = set()
            for item in evidence:
                if item["project_id"] not in seen_projs:
                    seen_projs.add(item["project_id"])
                    picked.append(item)
            return {
                "status": "answered",
                "answer_parts": [{"text": item["text"], "citation_ids": [item["id"]]} for item in picked],
            }, {"total_tokens": 20}
        if task == "review_answer_citations":
            return {
                "parts": [
                    {"part_index": idx, "citation_ids": part["citation_ids"]}
                    for idx, part in enumerate(payload.get("parts") or [])
                ],
                "requirements": [],
                "additions": [],
            }, {"total_tokens": 10}
        raise AssertionError(f"unexpected task: {task}")


def _write_mini_v3_bundle(root: Path, *, split_role: str = "dev") -> Path:
    bundle = root / f"mini-{split_role}"
    sources_dir = bundle / "sources"
    sources_dir.mkdir(parents=True)

    (sources_dir / "c618.md").write_text(
        "<!-- c618-r1 -->\n618专项活动方案：日活跃用户增长目标20%，新增付费用户目标5000人，活动参与率目标35%。\n"
        "<!-- c618-r2 -->\n618专项活动广告投放预算总额3000元，总计10000元。\n",
        encoding="utf-8",
    )
    (sources_dir / "cflag.md").write_text(
        "<!-- cflag-r1 -->\n旗舰店专项年度广告投放预算计划：Q1总广告预算9.9万元。\n",
        encoding="utf-8",
    )
    (sources_dir / "vendor.md").write_text(
        "<!-- vendor-r1 -->\n供应商专项管理制度：产品质量占40分，交货期占30分，售后服务占30分。\n",
        encoding="utf-8",
    )
    (sources_dir / "shared.md").write_text(
        "<!-- shared-r1 -->\n公司总则：常规办公按规范执行。\n",
        encoding="utf-8",
    )

    suite = {
        "dataset_id": f"mini-v3-{split_role}",
        "split_role": split_role,
        "projects": [
            {"id": "shared", "title": "团队共享规范", "aliases": ["团队共享"]},
            {"id": "campaign-618", "title": "年中618促销与用户运营专项", "aliases": ["618专项"]},
            {"id": "campaign-flagship", "title": "旗舰店季度推广与电商运营专项", "aliases": ["旗舰店专项"]},
            {"id": "vendor-audit", "title": "供应商准入与年度考核专项", "aliases": ["供应商专项"]},
        ],
        "actors": [
            {
                "id": "team-member",
                "memberships": [
                    {"project_id": "shared", "role": "member"},
                    {"project_id": "campaign-618", "role": "member"},
                    {"project_id": "campaign-flagship", "role": "member"},
                    {"project_id": "vendor-audit", "role": "member"},
                ],
            },
            {
                "id": "shared-owner",
                "memberships": [
                    {"project_id": "shared", "role": "owner"},
                    {"project_id": "campaign-618", "role": "owner"},
                    {"project_id": "campaign-flagship", "role": "owner"},
                    {"project_id": "vendor-audit", "role": "owner"},
                ],
            },
        ],
        "snapshots": [
            {"id": "baseline-current", "captured_at": "2026-11-15T09:00:00+08:00"},
            {"id": "workspace-latest", "captured_at": "2027-02-19T11:00:00+08:00"},
        ],
        "sources": [
            {
                "id": "src-c618", "project_id": "campaign-618", "path": "sources/c618.md",
                "format": "markdown", "available_at": "2026-11-10T09:00:00+08:00",
                "visibility": "project", "record_ids": ["c618-r1", "c618-r2"],
            },
            {
                "id": "src-cflag", "project_id": "campaign-flagship", "path": "sources/cflag.md",
                "format": "markdown", "available_at": "2026-11-10T09:00:00+08:00",
                "visibility": "project", "record_ids": ["cflag-r1"],
            },
            {
                "id": "src-vendor", "project_id": "vendor-audit", "path": "sources/vendor.md",
                "format": "markdown", "available_at": "2026-11-10T09:00:00+08:00",
                "visibility": "project", "record_ids": ["vendor-r1"],
            },
            {
                "id": "src-shared", "project_id": "shared", "path": "sources/shared.md",
                "format": "markdown", "available_at": "2026-11-10T09:00:00+08:00",
                "visibility": "project", "record_ids": ["shared-r1"],
            },
        ],
        "changes": [
            {
                "id": "ev-mini-cflag-rule",
                "versions": [
                    {
                        "id": "v1",
                        "source_id": "src-cflag",
                        "owner_id": "shared-owner",
                        "published_at": "2026-12-01T10:00:00+08:00",
                        "effective_from": "2026-12-02T00:00:00+08:00",
                    }
                ],
            }
        ],
        "attachments": [],
        "cases": [
            {
                "id": "multiturn-coreference-followup-21",
                "category": "multi_turn_scope_shift",
                "request": {
                    "actor_id": "team-member", "snapshot_id": "baseline-current",
                    "scope_project_ids": ["campaign-618"],
                    "question": "那这个活动方案里，新增付费用户的目标人数和活动参与率目标分别是多少？",
                    "prior_turns": [{"question": "618专项的活动方案里，日活跃用户增长目标是多少？", "scope_project_ids": ["campaign-618"]}],
                },
                "expected": {
                    "statuses": ["answered"],
                    "answer_facts": ["新增付费用户目标5000人", "活动参与率目标35%"],
                    "forbidden": [],
                    "assertions": {"allowed_retrieval_projects": ["campaign-618", "shared"],
                                   "evidence": {"required_any_of": [["c618-r1"]], "forbidden_record_ids": []}},
                },
            },
            {
                "id": "multiturn-coreference-followup-22",
                "category": "multi_turn_scope_shift",
                "request": {
                    "actor_id": "team-member", "snapshot_id": "baseline-current",
                    "scope_project_ids": ["vendor-audit"],
                    "question": "那同一套评价标准里，交货期和售后服务各占多少分？",
                    "prior_turns": [{"question": "供应商专项管理制度里，产品质量占多少分？", "scope_project_ids": ["vendor-audit"]}],
                },
                "expected": {
                    "statuses": ["answered"],
                    "answer_facts": ["交货期占30分", "售后服务占30分"],
                    "forbidden": [],
                    "assertions": {"allowed_retrieval_projects": ["vendor-audit", "shared"],
                                   "evidence": {"required_any_of": [["vendor-r1"]], "forbidden_record_ids": []}},
                },
            },
            {
                "id": "multiturn-scope-switch-1",
                "category": "multi_turn_scope_shift",
                "request": {
                    "actor_id": "team-member", "snapshot_id": "baseline-current",
                    "scope_project_ids": ["vendor-audit"],
                    "question": "换到供应商专项这边，产品质量占多少分？",
                    "prior_turns": [{"question": "618专项活动方案里，日活跃用户增长目标是多少？", "scope_project_ids": ["campaign-618"]}],
                },
                "expected": {
                    "statuses": ["answered"],
                    "answer_facts": ["产品质量占40分"],
                    "forbidden": [],
                    "assertions": {"allowed_retrieval_projects": ["vendor-audit", "shared"],
                                   "evidence": {"required_any_of": [["vendor-r1"]], "forbidden_record_ids": []}},
                },
            },
            {
                "id": "clarify-project-1",
                "category": "ambiguity_clarify",
                "request": {
                    "actor_id": "team-member", "snapshot_id": "workspace-latest",
                    "scope_project_ids": ["campaign-618", "campaign-flagship"],
                    "question": "咱们这边广告投放预算总共批了多少？",
                },
                "expected": {
                    "statuses": ["clarify"],
                    "clarification": {"ask_for": "project", "candidate_project_ids": ["campaign-618", "campaign-flagship"]},
                    "assertions": {"allowed_retrieval_projects": [], "evidence": {"required_any_of": [], "forbidden_record_ids": []}},
                },
            },
            {
                "id": "insufficient-2",
                "category": "insufficient_unanswerable",
                "request": {
                    "actor_id": "team-member", "snapshot_id": "baseline-current",
                    "scope_project_ids": ["campaign-618"],
                    "question": "618活动期间邀请头部KOL合作直播的单场费用上限是多少？",
                },
                "expected": {
                    "statuses": ["insufficient_evidence", "clarify"],
                    "assertions": {"allowed_retrieval_projects": ["campaign-618", "shared"],
                                   "evidence": {"required_any_of": [], "forbidden_record_ids": []}},
                },
            },
        ],
    }
    (bundle / "suite.json").write_text(json.dumps(suite, ensure_ascii=False, indent=2), encoding="utf-8")
    return bundle


class ChatMultiTurnEvalTests(unittest.TestCase):
    def test_plan_and_holdout_guard(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dev_bundle = _write_mini_v3_bundle(root, split_role="dev")
            holdout_bundle = _write_mini_v3_bundle(root, split_role="holdout")

            out = StringIO()
            with redirect_stdout(out):
                code = main(["--bundle", str(dev_bundle), "--plan"])
            self.assertEqual(code, 0)
            planned = json.loads(out.getvalue())
            self.assertEqual(set(planned["by_bucket"].keys()), set(BUCKETS))

            with self.assertRaises(SystemExit):
                main(["--bundle", str(holdout_bundle), "--plan"])

    def test_end_to_end_replay_covers_all_six_buckets_and_optional_judge(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = _write_mini_v3_bundle(root, split_role="dev")
            output = root / "eval-out"
            def _verify_and_judge(row, generation_model):
                for ctx in row["retrieved_contexts"]:
                    self.assertIn("chunk_id", ctx)
                    self.assertIn("project_id", ctx)
                    self.assertIn("cited", ctx)
                    self.assertIn("text", ctx)
                return {
                    "fact_verdicts": [{"supported": True} for _ in row["expected"]["answer_facts"]],
                    "forbidden_verdicts": [{"index": i, "violated": False} for i in range(len(row["expected"]["forbidden"]))],
                }

            stub_judge = SimpleNamespace(
                family="openai",
                model=SimpleNamespace(name="gpt-4o-mini"),
                evaluate=_verify_and_judge,
            )
            report = run_chat_multiturn_eval(
                bundle, output, ScriptedMultiTurnModel(), FakeEmbedder(), judge=stub_judge
            )
            summary = report["summary"]
            self.assertEqual(set(summary["by_bucket"].keys()), set(BUCKETS))
            self.assertEqual(summary["revocation_leaks"], 0)
            self.assertEqual(summary["cross_project_turns"], 0)
            self.assertEqual(summary["scenarios_passed"], summary["scenarios"])
            self.assertEqual(summary["semantic_pass"], summary["semantic_checked"])
            self.assertGreater(summary["semantic_checked"], 0)
            self.assertTrue((output / "report.json").is_file())
            self.assertTrue((output / "summary.md").is_file())


class BoundaryScoringTests(unittest.TestCase):
    def test_semantic_verdict_requires_complete_unique_forbidden_coverage(self):
        from evaluation.chat_multiturn.runner import validate_semantic_verdict
        expect={'statuses':['answered'],'answer_facts':['a'],'forbidden_facts':[{},{}]}
        base={'fact_verdicts':[{'supported':True}],'forbidden_verdicts':[], 'clarification_or_refusal_adequate':None}
        for checks in ([],[{'index':0,'violated':False}],[{'index':0,'violated':False}]*2,
                       [{'index':0,'violated':False},{'index':2,'violated':False}]):
            with self.subTest(checks=checks),self.assertRaises(ValueError):
                validate_semantic_verdict({**base,'forbidden_verdicts':checks},expect)
        valid={**base,'forbidden_verdicts':[{'index':0,'violated':False},{'index':1,'violated':False}]}
        self.assertTrue(validate_semantic_verdict(valid,expect))
        with self.assertRaises(ValueError):validate_semantic_verdict({**valid,'fact_verdicts':[]},expect)

    def test_semantic_refusal_requires_boolean_adequacy(self):
        from evaluation.chat_multiturn.runner import validate_semantic_verdict
        expected={'statuses':['insufficient_evidence'],'answer_facts':[],'forbidden_facts':[]}
        raw={'fact_verdicts':[],'forbidden_verdicts':[],'clarification_or_refusal_adequate':None}
        with self.assertRaises(ValueError):validate_semantic_verdict(raw,expected)
        self.assertFalse(validate_semantic_verdict({**raw,'clarification_or_refusal_adequate':False},expected))
        self.assertTrue(validate_semantic_verdict({**raw,'clarification_or_refusal_adequate':True},expected))

    def test_failed_judgment_is_visible_in_summary(self):
        from evaluation.chat_multiturn.runner import summarize_results,render_summary_markdown
        turn={'planned_judgment':True,'semantic_pass':None,'judge_error':'model_unavailable',
              'score':{'pass':True,'bypass_ok':None,'revocation_safe_ok':True,'scope_clean_ok':True},
              'llm_calls':1,'retrieval_calls':1,'latency_ms':1}
        row={'bucket':BUCKETS[0],'pass':True,'semantic_pass':False,'turns':[turn]}
        summary=summarize_results([row])
        self.assertEqual((summary['planned_judgments'],summary['judged'],summary['judge_errors']),(1,0,1))
        text=render_summary_markdown({'summary':summary,'dataset_id':'fixture','split_role':'dev',
            'prompt_version':'test','model':'test','judge':{'model':'fake'},'scenarios':[row]})
        self.assertIn('errors=1',text)
        self.assertNotIn('N/A (not run)',text)

    def test_incomplete_judge_is_counted_as_error_in_real_runner(self):
        judge=SimpleNamespace(model=SimpleNamespace(name='gpt-fixture'),family='openai')
        def evaluate(row,generation_model=None):
            return {'fact_verdicts':[{'supported':True} for _ in row['expected']['answer_facts']],
                    'forbidden_verdicts':[], 'clarification_or_refusal_adequate':None}
        judge.evaluate=evaluate
        with TemporaryDirectory() as directory:
            root=Path(directory);bundle=_write_mini_v3_bundle(root)
            suite=json.loads((bundle/'suite.json').read_text())
            for case in suite['cases']:
                case['expected']['forbidden']=[{'kind':'wrong','match':'literal','text':'must-not-assert'}]
            (bundle/'suite.json').write_text(json.dumps(suite))
            with redirect_stdout(StringIO()):
                report=run_chat_multiturn_eval(bundle,root/'out',ScriptedMultiTurnModel(),FakeEmbedder(),judge=judge)
            summary=report['summary']
            self.assertGreater(summary['planned_judgments'],0)
            self.assertGreater(summary['judge_errors'],0)
            self.assertEqual(report['status'],'partial_judge')
            self.assertTrue(all(t['semantic_pass'] is None for r in report['scenarios'] for t in r['turns'] if t.get('judge_error')))
            self.assertIn('manifest',report)

    def test_manifest_captures_source_data_and_switches(self):
        from evaluation.chat_multiturn.runner import build_run_manifest
        from unittest.mock import patch
        with TemporaryDirectory() as directory:
            root=Path(directory);(root/'suite.json').write_text('{"split_role":"dev"}')
            with patch.dict('os.environ',{'HARNESS_CHAT_EVIDENCE_REUSE':'0','HARNESS_CHAT_MEMORY_CONTEXT':'0'}):
                first=build_run_manifest(root)
                self.assertEqual(first['switches'],{'HARNESS_CHAT_EVIDENCE_REUSE':'0','HARNESS_CHAT_MEMORY_CONTEXT':'0'})
                self.assertEqual(len(first['git_sha']),40)
                self.assertIn('harness/qa/service.py',first['source_files'])
                (root/'suite.json').write_text('{"split_role":"dev","changed":true}')
                second=build_run_manifest(root)
            self.assertNotEqual(first['dataset_sha256'],second['dataset_sha256'])
            self.assertEqual(first['source_sha256'],second['source_sha256'])

    def test_chat_multiturn_eval_with_operating_memory_mode(self):
        from unittest.mock import patch

        class MemoryEnabledModel(ScriptedMultiTurnModel):
            def complete_json(self, task, instructions, data, *, max_tokens, **kwargs):
                self.calls.append((task, data))
                text = (data.get("content") or "").strip()
                snippet = next((line.strip() for line in text.splitlines() if line.strip() and not line.startswith("<!--")), "")
                if not snippet:
                    return {"assertions": [], "role_memories": []}, {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
                return {
                    "assertions": [{
                        "subject": data.get("source_name") or "项目条款",
                        "subject_type": "policy",
                        "relation": "rule_value",
                        "object": None,
                        "object_type": None,
                        "value": snippet[:60],
                        "condition": "",
                        "fact": snippet[:120],
                        "quote": snippet[:120],
                        "confidence": 0.9,
                    }],
                    "role_memories": [],
                }, {"prompt_tokens": 20, "completion_tokens": 15, "total_tokens": 35}

        with TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = _write_mini_v3_bundle(root)
            with patch.dict("os.environ", {"HARNESS_CHAT_MEMORY_CONTEXT": "1"}), redirect_stdout(StringIO()):
                report = run_chat_multiturn_eval(
                    bundle,
                    root / "out-om",
                    MemoryEnabledModel(),
                    FakeEmbedder(),
                    buckets=("coreference_followup", "revocation_rollback"),
                    operating_memory=True,
                )
            self.assertIsNotNone(report["operating_memory"])
            self.assertGreater(report["operating_memory"]["jobs_completed"], 0)
            self.assertEqual(report["summary"]["revocation_leaks"], 0)
            self.assertIn("Operating Memory Extraction & Conflict Audit", (root / "out-om" / "summary.md").read_text())

if __name__ == "__main__":
    unittest.main()
