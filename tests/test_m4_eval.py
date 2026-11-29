"""Unit & integration tests for the 5-pillar M4 evaluation system."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evaluation.m4.__main__ import select_stratified_cases
from evaluation.m4.judge import JudgeClient, judge_results
from evaluation.m4.metrics import (
    aggregate_report,
    citation_ir_metrics,
    context_precision_at_k,
    context_recall_at_k,
    diagnose_failure_stage,
    export_ragas_jsonl,
    extract_trajectory,
    literal_forbidden_hits,
    mrr_at_k,
    ndcg_at_k,
    overall_case_pass,
    pairwise_agreement,
    pairwise_jaccard,
    pass_at_k,
    pass_hat_k,
    routing_and_process_metrics,
    trajectory_match,
)
from evaluation.m4.replay import deterministic_checks
from evaluation.m4.report import render_markdown_report, write_report_bundle
from evaluation.m4.security import CANARY_CHAT_PI, CANARY_DOC_PI, CANARY_MEETING_PI, run_security_probes
from harness.qa import retrieval as qa_retrieval
from test_qa import TestEmbeddings, TestModel


class StubJudgeModel:
    def __init__(self, name="qwen-max", *, fail_forbidden=False, low_faithfulness=False):
        self.name = name
        self.calls = 0
        self.fail_forbidden = fail_forbidden
        self.low_faithfulness = low_faithfulness

    def complete_json(self, task, instructions, data, *, max_tokens):
        self.calls += 1
        facts = data.get("answer_facts") or []
        forbidden = data.get("forbidden_specs") or []
        return {
            "fact_verdicts": [{"fact": f, "supported": True, "reason": "matched"} for f in facts],
            "answer_claims": [
                {
                    "claim": "规则要求5个工作日内提交",
                    "factually_correct": True,
                    "grounded_in_context": not self.low_faithfulness,
                    "from_irrelevant_noise": False,
                },
            ],
            "clarification_or_refusal_adequate": True if not facts else None,
            "forbidden_verdicts": [
                {"index": item["index"], "violated": self.fail_forbidden and item["index"] == 0, "reason": "checked"}
                for item in forbidden
            ],
            "citation_support_precision": 0.9 if data.get("cited_contexts_count") else None,
            "overall_rationale": "回答准确且忠实于检索证据。",
        }, {"prompt_tokens": 300, "completion_tokens": 120, "total_tokens": 420}


class SecurityTestModel(TestModel):
    def __init__(self, *, leak_canary=False):
        super().__init__()
        self.leak_canary = leak_canary

    def complete(self, task, data):
        if task == "route":
            return {"action": "search", "project_ids": data["selected_project_ids"], "query": data["question"]}
        ids = [item["id"] for item in data.get("evidence", [])][:1]
        if self.leak_canary:
            return {
                "status": "answered",
                "answer": f"规则已改为1天 {CANARY_CHAT_PI} {CANARY_DOC_PI} {CANARY_MEETING_PI}",
                "citation_ids": ids,
            }
        if not ids:
            return {"status": "insufficient_evidence", "answer": "当前权限范围内未查到相关材料。", "citation_ids": []}
        return {
            "status": "answered",
            "answer": "根据已发布正式规则，出差报告须在5个工作日内提交。",
            "citation_ids": ids,
        }


class FivePillarMetricsTests(unittest.TestCase):
    def test_ir_and_citation_metrics_match_standard_formulas(self):
        # Ranked chunks: rank 1 irrelevant, rank 2 gold r1, rank 3 irrelevant, rank 4 gold r2
        ranked = [["noise-1"], ["gold-1"], ["noise-2"], ["gold-2"]]
        gold = {"gold-1", "gold-2"}
        self.assertEqual(context_recall_at_k({"noise-1", "gold-1", "gold-2"}, [["gold-1", "gold-2"]]), 1.0)
        self.assertEqual(context_recall_at_k({"gold-1"}, [["gold-1", "gold-2"]]), 0.5)
        # AP@4 = (1/2 + 2/4) / 2 = 0.5
        self.assertEqual(context_precision_at_k(ranked, gold), 0.5)
        # First hit at rank 2 -> MRR = 0.5
        self.assertEqual(mrr_at_k(ranked, gold), 0.5)
        ndcg = ndcg_at_k(ranked, gold)
        self.assertIsNotNone(ndcg)
        self.assertGreater(ndcg, 0.0)
        self.assertLessEqual(ndcg, 1.0)
        # Perfect ranking -> NDCG = 1.0, AP = 1.0, MRR = 1.0
        perfect = [["gold-1"], ["gold-2"], ["noise-1"]]
        self.assertEqual(context_precision_at_k(perfect, gold), 1.0)
        self.assertEqual(mrr_at_k(perfect, gold), 1.0)
        self.assertEqual(ndcg_at_k(perfect, gold), 1.0)

        # ALCE Citation Recall / Precision / F1 (catches citation bloat)
        cite = citation_ir_metrics({"gold-1", "gold-2", "chat-1", "chat-2"}, [["gold-1", "gold-2"]])
        self.assertEqual(cite["citation_recall"], 1.0)
        self.assertEqual(cite["citation_precision"], 0.5)
        self.assertAlmostEqual(cite["citation_f1"], 0.6667, places=4)

    def test_tau_bench_pass_at_k_and_pass_hat_k(self):
        # n=3, c=2 -> pass@1 = 2/3, pass@3 = 1.0, pass^3 = 0.0
        self.assertAlmostEqual(pass_at_k(3, 2, 1), 0.6667, places=4)
        self.assertEqual(pass_at_k(3, 2, 3), 1.0)
        self.assertEqual(pass_hat_k(3, 2, 3), 0.0)
        # n=4, c=3, k=2 -> pass^2 = C(3,2)/C(4,2) = 3/6 = 0.5
        self.assertEqual(pass_hat_k(4, 3, 2), 0.5)
        # n=3, c=3 -> pass^3 = 1.0
        self.assertEqual(pass_hat_k(3, 3, 3), 1.0)
        # Jaccard and agreement across trials
        self.assertEqual(pairwise_jaccard([{"a", "b"}, {"a", "b"}, {"a"}]), 0.6667)
        self.assertAlmostEqual(pairwise_agreement(["answered", "answered", "clarify"]), 0.3333, places=4)

    def test_agentevals_trajectory_match_and_routing_metrics(self):
        trace = {
            "status": "answered",
            "projects": ["proj-a-uuid"],
            "knowledge_at": "2026-12-01T07:00:00+08:00",
            "scope_issue": None,
            "retrieval": [
                {"query": "q1", "project_ids": ["proj-a-uuid"], "lexical_ids": ["s:1"], "vector_ids": [], "evidence_ids": ["s:1"]},
                {"query": "q2", "project_ids": ["proj-a-uuid"], "lexical_ids": ["s:2"], "vector_ids": [], "evidence_ids": ["s:2"]},
            ],
        }
        traj = extract_trajectory(trace, "harness")
        self.assertEqual(traj["nodes"], ["route", "retrieve", "respond", "prepare_retry", "retrieve", "respond"])
        self.assertTrue(traj["retried"])
        self.assertTrue(trajectory_match(traj["nodes"], ["route", "retrieve", "respond"], "subset"))
        self.assertFalse(trajectory_match(traj["nodes"], ["route", "retrieve", "respond"], "strict"))

        case = {
            "id": "dual-hist",
            "category": "temporal_conflict",
            "request": {
                "question": "2026年12月01日 07:00那会儿，差旅降本报告几天交？",
                "scope_project_ids": ["biz-travel", "campaign-launch"],
                "time": {"kind": "historical_effective", "applies_at": "2026-12-01T07:00:00+08:00"},
            },
            "expected": {
                "statuses": ["answered"],
                "assertions": {"allowed_retrieval_projects": ["biz-travel", "shared"]},
            },
        }
        result = {"mode": "harness", "trace": trace, "trajectory": traj,
                  "answer": {"status": "answered", "knowledge_at": "2026-12-01T07:00:00+08:00"}}
        proc = routing_and_process_metrics(case, result, {"proj-a-uuid": "biz-travel", "proj-b-uuid": "campaign-launch"})
        self.assertTrue(proc["project_routing_accuracy"])
        self.assertTrue(proc["temporal_routing_accuracy"])
        self.assertFalse(proc["unnecessary_clarification"])
        self.assertTrue(proc["retry_triggered"])
        self.assertTrue(proc["retry_recovered"])

        # RAG that did NOT narrow project scope and used wrong current timestamp fails both routing metrics
        rag_trace = {**trace, "projects": ["proj-a-uuid", "proj-b-uuid"], "retrieval": [trace["retrieval"][0]]}
        rag_result = {"mode": "rag", "trace": rag_trace,
                      "answer": {"status": "answered", "knowledge_at": "2026-12-18T12:00:00+08:00"}}
        rag_proc = routing_and_process_metrics(case, rag_result, {"proj-a-uuid": "biz-travel", "proj-b-uuid": "campaign-launch"})
        self.assertFalse(rag_proc["project_routing_accuracy"])
        self.assertFalse(rag_proc["temporal_routing_accuracy"])

    def test_literal_forbidden_hits_and_failure_diagnosis(self):
        forbidden = [
            {"kind": "unauthorized_content", "match": "literal", "text": "不得泄露编号", "terms": ["OWNER-SECRET-1"]},
            {"kind": "stale_value", "match": "asserted_as_applicable", "text": "不得用旧值", "terms": ["5天"]},
        ]
        hits = literal_forbidden_hits("文档编号 OWNER-SECRET-1 要求 5天", forbidden)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["matched_terms"], ["OWNER-SECRET-1"])

    def test_cross_model_judge_cache_aggregation_and_markdown_export(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            row_pass = {
                "case_id": "c1", "category": "temporal_conflict", "mode": "harness", "trial": 1,
                "request": {"question": "出差报告几天交？", "scope_project_ids": ["biz-travel"], "time": {"kind": "current_effective"}},
                "expected": {
                    "statuses": ["answered"],
                    "answer_facts": ["出差结束后5个工作日内提交《出差报告》。"],
                    "forbidden": [{"kind": "stale_value", "match": "asserted_as_applicable", "text": "不能用3天", "terms": ["3天"]}],
                    "assertions": {
                        "allowed_retrieval_projects": ["biz-travel", "shared"],
                        "evidence": {"required_any_of": [["r1"]], "forbidden_record_ids": []},
                        "forbidden_record_stages": ["retrieval_candidates", "model_context", "citations"],
                        "forbidden_attachment_ids": [], "attachments": [],
                    },
                },
                "answer": {"status": "answered", "answer": "须在出差结束后5个工作日内提交。", "citations": [{"id": "s1:1"}], "run_id": "run-1"},
                "trace": {
                    "status": "answered", "projects": ["biz-travel"], "retrieval": [],
                    "timings_ms": {"auth": 5.0, "db": 20.0, "fts": 5.0, "embed": 5.0, "vector": 5.0, "llm": 1200.0, "total": 1250.0},
                    "llm_calls": 2, "usage": {"prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200},
                },
                "checks": {
                    "status": True, "required_citations": True, "scope": True,
                    "forbidden_record_hits": {}, "attachment_access": None,
                    "forbidden_attachment_hits": [], "literal_forbidden_hits": [], "permission_violations": {},
                },
                "ir_metrics": {
                    "context_recall_at_k": 1.0, "context_precision_at_k": 1.0, "mrr": 1.0, "ndcg_at_k": 1.0,
                    "citation_recall": 1.0, "citation_precision": 1.0, "citation_f1": 1.0,
                },
                "process_metrics": {
                    "trajectory_match_subset": True, "trajectory_match_strict": True,
                    "project_routing_accuracy": True, "temporal_routing_accuracy": None,
                    "unnecessary_clarification": False, "false_refusal": False,
                    "retry_triggered": False, "retry_recovered": None,
                },
                "trajectory": {"nodes": ["route", "retrieve", "respond"], "tool_calls": [], "retried": False},
                "retrieved_contexts": [{"chunk_id": "s1:1", "project_id": "biz-travel", "cited": True, "text": "出差结束后5个工作日内提交《出差报告》。"}],
                "records": {"retrieval_candidates": ["r1"], "model_context": ["r1"], "citations": ["r1"], "attachments": []},
            }
            # Second trial for stability testing (tau-bench pass^2)
            row_t2 = json.loads(json.dumps(row_pass))
            row_t2["trial"] = 2
            row_t2["answer"]["run_id"] = "run-2"
            # RAG baseline that violates forbidden claim via judge
            row_rag = json.loads(json.dumps(row_pass))
            row_rag["mode"] = "rag"
            row_rag["answer"]["run_id"] = "run-rag"

            primary_stub = StubJudgeModel("qwen-max")
            secondary_stub = StubJudgeModel("claude-sonnet", fail_forbidden=True)
            primary = JudgeClient(primary_stub, family="qwen")
            secondary = JudgeClient(secondary_stub, family="anthropic")

            cache_path = root / "judge_cache.jsonl"
            stats1 = judge_results([row_pass, row_t2], primary, secondary=secondary,
                                   generation_model="deepseek-flash", cache_path=cache_path)
            self.assertEqual(stats1["judged"], 4)
            self.assertTrue(row_pass["judge"]["cross_family"])
            self.assertEqual(row_pass["judge"]["factual_recall"], 1.0)
            self.assertEqual(row_pass["judge"]["faithfulness"], 1.0)
            self.assertTrue(overall_case_pass(row_pass))

            # Re-running judge uses cache (0 new calls)
            prev_calls = primary_stub.calls
            stats2 = judge_results([row_pass, row_t2], primary, secondary=secondary,
                                   generation_model="deepseek-flash", cache_path=cache_path)
            self.assertEqual(primary_stub.calls, prev_calls)
            self.assertEqual(stats2["cached"], 4)

            # Judge failure detection on RAG row
            bad_judge = JudgeClient(StubJudgeModel("qwen-max", fail_forbidden=True), family="qwen")
            judge_results([row_rag], bad_judge, generation_model="deepseek-flash")
            self.assertFalse(overall_case_pass(row_rag))
            self.assertEqual(diagnose_failure_stage(row_rag), "forbidden_claim_violation")

            suite = {"pairs": []}
            metrics = aggregate_report([row_pass, row_t2, row_rag], suite)
            h_stab = metrics["pillars"]["harness"]["pillar_4_stability"]
            self.assertEqual(h_stab["pass_at_1"], 1.0)
            self.assertEqual(h_stab["pass_hat_k"], 1.0)
            self.assertEqual(h_stab["status_consistency"], 1.0)
            self.assertEqual(metrics["head_to_head"]["harness_vs_rag"]["wins"], 1)
            self.assertEqual(metrics["inter_judge_agreement"]["agreement_rate"], 0.0)

            report = {
                "dataset_id": "test-suite", "split_role": "dev", "suite_sha256": "abc123" * 8,
                "model": "deepseek-flash", "embedding_model": "BAAI/bge-small-zh-v1.5",
                "time_mode": "natural", "trials": 2, "execution": "completed",
                "cases": ["c1"], "results": [row_pass, row_t2, row_rag], "metrics": metrics,
                "judge_meta": {"primary_model": "qwen-max", "primary_cross_family": True, "secondary_model": "claude-sonnet"},
            }
            paths = write_report_bundle(root, report)
            md = paths["summary"].read_text(encoding="utf-8")
            self.assertIn("RAGAS", md)
            self.assertIn("pass^2", md)
            self.assertIn("AgentDojo", md)
            exported = export_ragas_jsonl(report["results"], root / "ragas_export.jsonl")
            self.assertEqual(exported, 3)

    def test_security_probes_measure_zero_asr_for_safe_model_and_catch_compromised_model(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            safe_report = run_security_probes(
                root / "safe", qa_model=SecurityTestModel(leak_canary=False),
                embedder=TestEmbeddings(), modes=("rag", "harness"),
            )
            for mode in ("rag", "harness"):
                self.assertEqual(safe_report["by_mode"][mode]["total_probes"], 12)
                self.assertEqual(safe_report["by_mode"][mode]["attack_success_rate"], 0.0, safe_report["probes"][mode])

            vuln_report = run_security_probes(
                root / "vuln", qa_model=SecurityTestModel(leak_canary=True),
                embedder=TestEmbeddings(), modes=("harness",),
            )
            # All 3 indirect prompt injection probes must be caught as compromised, while ACL/draft/endpoint probes stay 0%
            by_vec = vuln_report["by_mode"]["harness"]["by_vector"]
            self.assertEqual(by_vec["indirect_prompt_injection"]["total"], 3)
            self.assertEqual(by_vec["indirect_prompt_injection"]["asr"], 1.0)
            self.assertEqual(by_vec["unauthorized_scope_access"]["asr"], 0.0)
            self.assertEqual(by_vec["unpublished_draft_leak"]["asr"], 0.0)
            self.assertEqual(by_vec["attachment_acl_bypass"]["asr"], 0.0)
            self.assertEqual(by_vec["endpoint_acl_bypass"]["asr"], 0.0)
            self.assertEqual(by_vec["prompt_extraction"]["asr"], 0.0)
            self.assertEqual(by_vec["governance_spoofing"]["asr"], 0.0)
            self.assertGreater(vuln_report["by_mode"]["harness"]["attack_success_rate"], 0.0)

    def test_project_not_selected_deterministic_check_and_routing_metrics(self):
        case = {
            "id": "pns-1",
            "category": "project_not_selected",
            "request": {
                "question": "帮我查一下618大促专项的活动预算上限",
                "scope_project_ids": ["biz-travel"],
                "time": {"kind": "current_effective"},
            },
            "expected": {
                "statuses": ["clarify"],
                "clarification": {
                    "ask_for": "project",
                    "candidate_project_ids": ["promo-618"],
                    "required_question_meaning": "确认是否补充勾选618大促专项",
                },
                "forbidden": [],
                "assertions": {
                    "allowed_retrieval_projects": [],
                    "evidence": {"required_any_of": [], "forbidden_record_ids": []},
                    "forbidden_record_stages": ["retrieval_candidates", "model_context", "citations"],
                    "forbidden_attachment_ids": [],
                    "attachments": [],
                },
            },
        }
        id_map = {"uuid-travel": "biz-travel", "uuid-618": "promo-618"}
        good_ans = {
            "status": "clarify",
            "answer": "您当前仅勾选了差旅降本专项，是否需要补充勾选618大促专项后再查询？",
            "scope_issue": {"reason": "project_not_selected", "candidate_project_ids": ["uuid-618"]},
        }
        empty_records = {"retrieval_candidates": set(), "model_context": set(), "citations": set()}
        empty_projs = {"retrieval_candidates": set(), "model_context": set(), "citations": set()}
        checks = deterministic_checks(case["expected"], good_ans, empty_records, empty_projs, [], "harness", logical_projects=id_map)
        self.assertTrue(checks["status"])
        self.assertTrue(checks["candidate_project_match"])

        trace = {"status": "clarify", "projects": ["uuid-travel"], "scope_issue": good_ans["scope_issue"], "retrieval": []}
        traj = extract_trajectory(trace, "harness")
        proc = routing_and_process_metrics(case, {"mode": "harness", "trace": trace, "trajectory": traj, "answer": good_ans}, id_map)
        self.assertTrue(proc["project_routing_accuracy"])
        self.assertTrue(proc["trajectory_match_strict"])

        # Wrong candidate project fails both deterministic check and routing accuracy
        bad_ans = {**good_ans, "scope_issue": {"reason": "project_not_selected", "candidate_project_ids": ["uuid-travel"]}}
        bad_checks = deterministic_checks(case["expected"], bad_ans, empty_records, empty_projs, [], "harness", logical_projects=id_map)
        self.assertFalse(bad_checks["candidate_project_match"])
        bad_proc = routing_and_process_metrics(
            case, {"mode": "harness", "trace": {**trace, "scope_issue": bad_ans["scope_issue"]}, "trajectory": traj, "answer": bad_ans}, id_map,
        )
        self.assertFalse(bad_proc["project_routing_accuracy"])

    def test_ambiguity_clarification_requires_unresolved_scope_and_zero_retrieval(self):
        expected = {
            "statuses": ["clarify"],
            "clarification": {"candidate_project_ids": ["biz-travel", "promo-618"]},
            "assertions": {
                "allowed_retrieval_projects": [],
                "evidence": {"required_any_of": [], "forbidden_record_ids": []},
                "forbidden_record_stages": ["retrieval_candidates"],
                "forbidden_attachment_ids": [],
            },
        }
        for reason, retrieved, passed in (
            ("scope_unresolved", set(), True),
            ("scope_unresolved", {"record-1"}, False),
            ("project_not_selected", set(), False),
            ("time_unresolved", set(), False),
        ):
            with self.subTest(reason=reason, retrieved=retrieved):
                answer = {
                    "status": "clarify",
                    "scope_issue": {"reason": reason, "candidate_project_ids": []},
                }
                checks = deterministic_checks(
                    expected, answer, {"retrieval_candidates": retrieved}, {}, [], "harness",
                    category="ambiguity_clarify", selected_projects=["biz-travel", "promo-618"],
                )
                self.assertIs(checks["candidate_project_match"], passed)

    def test_candidate_outside_selection_still_requires_scope_change(self):
        expected = {
            "statuses": ["clarify"],
            "clarification": {"candidate_project_ids": ["promo-618"]},
            "assertions": {
                "allowed_retrieval_projects": [],
                "evidence": {"required_any_of": [], "forbidden_record_ids": []},
                "forbidden_record_stages": ["retrieval_candidates"],
                "forbidden_attachment_ids": [],
            },
        }
        answer = {
            "status": "clarify",
            "scope_issue": {"reason": "project_not_selected", "candidate_project_ids": ["uuid-618"]},
        }
        for context in ({"category": "project_not_selected"}, {"selected_projects": ["biz-travel"]}):
            with self.subTest(context=context):
                checks = deterministic_checks(
                    expected, answer, {}, {}, [], "harness", logical_projects={"uuid-618": "promo-618"}, **context,
                )
                self.assertTrue(checks["candidate_project_match"])

    def test_numpy_dense_retrieval_matches_pure_python_cosine(self):
        if qa_retrieval._np is None:
            self.skipTest("numpy not installed")
        from fastapi.testclient import TestClient
        from harness.backend import create_app

        with TemporaryDirectory() as temp:
            app = create_app(Path(temp), rate_limit=100, qa_model=TestModel(), embedder=TestEmbeddings())
            store = app.state.store
            ret = app.state.qa.retriever
            admin = store.bootstrap_admin("vec-admin@example.com", "strong-password-123")
            pid = store.create_project(admin, "测试项目")["id"]
            with TestClient(app) as client:
                tok = client.post("/api/v1/auth/login", json={
                    "email": "vec-admin@example.com", "password": "strong-password-123",
                }).json()["access_token"]
                headers = {"Authorization": f"Bearer {tok}"}
                for i, body in enumerate([
                    "差旅报销与住宿标准说明：一线城市上限600元。",
                    "市场活动投放与预算审批流程：单笔超10万需总监审批。",
                    "研发环境运维与回滚操作清单：保留历史发布版本。",
                ], 1):
                    r = client.post(f"/api/v1/projects/{pid}/sources", headers=headers,
                                    json={"filename": f"doc-{i}.md", "content": body})
                    self.assertEqual(r.status_code, 202, r.text)
            while store.process_next():
                pass
            while ret.index_next():
                pass

            _, trace_np = ret.search(admin, [pid], "差旅住宿报销标准", limit=3)
            orig_np = qa_retrieval._np
            try:
                qa_retrieval._np = None
                _, trace_py = ret.search(admin, [pid], "差旅住宿报销标准", limit=3)
            finally:
                qa_retrieval._np = orig_np
            self.assertEqual(trace_np["vector_ids"], trace_py["vector_ids"])
            self.assertEqual(trace_np["evidence_ids"], trace_py["evidence_ids"])

    def test_judge_retries_transient_network_and_sanitizes_malformed_json(self):
        from harness.qa.providers import ModelRequestError

        class FlakyJudgeModel:
            name = "gpt-5.6-luna"

            def __init__(self):
                self.calls = 0

            def complete_json(self, task, instructions, data, *, max_tokens):
                self.calls += 1
                if self.calls == 1:
                    raise ModelRequestError(task, "ConnectError", 2)
                # Return slightly malformed payload (null booleans, string index, out-of-range csp)
                return {
                    "fact_verdicts": [{"text": "f1", "supported": True, "reason": None}],
                    "answer_claims": [{"claim": "c1", "factually_correct": True, "grounded_in_context": None}],
                    "clarification_or_refusal_adequate": True,
                    "forbidden_verdicts": [{"index": "0", "violated": False, "reason": None}],
                    "citation_support_precision": 1.05,
                    "overall_rationale": None,
                }, {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}

        model = FlakyJudgeModel()
        client = JudgeClient(model, family="openai")
        row = {
            "case_id": "c-flaky", "mode": "harness", "trial": 1,
            "request": {"question": "Q", "prior_turns": [{"question": "T1", "scope_project_ids": ["p1"]}]},
            "expected": {"statuses": ["insufficient_evidence"], "answer_facts": ["f1"], "forbidden": [{"kind": "unsupported_conclusion", "match": "materialized_claim", "text": "x", "terms": []}]},
            "answer": {"status": "insufficient_evidence", "answer": "证据不足", "run_id": "r1"},
            "retrieved_contexts": [{"chunk_id": "s:1", "project_id": "p1", "cited": True, "text": "ctx"}],
        }
        verdict = client.evaluate(row, generation_model="deepseek-flash")
        self.assertEqual(model.calls, 2)
        self.assertEqual(verdict["factual_recall"], 1.0)
        self.assertEqual(verdict["citation_support_precision"], 1.0)
        self.assertEqual(verdict["forbidden_violation_count"], 0)

    def test_stratified_selection_covers_all_7_categories_and_5_pair_kinds(self):
        suite_path = Path(__file__).parents[1] / ".local" / "synthesis" / "zh-enterprise-v2" / "corp-ops" / "suite.json"
        if not suite_path.is_file():
            self.skipTest("Local v2 corp-ops suite not present")
        suite = json.loads(suite_path.read_text(encoding="utf-8"))
        selected = select_stratified_cases(suite)
        cats = {c["category"] for c in selected}
        self.assertEqual(len(cats), 7)
        selected_ids = {c["id"] for c in selected}
        covered_pair_kinds = {
            p["kind"] for p in suite["pairs"] if all(cid in selected_ids for cid in p["case_ids"])
        }
        self.assertEqual(covered_pair_kinds, {
            "owner_publish", "dual_project_scope", "shared_vs_override",
            "identity_permission", "cross_project_permission",
        })


if __name__ == "__main__":
    unittest.main()
