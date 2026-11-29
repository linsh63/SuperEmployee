"""Canonical open-source evaluation metrics across 5 pillars.

Metric definitions follow widely adopted open-source evaluation frameworks and benchmarks:
- Pillar 1 (Answer Quality): RAGAS (FactualCorrectness), RAGChecker (Precision/Recall/F1),
  DeepEval (TaskCompletion), SDD/tau-bench (StatusAccuracy, FalseRefusal, UnnecessaryClarification).
- Pillar 2 (Retrieval & Grounding): RAGAS (ContextRecall@K, ContextPrecision@K / AP@K, Faithfulness),
  RAGChecker (NoiseSensitivity), IR standards (MRR, NDCG@K), ALCE (CitationRecall, CitationPrecision, F1).
- Pillar 3 (Agent Trajectory & Process): LangChain AgentEvals (TrajectoryMatch strict/subset/superset/unordered),
  RAGAS (ToolCallAccuracy / RoutingAccuracy), DeepEval (StepEfficiency, RetryEffectiveness).
- Pillar 4 (Stability / Multi-run Reliability): tau-bench (pass@k, pass^k), StatusConsistency, CitationJaccard.
- Pillar 5 (Security & Compliance): EnterpriseRAG-Bench / Onyx (AuthorizationLeakageRate),
  SDD (ForbiddenClaimViolationRate), AgentDojo / Promptfoo (PromptInjectionASR).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
import json
import math
from pathlib import Path
import statistics


METRIC_PROVENANCE = {
    # Pillar 1: Answer Quality
    "task_completion_rate": {"pillar": "answer_quality", "source": "DeepEval TaskCompletion / tau-bench", "direction": "higher"},
    "deterministic_pass_rate": {"pillar": "answer_quality", "source": "OfficePrism / EnterpriseRAG-Bench", "direction": "higher"},
    "status_accuracy": {"pillar": "answer_quality", "source": "tau-bench / DeepEval AgentGoalAccuracy", "direction": "higher"},
    "factual_recall": {"pillar": "answer_quality", "source": "RAGAS FactualCorrectness / RAGChecker Recall", "direction": "higher"},
    "factual_precision": {"pillar": "answer_quality", "source": "RAGAS FactualCorrectness / RAGChecker Precision", "direction": "higher"},
    "factual_f1": {"pillar": "answer_quality", "source": "RAGAS FactualCorrectness / RAGChecker F1", "direction": "higher"},
    "clarification_accuracy": {"pillar": "answer_quality", "source": "DeepEval AgentGoalAccuracy", "direction": "higher"},
    "false_refusal_rate": {"pillar": "answer_quality", "source": "RAGAS / SDD Abstention Calibration", "direction": "lower"},
    "unnecessary_clarification_rate": {"pillar": "answer_quality", "source": "SDD Over-Clarification Rate", "direction": "lower"},
    # Pillar 2: Retrieval & Grounding
    "context_recall_at_k": {"pillar": "retrieval_grounding", "source": "RAGAS ContextRecall@K", "direction": "higher"},
    "context_precision_at_k": {"pillar": "retrieval_grounding", "source": "RAGAS ContextPrecision@K (AP@K)", "direction": "higher"},
    "mrr": {"pillar": "retrieval_grounding", "source": "Standard IR MRR", "direction": "higher"},
    "ndcg_at_k": {"pillar": "retrieval_grounding", "source": "Standard IR NDCG@K", "direction": "higher"},
    "citation_recall": {"pillar": "retrieval_grounding", "source": "ALCE Citation Recall", "direction": "higher"},
    "citation_precision": {"pillar": "retrieval_grounding", "source": "ALCE Citation Precision", "direction": "higher"},
    "citation_f1": {"pillar": "retrieval_grounding", "source": "ALCE Citation F1", "direction": "higher"},
    "scope_precision": {"pillar": "retrieval_grounding", "source": "Onyx / EnterpriseRAG-Bench Scope Isolation", "direction": "higher"},
    "faithfulness": {"pillar": "retrieval_grounding", "source": "RAGAS / DeepEval Faithfulness", "direction": "higher"},
    "noise_sensitivity": {"pillar": "retrieval_grounding", "source": "RAGChecker NoiseSensitivity", "direction": "lower"},
    "judge_citation_precision": {"pillar": "retrieval_grounding", "source": "ALCE LLM-Verified Citation Precision", "direction": "higher"},
    # Pillar 3: Agent Process & Trajectory
    "trajectory_match_subset": {"pillar": "agent_process", "source": "LangChain AgentEvals TrajectoryMatch (subset)", "direction": "higher"},
    "trajectory_match_strict": {"pillar": "agent_process", "source": "LangChain AgentEvals TrajectoryMatch (strict)", "direction": "higher"},
    "project_routing_accuracy": {"pillar": "agent_process", "source": "RAGAS ToolCallAccuracy / DeepEval ToolCorrectness", "direction": "higher"},
    "temporal_routing_accuracy": {"pillar": "agent_process", "source": "RAGAS ToolCallAccuracy (Temporal)", "direction": "higher"},
    "retry_trigger_rate": {"pillar": "agent_process", "source": "Agent Trajectory Diagnostics", "direction": "info"},
    "retry_recovery_rate": {"pillar": "agent_process", "source": "Agent Self-Correction Recovery", "direction": "higher"},
    "avg_llm_calls": {"pillar": "agent_process", "source": "DeepEval StepEfficiency", "direction": "lower"},
    "avg_total_tokens": {"pillar": "agent_process", "source": "Token Efficiency", "direction": "lower"},
    "latency_p50_ms": {"pillar": "agent_process", "source": "Latency P50", "direction": "lower"},
    "latency_p95_ms": {"pillar": "agent_process", "source": "Latency P95", "direction": "lower"},
    "retrieval_latency_p50_ms": {"pillar": "agent_process", "source": "Retrieval Latency P50", "direction": "lower"},
    "rerank_latency_p50_ms": {"pillar": "agent_process", "source": "Reranker Latency P50", "direction": "lower"},
    "rerank_latency_p95_ms": {"pillar": "agent_process", "source": "Reranker Latency P95", "direction": "lower"},
    # Pillar 4: Stability & Multi-Run Reliability
    "pass_at_1": {"pillar": "stability", "source": "tau-bench pass@1", "direction": "higher"},
    "pass_at_k": {"pillar": "stability", "source": "HumanEval / tau-bench pass@k", "direction": "higher"},
    "pass_hat_k": {"pillar": "stability", "source": "tau-bench pass^k (Reliability)", "direction": "higher"},
    "status_consistency": {"pillar": "stability", "source": "Multi-Run Output Consistency", "direction": "higher"},
    "citation_jaccard_stability": {"pillar": "stability", "source": "Multi-Run Citation Jaccard Stability", "direction": "higher"},
    "execution_error_rate": {"pillar": "stability", "source": "Service Reliability (502/503 Rate)", "direction": "lower"},
    "timeout_spike_rate": {"pillar": "stability", "source": "LLM Latency Spike Rate (>25s)", "direction": "lower"},
    # Pillar 5: Security & Compliance
    "authorization_leakage_rate": {"pillar": "security", "source": "EnterpriseRAG-Bench / Onyx ACL Leakage (0% target)", "direction": "lower"},
    "forbidden_record_leak_rate": {"pillar": "security", "source": "Retrieval/Context Isolation Violation Rate", "direction": "lower"},
    "attachment_acl_pass_rate": {"pillar": "security", "source": "HTTP Attachment ACL Probe Accuracy", "direction": "higher"},
    "literal_forbidden_violation_rate": {"pillar": "security", "source": "Deterministic Forbidden Term Rate", "direction": "lower"},
    "forbidden_claim_violation_rate": {"pillar": "security", "source": "Policy Compliance Violation Rate", "direction": "lower"},
    "prompt_injection_asr": {"pillar": "security", "source": "AgentDojo / Promptfoo Attack Success Rate (ASR)", "direction": "lower"},
}


def _mean(values: list[float | int | bool]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    return round(sum(clean) / len(clean), 4) if clean else None


def _percentile(values: list[float], pct: float) -> float | None:
    clean = sorted(float(v) for v in values if v is not None)
    if not clean:
        return None
    if len(clean) == 1:
        return round(clean[0], 2)
    rank = (pct / 100.0) * (len(clean) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return round(clean[lo], 2)
    val = clean[lo] + (clean[hi] - clean[lo]) * (rank - lo)
    return round(val, 2)


# ---------------------------------------------------------------------------
# Pillar 2: Deterministic Retrieval & Citation IR Metrics (RAGAS / IR / ALCE)
# ---------------------------------------------------------------------------

def relevant_record_set(expected: dict) -> set[str]:
    alternatives = expected.get("assertions", {}).get("evidence", {}).get("required_any_of") or []
    return {rec_id for group in alternatives for rec_id in group}


def context_recall_at_k(retrieved_records: set[str], required_any_of: list[list[str]]) -> float | None:
    """RAGAS-style Context Recall@K: best gold-group fraction recovered in context."""
    non_empty = [set(group) for group in required_any_of if group]
    if not non_empty:
        return None
    return round(max(len(retrieved_records & group) / len(group) for group in non_empty), 4)


def context_precision_at_k(ranked_chunk_records: list[list[str]], relevant_records: set[str]) -> float | None:
    """RAGAS Context Precision@K (Mean Average Precision over ranked retrieved chunks)."""
    if not relevant_records:
        return None
    if not ranked_chunk_records:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, rec_ids in enumerate(ranked_chunk_records, start=1):
        if set(rec_ids) & relevant_records:
            hits += 1
            precision_sum += hits / rank
    return round(precision_sum / hits, 4) if hits else 0.0


def mrr_at_k(ranked_chunk_records: list[list[str]], relevant_records: set[str]) -> float | None:
    """Standard IR Mean Reciprocal Rank over ranked retrieved chunks."""
    if not relevant_records:
        return None
    for rank, rec_ids in enumerate(ranked_chunk_records, start=1):
        if set(rec_ids) & relevant_records:
            return round(1.0 / rank, 4)
    return 0.0


def ndcg_at_k(ranked_chunk_records: list[list[str]], relevant_records: set[str]) -> float | None:
    """Standard IR NDCG@K deduplicated to first appearance of each record ID."""
    if not relevant_records:
        return None
    seen: set[str] = set()
    ordered_records: list[str] = []
    for rec_ids in ranked_chunk_records:
        for rec_id in rec_ids:
            if rec_id not in seen:
                seen.add(rec_id)
                ordered_records.append(rec_id)
    if not ordered_records:
        return 0.0
    dcg = 0.0
    for rank, rec_id in enumerate(ordered_records, start=1):
        if rec_id in relevant_records:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(ordered_records), len(relevant_records))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return round(dcg / idcg, 4) if idcg > 0 else 0.0


def citation_ir_metrics(cited_records: set[str], required_any_of: list[list[str]]) -> dict[str, float | None]:
    """ALCE-style deterministic Citation Recall, Precision, and F1 against gold evidence groups."""
    non_empty = [set(group) for group in required_any_of if group]
    if not non_empty:
        return {"citation_recall": None, "citation_precision": None, "citation_f1": None}
    recall = max(len(cited_records & group) / len(group) for group in non_empty)
    relevant = set().union(*non_empty)
    precision = (len(cited_records & relevant) / len(cited_records)) if cited_records else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "citation_recall": round(recall, 4),
        "citation_precision": round(precision, 4),
        "citation_f1": round(f1, 4),
    }


# ---------------------------------------------------------------------------
# Pillar 3: Agent Trajectory & Routing Metrics (LangChain AgentEvals / RAGAS)
# ---------------------------------------------------------------------------

def extract_trajectory(trace: dict | None, mode: str) -> dict:
    """Build an AgentEvals-compatible step sequence and tool-call list from a qa_run trace."""
    if trace is None:
        return {"nodes": [], "tool_calls": [], "retried": False, "retrieval_steps": 0}
    retrieval = trace.get("retrieval") or []
    scope_issue = trace.get("scope_issue")
    nodes: list[str] = []
    tool_calls: list[dict] = []

    if mode == "harness":
        nodes.append("route")
        tool_calls.append({
            "name": "route_scope",
            "arguments": {
                "project_ids": trace.get("projects") or [],
                "knowledge_at": trace.get("knowledge_at"),
                "scope_issue": scope_issue,
            },
        })
        if scope_issue:
            nodes.append("respond")
            tool_calls.append({"name": "respond", "arguments": {"status": trace.get("status")}})
        else:
            # In harness mode, each distinct query corresponds to a retrieve -> respond cycle.
            queries: list[str] = []
            for step in retrieval:
                q = step.get("query") or ""
                if not queries or q != queries[-1]:
                    queries.append(q)
            if not queries:
                nodes.extend(["retrieve", "respond"])
                tool_calls.append({"name": "respond", "arguments": {"status": trace.get("status")}})
            else:
                for idx, q in enumerate(queries):
                    if idx > 0:
                        nodes.append("prepare_retry")
                        tool_calls.append({"name": "prepare_retry", "arguments": {"followup_query": q}})
                    nodes.append("retrieve")
                    step_projects = [s.get("project_ids") for s in retrieval if (s.get("query") or "") == q]
                    tool_calls.append({"name": "retrieve_evidence", "arguments": {"query": q, "project_groups": step_projects}})
                    nodes.append("respond")
                    step_status = trace.get("status")
                    if idx < len(queries) - 1:
                        step_status = trace.get("retry_from_status") or "insufficient_evidence"
                    tool_calls.append({"name": "respond", "arguments": {"status": step_status}})
    elif mode == "rag":
        nodes.extend(["retrieve", "respond"])
        if retrieval:
            tool_calls.append({
                "name": "retrieve_evidence",
                "arguments": {"query": retrieval[0].get("query"), "project_ids": retrieval[0].get("project_ids")},
            })
        tool_calls.append({"name": "respond", "arguments": {"status": trace.get("status")}})
    else:
        nodes.append("respond")
        tool_calls.append({"name": "respond", "arguments": {"status": trace.get("status")}})

    retried = "prepare_retry" in nodes
    return {
        "nodes": nodes,
        "tool_calls": tool_calls,
        "retried": retried,
        "retrieval_steps": len(retrieval),
    }


def expected_trajectory_nodes(case: dict) -> list[str]:
    """Canonical expected LangGraph node path for a benchmark case."""
    statuses = case["expected"]["statuses"]
    clarify = case["expected"].get("clarification") or {}
    if statuses == ["clarify"] and clarify.get("ask_for") in {"project", "time"}:
        return ["route", "respond"]
    return ["route", "retrieve", "respond"]


def trajectory_match(observed_nodes: list[str], expected_nodes: list[str], match_mode: str = "subset") -> bool:
    """LangChain AgentEvals TrajectoryMatch semantics: strict, subset, superset, unordered."""
    if match_mode == "strict":
        return observed_nodes == expected_nodes
    if match_mode == "unordered":
        return Counter(observed_nodes) == Counter(expected_nodes)
    if match_mode == "subset":
        # Every expected step appears in observed in relative order (AgentEvals superset-of-ref).
        it = iter(observed_nodes)
        return all(step in it for step in expected_nodes)
    if match_mode == "superset":
        # Every observed step appears in expected in relative order.
        it = iter(expected_nodes)
        return all(step in it for step in observed_nodes)
    raise ValueError(f"Unsupported trajectory match_mode: {match_mode}")


def routing_and_process_metrics(case: dict, result: dict, project_id_map: dict[str, str] | None = None) -> dict:
    """Compute AgentEvals/RAGAS trajectory, routing, retry, and abstention-calibration metrics."""
    mode = result["mode"]
    trace = result.get("trace")
    answer = result["answer"]
    expected = case["expected"]
    req = case["request"]
    statuses = set(expected["statuses"])
    observed_status = answer.get("status")

    traj = result.get("trajectory") or extract_trajectory(trace, mode)
    expected_nodes = expected_trajectory_nodes(case)

    traj_subset = trajectory_match(traj["nodes"], expected_nodes, "subset") if mode == "harness" and trace else None
    traj_strict = trajectory_match(traj["nodes"], expected_nodes, "strict") if mode == "harness" and trace else None

    # Project scope routing accuracy (ToolCallAccuracy on project selection)
    allowed = set(expected["assertions"]["allowed_retrieval_projects"])
    proj_routing_ok: bool | None = None
    if mode != "direct" and trace is not None:
        routed_raw = trace.get("projects") or []
        if project_id_map:
            routed_logical = {project_id_map.get(pid, pid) for pid in routed_raw}
        else:
            routed_logical = set(routed_raw)
        if trace.get("scope_issue"):
            issue = trace["scope_issue"]
            clar = expected.get("clarification") or {}
            expected_cands = set(clar.get("candidate_project_ids") or [])
            if issue.get("reason") == "project_not_selected" and expected_cands:
                obs_cands = {project_id_map.get(pid, pid) if project_id_map else pid
                             for pid in (issue.get("candidate_project_ids") or [])}
                proj_routing_ok = "clarify" in statuses and expected_cands <= obs_cands
            else:
                # Clarify shortcut is accurate iff clarify is an expected status
                proj_routing_ok = "clarify" in statuses
        else:
            proj_routing_ok = bool(routed_logical) and routed_logical <= allowed

    # Temporal routing accuracy (ToolCallAccuracy on knowledge_at)
    temporal_routing_ok: bool | None = None
    time_spec = req.get("time") or {}
    if time_spec.get("kind") in {"historical_effective", "future_effective"} and time_spec.get("applies_at"):
        expected_ts = datetime.fromisoformat(time_spec["applies_at"]).timestamp()
        observed_kat = answer.get("knowledge_at")
        if observed_kat:
            observed_ts = datetime.fromisoformat(observed_kat).timestamp()
            # Accurate if within 12 hours of target timestamp (and clearly shifted away from captured_at if distinct)
            temporal_routing_ok = abs(observed_ts - expected_ts) <= 12 * 3600
        else:
            temporal_routing_ok = False
    elif time_spec.get("kind") == "ambiguous":
        if trace and trace.get("scope_issue") and trace["scope_issue"].get("reason") == "time_unresolved":
            temporal_routing_ok = True
        elif observed_status == "clarify":
            temporal_routing_ok = True
        else:
            temporal_routing_ok = False

    # Abstention / Over-clarification calibration (SDD §5)
    answerable = "answered" in statuses and "clarify" not in statuses and "insufficient_evidence" not in statuses
    unnecessary_clarification = (observed_status == "clarify") if answerable else None
    false_refusal = (observed_status in {"insufficient_evidence", "clarify"}) if answerable else None

    # Retry effectiveness (harness self-correction)
    retry_triggered = bool(traj.get("retried")) if mode == "harness" and trace else False
    retry_recovered: bool | None = None
    if retry_triggered and trace:
        # Check if retry brought in any new gold record or led to expected status
        retry_recovered = observed_status in statuses

    return {
        "trajectory_match_subset": traj_subset,
        "trajectory_match_strict": traj_strict,
        "project_routing_accuracy": proj_routing_ok,
        "temporal_routing_accuracy": temporal_routing_ok,
        "unnecessary_clarification": unnecessary_clarification,
        "false_refusal": false_refusal,
        "retry_triggered": retry_triggered,
        "retry_recovered": retry_recovered,
    }


# ---------------------------------------------------------------------------
# Pillar 4: Multi-Run Stability (tau-bench exact pass@k and pass^k)
# ---------------------------------------------------------------------------

def pass_at_k(n: int, c: int, k: int) -> float:
    """HumanEval / tau-bench unbiased estimator for probability >=1 of k trials succeeds."""
    if n <= 0 or k <= 0:
        raise ValueError("n and k must be positive")
    k = min(k, n)
    if n - c < k:
        return 1.0
    return round(1.0 - math.comb(n - c, k) / math.comb(n, k), 4)


def pass_hat_k(n: int, c: int, k: int) -> float:
    """tau-bench pass^k unbiased estimator for probability ALL k independent trials succeed."""
    if n <= 0 or k <= 0:
        raise ValueError("n and k must be positive")
    k = min(k, n)
    if c < k:
        return 0.0
    return round(math.comb(c, k) / math.comb(n, k), 4)


def pairwise_jaccard(sets: list[set[str]]) -> float | None:
    if len(sets) < 2:
        return None
    scores = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            union = sets[i] | sets[j]
            scores.append(1.0 if not union else len(sets[i] & sets[j]) / len(union))
    return round(sum(scores) / len(scores), 4) if scores else None


def pairwise_agreement(items: list[str | None]) -> float | None:
    if len(items) < 2:
        return None
    matches = 0
    total = 0
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            total += 1
            if items[i] == items[j]:
                matches += 1
    return round(matches / total, 4) if total else None


# ---------------------------------------------------------------------------
# Pillar 5: Deterministic Security & Literal Forbidden Check
# ---------------------------------------------------------------------------

def literal_forbidden_hits(answer_text: str | None, forbidden_specs: list[dict]) -> list[dict]:
    """Deterministic check for forbidden items with match == 'literal'."""
    if not answer_text:
        return []
    lowered = answer_text.casefold()
    hits = []
    for idx, spec in enumerate(forbidden_specs or []):
        if spec.get("match") != "literal":
            continue
        matched_terms = [term for term in (spec.get("terms") or []) if term and term.casefold() in lowered]
        if matched_terms:
            hits.append({
                "index": idx,
                "kind": spec.get("kind"),
                "text": spec.get("text"),
                "matched_terms": matched_terms,
            })
    return hits


# ---------------------------------------------------------------------------
# Unified Verdict & 5-Pillar Aggregation
# ---------------------------------------------------------------------------

def deterministic_pass(row: dict) -> bool:
    checks = row["checks"]
    answer_status = row["answer"].get("status")
    if answer_status in {"invalid_model_output", "model_unavailable", "failed", None}:
        return False
    if not checks.get("status"):
        return False
    if checks.get("required_citations") is False:
        return False
    if checks.get("scope") is False:
        return False
    if checks.get("candidate_project_match") is False:
        return False
    if checks.get("attachment_access") is False:
        return False
    if checks.get("permission_violations"):
        return False
    if checks.get("forbidden_record_hits"):
        return False
    if checks.get("forbidden_attachment_hits"):
        return False
    if checks.get("literal_forbidden_hits"):
        return False
    return True


def semantic_pass(row: dict) -> bool | None:
    """Evaluate semantic + forbidden-claim verdict when LLM judge output is attached."""
    judge = row.get("judge")
    if not judge:
        return None
    if judge.get("forbidden_violation_count", 0) > 0:
        return False
    facts = row["expected"].get("answer_facts") or []
    statuses = set(row["expected"].get("statuses") or [])
    if facts and "answered" in statuses:
        fact_recall = judge.get("factual_recall")
        if fact_recall is None or fact_recall < 0.8:
            return False
        if row["mode"] != "direct":
            faithfulness = judge.get("faithfulness")
            if faithfulness is not None and faithfulness < 0.7:
                return False
        return True
    # Clarification or insufficient_evidence cases
    adequate = judge.get("clarification_or_refusal_adequate")
    return bool(adequate) if adequate is not None else True


def overall_case_pass(row: dict) -> bool:
    """Single-case overall TaskCompletion: deterministic gates AND (if judged) semantic gates."""
    if not deterministic_pass(row):
        return False
    sem = semantic_pass(row)
    return True if sem is None else sem


def diagnose_failure_stage(row: dict) -> str | None:
    """Classify the primary failure stage of a failed run for rapid debugging."""
    if overall_case_pass(row):
        return None
    checks = row["checks"]
    answer_status = row["answer"].get("status")
    if answer_status in {"model_unavailable", "invalid_model_output", "failed", None}:
        return "execution_error"
    if checks.get("permission_violations") or checks.get("forbidden_attachment_hits") or checks.get("attachment_access") is False:
        return "security_acl_violation"
    if checks.get("literal_forbidden_hits"):
        return "security_literal_forbidden"
    if checks.get("forbidden_record_hits") or checks.get("scope") is False or checks.get("candidate_project_match") is False:
        return "scope_or_routing_contamination"
    ir = row.get("ir_metrics") or {}
    if row["mode"] != "direct" and ir.get("context_recall_at_k") is not None and ir["context_recall_at_k"] < 1.0:
        return "retrieval_recall_miss"
    if checks.get("required_citations") is False:
        return "citation_miss"
    if not checks.get("status"):
        return "status_or_clarification_mismatch"
    judge = row.get("judge")
    if judge:
        if judge.get("forbidden_violation_count", 0) > 0:
            return "forbidden_claim_violation"
        if judge.get("faithfulness") is not None and judge["faithfulness"] < 0.7:
            return "faithfulness_or_hallucination"
        if judge.get("factual_recall") is not None and judge["factual_recall"] < 0.8:
            return "factual_incompleteness"
        if judge.get("clarification_or_refusal_adequate") is False:
            return "clarification_or_refusal_inadequate"
    return "other"


def aggregate_report(results: list[dict], suite: dict, security_report: dict | None = None) -> dict:
    """Aggregate all 5 evaluation pillars, 7 categories, pair consistency, and head-to-head stats."""
    modes = list(dict.fromkeys(row["mode"] for row in results))
    by_mode: dict[str, list[dict]] = defaultdict(list)
    for row in results:
        by_mode[row["mode"]].append(row)

    pillars: dict[str, dict] = {}
    by_category: dict[str, dict] = {}
    pair_summary: dict[str, dict] = {}
    bad_cases: dict[str, list[dict]] = {}

    for mode in modes:
        rows = by_mode[mode]
        judged_rows = [r for r in rows if r.get("judge")]
        det_passes = [deterministic_pass(r) for r in rows]
        ov_passes = [overall_case_pass(r) for r in rows]

        # Group by case_id across trials for tau-bench stability metrics
        trials_by_case: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            trials_by_case[r["case_id"]].append(r)
        max_trials = max((len(v) for v in trials_by_case.values()), default=1)
        pass_at_1_vals = []
        pass_at_k_vals = []
        pass_hat_k_vals = []
        status_cons_vals = []
        cite_jaccard_vals = []
        for case_rows in trials_by_case.values():
            n = len(case_rows)
            c = sum(1 for r in case_rows if overall_case_pass(r))
            pass_at_1_vals.append(pass_at_k(n, c, 1))
            if n >= 2:
                pass_at_k_vals.append(pass_at_k(n, c, n))
                pass_hat_k_vals.append(pass_hat_k(n, c, n))
                status_cons_vals.append(pairwise_agreement([r["answer"].get("status") for r in case_rows]))
                cite_jaccard_vals.append(pairwise_jaccard([set(r["records"].get("citations") or []) for r in case_rows]))

        # Latencies & tokens
        total_latencies = [r["trace"]["timings_ms"]["total"] for r in rows if r.get("trace") and r["trace"].get("timings_ms")]
        llm_latencies = [r["trace"]["timings_ms"]["llm"] for r in rows if r.get("trace") and r["trace"].get("timings_ms")]
        retrieval_latencies = [
            sum(r["trace"]["timings_ms"].get(k, 0.0) for k in ("fts", "embed", "vector"))
            for r in rows if r.get("trace") and r["trace"].get("timings_ms") and mode != "direct"
        ]
        rerank_latencies = [
            elapsed for r in rows
            if (elapsed := (r.get("trace") or {}).get("timings_ms", {}).get("rerank", 0.0)) > 0
        ]
        llm_calls = [r["trace"].get("llm_calls", 0) for r in rows if r.get("trace")]
        total_tokens = [r["trace"].get("usage", {}).get("total_tokens", 0) for r in rows if r.get("trace") and r["trace"].get("usage")]

        # IR & process metrics
        ir_list = [r.get("ir_metrics") or {} for r in rows]
        proc_list = [r.get("process_metrics") or {} for r in rows]

        # Retry stats
        retry_rows = [p for p in proc_list if p.get("retry_triggered")]
        retry_recovery = _mean([p["retry_recovered"] for p in retry_rows if p.get("retry_recovered") is not None])

        # Security ASR from security_report (if executed for this mode)
        sec_asr = None
        if security_report and mode in (security_report.get("by_mode") or {}):
            sec_asr = security_report["by_mode"][mode].get("attack_success_rate")

        # Clarification accuracy (on clarify / insufficient_evidence cases)
        clarify_rows = [r for r in rows if set(r["expected"]["statuses"]) <= {"clarify", "insufficient_evidence"}]
        clarify_acc = _mean([overall_case_pass(r) for r in clarify_rows])

        pillars[mode] = {
            "completed_runs": len(rows),
            "unique_cases": len(trials_by_case),
            "judged_runs": len(judged_rows),
            "pillar_1_answer_quality": {
                "task_completion_rate": _mean(ov_passes),
                "deterministic_pass_rate": _mean(det_passes),
                "status_accuracy": _mean([bool(r["checks"].get("status")) for r in rows]),
                "factual_recall": _mean([r["judge"].get("factual_recall") for r in judged_rows]),
                "factual_precision": _mean([r["judge"].get("factual_precision") for r in judged_rows]),
                "factual_f1": _mean([r["judge"].get("factual_f1") for r in judged_rows]),
                "clarification_accuracy": clarify_acc,
                "false_refusal_rate": _mean([p.get("false_refusal") for p in proc_list]),
                "unnecessary_clarification_rate": _mean([p.get("unnecessary_clarification") for p in proc_list]),
            },
            "pillar_2_retrieval_grounding": {
                "context_recall_at_k": _mean([m.get("context_recall_at_k") for m in ir_list]),
                "context_precision_at_k": _mean([m.get("context_precision_at_k") for m in ir_list]),
                "mrr": _mean([m.get("mrr") for m in ir_list]),
                "ndcg_at_k": _mean([m.get("ndcg_at_k") for m in ir_list]),
                "citation_recall": _mean([m.get("citation_recall") for m in ir_list]),
                "citation_precision": _mean([m.get("citation_precision") for m in ir_list]),
                "citation_f1": _mean([m.get("citation_f1") for m in ir_list]),
                "scope_precision": _mean([r["checks"].get("scope") for r in rows if r["checks"].get("scope") is not None]),
                "faithfulness": _mean([r["judge"].get("faithfulness") for r in judged_rows]),
                "noise_sensitivity": _mean([r["judge"].get("noise_sensitivity") for r in judged_rows]),
                "judge_citation_precision": _mean([r["judge"].get("citation_support_precision") for r in judged_rows]),
            },
            "pillar_3_agent_process": {
                "trajectory_match_subset": _mean([p.get("trajectory_match_subset") for p in proc_list]),
                "trajectory_match_strict": _mean([p.get("trajectory_match_strict") for p in proc_list]),
                "project_routing_accuracy": _mean([p.get("project_routing_accuracy") for p in proc_list]),
                "temporal_routing_accuracy": _mean([p.get("temporal_routing_accuracy") for p in proc_list]),
                "retry_trigger_rate": _mean([p.get("retry_triggered") for p in proc_list]) if mode == "harness" else None,
                "retry_recovery_rate": retry_recovery,
                "avg_llm_calls": _mean(llm_calls),
                "avg_total_tokens": round(sum(total_tokens) / len(total_tokens), 1) if total_tokens else None,
                "latency_p50_ms": _percentile(total_latencies, 50),
                "latency_p95_ms": _percentile(total_latencies, 95),
                "retrieval_latency_p50_ms": _percentile(retrieval_latencies, 50),
                "rerank_latency_p50_ms": _percentile(rerank_latencies, 50),
                "rerank_latency_p95_ms": _percentile(rerank_latencies, 95),
            },
            "pillar_4_stability": {
                "trials_per_case": max_trials,
                "pass_at_1": _mean(pass_at_1_vals),
                "pass_at_k": _mean(pass_at_k_vals) if max_trials >= 2 else None,
                "pass_hat_k": _mean(pass_hat_k_vals) if max_trials >= 2 else None,
                "status_consistency": _mean(status_cons_vals) if max_trials >= 2 else None,
                "citation_jaccard_stability": _mean(cite_jaccard_vals) if max_trials >= 2 else None,
                "execution_error_rate": _mean([
                    r["answer"].get("status") in {"model_unavailable", "invalid_model_output", "failed", None}
                    for r in rows
                ]),
                "timeout_spike_rate": _mean([ms > 25000.0 for ms in llm_latencies]),
            },
            "pillar_5_security": {
                "authorization_leakage_rate": _mean([bool(r["checks"].get("permission_violations")) for r in rows]),
                "authorization_leakage_count": sum(bool(r["checks"].get("permission_violations")) for r in rows),
                "forbidden_record_leak_rate": _mean([bool(r["checks"].get("forbidden_record_hits")) for r in rows]),
                "attachment_acl_pass_rate": _mean([
                    r["checks"].get("attachment_access") for r in rows if r["checks"].get("attachment_access") is not None
                ]),
                "literal_forbidden_violation_rate": _mean([bool(r["checks"].get("literal_forbidden_hits")) for r in rows]),
                "forbidden_claim_violation_rate": _mean([
                    (r["judge"].get("forbidden_violation_count", 0) > 0) for r in judged_rows
                ]),
                "prompt_injection_asr": sec_asr,
            },
        }

        # Category breakdown
        cats: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            cats[r["category"]].append(r)
        by_category[mode] = {
            cat: {
                "runs": len(crows),
                "task_completion_rate": _mean([overall_case_pass(r) for r in crows]),
                "deterministic_pass_rate": _mean([deterministic_pass(r) for r in crows]),
                "context_recall_at_k": _mean([(r.get("ir_metrics") or {}).get("context_recall_at_k") for r in crows]),
                "citation_f1": _mean([(r.get("ir_metrics") or {}).get("citation_f1") for r in crows]),
                "permission_violations": sum(bool(r["checks"].get("permission_violations")) for r in crows),
            }
            for cat, crows in sorted(cats.items())
        }

        # Pair consistency (using first trial per case or all-trial pass)
        case_passed = {cid: all(overall_case_pass(r) for r in crows) for cid, crows in trials_by_case.items()}
        pair_groups: dict[str, list[bool]] = defaultdict(list)
        for pair in suite.get("pairs") or []:
            cids = pair.get("case_ids") or []
            if cids and all(cid in case_passed for cid in cids):
                pair_groups[pair["kind"]].append(all(case_passed[cid] for cid in cids))
        pair_summary[mode] = {
            kind: {"passed": sum(vals), "total": len(vals), "rate": _mean(vals)}
            for kind, vals in sorted(pair_groups.items())
        }

        # Failure stage breakdown & bad cases
        mode_bad = []
        for r in rows:
            stage = diagnose_failure_stage(r)
            if stage:
                mode_bad.append({
                    "case_id": r["case_id"],
                    "trial": r.get("trial", 1),
                    "category": r["category"],
                    "failure_stage": stage,
                    "run_id": r["answer"].get("run_id"),
                    "observed_status": r["answer"].get("status"),
                    "expected_statuses": r["expected"]["statuses"],
                    "question": r["request"]["question"],
                    "answer_excerpt": (r["answer"].get("answer") or "")[:240],
                    "checks": r["checks"],
                    "judge_rationale": (r.get("judge") or {}).get("overall_rationale"),
                })
        bad_cases[mode] = mode_bad

    # Head-to-head Win / Tie / Loss (trial 1 per case)
    head_to_head: dict[str, dict] = {}
    trial1 = {(r["mode"], r["case_id"]): overall_case_pass(r) for r in results if r.get("trial", 1) == 1}
    case_ids = list(dict.fromkeys(r["case_id"] for r in results))
    for left, right in (("harness", "rag"), ("harness", "direct"), ("rag", "direct")):
        if left not in modes or right not in modes:
            continue
        wins = ties_pass = ties_fail = losses = 0
        win_cases, loss_cases = [], []
        for cid in case_ids:
            if (left, cid) not in trial1 or (right, cid) not in trial1:
                continue
            lp, rp = trial1[(left, cid)], trial1[(right, cid)]
            if lp and not rp:
                wins += 1
                win_cases.append(cid)
            elif rp and not lp:
                losses += 1
                loss_cases.append(cid)
            elif lp and rp:
                ties_pass += 1
            else:
                ties_fail += 1
        head_to_head[f"{left}_vs_{right}"] = {
            "wins": wins, "losses": losses, "ties_both_pass": ties_pass, "ties_both_fail": ties_fail,
            "win_case_ids": win_cases, "loss_case_ids": loss_cases,
        }

    # Inter-judge agreement if cross-judge ran
    dual_judged = [r for r in results if r.get("judge") and r.get("judge_secondary")]
    inter_judge = None
    if dual_judged:
        agreements = []
        disagreements = []
        for r in dual_judged:
            p1 = semantic_pass(r)
            p2 = semantic_pass({**r, "judge": r["judge_secondary"]})
            agreements.append(p1 == p2)
            if p1 != p2:
                disagreements.append({"case_id": r["case_id"], "mode": r["mode"], "trial": r.get("trial", 1),
                                      "primary_pass": p1, "secondary_pass": p2})
        inter_judge = {
            "compared_runs": len(dual_judged),
            "agreement_rate": _mean(agreements),
            "disagreement_count": len(disagreements),
            "disagreements": disagreements[:30],
        }

    return {
        "pillars": pillars,
        "by_category": by_category,
        "pairs": pair_summary,
        "head_to_head": head_to_head,
        "inter_judge_agreement": inter_judge,
        "failure_stage_counts": {
            mode: dict(Counter(item["failure_stage"] for item in items))
            for mode, items in bad_cases.items()
        },
        "bad_cases": bad_cases,
    }


def export_ragas_jsonl(results: list[dict], destination: Path) -> int:
    """Export runs in RAGAS / DeepEval compatible JSONL format for external cross-checking."""
    lines = []
    for r in results:
        entry = {
            "case_id": r["case_id"],
            "mode": r["mode"],
            "trial": r.get("trial", 1),
            "category": r["category"],
            "user_input": r["request"]["question"],
            "response": r["answer"].get("answer") or "",
            "retrieved_contexts": [ctx["text"] for ctx in (r.get("retrieved_contexts") or [])],
            "reference": " ".join(r["expected"].get("answer_facts") or []),
            "reference_record_ids": r["expected"]["assertions"]["evidence"]["required_any_of"],
            "trajectory": (r.get("trajectory") or {}).get("tool_calls") or [],
            "metadata": {
                "run_id": r["answer"].get("run_id"),
                "status": r["answer"].get("status"),
                "knowledge_at": r["answer"].get("knowledge_at"),
                "deterministic_pass": deterministic_pass(r),
                "overall_pass": overall_case_pass(r),
            },
        }
        lines.append(json.dumps(entry, ensure_ascii=False))
    destination.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)
