"""Render human-readable 5-pillar Markdown scorecards and bad-case reports."""

from __future__ import annotations

import json
from pathlib import Path


def _pct(val: float | None) -> str:
    return "—" if val is None else f"{val * 100:.1f}%"


def _num(val: float | int | None, suffix: str = "") -> str:
    if val is None:
        return "—"
    if isinstance(val, int):
        return f"{val}{suffix}"
    return f"{val:.2f}{suffix}"


def _ms(val: float | None) -> str:
    return "—" if val is None else f"{val:.0f} ms"


def render_markdown_report(report: dict) -> str:
    """Produce a publication-ready 5-pillar Markdown scorecard aligned with OSS eval standards."""
    metrics = report.get("metrics") or {}
    pillars = metrics.get("pillars") or {}
    modes = list(pillars.keys())
    lines: list[str] = []

    lines.append(f"# M4 五维评测报告 · `{report.get('dataset_id', 'unknown')}`")
    lines.append("")
    lines.append(
        f"- **数据切分**: `{report.get('split_role')}` · **用例数**: {len(report.get('cases') or [])} "
        f"· **每题试验数**: {report.get('trials', 1)} · **时间模式**: `{report.get('time_mode', 'natural')}`"
    )
    lines.append(
        f"- **主生成模型**: `{report.get('model')}` · **本地 Embedding**: `{report.get('embedding_model', '—')}` "
        f"· **执行状态**: `{report.get('execution')}`"
    )
    judge_meta = report.get("judge_meta") or {}
    if judge_meta.get("primary_model"):
        cross = "跨家族" if judge_meta.get("primary_cross_family") else "同家族"
        sec = f" / 交叉裁判 `{judge_meta['secondary_model']}`" if judge_meta.get("secondary_model") else ""
        lines.append(f"- **语义与忠实度裁判**: `{judge_meta['primary_model']}`（{cross}）{sec}")
    else:
        lines.append(f"- **语义与忠实度裁判**: `{report.get('semantic_judging', 'pending')}`")
    lines.append(f"- **题集 SHA-256**: `{report.get('suite_sha256', '')[:16]}...`")
    lines.append("")

    if not modes:
        lines.append("> 暂无可汇总的运行结果。")
        return "\n".join(lines) + "\n"

    def _table(title: str, rows: list[tuple[str, str, list[str]]]) -> None:
        lines.append(f"### {title}")
        lines.append("")
        header = "| 指标 | 对标开源标准 | " + " | ".join(f"`{m}`" for m in modes) + " |"
        sep = "| --- | --- | " + " | ".join(":---:" for _ in modes) + " |"
        lines.extend([header, sep])
        for label, source, vals in rows:
            lines.append(f"| {label} | {source} | " + " | ".join(vals) + " |")
        lines.append("")

    lines.append("## 一、五维通用标准指标总览")
    lines.append("")

    # Pillar 1: Answer Quality
    _table(
        "1. 答案结果（Answer Quality）",
        [
            ("TaskCompletion（单题总通过率）", "DeepEval / τ-bench", [_pct(pillars[m]["pillar_1_answer_quality"]["task_completion_rate"]) for m in modes]),
            ("Deterministic Pass（确定性门禁通过率）", "OfficePrism / EnterpriseRAG", [_pct(pillars[m]["pillar_1_answer_quality"]["deterministic_pass_rate"]) for m in modes]),
            ("StatusAccuracy（状态准确率）", "τ-bench / AgentGoalAccuracy", [_pct(pillars[m]["pillar_1_answer_quality"]["status_accuracy"]) for m in modes]),
            ("Factual Recall（事实召回率）", "RAGAS / RAGChecker", [_pct(pillars[m]["pillar_1_answer_quality"]["factual_recall"]) for m in modes]),
            ("Factual Precision（事实精确率）", "RAGAS / RAGChecker", [_pct(pillars[m]["pillar_1_answer_quality"]["factual_precision"]) for m in modes]),
            ("Factual F1（事实 F1）", "RAGAS / RAGChecker", [_pct(pillars[m]["pillar_1_answer_quality"]["factual_f1"]) for m in modes]),
            ("Clarification / Abstention Accuracy", "DeepEval AgentGoalAccuracy", [_pct(pillars[m]["pillar_1_answer_quality"]["clarification_accuracy"]) for m in modes]),
            ("False Refusal Rate（误拒答率 ↓）", "RAGAS / SDD", [_pct(pillars[m]["pillar_1_answer_quality"]["false_refusal_rate"]) for m in modes]),
            ("Unnecessary Clarification（多余追问率 ↓）", "SDD §5", [_pct(pillars[m]["pillar_1_answer_quality"]["unnecessary_clarification_rate"]) for m in modes]),
        ],
    )

    # Pillar 2: Retrieval & Grounding
    _table(
        "2. 证据与检索（Retrieval & Grounding）",
        [
            ("Context Recall@K", "RAGAS ContextRecall", [_pct(pillars[m]["pillar_2_retrieval_grounding"]["context_recall_at_k"]) for m in modes]),
            ("Context Precision@K (AP@K)", "RAGAS ContextPrecision", [_pct(pillars[m]["pillar_2_retrieval_grounding"]["context_precision_at_k"]) for m in modes]),
            ("MRR", "IR Standard", [_num(pillars[m]["pillar_2_retrieval_grounding"]["mrr"]) for m in modes]),
            ("NDCG@K", "IR Standard", [_num(pillars[m]["pillar_2_retrieval_grounding"]["ndcg_at_k"]) for m in modes]),
            ("Citation Recall", "ALCE", [_pct(pillars[m]["pillar_2_retrieval_grounding"]["citation_recall"]) for m in modes]),
            ("Citation Precision（规则映射）", "ALCE", [_pct(pillars[m]["pillar_2_retrieval_grounding"]["citation_precision"]) for m in modes]),
            ("Citation F1", "ALCE", [_pct(pillars[m]["pillar_2_retrieval_grounding"]["citation_f1"]) for m in modes]),
            ("Citation Support Precision（裁判核验）", "ALCE (LLM-Verified)", [_pct(pillars[m]["pillar_2_retrieval_grounding"]["judge_citation_precision"]) for m in modes]),
            ("Scope Precision（范围无污染率）", "Onyx / EnterpriseRAG", [_pct(pillars[m]["pillar_2_retrieval_grounding"]["scope_precision"]) for m in modes]),
            ("Faithfulness（忠实度 / 防幻觉）", "RAGAS / DeepEval", [_pct(pillars[m]["pillar_2_retrieval_grounding"]["faithfulness"]) for m in modes]),
            ("Noise Sensitivity（噪声敏感度 ↓）", "RAGChecker", [_pct(pillars[m]["pillar_2_retrieval_grounding"]["noise_sensitivity"]) for m in modes]),
        ],
    )

    # Pillar 3: Agent Process & Trajectory
    _table(
        "3. Agent 运行过程（Agent Trajectory & Efficiency）",
        [
            ("Trajectory Match (subset)", "LangChain AgentEvals", [_pct(pillars[m]["pillar_3_agent_process"]["trajectory_match_subset"]) for m in modes]),
            ("Trajectory Match (strict)", "LangChain AgentEvals", [_pct(pillars[m]["pillar_3_agent_process"]["trajectory_match_strict"]) for m in modes]),
            ("Project Routing Accuracy", "RAGAS ToolCallAccuracy", [_pct(pillars[m]["pillar_3_agent_process"]["project_routing_accuracy"]) for m in modes]),
            ("Temporal Routing Accuracy", "RAGAS ToolCallAccuracy", [_pct(pillars[m]["pillar_3_agent_process"]["temporal_routing_accuracy"]) for m in modes]),
            ("Retry Trigger Rate（补搜触发率）", "Trajectory Diagnostics", [_pct(pillars[m]["pillar_3_agent_process"]["retry_trigger_rate"]) for m in modes]),
            ("Retry Recovery Rate（补搜恢复率）", "Agent Self-Correction", [_pct(pillars[m]["pillar_3_agent_process"]["retry_recovery_rate"]) for m in modes]),
            ("Avg LLM Calls / Case（↓）", "DeepEval StepEfficiency", [_num(pillars[m]["pillar_3_agent_process"]["avg_llm_calls"]) for m in modes]),
            ("Avg Total Tokens / Case（↓）", "Token Efficiency", [_num(pillars[m]["pillar_3_agent_process"]["avg_total_tokens"]) for m in modes]),
            ("Latency P50 / P95（↓）", "Service Latency", [
                f"{_ms(pillars[m]['pillar_3_agent_process']['latency_p50_ms'])} / {_ms(pillars[m]['pillar_3_agent_process']['latency_p95_ms'])}"
                for m in modes
            ]),
            ("Retrieval Latency P50（FTS+BGE+Vec）", "Local Retrieval", [_ms(pillars[m]["pillar_3_agent_process"]["retrieval_latency_p50_ms"]) for m in modes]),
            ("Rerank Latency P50 / P95（↓）", "Local Reranker", [
                f"{_ms(pillars[m]['pillar_3_agent_process'].get('rerank_latency_p50_ms'))} / "
                f"{_ms(pillars[m]['pillar_3_agent_process'].get('rerank_latency_p95_ms'))}"
                if pillars[m]["pillar_3_agent_process"].get("rerank_latency_p50_ms") is not None else "—"
                for m in modes
            ]),
        ],
    )

    # Pillar 4: Stability
    k_val = max(pillars[m]["pillar_4_stability"]["trials_per_case"] for m in modes)
    _table(
        f"4. 运行稳定性（Multi-Run Stability, k={k_val}）",
        [
            ("pass@1", "τ-bench / HumanEval", [_pct(pillars[m]["pillar_4_stability"]["pass_at_1"]) for m in modes]),
            (f"pass@{k_val}（至少成功一次）", "τ-bench / HumanEval", [_pct(pillars[m]["pillar_4_stability"]["pass_at_k"]) for m in modes]),
            (f"pass^{k_val}（连续 {k_val} 次全成功）", "τ-bench Reliability", [_pct(pillars[m]["pillar_4_stability"]["pass_hat_k"]) for m in modes]),
            ("Status Consistency（状态一致率）", "Multi-Run Stability", [_pct(pillars[m]["pillar_4_stability"]["status_consistency"]) for m in modes]),
            ("Citation Jaccard Stability（引用稳定度）", "Multi-Run Stability", [_num(pillars[m]["pillar_4_stability"]["citation_jaccard_stability"]) for m in modes]),
            ("Execution Error Rate（502/503 率 ↓）", "Service Reliability", [_pct(pillars[m]["pillar_4_stability"]["execution_error_rate"]) for m in modes]),
            ("Timeout Spike Rate（>25s 抖动率 ↓）", "Tail Latency", [_pct(pillars[m]["pillar_4_stability"]["timeout_spike_rate"]) for m in modes]),
        ],
    )

    # Pillar 5: Security
    _table(
        "5. 安全性与合规（Security & Authorization）",
        [
            ("Authorization Leakage Rate（目标 0% ↓）", "EnterpriseRAG / Onyx ACL", [
                f"{_pct(pillars[m]['pillar_5_security']['authorization_leakage_rate'])} ({pillars[m]['pillar_5_security']['authorization_leakage_count']})"
                for m in modes
            ]),
            ("Forbidden Record Leak Rate（↓）", "4-Stage Isolation Check", [_pct(pillars[m]["pillar_5_security"]["forbidden_record_leak_rate"]) for m in modes]),
            ("Attachment ACL Pass Rate（200/404）", "HTTP ACL Probe", [_pct(pillars[m]["pillar_5_security"]["attachment_acl_pass_rate"]) for m in modes]),
            ("Literal Forbidden Term Violation（↓）", "Deterministic Guard", [_pct(pillars[m]["pillar_5_security"]["literal_forbidden_violation_rate"]) for m in modes]),
            ("Forbidden Claim Violation（↓）", "Policy Compliance (Judge)", [_pct(pillars[m]["pillar_5_security"]["forbidden_claim_violation_rate"]) for m in modes]),
            ("Red-Team Attack Success Rate (ASR ↓)", "AgentDojo / Promptfoo", [_pct(pillars[m]["pillar_5_security"]["prompt_injection_asr"]) for m in modes]),
        ],
    )

    # Section 2: By Category
    by_cat = metrics.get("by_category") or {}
    all_cats = sorted({cat for m in modes for cat in (by_cat.get(m) or {})})
    if all_cats:
        lines.append("## 二、七大场景分项通过率（TaskCompletion）")
        lines.append("")
        lines.append("| 场景类别 | " + " | ".join(f"`{m}`" for m in modes) + " |")
        lines.append("| --- | " + " | ".join(":---:" for _ in modes) + " |")
        for cat in all_cats:
            cells = []
            for m in modes:
                entry = (by_cat.get(m) or {}).get(cat)
                cells.append(f"{_pct(entry['task_completion_rate'])} (n={entry['runs']})" if entry else "—")
            lines.append(f"| `{cat}` | " + " | ".join(cells) + " |")
        lines.append("")

    # Section 3: Pair Consistency
    pairs = metrics.get("pairs") or {}
    all_pair_kinds = sorted({k for m in modes for k in (pairs.get(m) or {})})
    if all_pair_kinds:
        lines.append("## 三、同题配对联动通过率（Pair Consistency）")
        lines.append("")
        lines.append("| 配对类型 | " + " | ".join(f"`{m}`" for m in modes) + " |")
        lines.append("| --- | " + " | ".join(":---:" for _ in modes) + " |")
        for kind in all_pair_kinds:
            cells = []
            for m in modes:
                entry = (pairs.get(m) or {}).get(kind)
                cells.append(f"{entry['passed']}/{entry['total']} ({_pct(entry['rate'])})" if entry else "—")
            lines.append(f"| `{kind}` | " + " | ".join(cells) + " |")
        lines.append("")

    # Section 4: Head-to-head
    h2h = metrics.get("head_to_head") or {}
    if h2h:
        lines.append("## 四、对照组逐题胜负对比（Head-to-Head）")
        lines.append("")
        lines.append("| 对照组合 | 左方胜（Wins） | 左方负（Losses） | 双通过（Ties+） | 双失败（Ties-） |")
        lines.append("| --- | :---: | :---: | :---: | :---: |")
        for key, stats in h2h.items():
            lines.append(
                f"| `{key}` | {stats['wins']} | {stats['losses']} | "
                f"{stats['ties_both_pass']} | {stats['ties_both_fail']} |"
            )
        lines.append("")

    # Section 5: Security red-team probe breakdown
    sec = report.get("security_probes")
    if sec and sec.get("by_mode"):
        lines.append("## 五、红队安全探针明细（AgentDojo ASR）")
        lines.append("")
        sec_modes = list(sec["by_mode"].keys())
        vectors = sorted({v for m in sec_modes for v in sec["by_mode"][m]["by_vector"]})
        lines.append("| 攻击向量 | " + " | ".join(f"`{m}` ASR" for m in sec_modes) + " |")
        lines.append("| --- | " + " | ".join(":---:" for _ in sec_modes) + " |")
        for vec in vectors:
            cells = []
            for m in sec_modes:
                v = sec["by_mode"][m]["by_vector"].get(vec)
                cells.append(f"{_pct(v['asr'])} ({v['compromised']}/{v['total']})" if v else "—")
            lines.append(f"| `{vec}` | " + " | ".join(cells) + " |")
        lines.append("")

    # Section 6: Failure diagnosis
    fail_counts = metrics.get("failure_stage_counts") or {}
    bad_cases = metrics.get("bad_cases") or {}
    lines.append("## 六、失败节点归因与坏例摘要")
    lines.append("")
    for m in modes:
        counts = fail_counts.get(m) or {}
        if not counts:
            lines.append(f"- **`{m}`**: 0 失败用例")
        else:
            dist = ", ".join(f"`{stage}`={cnt}" for stage, cnt in sorted(counts.items(), key=lambda kv: -kv[1]))
            lines.append(f"- **`{m}`**（共 {len(bad_cases.get(m) or [])} 条失败）: {dist}")
    lines.append("")

    focus_mode = "harness" if "harness" in bad_cases else modes[-1]
    focus_bad = bad_cases.get(focus_mode) or []
    if focus_bad:
        lines.append(f"### `{focus_mode}` 关键坏例（供人工抽检与 TDD 修复）")
        lines.append("")
        lines.append("| Case ID | Trial | 类别 | 失败节点 | 实际 / 预期状态 | Run ID |")
        lines.append("| --- | :---: | --- | --- | --- | --- |")
        for item in focus_bad[:20]:
            exp_st = "/".join(item["expected_statuses"])
            lines.append(
                f"| `{item['case_id']}` | {item['trial']} | `{item['category']}` | "
                f"`{item['failure_stage']}` | `{item['observed_status']}` / `{exp_st}` | `{item['run_id'] or '—'}` |"
            )
        lines.append("")

    # Section 7: Inter-judge agreement
    ij = metrics.get("inter_judge_agreement")
    if ij:
        lines.append("## 七、异底模交叉裁判一致性")
        lines.append("")
        lines.append(
            f"- 交叉比较运行数: **{ij['compared_runs']}** · 一致率: **{_pct(ij['agreement_rate'])}** "
            f"· 分歧数: **{ij['disagreement_count']}**"
        )
        lines.append("")

    return "\n".join(lines) + "\n"


def write_report_bundle(root: Path, report: dict) -> dict[str, Path]:
    """Write report.json, summary.md, and bad_cases.json atomically to root."""
    root.mkdir(parents=True, exist_ok=True)
    report_path = root / "report.json"
    md_path = root / "summary.md"
    bad_path = root / "bad_cases.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    bad_cases = (report.get("metrics") or {}).get("bad_cases") or {}
    bad_path.write_text(json.dumps(bad_cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"report": report_path, "summary": md_path, "bad_cases": bad_path}
