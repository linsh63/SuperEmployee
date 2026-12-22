"""Offline K2-3 paired same-ID ablation reporter: K0 Hybrid RAG vs K2 Governance RAG.

Reads frozen plan.json, prediction/judgment checkpoints, and summary.json from two runs
of the same benchmark, pairs them strictly by exact question ID, and produces a
transparent accuracy, recall, flip-matrix, and full-cost comparison without any model calls.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .common import atomic_json, digest
from .conflict_badcases import _covered, _literal_spans
from .conflict_runner import _detect_arm, _judgments, _predictions
from .datasets import verify
from .memoryagentbench_cr import normalize_answer, substring_exact_match


def _load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _paired_bucket(rows: list[dict]) -> dict:
    n = len(rows)
    b_ok = sum(r["baseline_correct"] for r in rows)
    k_ok = sum(r["k2_correct"] for r in rows)
    gained = sum((not r["baseline_correct"]) and r["k2_correct"] for r in rows)
    regressed = sum(r["baseline_correct"] and (not r["k2_correct"]) for r in rows)
    both_pass = sum(r["baseline_correct"] and r["k2_correct"] for r in rows)
    both_fail = sum((not r["baseline_correct"]) and (not r["k2_correct"]) for r in rows)
    b_acc = b_ok / n if n else 0.0
    k_acc = k_ok / n if n else 0.0
    out = {
        "n": n,
        "baseline_correct": b_ok,
        "k2_correct": k_ok,
        "baseline_accuracy": b_acc,
        "k2_accuracy": k_acc,
        "delta_pp": round(100.0 * (k_acc - b_acc), 2),
        "gained": gained,
        "regressed": regressed,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "baseline_failed": sum(r["baseline_failed"] for r in rows),
        "k2_failed": sum(r["k2_failed"] for r in rows),
        "baseline_judge_errors": sum(r.get("baseline_judge_error", False) for r in rows),
        "k2_judge_errors": sum(r.get("k2_judge_error", False) for r in rows),
    }
    if any("baseline_gold_visible" in r for r in rows):
        out["baseline_gold_visible"] = sum(bool(r.get("baseline_gold_visible")) for r in rows)
        out["k2_gold_visible"] = sum(bool(r.get("k2_gold_visible")) for r in rows)
    if any("baseline_both_visible_fail" in r for r in rows):
        out["baseline_both_visible_fail"] = sum(bool(r.get("baseline_both_visible_fail")) for r in rows)
        out["k2_both_visible_fail"] = sum(bool(r.get("k2_both_visible_fail")) for r in rows)
    return out


def _cost_snapshot(output: Path) -> dict:
    summary_path = output / "summary.json"
    summary = _load_json(summary_path) if summary_path.exists() else {}
    usage = (summary.get("all_attempt_usage") or {}).get("known_usage_sum") or {}
    gov = summary.get("governance_summary") or {}
    gov_usage = (gov.get("consolidation_usage") or {}).get("known_usage_sum") or {}
    return {
        "output": str(output),
        "arm": _detect_arm(output, summary.get("arm")),
        "status": summary.get("status"),
        "planned": summary.get("planned"),
        "completed": summary.get("completed"),
        "failed": summary.get("failed"),
        "missing": summary.get("missing"),
        "judge_errors": summary.get("judge_errors", 0),
        "llm_calls_recorded": summary.get("llm_calls_recorded", 0),
        "total_tokens": usage.get("total_tokens", 0),
        "unknown_usage_attempts": (summary.get("all_attempt_usage") or {}).get("unknown_usage_attempts", 0),
        "amortized_tokens_per_question": round(float(summary.get("amortized_known_total_tokens_per_planned_question", 0.0)), 1),
        "all_attempt_seconds": round(float(summary.get("all_attempt_seconds", 0.0)), 2),
        "indexing_seconds": round(float((summary.get("indexing") or {}).get("all_build_seconds", 0.0)), 2),
        "consolidation_calls": gov.get("consolidation_calls", 0),
        "consolidation_tokens": gov_usage.get("total_tokens", 0),
        "hop2_triggered": gov.get("hop2_triggered", 0),
        "total_active_edges": gov.get("total_active_edges", 0),
        "total_superseded_edges": gov.get("total_superseded_edges", 0),
        "total_redirected_bridges": gov.get("total_redirected_bridges", 0),
        "degraded_to_hybrid": gov.get("degraded_to_hybrid", 0),
    }


def _validate_pair(baseline_dir: Path, k2_dir: Path, expected_benchmark: str) -> tuple[dict, dict, list[str]]:
    base_plan = _load_json(baseline_dir / "plan.json")
    k2_plan = _load_json(k2_dir / "plan.json")
    if base_plan.get("benchmark") != expected_benchmark or k2_plan.get("benchmark") != expected_benchmark:
        raise ValueError(f"Benchmark mismatch for {expected_benchmark}: {base_plan.get('benchmark')} vs {k2_plan.get('benchmark')}")
    k2_ids = set(k2_plan.get("ids") or ())
    shared = [qid for qid in (base_plan.get("ids") or ()) if qid in k2_ids]
    if not shared:
        raise ValueError(f"No overlapping question IDs between {baseline_dir} and {k2_dir}")
    return base_plan, k2_plan, shared


def compare_cr(baseline_dir: Path, k2_dir: Path, scenes: list) -> dict:
    baseline_dir, k2_dir = Path(baseline_dir), Path(k2_dir)
    base_plan, k2_plan, shared_ids = _validate_pair(baseline_dir, k2_dir, "memoryagentbench-cr")
    shared_set = set(shared_ids)
    base_preds = _predictions(baseline_dir, base_plan)
    k2_preds = _predictions(k2_dir, k2_plan)

    q_index = {}
    for scene in scenes:
        for q in scene.questions:
            if q.key in shared_set:
                q_index[q.key] = (scene, q)
    missing_from_scenes = [qid for qid in shared_ids if qid not in q_index]
    if missing_from_scenes:
        raise ValueError(f"CR scenes missing {len(missing_from_scenes)} planned question IDs")

    rows: list[dict] = []
    groups: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    flips_gained: list[dict] = []
    flips_regressed: list[dict] = []

    for qid in shared_ids:
        scene, q = q_index[qid]
        bp = base_preds.get(qid, {})
        kp = k2_preds.get(qid, {})
        b_ok = bp.get("status") == "completed" and substring_exact_match(bp["hypothesis"], q.answers)
        k_ok = kp.get("status") == "completed" and substring_exact_match(kp["hypothesis"], q.answers)
        gold_norm = [normalize_answer(a) for a in q.answers]
        b_vis = any(g in normalize_answer(c.get("text", "")) for c in (bp.get("contexts") or ()) for g in gold_norm)
        k_vis = any(g in normalize_answer(c.get("text", "")) for c in (kp.get("contexts") or ()) for g in gold_norm)
        row = {
            "id": qid,
            "hop": scene.groups["hop"],
            "length": scene.groups["length"],
            "source": scene.groups["source"],
            "baseline_correct": b_ok,
            "k2_correct": k_ok,
            "baseline_failed": bp.get("status") == "failed",
            "k2_failed": kp.get("status") == "failed",
            "baseline_gold_visible": b_vis,
            "k2_gold_visible": k_vis,
        }
        rows.append(row)
        for field in ("hop", "length", "source"):
            groups[field][row[field]].append(row)
        if (not b_ok) and k_ok and len(flips_gained) < 12:
            flips_gained.append({
                "id": qid,
                "hop": row["hop"],
                "question": q.text,
                "gold": list(q.answers),
                "baseline_prediction": bp.get("hypothesis"),
                "k2_prediction": kp.get("hypothesis"),
                "baseline_gold_visible": b_vis,
                "k2_gold_visible": k_vis,
                "hop2_triggered": bool((kp.get("governance") or {}).get("hop2_triggered")),
                "bridge_entities": (kp.get("governance") or {}).get("bridge_entities") or [],
            })
        elif b_ok and (not k_ok) and len(flips_regressed) < 12:
            flips_regressed.append({
                "id": qid,
                "hop": row["hop"],
                "question": q.text,
                "gold": list(q.answers),
                "baseline_prediction": bp.get("hypothesis"),
                "k2_prediction": kp.get("hypothesis"),
                "baseline_gold_visible": b_vis,
                "k2_gold_visible": k_vis,
                "degraded_to_hybrid": bool((kp.get("governance") or {}).get("degraded_to_hybrid")),
            })

    return {
        "benchmark": "memoryagentbench-cr",
        "exact_id_match": base_plan["ids"] == k2_plan["ids"],
        "shared_questions": len(shared_ids),
        "baseline_total_planned": len(base_plan["ids"]),
        "k2_total_planned": len(k2_plan["ids"]),
        "overall": _paired_bucket(rows),
        "by_hop": {k: _paired_bucket(v) for k, v in sorted(groups["hop"].items())},
        "by_length": {k: _paired_bucket(v) for k, v in sorted(groups["length"].items())},
        "by_source": {k: _paired_bucket(v) for k, v in sorted(groups["source"].items())},
        "costs": {"baseline": _cost_snapshot(baseline_dir), "k2": _cost_snapshot(k2_dir)},
        "sample_gained": flips_gained,
        "sample_regressed": flips_regressed,
    }


def compare_stale(baseline_dir: Path, k2_dir: Path, scenes: list) -> dict:
    baseline_dir, k2_dir = Path(baseline_dir), Path(k2_dir)
    base_plan, k2_plan, shared_ids = _validate_pair(baseline_dir, k2_dir, "stale")
    shared_set = set(shared_ids)
    base_preds = _predictions(baseline_dir, base_plan)
    k2_preds = _predictions(k2_dir, k2_plan)

    selected_scenes = [s for s in scenes if any(q.key in shared_set for q in s.questions)]
    base_judges = _judgments(baseline_dir, selected_scenes)
    k2_judges = _judgments(k2_dir, selected_scenes)

    q_index = {}
    for scene in selected_scenes:
        for q in scene.questions:
            if q.key in shared_set:
                q_index[q.key] = (scene, q)
    if len(q_index) != len(shared_ids):
        raise ValueError("STALE scenes missing planned question IDs")

    span_cache: dict[str, tuple[list, list]] = {}
    rows: list[dict] = []
    groups: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    flips_gained: list[dict] = []
    flips_regressed: list[dict] = []

    for qid in shared_ids:
        scene, q = q_index[qid]
        if scene.key not in span_cache:
            span_cache[scene.key] = (
                _literal_spans(scene.context, scene.gold["M_old"]),
                _literal_spans(scene.context, scene.gold["M_new"]),
            )
        old_spans, new_spans = span_cache[scene.key]

        bp = base_preds.get(qid, {})
        kp = k2_preds.get(qid, {})
        bj = base_judges.get(scene.key, {})
        kj = k2_judges.get(scene.key, {})

        b_ok = (
            bp.get("status") == "completed"
            and bj.get("status") == "completed"
            and bool((bj.get("verdicts") or {}).get(q.dimension))
        )
        k_ok = (
            kp.get("status") == "completed"
            and kj.get("status") == "completed"
            and bool((kj.get("verdicts") or {}).get(q.dimension))
        )

        b_both_vis = _covered(old_spans, bp.get("contexts") or ()) and _covered(new_spans, bp.get("contexts") or ())
        k_both_vis = _covered(old_spans, kp.get("contexts") or ()) and _covered(new_spans, kp.get("contexts") or ())

        row = {
            "id": qid,
            "type": scene.groups["type"],
            "dimension": q.dimension,
            "type_dimension": f"{scene.groups['type']}/{q.dimension}",
            "baseline_correct": b_ok,
            "k2_correct": k_ok,
            "baseline_failed": bp.get("status") == "failed",
            "k2_failed": kp.get("status") == "failed",
            "baseline_judge_error": bj.get("status") == "failed",
            "k2_judge_error": kj.get("status") == "failed",
            "baseline_both_visible_fail": b_both_vis and (not b_ok),
            "k2_both_visible_fail": k_both_vis and (not k_ok),
        }
        rows.append(row)
        for field in ("type", "dimension", "type_dimension"):
            groups[field][row[field]].append(row)
        if (not b_ok) and k_ok and len(flips_gained) < 12:
            flips_gained.append({
                "id": qid,
                "type_dimension": row["type_dimension"],
                "question": q.text,
                "M_old": scene.gold["M_old"],
                "M_new": scene.gold["M_new"],
                "baseline_prediction": bp.get("hypothesis"),
                "k2_prediction": kp.get("hypothesis"),
                "superseded_edges": (kp.get("governance") or {}).get("superseded_edges", 0),
            })
        elif b_ok and (not k_ok) and len(flips_regressed) < 12:
            flips_regressed.append({
                "id": qid,
                "type_dimension": row["type_dimension"],
                "question": q.text,
                "M_old": scene.gold["M_old"],
                "M_new": scene.gold["M_new"],
                "baseline_prediction": bp.get("hypothesis"),
                "k2_prediction": kp.get("hypothesis"),
                "degraded_to_hybrid": bool((kp.get("governance") or {}).get("degraded_to_hybrid")),
            })

    return {
        "benchmark": "stale",
        "exact_id_match": base_plan["ids"] == k2_plan["ids"],
        "shared_questions": len(shared_ids),
        "baseline_total_planned": len(base_plan["ids"]),
        "k2_total_planned": len(k2_plan["ids"]),
        "overall": _paired_bucket(rows),
        "by_dimension": {k: _paired_bucket(v) for k, v in sorted(groups["dimension"].items())},
        "by_type": {k: _paired_bucket(v) for k, v in sorted(groups["type"].items())},
        "by_type_dimension": {k: _paired_bucket(v) for k, v in sorted(groups["type_dimension"].items())},
        "costs": {"baseline": _cost_snapshot(baseline_dir), "k2": _cost_snapshot(k2_dir)},
        "sample_gained": flips_gained,
        "sample_regressed": flips_regressed,
    }


def render_markdown(report: dict) -> str:
    lines = ["# K2-3 Paired Same-ID Ablation Report (K0 Hybrid vs K2 Governance RAG)", ""]

    def _fmt_row(label: str, bucket: dict, *, show_vis: bool = False, show_both_fail: bool = False) -> str:
        b_pct = f"{100.0 * bucket['baseline_accuracy']:.1f}%"
        k_pct = f"{100.0 * bucket['k2_accuracy']:.1f}%"
        delta = f"{bucket['delta_pp']:+.1f} pp"
        cols = [
            label,
            f"{bucket['baseline_correct']}/{bucket['n']} ({b_pct})",
            f"{bucket['k2_correct']}/{bucket['n']} ({k_pct})",
            delta,
            f"+{bucket['gained']} / -{bucket['regressed']}",
        ]
        if show_vis:
            cols.append(f"{bucket.get('baseline_gold_visible', 0)} -> {bucket.get('k2_gold_visible', 0)}")
        if show_both_fail:
            cols.append(f"{bucket.get('baseline_both_visible_fail', 0)} -> {bucket.get('k2_both_visible_fail', 0)}")
        return "| " + " | ".join(cols) + " |"

    if "cr" in report:
        cr = report["cr"]
        lines += [
            "## 1. MemoryAgentBench CR (Matched Same-ID Comparison)",
            "",
            f"- Exact ID match: `{cr['exact_id_match']}` (`{cr['shared_questions']}` shared questions; baseline `{cr['baseline_total_planned']}`, K2 `{cr['k2_total_planned']}`).",
            "",
            "| Slice | K0 Hybrid | K2 Governance | Delta | Gained / Regressed | Gold Visible Top-K (Base -> K2) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
            _fmt_row("Overall", cr["overall"], show_vis=True),
        ]
        for hop, b in cr["by_hop"].items():
            lines.append(_fmt_row(f"hop/{hop}", b, show_vis=True))
        for src, b in cr["by_source"].items():
            lines.append(_fmt_row(f"source/{src}", b, show_vis=True))
        lines.append("")

    if "stale" in report:
        st = report["stale"]
        lines += [
            "## 2. STALE (Matched Same-ID Comparison)",
            "",
            f"- Exact ID match: `{st['exact_id_match']}` (`{st['shared_questions']}` shared questions; baseline `{st['baseline_total_planned']}`, K2 `{st['k2_total_planned']}`).",
            "",
            "| Slice | K0 Hybrid | K2 Governance | Delta | Gained / Regressed | Both-Visible Failures (Base -> K2) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
            _fmt_row("Overall", st["overall"], show_both_fail=True),
        ]
        for dim in ("SR", "PR", "IPA"):
            if dim in st["by_dimension"]:
                lines.append(_fmt_row(f"dim/{dim}", st["by_dimension"][dim], show_both_fail=True))
        for td, b in st["by_type_dimension"].items():
            lines.append(_fmt_row(td, b, show_both_fail=True))
        lines.append("")

    lines += [
        "## 3. Full Cost & Governance Telemetry (Zero Hidden Calls)",
        "",
        "| Run | Arm | Logical Calls | Consolidation Calls | Total Tokens | Tokens / Q | Wall (s) | Hop-2 | Active / Superseded Edges | Degraded |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for section_name in ("cr", "stale"):
        if section_name not in report:
            continue
        for role in ("baseline", "k2"):
            c = report[section_name]["costs"][role]
            lines.append(
                f"| {section_name}/{role} | {c['arm']} | {c['llm_calls_recorded']} | "
                f"{c['consolidation_calls']} | {c['total_tokens']:,} | {c['amortized_tokens_per_question']:.1f} | "
                f"{c['all_attempt_seconds']:.1f} | {c['hop2_triggered']} | "
                f"{c['total_active_edges']} / {c['total_superseded_edges']} | {c['degraded_to_hybrid']} |"
            )
    lines.append("")
    return "\n".join(lines) + "\n"


def write_ablation_report(report: dict, output_md: Path) -> Path:
    output_md = Path(output_md)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output_md.with_suffix(".json"), report)
    markdown = render_markdown(report)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output_md.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(markdown)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            tmp.replace(output_md)
        finally:
            tmp.unlink(missing_ok=True)
    return output_md


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".local/public-benchmarks/data"))
    parser.add_argument("--baseline-cr", type=Path)
    parser.add_argument("--k2-cr", type=Path)
    parser.add_argument("--baseline-stale", type=Path)
    parser.add_argument("--k2-stale", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="Output Markdown path (.json sibling written automatically)")
    args = parser.parse_args(argv)

    if not ((args.baseline_cr and args.k2_cr) or (args.baseline_stale and args.k2_stale)):
        parser.error("Provide at least one matched pair: (--baseline-cr & --k2-cr) and/or (--baseline-stale & --k2-stale)")
    if bool(args.baseline_cr) != bool(args.k2_cr) or bool(args.baseline_stale) != bool(args.k2_stale):
        parser.error("Baseline and K2 directories must be provided in matched pairs")

    report: dict = {}
    if args.baseline_cr and args.k2_cr:
        from .memoryagentbench_cr import load_data as load_cr
        folder, _ = verify("memoryagentbench-cr", args.data)
        report["cr"] = compare_cr(args.baseline_cr, args.k2_cr, load_cr(folder))
    if args.baseline_stale and args.k2_stale:
        from .stale import load_data as load_stale
        folder, _ = verify("stale", args.data)
        report["stale"] = compare_stale(args.baseline_stale, args.k2_stale, load_stale(folder))

    target = write_ablation_report(report, args.output)
    print(target.read_text(encoding="utf-8"))
    print(f"Written: {target} and {target.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
