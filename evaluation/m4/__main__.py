"""Run the 5-pillar M4 benchmark evaluation (Outcome, Retrieval, Trajectory, Stability, Security)."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import mkdtemp

from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator, ValidationError

from harness.backend import create_app
from harness.backend.store import StoreError
from harness.qa.providers import ChatModel, EmbeddingUnavailable, LocalBGE, configured_model
from .judge import configured_judges, infer_model_family, judge_results
from .metrics import (
    aggregate_report,
    citation_ir_metrics,
    export_ragas_jsonl,
    extract_trajectory,
    literal_forbidden_hits,
    routing_and_process_metrics,
)
from .replay import ReplayClock, WorkspaceReplay
from .report import write_report_bundle
from .security import run_security_probes


SCHEMA = Path(__file__).parents[1] / "m3" / "zh-benchmark.schema.json"
SCHEMA_V3 = Path(__file__).parents[1] / "m3" / "zh-benchmark-v3.schema.json"
MODES = ("direct", "rag", "harness")
PILOT_CASES = (
    "ev-1-travel-report-submit-days-before",
    "ev-1-travel-report-submit-days-scheduled",
    "ev-1-travel-report-submit-days-after",
    "ev-1-travel-report-submit-days-history",
    "ev-1-travel-report-submit-days-scope-dual",
    "clarify-3",
    "acl-biz-travel-restricted-1-owner",
    "acl-biz-travel-restricted-1-member",
)


def _schema_for_suite(suite: dict) -> Path:
    return SCHEMA_V3 if suite.get("schema_version") == "3.0" else SCHEMA


def _select_pilot_cases(suite: dict) -> list[dict]:
    by_id = {c["id"]: c for c in suite["cases"]}
    if suite.get("schema_version") != "3.0" and all(cid in by_id for cid in PILOT_CASES):
        return [by_id[cid] for cid in PILOT_CASES]
    # v3 pilot selector: pick 1 representative case per category (up to 12) + first 3-version/rollback/acl pair
    chosen: list[str] = []
    for cat in sorted({c["category"] for c in suite["cases"]}):
        first = next((c["id"] for c in suite["cases"] if c["category"] == cat), None)
        if first and first not in chosen:
            chosen.append(first)
    for pair in suite.get("pairs") or []:
        if pair["kind"] in {"three_version_chain", "rollback_chain", "project_not_selected_vs_selected"}:
            for cid in pair["case_ids"]:
                if cid not in chosen:
                    chosen.append(cid)
            break
    return [by_id[cid] for cid in chosen]


def summarize(results: list[dict], modes: tuple[str, ...] = MODES) -> dict:
    """Compact deterministic summary retained for backwards compatibility."""
    summary = {}
    for mode in modes:
        checks = [row["checks"] for row in results if row["mode"] == mode]
        entry = {"completed": len(checks)}
        for field in ("status", "required_citations", "scope", "attachment_access"):
            measured = [row[field] for row in checks if row.get(field) is not None]
            entry[field] = {"passed": sum(measured), "checked": len(measured)}
        for field in ("permission_violations", "forbidden_record_hits", "forbidden_attachment_hits", "literal_forbidden_hits"):
            entry[field] = sum(bool(row.get(field)) for row in checks)
        summary[mode] = entry
    return summary


def select_stratified_cases(suite: dict) -> list[dict]:
    """Deterministically pick a balanced ~24-case subset spanning all 7 categories and all 5 pair kinds."""
    by_id = {c["id"]: c for c in suite["cases"]}
    chosen: list[str] = []

    def _add(cid: str) -> None:
        if cid in by_id and cid not in chosen:
            chosen.append(cid)

    # 1. Include the first complete pair of every pair kind (owner_publish, dual_project_scope,
    #    shared_vs_override, identity_permission, cross_project_permission)
    seen_pair_kinds: set[str] = set()
    for pair in suite.get("pairs") or []:
        kind = pair["kind"]
        if kind not in seen_pair_kinds:
            seen_pair_kinds.add(kind)
            for cid in pair["case_ids"]:
                _add(cid)

    # 2. Ensure historical, future, and scheduled temporal coverage
    for wanted_kind in ("historical_effective", "future_effective"):
        for c in suite["cases"]:
            if c["request"]["time"]["kind"] == wanted_kind:
                _add(c["id"])
                break
    for c in suite["cases"]:
        if c["id"].endswith("-scheduled"):
            _add(c["id"])
            break

    # 3. Ensure at least 3 cases from every one of the 7 categories
    for cat in sorted({c["category"] for c in suite["cases"]}):
        current = [cid for cid in chosen if by_id[cid]["category"] == cat]
        for c in suite["cases"]:
            if len(current) >= 3:
                break
            if c["category"] == cat and c["id"] not in chosen:
                _add(c["id"])
                current.append(c["id"])

    return [by_id[cid] for cid in chosen]


def _load_checkpoint(path: Path) -> dict[tuple[str, str, int], dict]:
    done: dict[tuple[str, str, int], dict] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            done[(row["case_id"], row["mode"], row.get("trial", 1))] = row
    return done


def _append_checkpoint(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _backfill_legacy_row(row: dict, suite_cases: dict[str, dict]) -> None:
    """Backfill v2 metrics fields when re-scoring an older M4 pilot report.json."""
    case = suite_cases.get(row["case_id"])
    row.setdefault("trial", 1)
    if "literal_forbidden_hits" not in row["checks"]:
        row["checks"]["literal_forbidden_hits"] = literal_forbidden_hits(
            row["answer"].get("answer"), row["expected"].get("forbidden") or [],
        )
    if "trajectory" not in row:
        row["trajectory"] = extract_trajectory(row.get("trace"), row["mode"])
    if "ir_metrics" not in row:
        req_any = row["expected"]["assertions"]["evidence"]["required_any_of"]
        cite = citation_ir_metrics(set(row["records"].get("citations") or []), req_any)
        row["ir_metrics"] = {
            "context_recall_at_k": None, "context_precision_at_k": None,
            "mrr": None, "ndcg_at_k": None, **cite,
        }
    if "process_metrics" not in row and case is not None:
        row["process_metrics"] = routing_and_process_metrics(case, row)


def _configured_model_with_timeout(timeout: int) -> ChatModel | None:
    base = configured_model()
    if base is None:
        return None
    base.timeout = timeout
    return base


def _run_judge_only(options) -> int:
    report_path = options.report.resolve()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    suite = json.loads(options.suite.read_text(encoding="utf-8"))
    by_case = {c["id"]: c for c in suite["cases"]}
    for row in report.get("results") or []:
        _backfill_legacy_row(row, by_case)

    primary, secondary = configured_judges(timeout=options.judge_timeout)
    if primary is None:
        print("Set JUDGE_API_KEY, JUDGE_BASE_URL, and JUDGE_MODEL to run --judge-only.", file=sys.stderr)
        return 2

    gen_model = report.get("model")
    stats = judge_results(
        report["results"],
        primary,
        secondary=secondary,
        generation_model=gen_model,
        cache_path=report_path.parent / "judge_cache.jsonl",
    )
    report["semantic_judging"] = "completed" if stats["judge_errors"] == 0 else "partial"
    report["judge_meta"] = {
        "primary_model": primary.name,
        "primary_family": primary.family,
        "primary_cross_family": primary.family != infer_model_family(gen_model or ""),
        "secondary_model": secondary.name if secondary else None,
        "secondary_family": secondary.family if secondary else None,
        "stats": stats,
    }
    modes = tuple(dict.fromkeys(r["mode"] for r in report["results"])) or MODES
    report["summary"] = summarize(report["results"], modes)
    report["metrics"] = aggregate_report(report["results"], suite, report.get("security_probes"))
    bundle = write_report_bundle(report_path.parent, report)
    export_ragas_jsonl(report["results"], report_path.parent / "ragas_export.jsonl")
    print(f"Judged {stats} · Report: {bundle['report']} · Summary: {bundle['summary']}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=False)
    selection.add_argument("--pilot", action="store_true", help="Eight fixed corp-ops pilot cases")
    selection.add_argument("--stratified", action="store_true", help="Balanced ~24-case subset spanning all 7 categories & 5 pair kinds")
    selection.add_argument("--all", action="store_true", help="Run all cases in the suite")
    selection.add_argument("--category", action="append", help="Filter by category (repeatable)")
    selection.add_argument("--case", action="append", help="Specific case ID (repeatable)")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--time-mode", choices=("natural", "explicit"), default="natural",
                        help="'natural' tests NL temporal routing; 'explicit' passes applies_at via API")
    parser.add_argument("--trials", type=int, default=1, help="Independent trials per case (>=2 enables tau-bench pass^k)")
    parser.add_argument("--allow-holdout", action="store_true", help="Explicitly permit running against a holdout split")
    parser.add_argument("--security-probes", action="store_true", help="Run the 12-vector AgentDojo/Promptfoo/ACL security probe suite")
    parser.add_argument("--judge", action="store_true", help="Run cross-model LLM-as-a-Judge after replay")
    parser.add_argument("--judge-only", action="store_true", help="Score an existing --report JSON without re-running QA")
    parser.add_argument("--report", type=Path, help="Existing report.json path (used with --judge-only)")
    parser.add_argument("--plan", action="store_true", help="Validate and preview budget with zero model calls")
    parser.add_argument("--output", type=Path, help="Fixed output directory (enables atomic checkpoint & resume)")
    parser.add_argument("--output-root", type=Path, default=Path(".local"))
    parser.add_argument("--timeout", type=int, default=25, help="Per-request LLM timeout in seconds")
    parser.add_argument("--judge-timeout", type=int, default=45, help="Per-request judge timeout in seconds")
    options = parser.parse_args()

    if options.judge_only:
        if not options.report:
            parser.error("--judge-only requires --report <path/to/report.json>")
        return _run_judge_only(options)

    if options.trials < 1:
        parser.error("--trials must be >= 1")
    if not any((options.pilot, options.stratified, options.all, options.category, options.case)):
        parser.error("Specify one of --pilot, --stratified, --all, --category, or --case.")

    try:
        raw = options.suite.read_bytes()
        suite = json.loads(raw)
        schema = json.loads(_schema_for_suite(suite).read_text(encoding="utf-8"))
        Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(suite)
        if len(suite["workspaces"]) != 1:
            parser.error("Provide a single-workspace suite.json.")
        if suite["split_role"] == "holdout" and not options.allow_holdout:
            parser.error("Refusing to run on holdout split without --allow-holdout.")
        by_case = {case["id"]: case for case in suite["cases"]}
        snapshots = {row["id"]: datetime.fromisoformat(row["captured_at"]) for row in suite["snapshots"]}
        if options.pilot:
            selected = _select_pilot_cases(suite)
        elif options.stratified:
            selected = select_stratified_cases(suite)
        elif options.all:
            selected = list(suite["cases"])
        elif options.category:
            wanted = set(options.category)
            selected = [c for c in suite["cases"] if c["category"] in wanted]
            if not selected:
                parser.error(f"No cases matched categories: {sorted(wanted)}")
        else:
            selected = [by_case[cid] for cid in dict.fromkeys(options.case)]
        cases = sorted(selected, key=lambda c: (snapshots[c["request"]["snapshot_id"]], c["id"]))
    except (OSError, ValueError, KeyError, ValidationError) as error:
        parser.error(str(error))

    modes = tuple(dict.fromkeys(options.modes))
    if options.plan:
        cat_counts = Counter(c["category"] for c in cases)
        print(f"Suite: {suite['dataset_id']} ({suite['split_role']}) · time_mode={options.time_mode}")
        print(f"Selected: {len(cases)} cases × {len(modes)} modes × {options.trials} trial(s) = {len(cases) * len(modes) * options.trials} runs")
        print(f"Categories: {dict(sorted(cat_counts.items()))}")
        calls_per_case = sum(2 if m == "harness" else 1 for m in modes)
        nominal_qa_calls = len(cases) * calls_per_case * options.trials
        sec_modes = tuple(m for m in modes if m != "direct") or modes
        sec_calls = (9 * sum(2 if m == "harness" else 1 for m in sec_modes)) if options.security_probes else 0
        judge_calls = (len(cases) * len(modes) * options.trials) if options.judge else 0
        print(f"Nominal LLM calls: QA={nominal_qa_calls}, Security={sec_calls}, Judge={judge_calls}")
        for case in cases:
            print(f"  {case['id']}    [{case['category']}]    {case['request']['snapshot_id']}    time={case['request']['time']['kind']}")
        return 0

    model = _configured_model_with_timeout(options.timeout)
    if model is None:
        parser.error("Set DEEPSEEK_API_KEY and DEEPSEEK_MODEL.")
    primary_judge, secondary_judge = configured_judges(timeout=options.judge_timeout) if options.judge else (None, None)
    if options.judge and primary_judge is None:
        parser.error("--judge requires JUDGE_API_KEY, JUDGE_BASE_URL, and JUDGE_MODEL.")

    if options.output:
        root = options.output.resolve()
        root.mkdir(parents=True, exist_ok=True)
    else:
        options.output_root.mkdir(parents=True, exist_ok=True)
        root = Path(mkdtemp(prefix="m4-live-", dir=options.output_root)).resolve()

    checkpoint_path = root / "checkpoint.jsonl"
    done_map = _load_checkpoint(checkpoint_path)

    report = {
        "dataset_id": suite["dataset_id"],
        "suite_sha256": sha256(raw).hexdigest(),
        "split_role": suite["split_role"],
        "time_mode": options.time_mode,
        "trials": options.trials,
        "modes": list(modes),
        "semantic_judging": "pending",
        "model": model.name,
        "cases": [case["id"] for case in cases],
        "results": [],
        "security_probes": None,
        "execution": "incomplete",
    }
    print(f"M4 5-Pillar Eval · {root} · model={model.name} · cases={len(cases)} · trials={options.trials} · resumed={len(done_map)}", flush=True)

    try:
        embedder = LocalBGE(root / "models")
        embedder.embed(["多项目知识评测"])
        report["embedding_model"] = embedder.name
        clock = ReplayClock()
        # Use a fresh ephemeral DB subdir per invocation so snapshot advance is always chronological
        db_dir = root / "workspace-db"
        if db_dir.exists():
            # Clean stale SQLite files before chronological replay while preserving checkpoint.jsonl & models/
            for child in db_dir.glob("harness.sqlite3*"):
                child.unlink()
        app = create_app(db_dir, rate_limit=10_000, qa_model=model, embedder=embedder, knowledge_clock=clock)
        with TestClient(app) as client:
            replay = WorkspaceReplay(app, client, clock, suite, options.suite.parent)
            for case in cases:
                snapshot = case["request"]["snapshot_id"]
                needed = [
                    (mode, trial)
                    for mode in modes
                    for trial in range(1, options.trials + 1)
                    if (case["id"], mode, trial) not in done_map
                ]
                if not needed:
                    continue
                replay.advance(snapshots[snapshot])
                for mode, trial in needed:
                    row = replay.evaluate_case(case, mode, time_mode=options.time_mode, trial=trial)
                    done_map[(case["id"], mode, trial)] = row
                    _append_checkpoint(checkpoint_path, row)
                    print(f"{case['id']} [{mode}#t{trial}] {row['answer']['status']} · {row['answer'].get('run_id')}", flush=True)

        # Assemble ordered results list
        ordered_results = [
            done_map[(case["id"], mode, trial)]
            for case in cases
            for mode in modes
            for trial in range(1, options.trials + 1)
            if (case["id"], mode, trial) in done_map
        ]
        report["results"] = ordered_results

        # Optional Pillar 5 Red-Team Security Probes
        if options.security_probes:
            sec_modes = tuple(m for m in modes if m != "direct") or modes
            print(f"Running security probes for modes={sec_modes}...", flush=True)
            report["security_probes"] = run_security_probes(
                root, qa_model=model, embedder=embedder, modes=sec_modes,
            )

        # Optional Cross-Model LLM Judge
        if options.judge and primary_judge is not None:
            print(f"Running LLM-as-a-Judge ({primary_judge.name})...", flush=True)
            stats = judge_results(
                report["results"],
                primary_judge,
                secondary=secondary_judge,
                generation_model=model.name,
                cache_path=root / "judge_cache.jsonl",
            )
            report["semantic_judging"] = "completed" if stats["judge_errors"] == 0 else "partial"
            report["judge_meta"] = {
                "primary_model": primary_judge.name,
                "primary_family": primary_judge.family,
                "primary_cross_family": primary_judge.family != infer_model_family(model.name),
                "secondary_model": secondary_judge.name if secondary_judge else None,
                "secondary_family": secondary_judge.family if secondary_judge else None,
                "stats": stats,
            }

        report["execution"] = "completed"
    except (ValueError, StoreError, EmbeddingUnavailable, OSError, KeyError) as error:
        report["error"] = str(error)
        run_id = getattr(error, "run_id", None)
        if run_id:
            report["failed_run_id"] = run_id
        print(f"FAIL {type(error).__name__}: {error}", file=sys.stderr)
    finally:
        if not report["results"] and done_map:
            report["results"] = list(done_map.values())
        report["summary"] = summarize(report["results"], modes)
        report["metrics"] = aggregate_report(report["results"], suite, report.get("security_probes"))
        bundle = write_report_bundle(root, report)
        export_ragas_jsonl(report["results"], root / "ragas_export.jsonl")
        print(f"Report: {bundle['report']}", flush=True)
        print(f"Summary: {bundle['summary']}", flush=True)
    return 0 if report["execution"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
