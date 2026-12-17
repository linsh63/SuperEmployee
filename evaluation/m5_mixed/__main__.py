"""Replay the pinned baselines and the current Harness on frozen mixed-source inputs."""

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

from evaluation.m4.judge import JUDGE_PROMPT_VERSION, configured_judges, infer_model_family
from harness.backend.store import StoreError
from harness.ingestion.classifier import PROMPT_VERSION as ATTRIBUTION_PROMPT_VERSION
from harness.qa.providers import EmbeddingUnavailable, PROMPT_VERSION, configured_embedder, configured_model

from .contract import DEFAULT_DATASET, SPLITS, load_dataset
from .current import CURRENT, CurrentReplay
from .replay import BASELINE_COMMIT, MODES, frozen_process, runtime_view
from .scoring import aggregate, judge_row, score_delivery, score_qa, score_write, select_checkpoints, semantic_pass


EVALUATOR_VERSION = "m5-mixed-baselines-v2"
DEFAULT_CURRENT_DATASET = Path(".local/synthesis/corp-ops-v4-mixed-v2")
BASELINE_DESCRIPTIONS = {
    "direct": "One original direct-mode model request with the question and simulated time only.",
    "raw_rag": "Original RAG mode over whole eligible raw containers, with no question-specific project routing.",
    "old_harness": (
        "Original Harness over the same whole raw containers. The compatibility wrapper uses current actor "
        "grants intersected with the question container bindings when supplied. The native HTTP result without "
        "scope is separately recorded."
    ),
}
CURRENT_DESCRIPTION = "Current mixed ingestion, durable matter processing, no-scope QA, and group delivery."
RETRYABLE_JUDGE_ERRORS = {"model_unavailable", "invalid_judge_output"}


def _atomic_text(path: Path, text: str) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, value) -> None:
    _atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


@contextmanager
def _output_lock(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("another evaluator is already writing this output directory") from None
        yield


def _model_key(model) -> dict:
    endpoint = getattr(model, "endpoint", "")
    return {"model": model.name, "endpoint_sha256": sha256(endpoint.encode("utf-8")).hexdigest()}


def _run_metadata(manifest, split, model, judge, *, timeout):
    retrieval = {name: os.environ.get(name) for name in (
        "HARNESS_DISABLE_RERANK", "HARNESS_RERANK_DEVICE", "HARNESS_EMBEDDING_CACHE", "HARNESS_RERANK_CACHE",
    )}
    retrieval.update({name: os.environ[name] for name in (
        "HARNESS_EMBEDDING_PROVIDER", "HARNESS_EMBEDDING_MODEL", "HARNESS_RERANK_PROVIDER", "HARNESS_RERANK_MODEL",
        "HARNESS_EMBEDDING_DEVICE",
    ) if name in os.environ})
    if os.environ.get("HARNESS_EMBEDDING_PROVIDER", "").strip().lower() == "siliconflow":
        retrieval["HARNESS_EMBEDDING_MODEL"] = os.environ.get("HARNESS_EMBEDDING_MODEL", "BAAI/bge-m3")
    if os.environ.get("HARNESS_RERANK_PROVIDER", "").strip().lower() == "siliconflow":
        retrieval["HARNESS_RERANK_MODEL"] = os.environ.get("HARNESS_RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
    if any(os.environ.get(name, "").strip().lower() == "siliconflow"
           for name in ("HARNESS_EMBEDDING_PROVIDER", "HARNESS_RERANK_PROVIDER")):
        endpoint = os.environ.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").rstrip("/")
        retrieval["siliconflow_endpoint_sha256"] = sha256(endpoint.encode()).hexdigest()
        retrieval["SILICONFLOW_MIN_INTERVAL_SECONDS"] = os.environ.get("SILICONFLOW_MIN_INTERVAL_SECONDS", "0")
    return {
        "dataset_id": manifest["dataset_id"],
        "bundle_sha256": manifest["bundle_sha256"],
        "split": split,
        "baseline_commit": BASELINE_COMMIT,
        "evaluator_version": EVALUATOR_VERSION,
        "qa": {**_model_key(model), "timeout_seconds": timeout},
        "retrieval_configuration": retrieval,
        "judge": ({**_model_key(judge.model), "family": judge.family, "prompt_version": JUDGE_PROMPT_VERSION,
                   "timeout_seconds": getattr(judge.model, "timeout", None)} if judge else None),
    }


def _prepare_output(path, metadata):
    descriptor = path / "run.json"
    if descriptor.is_file():
        if json.loads(descriptor.read_bytes()) != metadata:
            raise ValueError("resume metadata differs from this dataset, split, baseline or model configuration")
    else:
        _atomic_json(descriptor, metadata)
    result_path = path / "checkpoints"
    result_path.mkdir(exist_ok=True)
    return result_path


def _checkpoint_file(folder, mode, checkpoint):
    key = sha256(checkpoint["id"].encode("utf-8")).hexdigest()
    return folder / f"{mode}-{key}.json"


def _current_fingerprint():
    root = Path(__file__).resolve().parents[2]
    digest = sha256()
    for module in ("harness/backend", "harness/ingestion", "harness/qa", "evaluation/m5_mixed"):
        for path in sorted((root / module).glob("*.py")):
            digest.update(str(path.relative_to(root)).encode())
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
    return digest.hexdigest()


def _run_case(checkpoint, expected, records, mode, worker, runtime, split_root):
    row = {"checkpoint_id": checkpoint["id"], "chain_id": checkpoint["chain_id"],
           "kind": checkpoint["kind"], "category": checkpoint["category"], "mode": mode}
    if checkpoint["kind"] != "qa":
        return {**row, "status": "not_supported", "reason": "no_write_or_delivery_capability"}
    view = ({"question": checkpoint["question"], "at": checkpoint["at"]}
            if mode == "direct" else runtime_view(runtime, split_root, checkpoint))
    run = worker.evaluate(view, mode)
    return {**row, "status": "evaluated", "run": run, "score": score_qa(run, expected, records, mode=mode)}


def _current_case(checkpoint, expected, records, worker):
    kind = checkpoint["kind"]
    run = worker.evaluate(checkpoint)
    row = {"checkpoint_id": checkpoint["id"], "chain_id": checkpoint["chain_id"], "kind": kind,
           "category": checkpoint["category"], "mode": CURRENT, "run": run}
    if kind == "write":
        score = score_write(run, expected, records)
        status = "partially_supported" if score["unsupported_assertions"] else "evaluated"
    elif kind == "delivery":
        score = score_delivery(run, expected)
        status = "not_supported" if run["status"] == "not_supported" else "evaluated"
    else:
        score = score_qa(run, expected, records, mode=CURRENT)
        focus = set(run["focus_context_record_ids"])
        score["focus_forbidden_records"] = sorted(focus & set(expected["forbidden_record_ids"]))
        allowed = set(expected["allowed_projects"]) | {"shared"}
        score["focus_cross_project_records"] = sorted(key for key in focus if set(records[key]["project_ids"]) - allowed)
        status = "evaluated"
    return {**row, "status": status, "score": score}


def _apply_judge(row, checkpoint, expected, judge, generation_model):
    if judge is None or row["kind"] != "qa" or "judge" in row or not row["run"]["answer"].get("answer"):
        return False
    verdict = None
    try:
        verdict = judge.evaluate(judge_row(checkpoint, expected, row["mode"], row["run"]),
                                 generation_model=generation_model)
        passed = semantic_pass(verdict, expected)
    except StoreError as error:
        row["judge_error"] = error.code
    except (KeyError, TypeError, ValueError):
        row["judge_error"] = "invalid_judge_output"
    else:
        row["judge"] = verdict
        row["semantic_pass"] = passed
        row.pop("judge_error", None)
    return True


def _summary_text(report):
    lines = [
        "# Mixed-source benchmark comparison", "",
        f"`{report['split']}` split · {report['completed_rows']}/{report['planned_rows']} rows "
        f"· `{report['status']}`", "",
        "| Baseline | QA | Status match | Strict evidence/status pass | Semantic pass | Verified task pass | "
        "Cross-project context | Unsupported write | Unsupported delivery |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, values in report["summary"].items():
        hits = values["qa_with_cross_project_records"]
        semantic = values.get("semantic_pass")
        verified = values["verified_task_pass"]
        lines.append(
            f"| {mode} | {values['qa']} | {values['status_ok']} | {values['deterministic_pass']} | "
            f"{semantic if semantic is not None else 'N/A'} | "
            f"{verified if verified is not None else 'N/A'} | {hits['context'] if hits is not None else 'N/A'} | "
            f"{values['write_not_supported']} | {values['delivery_not_supported']} |"
        )
    lines.extend([
        "", "Direct has no evidence checks, so its deterministic result covers status only. "
        "Verified task pass requires both the deterministic gate and a valid independent judge verdict.",
        "", "Wrong-project records inside otherwise readable raw containers are attributed from Gold spans. "
        "These are scope-contamination observations, separate from source-access authorization.",
        "", "Write and delivery checkpoints are excluded from QA pass rates. "
        "The native no-scope HTTP probe is reported separately from compatibility-shell outcomes.", "",
    ])
    if CURRENT in report["summary"]:
        current = report["summary"][CURRENT]
        if current.get("retrieval_stages"):
            lines.extend([
                "## Current Harness retrieval stages", "",
                "| Stage | Observed | Complete required evidence | Mean coverage | Cross-project cases | Forbidden cases |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ])
            for stage, stats in current["retrieval_stages"].items():
                coverage = f"{stats['mean_coverage']:.1%}" if stats["mean_coverage"] is not None else "N/A"
                lines.append(f"| {stage} | {stats['observed']} | {stats['complete']}/{stats['eligible']} | {coverage} | "
                             f"{stats['cross_project_cases']} | {stats['forbidden_cases']} |")
            lines.append("")
        lines.extend([
            "## Current Harness write and delivery", "",
            f"- Write state checks passed: {current['write_state_pass']}/{current['write_evaluated']}. "
            f"Full checkpoint passes: {current['write_full_pass']}/{current['write_evaluated']}.",
            f"- Matter continuity: {current['persistent_matter_pass']}/{current['persistent_matter_checked']}. "
            f"Observed Worker actions: {current['automatic_event_action_pass']}/{current['automatic_event_action_checked']}.",
            f"- Group delivery checks passed: {current['delivery_pass']}/{current['delivery_evaluated']} "
            f"(provider failures: {current['delivery_provider_failures']}, "
            f"business failures: {current['delivery_business_failures']}). "
            f"Scheduled delivery checks unsupported: {current['delivery_not_supported']}.",
            f"- QA deterministic failures split: provider={current['qa_provider_failures']}, "
            f"business={current['qa_business_failures']} "
            f"(bounded provider retry recoveries: {current['qa_provider_retry_recovered']}).",
            f"- QA checkpoints with forbidden records in the scope-selection context: "
            f"{current['qa_focus_context_with_forbidden_records']}. With cross-project records in that context: "
            f"{current['qa_focus_context_with_cross_project_records']}. Strict QA checks use the answer model context "
            "and citations, with the same rules for all four groups.",
            "", "Chat replay ingests only the visible prefix. Current ingestion includes the authorized shared "
            "candidate, using the frozen reader list. The group roster uses the frozen chat reader list.", "",
        ])
    rows = [row for row in report["rows"] if row["kind"] == "qa"]
    examples = []
    for mode in report["summary"]:
        failed = [row for row in rows if row["mode"] == mode and not row["score"]["deterministic_pass"]]
        for row in failed[:3]:
            score = row["score"]
            reasons = []
            if not score["status_ok"]:
                reasons.append(f"status `{row['run']['answer']['status']}`")
            if score["required_evidence_cited"] is False:
                reasons.append("incomplete required citations")
            for field, message in (("cross_project_records", "other-project records"),
                                   ("forbidden_records", "forbidden records")):
                for stage in ("context", "citations"):
                    records = (score[field] or {}).get(stage, [])
                    if records:
                        reasons.append(f"{message} in {stage} ({len(records)})")
            if score["unneeded_context"]:
                reasons.append("retrieved when clarification alone was expected")
            examples.append(f"- `{mode}` · `{row['checkpoint_id']}` · {' · '.join(reasons)}")
    if examples:
        lines.extend(["## Failed deterministic checks", "", *examples, ""])
    return "\n".join(lines)


def run_replay(dataset, runtime, gold, manifest, checkpoints, output, model, judge=None, *, timeout=25,
               worker_factory=frozen_process, include_current=False, current_only=False, embedder=None,
               chain_ids=(), checkpoint_ids=(), allow_holdout=False, evidence_mode="governed"):
    split = runtime["split"]
    metadata = _run_metadata(manifest, split, model, judge, timeout=timeout)
    if chain_ids:
        metadata["chain_ids"] = sorted(set(chain_ids))
    if checkpoint_ids:
        metadata["checkpoint_ids"] = sorted(set(checkpoint_ids))
    modes = (CURRENT,) if current_only else (*MODES, CURRENT) if include_current else MODES
    if current_only:
        metadata["modes"] = list(modes)
    if CURRENT in modes:
        if split == "holdout" and not allow_holdout:
            raise ValueError("current Harness holdout replay requires --allow-holdout")
        metadata["current_harness"] = {"source_sha256": _current_fingerprint(),
                                       "attribution_prompt_version": ATTRIBUTION_PROMPT_VERSION,
                                       "qa_prompt_version": PROMPT_VERSION,
                                       "evidence_mode": evidence_mode,
                                       "shared_candidate": True, "timeline": "visible_chat_prefix"}
    records = {entry["record_id"]: entry for entry in gold["records"]}
    by_checkpoint = {checkpoint["id"]: checkpoint for checkpoint in checkpoints}
    descriptions = {**BASELINE_DESCRIPTIONS, CURRENT: CURRENT_DESCRIPTION}
    expected = {entry["id"]: entry for entry in gold["checkpoints"]}
    metadata_row_count = len(checkpoints) * len(modes)
    with _output_lock(output):
        results = _prepare_output(output, metadata)
        rows = []
        worker = None
        current = None
        group_runs = {}
        completed = False
        error = None
        try:
            with ExitStack() as stack:
                for checkpoint in checkpoints:
                    case_gold = expected[checkpoint["id"]]
                    for mode in modes:
                        path = _checkpoint_file(results, mode, checkpoint)
                        if path.is_file():
                            row = json.loads(path.read_bytes())
                            if row.get("mode") != mode or row.get("checkpoint_id") != checkpoint["id"]:
                                raise ValueError("checkpoint metadata does not match its result path")
                            if mode == CURRENT and row["kind"] == "delivery" and "group_run" in row["run"]:
                                group_runs[row["run"]["question_checkpoint_id"]] = row["run"]["group_run"]
                            if mode == CURRENT and row["kind"] == "qa" and "public_reply" in row["run"]:
                                group_runs[row["checkpoint_id"]] = row["run"]
                            cached = True
                        elif mode == CURRENT:
                            if current is None:
                                if embedder is None:
                                    embedder = configured_embedder(output / "models")
                                    try:
                                        embedder.embed(["混源知识基准"])
                                    except EmbeddingUnavailable:
                                        raise RuntimeError("configured embedding provider is unavailable; inspect credentials or model cache") from None
                                current = CurrentReplay(stack, runtime, dataset / split, model, embedder,
                                                        group_runs=group_runs, evidence_mode=evidence_mode)
                            row = _current_case(checkpoint, case_gold, records, current)
                            _atomic_json(path, row)
                            cached = False
                        else:
                            if checkpoint["kind"] == "qa" and worker is None:
                                worker = stack.enter_context(worker_factory(output, timeout=timeout))
                            row = _run_case(checkpoint, case_gold, records, mode, worker, runtime,
                                            dataset / runtime["split"])
                            _atomic_json(path, row)
                            cached = False
                        rows.append(row)
                        if _apply_judge(row, checkpoint, case_gold, judge, model.name):
                            _atomic_json(path, row)
                        print(f"{checkpoint['id']} [{mode}] {row['status']}{' (cached)' if cached else ''}",
                              flush=True)
            if CURRENT in modes and judge:
                for row in rows:
                    if row.get("judge_error") not in RETRYABLE_JUDGE_ERRORS:
                        continue
                    checkpoint = by_checkpoint[row["checkpoint_id"]]
                    if _apply_judge(row, checkpoint, expected[checkpoint["id"]], judge, model.name):
                        _atomic_json(_checkpoint_file(results, row["mode"], checkpoint), row)
                        print(f"{checkpoint['id']} [{row['mode']}] judge retry: "
                              f"{row.get('judge_error', 'completed')}", flush=True)
            completed = True
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as failure:
            error = str(failure)
            raise
        finally:
            summary = aggregate(rows, judged=judge is not None, modes=modes)
            report = {
                **metadata,
                "status": ("partial_judge" if any(v["judge_errors"] for v in summary.values()) else "completed")
                if completed else "incomplete",
                "error": error,
                "planned_rows": metadata_row_count,
                "completed_rows": len(rows),
                "baselines": {mode: descriptions[mode] for mode in modes},
                "summary": summary,
                "rows": rows,
            }
            _atomic_json(output / "report.json", report)
            _atomic_text(output / "summary.md", _summary_text(report))
    return report


def judge_existing_report(source_report_path: Path, runtime, gold, manifest, output: Path, judge):
    """Apply an independent judge to QA rows of an existing completed report into a fresh output dir."""
    source_path = source_report_path.resolve()
    if not source_path.is_file():
        raise ValueError(f"source report does not exist: {source_path}")
    if source_path.parent == output.resolve():
        raise ValueError("--output must be a separate directory from --judge-report to preserve source artifacts")
    source = json.loads(source_path.read_bytes())
    if source.get("dataset_id") != manifest["dataset_id"] or source.get("bundle_sha256") != manifest["bundle_sha256"]:
        raise ValueError("source report dataset or bundle_sha256 does not match the selected dataset")
    if source.get("split") != runtime["split"]:
        raise ValueError("source report split does not match --split")
    generation_model = (source.get("qa") or {}).get("model") or ""
    if judge.family == infer_model_family(generation_model):
        raise ValueError("the judge and baseline generator must use different model families")
    modes = tuple(source.get("modes") or list((source.get("summary") or {}).keys()))
    metadata = {
        key: source[key]
        for key in ("dataset_id", "bundle_sha256", "split", "baseline_commit", "evaluator_version",
                    "qa", "retrieval_configuration", "chain_ids", "checkpoint_ids", "modes", "current_harness")
        if key in source
    }
    metadata["judge"] = {
        **_model_key(judge.model),
        "family": judge.family,
        "prompt_version": JUDGE_PROMPT_VERSION,
        "timeout_seconds": getattr(judge.model, "timeout", None),
    }
    metadata["judged_from_report"] = str(source_path)
    by_checkpoint = {checkpoint["id"]: checkpoint for checkpoint in runtime["checkpoints"]}
    expected = {entry["id"]: entry for entry in gold["checkpoints"]}
    rows = []
    with _output_lock(output):
        results = _prepare_output(output, metadata)
        completed = False
        error = None
        try:
            for source_row in source.get("rows", []):
                checkpoint = by_checkpoint[source_row["checkpoint_id"]]
                mode = source_row["mode"]
                path = _checkpoint_file(results, mode, checkpoint)
                if path.is_file():
                    row = json.loads(path.read_bytes())
                    cached = True
                else:
                    row = json.loads(json.dumps(source_row))
                    cached = False
                changed = _apply_judge(row, checkpoint, expected[checkpoint["id"]], judge, generation_model)
                if changed or not cached:
                    _atomic_json(path, row)
                rows.append(row)
                if row["kind"] == "qa":
                    verdict_label = (
                        f"semantic={row.get('semantic_pass')}" if "judge" in row
                        else f"judge_error={row.get('judge_error')}" if "judge_error" in row
                        else "skipped"
                    )
                    print(f"{checkpoint['id']} [{mode}] {verdict_label}{' (cached)' if cached and not changed else ''}",
                          flush=True)
            for row in rows:
                if row.get("judge_error") not in RETRYABLE_JUDGE_ERRORS:
                    continue
                checkpoint = by_checkpoint[row["checkpoint_id"]]
                if _apply_judge(row, checkpoint, expected[checkpoint["id"]], judge, generation_model):
                    _atomic_json(_checkpoint_file(results, row["mode"], checkpoint), row)
                    print(f"{checkpoint['id']} [{row['mode']}] judge retry: "
                          f"{row.get('judge_error', 'completed')}", flush=True)
            completed = True
        except (OSError, ValueError, RuntimeError) as failure:
            error = str(failure)
            raise
        finally:
            summary = aggregate(rows, judged=True, modes=modes)
            report = {
                **metadata,
                "status": ("partial_judge" if any(v["judge_errors"] for v in summary.values()) else "completed")
                if completed else "incomplete",
                "error": error,
                "planned_rows": source.get("planned_rows", len(rows)),
                "completed_rows": len(rows),
                "baselines": source.get("baselines", {}),
                "summary": summary,
                "rows": rows,
            }
            _atomic_json(output / "report.json", report)
            _atomic_text(output / "summary.md", _summary_text(report))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--allow-holdout", action="store_true")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--pilot", action="store_true", help="select up to 24 category-balanced checkpoints")
    selection.add_argument("--all", action="store_true", help="run all checkpoints, resuming completed rows")
    selection.add_argument("--checkpoint", action="append", default=[], metavar="CHECKPOINT_ID",
                           help="run only the specified Dev checkpoints; may be repeated")
    parser.add_argument("--chain", action="append", default=[], metavar="CHAIN_ID",
                        help="limit replay to one or two Dev chains; repeat to select another")
    parser.add_argument("--plan", action="store_true", help="validate and list checkpoints without running models")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--judge", action="store_true", help="add independent answer judgments")
    parser.add_argument("--judge-report", type=Path,
                        help="judge QA rows from an existing completed report.json into a fresh --output directory")
    mode_selection = parser.add_mutually_exclusive_group()
    mode_selection.add_argument("--include-current", action="store_true", help="include current Harness in replay")
    mode_selection.add_argument("--current-only", action="store_true", help="evaluate only current Harness")
    parser.add_argument("--evidence-mode", choices=("governed", "records"), default=None,
                        help="question answering mode for the current Harness (default: governed)")
    parser.add_argument("--timeout", type=int, default=25)
    parser.add_argument("--judge-timeout", type=int)
    args = parser.parse_args(argv)
    chain_ids = sorted(set(args.chain))
    checkpoint_ids = sorted(set(args.checkpoint))
    if args.judge_report:
        if args.split == "holdout" and not args.allow_holdout:
            parser.error("holdout requires --allow-holdout")
        if args.output is None:
            parser.error("--judge-report requires an explicit fresh --output directory")
        judge_timeout = args.judge_timeout if args.judge_timeout is not None else 70
        if judge_timeout < 1:
            parser.error("timeouts must be positive")
        dataset = (args.dataset or DEFAULT_CURRENT_DATASET).resolve()
        try:
            runtime, gold, manifest = load_dataset(dataset, args.split)
        except (OSError, ValueError, KeyError) as error:
            parser.error(str(error))
        output = args.output.resolve()
        v3_frozen = Path(".local/synthesis/zh-enterprise-v3-max").resolve()
        if output.is_relative_to(dataset) or output.is_relative_to(v3_frozen):
            parser.error("evaluation output must be outside frozen dataset directories")
        judge, _ = configured_judges(timeout=judge_timeout)
        if judge is None:
            parser.error("--judge-report requires JUDGE_API_KEY, JUDGE_BASE_URL and JUDGE_MODEL")
        try:
            report = judge_existing_report(args.judge_report, runtime, gold, manifest, output, judge)
        except (OSError, ValueError, RuntimeError) as error:
            parser.exit(1, f"{parser.prog}: {error}\n")
        print(f"Report: {output / 'report.json'}")
        return 0 if report["status"] == "completed" else 1
    if not (args.pilot or args.all or chain_ids or checkpoint_ids):
        parser.error("select --pilot, --all, --chain CHAIN_ID, or --checkpoint CHECKPOINT_ID")
    if checkpoint_ids and args.split != "dev":
        parser.error("--checkpoint is Dev only")
    if checkpoint_ids and chain_ids:
        parser.error("--checkpoint cannot be combined with --chain")
    if chain_ids and args.split != "dev":
        parser.error("--chain is Dev only")
    if len(chain_ids) > 2:
        parser.error("--chain accepts at most two distinct Dev chains")
    current = args.include_current or args.current_only
    if args.evidence_mode and not current:
        parser.error("--evidence-mode requires --current-only or --include-current")
    evidence_mode = args.evidence_mode or "governed"
    judge_timeout = args.judge_timeout if args.judge_timeout is not None else (70 if current else 45)
    dataset = (args.dataset or (DEFAULT_CURRENT_DATASET if current else DEFAULT_DATASET)).resolve()
    if args.split == "holdout" and not args.allow_holdout:
        parser.error("holdout requires --allow-holdout")
    if args.timeout < 1 or judge_timeout < 1:
        parser.error("timeouts must be positive")
    try:
        runtime, gold, manifest = load_dataset(dataset, args.split)
        checkpoints = select_checkpoints(runtime, pilot=args.pilot, chain_ids=chain_ids,
                                         checkpoint_ids=checkpoint_ids)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    if args.plan:
        modes = (CURRENT,) if args.current_only else (*MODES, CURRENT) if args.include_current else MODES
        print(json.dumps({
            "dataset": manifest["dataset_id"], "split": args.split, "bundle_sha256": manifest["bundle_sha256"],
            "checkpoints": len(checkpoints), "by_kind": dict(Counter(row["kind"] for row in checkpoints)),
            "categories": sorted({row["category"] for row in checkpoints}),
            "qa_runs": sum(row["kind"] == "qa" for row in checkpoints) * len(modes),
            "modes": modes,
            **({"evidence_mode": evidence_mode} if current else {}),
            "checkpoint_ids": [row["id"] for row in checkpoints],
            **({"chain_ids": chain_ids} if chain_ids else {}),
        }, ensure_ascii=False, indent=2))
        return 0
    suffix = "pilot" if args.pilot else ("all" if current else "baseline")
    if current:
        suffix = ("current-only-" if args.current_only else "current-") + suffix
        if evidence_mode == "records":
            suffix += "-records"
    if chain_ids:
        suffix += "-chains-" + sha256(json.dumps(chain_ids).encode("utf-8")).hexdigest()[:12]
    if checkpoint_ids:
        suffix += "-checks-" + sha256(json.dumps(checkpoint_ids).encode("utf-8")).hexdigest()[:12]
    output = (args.output or Path(f".local/evaluation/m5-mixed-{args.split}-{suffix}")).resolve()
    v3_frozen = Path(".local/synthesis/zh-enterprise-v3-max").resolve()
    if output.is_relative_to(dataset) or output.is_relative_to(v3_frozen):
        parser.error("evaluation output must be outside frozen dataset directories")
    model = configured_model()
    if model is None:
        parser.error("real baseline replay requires DEEPSEEK_API_KEY and DEEPSEEK_MODEL")
    model.timeout = args.timeout
    judge = None
    if args.judge:
        judge, _ = configured_judges(timeout=judge_timeout)
        if judge is None:
            parser.error("--judge requires JUDGE_API_KEY, JUDGE_BASE_URL and JUDGE_MODEL")
        if judge.family == infer_model_family(model.name):
            parser.error("the judge and baseline generator must use different model families")
    try:
        report = run_replay(dataset, runtime, gold, manifest, checkpoints, output, model, judge,
                            timeout=args.timeout, include_current=args.include_current, current_only=args.current_only,
                            chain_ids=chain_ids, checkpoint_ids=checkpoint_ids,
                            allow_holdout=args.allow_holdout, evidence_mode=evidence_mode)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Report: {output / 'report.json'}")
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
