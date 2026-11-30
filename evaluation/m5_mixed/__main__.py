"""Replay the three pinned baselines on a frozen mixed-source split."""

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
from harness.qa.providers import configured_model

from .contract import DEFAULT_DATASET, SPLITS, load_dataset
from .replay import BASELINE_COMMIT, MODES, frozen_process, runtime_view
from .scoring import aggregate, judge_row, score_qa, select_checkpoints, semantic_pass


EVALUATOR_VERSION = "m5-mixed-baselines-v1"
BASELINE_DESCRIPTIONS = {
    "direct": "One original direct-mode model request with the question and simulated time only.",
    "raw_rag": "Original RAG mode over whole eligible raw containers, with no question-specific project routing.",
    "old_harness": (
        "Original Harness over the same whole raw containers. The compatibility wrapper uses current actor "
        "grants intersected with the question container bindings when supplied. The native HTTP result without "
        "scope is separately recorded."
    ),
}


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
    return {
        "dataset_id": manifest["dataset_id"],
        "bundle_sha256": manifest["bundle_sha256"],
        "split": split,
        "baseline_commit": BASELINE_COMMIT,
        "evaluator_version": EVALUATOR_VERSION,
        "qa": {**_model_key(model), "timeout_seconds": timeout},
        "retrieval_configuration": {name: os.environ.get(name) for name in (
            "HARNESS_DISABLE_RERANK", "HARNESS_RERANK_DEVICE", "HARNESS_EMBEDDING_CACHE", "HARNESS_RERANK_CACHE",
        )},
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


def _run_case(checkpoint, expected, records, mode, worker, runtime, split_root):
    row = {"checkpoint_id": checkpoint["id"], "chain_id": checkpoint["chain_id"],
           "kind": checkpoint["kind"], "category": checkpoint["category"], "mode": mode}
    if checkpoint["kind"] != "qa":
        return {**row, "status": "not_supported", "reason": "no_write_or_delivery_capability"}
    view = ({"question": checkpoint["question"], "at": checkpoint["at"]}
            if mode == "direct" else runtime_view(runtime, split_root, checkpoint))
    run = worker.evaluate(view, mode)
    return {**row, "status": "evaluated", "run": run, "score": score_qa(run, expected, records, mode=mode)}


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
        "# Mixed-source baseline comparison", "",
        f"`{report['split']}` split · {report['completed_rows']}/{report['planned_rows']} baseline rows "
        f"· `{report['status']}`", "",
        "| Baseline | QA | Status match | Strict evidence/status pass | Verified task pass | "
        "Cross-project context | Unsupported write | Unsupported delivery |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, values in report["summary"].items():
        hits = values["qa_with_cross_project_records"]
        verified = values["verified_task_pass"]
        lines.append(
            f"| {mode} | {values['qa']} | {values['status_ok']} | {values['deterministic_pass']} | "
            f"{verified if verified is not None else 'N/A'} | {hits['context'] if hits is not None else 'N/A'} | "
            f"{values['write_not_supported']} | {values['delivery_not_supported']} |"
        )
    lines.extend([
        "", "Direct has no evidence checks, so its deterministic result covers status only. "
        "Verified task pass requires both the deterministic gate and a valid independent judge verdict.",
        "", "Wrong-project records inside otherwise readable raw containers are attributed from Gold spans. "
        "These are scope-contamination observations, separate from source-access authorization.",
        "", "Non-QA checkpoints show unsupported capabilities and are excluded from QA pass rates. "
        "The native no-scope HTTP probe is reported separately from compatibility-shell outcomes.", "",
    ])
    rows = [row for row in report["rows"] if row["kind"] == "qa"]
    examples = []
    for mode in MODES:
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
               worker_factory=frozen_process):
    metadata = _run_metadata(manifest, runtime["split"], model, judge, timeout=timeout)
    records = {entry["record_id"]: entry for entry in gold["records"]}
    expected = {entry["id"]: entry for entry in gold["checkpoints"]}
    metadata_row_count = len(checkpoints) * len(MODES)
    with _output_lock(output):
        results = _prepare_output(output, metadata)
        rows = []
        worker = None
        completed = False
        error = None
        try:
            with ExitStack() as stack:
                for checkpoint in checkpoints:
                    case_gold = expected[checkpoint["id"]]
                    for mode in MODES:
                        path = _checkpoint_file(results, mode, checkpoint)
                        if path.is_file():
                            row = json.loads(path.read_bytes())
                            if row.get("mode") != mode or row.get("checkpoint_id") != checkpoint["id"]:
                                raise ValueError("checkpoint metadata does not match its result path")
                            cached = True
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
            completed = True
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as failure:
            error = str(failure)
            raise
        finally:
            summary = aggregate(rows, judged=judge is not None)
            report = {
                **metadata,
                "status": ("partial_judge" if any(v["judge_errors"] for v in summary.values()) else "completed")
                if completed else "incomplete",
                "error": error,
                "planned_rows": metadata_row_count,
                "completed_rows": len(rows),
                "baselines": BASELINE_DESCRIPTIONS,
                "summary": summary,
                "rows": rows,
            }
            _atomic_json(output / "report.json", report)
            _atomic_text(output / "summary.md", _summary_text(report))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--allow-holdout", action="store_true")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--pilot", action="store_true", help="select up to 24 category-balanced checkpoints")
    selection.add_argument("--all", action="store_true", help="run all checkpoints, resuming completed rows")
    parser.add_argument("--plan", action="store_true", help="validate and list checkpoints without running models")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--judge", action="store_true", help="add independent answer judgments")
    parser.add_argument("--timeout", type=int, default=25)
    parser.add_argument("--judge-timeout", type=int, default=45)
    args = parser.parse_args(argv)
    if args.split == "holdout" and not args.allow_holdout:
        parser.error("holdout requires --allow-holdout")
    if args.timeout < 1 or args.judge_timeout < 1:
        parser.error("timeouts must be positive")
    dataset = args.dataset.resolve()
    try:
        runtime, gold, manifest = load_dataset(dataset, args.split)
        checkpoints = select_checkpoints(runtime, pilot=args.pilot)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    if args.plan:
        print(json.dumps({
            "dataset": manifest["dataset_id"], "split": args.split, "bundle_sha256": manifest["bundle_sha256"],
            "checkpoints": len(checkpoints), "by_kind": dict(Counter(row["kind"] for row in checkpoints)),
            "categories": sorted({row["category"] for row in checkpoints}),
            "qa_runs": sum(row["kind"] == "qa" for row in checkpoints) * len(MODES),
            "checkpoint_ids": [row["id"] for row in checkpoints],
        }, ensure_ascii=False, indent=2))
        return 0
    suffix = "pilot" if args.pilot else "baseline"
    output = (args.output or Path(f".local/evaluation/m5-mixed-{args.split}-{suffix}")).resolve()
    v3_frozen = Path(".local/synthesis/zh-enterprise-v3-max").resolve()
    if output.is_relative_to(dataset) or output.is_relative_to(v3_frozen):
        parser.error("evaluation output must be outside frozen dataset directories")
    model = configured_model()
    if model is None:
        parser.error("real baseline replay requires DEEPSEEK_API_KEY and DEEPSEEK_MODEL")
    judge = None
    if args.judge:
        judge, _ = configured_judges(timeout=args.judge_timeout)
        if judge is None:
            parser.error("--judge requires JUDGE_API_KEY, JUDGE_BASE_URL and JUDGE_MODEL")
        if judge.family == infer_model_family(model.name):
            parser.error("the judge and baseline generator must use different model families")
    try:
        report = run_replay(dataset, runtime, gold, manifest, checkpoints, output, model, judge,
                            timeout=args.timeout)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Report: {output / 'report.json'}")
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
