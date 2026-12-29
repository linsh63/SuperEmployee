"""MemoryAgentBench Conflict_Resolution (CR) blind write-side compilation benchmark.

Feeds chronological fact batches into the REAL production write-side path
(`BackendStore` + `SQLiteRetriever` + `OperatingMemoryExtractor` +
`OperatingMemoryService` + `HARNESS_GOVERNANCE_RAG=1`) strictly blind to all
questions/answers, shares compiled workspaces across SH/MH scenes with identical
contexts, and scores deterministically via official `substring_exact_match`
(zero Judge API dependency).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter
from typing import Any

from harness.operating_memory.extractor import EXTRACT_PROMPT_VERSION, RECONCILE_PROMPT_VERSION
from .common import RunStore, atomic_json, digest, environment, freeze
from .conflict_k2_governance import GOVERNANCE_READER_ADDENDUM
from .conflict_runner import _model_key, _resume_guard, make_plan
from .conflict_runtime import failure_metadata
from .datasets import verify
from .memoryagentbench_cr import load_data, reader_prompt, substring_exact_match
from .stale_write_compile import ScenarioWriteCompiler


CR_WRITE_COMPILE_PROTOCOL = "cr-write-compile-v1"
DEFAULT_CR_BATCH_CHARS = 1200
_BASE_TS = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp()


def parse_cr_batches(context: str, *, batch_chars: int = DEFAULT_CR_BATCH_CHARS) -> list[dict[str, Any]]:
    """Split a chronological CR context into line-aligned, non-overlapping chronological batches."""
    if not context or not context.strip():
        raise ValueError("Empty CR context")
    limit = max(256, int(batch_chars))
    batches: list[dict[str, Any]] = []
    pos = 0
    n = len(context)
    lines: list[tuple[int, int, str]] = []
    for raw_line in context.splitlines(keepends=True):
        start = pos
        pos += len(raw_line)
        lines.append((start, pos, raw_line))

    cur_lines: list[str] = []
    cur_start: int | None = None
    cur_end = 0
    cur_len = 0

    def _flush() -> None:
        nonlocal cur_lines, cur_start, cur_end, cur_len
        if not cur_lines or cur_start is None:
            return
        body = "".join(cur_lines).strip("\n")
        if not body.strip():
            cur_lines, cur_start, cur_end, cur_len = [], None, 0, 0
            return
        idx = len(batches)
        ts = _BASE_TS + idx * 60.0
        ts_str = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
        header = f"=== Batch {idx + 1} [Time: {ts_str}] ==="
        batches.append({
            "index": idx,
            "session_number": idx + 1,
            "timestamp_str": ts_str,
            "timestamp": ts,
            "text": f"{header}\n{body}",
            "body": body,
            "context_char_start": cur_start,
            "context_char_end": cur_end,
        })
        cur_lines, cur_start, cur_end, cur_len = [], None, 0, 0

    for lstart, lend, raw_line in lines:
        if cur_lines and cur_len + len(raw_line) > limit:
            _flush()
        if cur_start is None:
            cur_start = lstart
        cur_lines.append(raw_line)
        cur_end = lend
        cur_len += len(raw_line)
    _flush()
    if not batches:
        raise ValueError("No CR batches constructed")
    return batches


def summarize_cr_write_compile(output: Path, plan: dict) -> dict[str, Any]:
    """Deterministically score predictions via official SubEM and aggregate write+read metrics."""
    output = Path(output)
    pred_dir = output / "predictions" / "checkpoints"
    compile_root = output / "compiled"

    by_group: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "completed": 0, "correct": 0, "failed": 0})
    total = completed = correct = failed = missing = 0
    read_tokens = 0
    read_seconds = 0.0
    active_edges_max = 0
    superseded_edges_max = 0

    id_meta = {}
    for row in plan.get("selected") or []:
        src = row.get("groups", {}).get("source", "")
        hop = row.get("groups", {}).get("hop", "")
        length = row.get("groups", {}).get("length", "")
        for qid in row.get("question_ids") or []:
            id_meta[qid] = {"source": src, "hop": hop, "length": length}

    for qid in plan["ids"]:
        total += 1
        meta = dict(id_meta.get(qid, {}))
        cp = pred_dir / f"{digest(qid)}.json"
        if not cp.is_file():
            g_hop = meta.get("hop", "unknown")
            g_src = meta.get("source", "unknown")
            for gkey in (f"hop:{g_hop}", f"source:{g_src}"):
                by_group[gkey]["total"] += 1
            missing += 1
            continue
        rec = json.loads(cp.read_text(encoding="utf-8"))
        rec_groups = rec.get("groups") or {}
        g_hop = rec_groups.get("hop") or meta.get("hop") or "unknown"
        g_src = rec_groups.get("source") or meta.get("source") or "unknown"
        for gkey in (f"hop:{g_hop}", f"source:{g_src}"):
            by_group[gkey]["total"] += 1
        if rec.get("status") != "completed":
            failed += 1
            for gkey in (f"hop:{g_hop}", f"source:{g_src}"):
                by_group[gkey]["failed"] += 1
            continue
        completed += 1
        hit = bool(rec.get("subem_correct"))
        if hit:
            correct += 1
        for gkey in (f"hop:{g_hop}", f"source:{g_src}"):
            by_group[gkey]["completed"] += 1
            if hit:
                by_group[gkey]["correct"] += 1
        usage = rec.get("usage") or {}
        read_tokens += int(usage.get("total_tokens") or 0)
        read_seconds += float(rec.get("seconds") or 0.0)
        gov = rec.get("governance") or {}
        active_edges_max = max(active_edges_max, int(gov.get("active_edges") or 0))
        superseded_edges_max = max(superseded_edges_max, int(gov.get("superseded_edges") or 0))

    write_tokens = 0
    write_seconds = 0.0
    compiled_batches = 0
    failed_batches = 0
    if compile_root.is_dir():
        for meta_file in sorted(compile_root.glob("*/workspace/compile_state.json")):
            st = json.loads(meta_file.read_text(encoding="utf-8"))
            for info in (st.get("sessions") or {}).values():
                if info.get("status") == "completed":
                    compiled_batches += 1
                else:
                    failed_batches += 1
                u = info.get("usage") or {}
                write_tokens += int(u.get("total_tokens") or 0)
                write_seconds += float(info.get("seconds") or 0.0)

    breakdown = {}
    for gkey, stats in sorted(by_group.items()):
        denom = stats["total"]
        breakdown[gkey] = {
            **stats,
            "accuracy": round(stats["correct"] / denom, 4) if denom else None,
        }

    summary = {
        "benchmark": "memoryagentbench-cr",
        "arm": "write_compile",
        "protocol": CR_WRITE_COMPILE_PROTOCOL,
        "extract_prompt_version": EXTRACT_PROMPT_VERSION,
        "reconcile_prompt_version": RECONCILE_PROMPT_VERSION,
        "planned": total,
        "completed": completed,
        "correct": correct,
        "failed": failed,
        "missing": missing,
        "accuracy": round(correct / total, 4) if total else None,
        "completed_accuracy": round(correct / completed, 4) if completed else None,
        "breakdown": breakdown,
        "write_compile": {
            "compiled_batches": compiled_batches,
            "failed_batches": failed_batches,
            "write_tokens": write_tokens,
            "write_seconds": round(write_seconds, 2),
            "active_edges_max": active_edges_max,
            "superseded_edges_max": superseded_edges_max,
        },
        "read_eval": {
            "read_tokens": read_tokens,
            "read_seconds": round(read_seconds, 2),
        },
    }
    atomic_json(output / "summary.json", summary)
    return summary


def run_cr_write_compile(
    scenes,
    plan: dict,
    output: Path,
    *,
    prompt_base: str,
    model,
    embedder,
    reranker=None,
    batch_chars: int = DEFAULT_CR_BATCH_CHARS,
    resume: bool = False,
    retry_failed: bool = False,
    top_k: int = 16,
    max_chars: int = 24000,
    max_tokens: int = 512,
    max_calls: int | None = None,
) -> dict[str, Any]:
    """Run blind write-side compilation + SubEM evaluation over frozen MemoryAgentBench-CR scenes."""
    output = Path(output)
    _resume_guard(output / "predictions", resume, retry_failed)
    freeze(output / "plan.json", plan)
    prompt = prompt_base + GOVERNANCE_READER_ADDENDUM
    metadata = {
        "ids": plan["ids"],
        "plan_sha256": digest(plan),
        "arm": "write_compile",
        "governance_protocol": CR_WRITE_COMPILE_PROTOCOL,
        "extract_prompt_version": EXTRACT_PROMPT_VERSION,
        "reconcile_prompt_version": RECONCILE_PROMPT_VERSION,
        "batch_chars": batch_chars,
        "reader": _model_key(model),
        "embedding": _model_key(embedder),
        "reranker": _model_key(reranker) if reranker is not None else None,
        "top_k": top_k,
        "max_chars": max_chars,
        "prompt_sha256": digest(prompt),
        "reader_max_tokens": max_tokens,
        "environment": environment(),
    }

    calls = 0

    def _can_call(needed: int = 1) -> bool:
        return max_calls is None or calls + needed <= max_calls

    def _on_call() -> None:
        nonlocal calls
        calls += 1

    # Share compiled workspace across SH/MH scenes with identical raw context!
    compilers: dict[str, tuple[ScenarioWriteCompiler, list[dict[str, Any]]]] = {}
    with RunStore(output / "predictions", metadata) as run:
        for scene in scenes:
            todo = [
                q for q in scene.questions
                if run.load(q.key) is None or (retry_failed and run.load(q.key)["status"] == "failed")
            ]
            if not todo:
                continue
            ctx_hash = digest(scene.context)
            if ctx_hash not in compilers:
                batches = parse_cr_batches(scene.context, batch_chars=batch_chars)
                compiler = ScenarioWriteCompiler(
                    output / "compiled" / ctx_hash / "workspace",
                    embedder,
                    reranker,
                    model,
                )
                compilers[ctx_hash] = (compiler, batches)
            compiler, batches = compilers[ctx_hash]
            compile_state = compiler.compile_sessions(
                batches, can_call=_can_call, on_call=_on_call, retry_failed=retry_failed,
            )
            if not compile_state.get("completed") and not _can_call(1):
                break

            for q in todo:
                if not _can_call(1):
                    break
                _on_call()
                t0 = perf_counter()
                try:
                    q_out = compiler.query_compiled(
                        q.text, sessions=batches, top_k=top_k, max_chars=max_chars,
                    )
                    payload = {"context": q_out["context_text"], "question": q.text}
                    raw_ans, raw_usage = model.complete_json(
                        "cr_write_compile_reader", prompt, payload, max_tokens=max_tokens,
                    )
                    ans_text = str((raw_ans or {}).get("answer") or "").strip() if isinstance(raw_ans, dict) else ""
                    if not ans_text:
                        raise ValueError("Empty reader answer")
                    subem = substring_exact_match(ans_text, q.answers)
                    record = {
                        "id": q.key,
                        "scene_key": scene.key,
                        "groups": dict(scene.groups),
                        "status": "completed",
                        "prediction": ans_text,
                        "subem_correct": subem,
                        "usage": raw_usage if isinstance(raw_usage, dict) else {},
                        "seconds": round(perf_counter() - t0, 3),
                        "retrieval": q_out["retrieval"],
                        "governance": {k: v for k, v in q_out["governance"].items() if k != "ledger_text"},
                    }
                except Exception as exc:
                    record = {
                        "id": q.key,
                        "scene_key": scene.key,
                        "groups": dict(scene.groups),
                        "status": "failed",
                        "prediction": None,
                        "subem_correct": False,
                        "error_type": type(exc).__name__,
                        "error": failure_metadata(exc),
                        "seconds": round(perf_counter() - t0, 3),
                    }
                run.save(q.key, record)
                print(
                    f"cr[write_compile] {q.key} {record['status']} subem={record['subem_correct']} calls={calls}",
                    flush=True,
                )

    return summarize_cr_write_compile(output, plan)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="Compile CR contexts blind and run deterministic SubEM evaluation")
    r.add_argument("--data", type=Path, default=Path(".local/public-benchmarks/data"))
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--subset", nargs="+", help="e.g. 6k or SH MH 32k")
    r.add_argument("--limit", type=int)
    r.add_argument("--max-questions", type=int)
    r.add_argument("--batch-chars", type=int, default=DEFAULT_CR_BATCH_CHARS)
    r.add_argument("--top-k", type=int, default=16)
    r.add_argument("--max-context-chars", type=int, default=24000)
    r.add_argument("--max-output-tokens", type=int, default=512)
    r.add_argument("--max-calls", type=int)
    r.add_argument("--timeout", type=int, default=90)
    r.add_argument("--resume", action="store_true")
    r.add_argument("--retry-failed", action="store_true")
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--require-cuda", action="store_true")
    r.add_argument("--cache", type=Path, default=Path("/media/data2/linsih/compose_ref/rag/m2-runtime/models"))
    return p


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    folder, manifest = verify("memoryagentbench-cr", args.data)
    scenes = load_data(folder)
    plan, selected = make_plan(
        "memoryagentbench-cr",
        scenes,
        manifest,
        subset=args.subset,
        limit=args.limit,
        max_questions=args.max_questions,
    )
    if args.dry_run:
        freeze(args.output / "plan.json", plan)
        batches_info = {s.key: len(parse_cr_batches(s.context, batch_chars=args.batch_chars)) for s in selected}
        print(json.dumps({
            "benchmark": "memoryagentbench-cr",
            "status": "dry_run",
            "scenes": len(selected),
            "questions": len(plan["ids"]),
            "batches_per_scene": batches_info,
        }, ensure_ascii=False))
        return 0

    from .conflict_transport import configured_reader
    from harness.qa.providers import LocalEnglishBGE, LocalReranker

    model = configured_reader()
    if model is None:
        raise SystemExit("Reader credentials missing: DEEPSEEK_MODEL/DEEPSEEK_API_KEY")
    model.timeout = args.timeout
    if args.require_cuda:
        from .conflict_runtime import local_cuda_providers
        embedder, reranker = local_cuda_providers(args.cache)
    else:
        embedder = LocalEnglishBGE(args.cache, download=False)
        reranker = LocalReranker(args.cache, download=False)

    summary = run_cr_write_compile(
        selected,
        plan,
        args.output,
        prompt_base=reader_prompt(folder),
        model=model,
        embedder=embedder,
        reranker=reranker,
        batch_chars=args.batch_chars,
        resume=args.resume,
        retry_failed=args.retry_failed,
        top_k=args.top_k,
        max_chars=args.max_context_chars,
        max_tokens=args.max_output_tokens,
        max_calls=args.max_calls,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
