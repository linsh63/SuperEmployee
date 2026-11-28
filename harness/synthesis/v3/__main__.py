"""CLI for v3-Max high-difficulty Chinese enterprise benchmark synthesis & 4-Gate Gold QA.

Examples:
  # Preview corpus stats, zero-overlap check, and call budgets (0 LLM calls):
  python -m harness.synthesis.v3 --pilot --plan
  python -m harness.synthesis.v3 --plan

  # Run fast pilot (~52 cases covering all 11 categories) + GPT Gate-3 Oracle + gold_review.md:
  python -m harness.synthesis.v3 --pilot --oracle --output .local/synthesis/zh-enterprise-v3-pilot

  # Run full 500-case (250 dev + 250 holdout) Gold build + freeze SHA-256 manifest:
  python -m harness.synthesis.v3 --oracle --freeze --output .local/synthesis/zh-enterprise-v3-max
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import re

from jsonschema.exceptions import ValidationError as SchemaError
from pydantic import ValidationError

from harness.backend.store import StoreError
from harness.qa.providers import ChatModel, LocalBGE
from harness.synthesis.__main__ import provider
from harness.synthesis.pipeline import Checkpoints, write_json
from .corpus import DEFAULT_OP_ROOT, DEFAULT_WB_ROOT, V3_WORKSPACE_IDS, load_v3_corpora
from .pipeline import FULL_V3_PROFILE, PILOT_V3_PROFILE, V3_TOKEN_LIMITS, generate_v3_workspace
from .prompts import V3_PROMPT_VERSION, V3_RENDER_VERSION


def _oracle_provider():
    """Resolve cross-family Oracle model from JUDGE_* env vars (supports OpenAI /v1/responses)."""
    key = os.getenv("JUDGE_API_KEY", "").strip()
    model = os.getenv("JUDGE_MODEL", "").strip()
    endpoint = os.getenv("JUDGE_BASE_URL", "").strip()
    if not all((key, model, endpoint)):
        raise ValueError("Oracle Gate 3 requires JUDGE_API_KEY, JUDGE_BASE_URL, and JUDGE_MODEL")
    family = os.getenv("JUDGE_FAMILY", "").strip().casefold()
    if not family:
        lower = model.casefold()
        if any(tok in lower for tok in ("gpt-", "o1", "o3", "o4")):
            family = "openai"
        elif "claude" in lower:
            family = "anthropic"
        elif "gemini" in lower:
            family = "google"
        elif "deepseek" in lower:
            family = "deepseek"
        else:
            family = "external"
    if family == "deepseek":
        raise ValueError("Oracle Gate 3 model must be cross-family (cannot be deepseek)")
    return ChatModel(endpoint, key, model, timeout=90), family


def _estimate_workspace(corpus, profile, *, include_oracle: bool) -> dict:
    n_events = sum(profile["event_counts"].values())
    targets = profile["targets"]
    oversample = profile["oversample"]
    # Estimate chunked question calls (chunk_size=16)
    cat_calls = sum((cnt + 15) // 16 for cnt in oversample.values())
    calls = {
        "plan": 1,
        "render": n_events,
        "questions": 1 + cat_calls,  # event-questions + all 7 specialized category batches
    }
    raw_candidates = (
        targets["temporal_conflict"]
        + targets["shared_override_chain"]
        + targets["permission_acl"]
        + targets["project_not_selected"]
        + sum(oversample.values())
    )
    if include_oracle:
        non_det = raw_candidates - targets["permission_acl"] - targets["project_not_selected"]
        calls["judge"] = (non_det + 7) // 8
    return {
        "workspace_id": corpus.id,
        "title": corpus.title,
        "split_role": corpus.split_role,
        "projects": [p.id for p in corpus.projects],
        "sister_pairs": [[a.id, b.id] for a, b in corpus.sister_pairs()],
        "real_base_docs": len(corpus.documents),
        "core_docs": len(corpus.core_documents),
        "ledger_docs": len(corpus.ledger_documents),
        "haystack_docs": len(corpus.haystack_documents),
        "real_base_records": sum(len(d.records) for d in corpus.documents),
        "overlay_events": profile["event_counts"],
        "target_cases_by_category": targets,
        "target_cases": sum(targets.values()),
        "oversampled_candidates": raw_candidates,
        "planned_calls": calls,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wb-root", type=Path, default=DEFAULT_WB_ROOT)
    parser.add_argument("--op-root", type=Path, default=DEFAULT_OP_ROOT)
    parser.add_argument("--workspace", action="append", choices=V3_WORKSPACE_IDS)
    parser.add_argument("--output", type=Path, default=Path(".local/synthesis/zh-enterprise-v3-max"))
    parser.add_argument("--pilot", action="store_true", help="Fast ~52-case preview covering all 11 categories")
    parser.add_argument("--oracle", action="store_true", help="Run Gate 3 cross-family GPT Oracle verification & Gold filtering")
    parser.add_argument("--freeze", action="store_true", help="Mark stage='frozen' (requires --oracle) and write SHA-256 manifest")
    parser.add_argument("--hybrid-audit", action="store_true", help="Include Local BGE dense vectors in Gate 2 retrieval audit")
    parser.add_argument("--max-calls", type=int, help="Maximum new generator calls in this invocation")
    parser.add_argument("--plan", action="store_true", help="Inspect zero-overlap corpora & call budgets with 0 API calls")
    args = parser.parse_args()

    if args.freeze and not args.oracle:
        parser.error("--freeze requires --oracle so only GPT-verified Gold cases are frozen")

    default_ws = ("corp-ops-v3",) if args.pilot else V3_WORKSPACE_IDS
    selected_ws = list(dict.fromkeys(args.workspace or default_ws))
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", args.output.name):
        parser.error("--output basename must use lowercase letters, digits and hyphens")

    profile = PILOT_V3_PROFILE if args.pilot else FULL_V3_PROFILE
    all_corpora = load_v3_corpora(wb_root=args.wb_root, op_root=args.op_root)
    corpora = [all_corpora[ws_id] for ws_id in selected_ws]

    ws_estimates = [_estimate_workspace(c, profile, include_oracle=args.oracle) for c in corpora]
    total_calls: dict[str, int] = {}
    for item in ws_estimates:
        for stg, cnt in item["planned_calls"].items():
            total_calls[stg] = total_calls.get(stg, 0) + cnt
    gen_calls = sum(cnt for stg, cnt in total_calls.items() if stg != "judge")
    cap = args.max_calls if args.max_calls is not None else max(gen_calls * 2, gen_calls + 20)

    estimate = {
        "schema_version": "3.0",
        "mode": "pilot" if args.pilot else "full",
        "prompt_version": V3_PROMPT_VERSION,
        "render_version": V3_RENDER_VERSION,
        "zero_overlap_verified": True,
        "output": str(args.output),
        "workspaces": ws_estimates,
        "total_real_base_docs": sum(w["real_base_docs"] for w in ws_estimates),
        "total_target_gold_cases": sum(w["target_cases"] for w in ws_estimates),
        "planned_calls_by_stage": total_calls,
        "max_new_generator_calls": cap,
    }
    if args.plan:
        print(json.dumps(estimate, ensure_ascii=False, indent=2))
        return 0

    model, family = provider("SYNTH")
    oracle_model, oracle_family = _oracle_provider() if args.oracle else (None, None)
    if oracle_family and oracle_family == family:
        parser.error("Oracle model family must differ from generator family")

    embedder = None
    if args.hybrid_audit:
        embedder = LocalBGE(args.output / ".bge-cache")
        embedder.embed(["中文企业高难知识评测"])

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".generation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "A v3 generator is already running in this output directory.\n")

        checkpoint = Checkpoints(args.output / ".checkpoints", cap)
        # Ensure v3 token limits are respected inside Checkpoints
        from harness.synthesis import pipeline as v2_pipeline
        v2_pipeline.TOKEN_LIMITS.update(V3_TOKEN_LIMITS)

        summaries, errors = {}, {}
        for corpus in corpora:
            ws_id = corpus.id
            try:
                summaries[ws_id] = generate_v3_workspace(
                    corpus,
                    args.output,
                    checkpoint,
                    model,
                    pilot=args.pilot,
                    oracle_model=oracle_model,
                    embedder=embedder,
                    freeze=args.freeze,
                )
                s = summaries[ws_id]
                print(
                    f"[{ws_id}] saved {s['cases']} Gold cases "
                    f"({s['corpus_stats']['total_sources']} total docs: "
                    f"{s['corpus_stats']['derived_sources']} core/ledger + "
                    f"{s['corpus_stats']['haystack_sources']} haystack + "
                    f"{s['corpus_stats']['synthetic_sources']} synthetic) -> {args.output / ws_id}",
                    flush=True,
                )
            except (StoreError, ValueError, OSError, KeyError, TypeError, SchemaError, ValidationError) as err:
                errors[ws_id] = f"{type(err).__name__}: {str(err)[:600]}"
                print(f"[{ws_id}] FAILED: {errors[ws_id]}", flush=True)
                if checkpoint.calls >= cap:
                    break

        report = {
            "schema_version": "3.0",
            "completed": summaries,
            "failed": errors,
            "new_generator_calls": checkpoint.calls,
            "checkpoint_hits": checkpoint.hits,
            "reported_tokens": dict(checkpoint.usage),
        }
        write_json(args.output / "last-run.json", report)
        print(f"Run report: {args.output / 'last-run.json'}", flush=True)
        return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
