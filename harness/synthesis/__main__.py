"""Generate v2 Chinese enterprise QA benchmark corpora (real base docs + overlay events + 7 categories).

Use `--plan` to inspect base documents and call budgets without making API calls.
Use `--pilot` for a fast ~7-call preview before running the full 2-workspace build.
"""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re

from jsonschema.exceptions import ValidationError as SchemaError
from pydantic import ValidationError

from harness.backend.store import StoreError
from harness.qa.providers import ChatModel

from .corpus import WORKSPACE_IDS, load_workspace_corpus, read_json
from .pipeline import (
    Checkpoints,
    FULL_PROFILE,
    PILOT_PROFILE,
    TOKEN_LIMITS,
    audit_existing,
    generate_workspace,
    write_json,
)
from .prompts import PROMPT_VERSION, RENDER_VERSION


def provider(prefix: str):
    fallback = prefix == "SYNTH"
    key = os.getenv(f"{prefix}_API_KEY") or (os.getenv("DEEPSEEK_API_KEY") if fallback else "")
    model = os.getenv(f"{prefix}_MODEL") or (os.getenv("DEEPSEEK_MODEL") if fallback else "")
    endpoint = os.getenv(f"{prefix}_BASE_URL") or (os.getenv("DEEPSEEK_BASE_URL") if fallback else "")
    family = os.getenv(f"{prefix}_FAMILY")
    if fallback and not endpoint:
        endpoint = "https://api.deepseek.com"
    if fallback and not family and endpoint.rstrip("/") in {"https://api.deepseek.com", "https://api.deepseek.com/v1"}:
        family = "deepseek"
    if not all((key, model, endpoint, family and family.strip())):
        raise ValueError(
            f"{prefix} requires API_KEY, MODEL, BASE_URL and FAMILY (or DEEPSEEK_API_KEY + DEEPSEEK_MODEL)"
        )
    if not endpoint.startswith(("http://", "https://")):
        raise ValueError(f"{prefix}_BASE_URL requires an HTTP endpoint")
    return ChatModel(endpoint, key, model, timeout=120), family.strip().casefold()


def parser_for_job():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed-root",
        type=Path,
        default=Path("/media/data2/linsih/compose_ref/data"),
        help="Directory containing Workspace-Bench-Lite-cn",
    )
    parser.add_argument(
        "--workspace",
        action="append",
        choices=WORKSPACE_IDS,
        help="Repeat to select specific workspaces (default: corp-ops + prod-delivery)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(".local/synthesis/zh-enterprise-v2"),
        help="Output directory (basename must be lowercase letters, digits, hyphens)",
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Fast 1-workspace (~30 cases, ~7 calls) smoke test to review output quality first",
    )
    parser.add_argument(
        "--max-calls",
        type=int,
        help="Maximum new model calls in this invocation, excluding transport retries",
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help="Run independent different-family judge replay and label cross-check",
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Inspect curated base corpora and planned call/case budgets without making API calls",
    )
    return parser


def _estimate_workspace(corpus, profile, include_judge: bool) -> dict:
    n_events = sum(profile["event_counts"].values())
    n_non_shared = len(corpus.non_shared_projects)
    n_restricted = len(corpus.restricted_topics)
    # 5 temporal cases + 2 scope cases per event; 2 cases per restricted topic + 2 per cross-project probe.
    est_categories = {
        "basic_semantic": profile["basic_semantic"],
        "multi_doc": profile["multi_doc"],
        "scope_constrained": n_events * 2,
        "temporal_conflict": n_events * 5,
        "insufficient_unanswerable": profile["insufficient_unanswerable"],
        "ambiguity_clarify": profile["ambiguity_clarify"],
        "permission_acl": n_restricted * 2 + n_non_shared * 2,
    }
    est_cases = sum(est_categories.values())
    calls = {
        "plan": 1,
        "render": n_events,
        "questions": 5,  # event-questions + 4 base category batches
    }
    if include_judge:
        judge_batches = (est_cases + 11) // 12
        calls |= {"judge": judge_batches, "compare": judge_batches}
    return {
        "workspace_id": corpus.id,
        "title": corpus.title,
        "split_role": corpus.split_role,
        "projects": [p.id for p in corpus.projects],
        "real_base_docs": len(corpus.documents),
        "real_base_records": sum(len(d.records) for d in corpus.documents),
        "overlay_events": profile["event_counts"],
        "estimated_cases_by_category": est_categories,
        "estimated_cases": est_cases,
        "planned_calls": calls,
    }


def main():
    parser = parser_for_job()
    args = parser.parse_args()
    default_workspaces = ("corp-ops",) if args.pilot else WORKSPACE_IDS
    workspaces = list(dict.fromkeys(args.workspace or default_workspaces))
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", args.output.name):
        parser.error("--output basename must use lowercase letters, digits and hyphens")

    profile = PILOT_PROFILE if args.pilot else FULL_PROFILE
    try:
        corpora = [load_workspace_corpus(args.seed_root, ws_id, pilot=args.pilot) for ws_id in workspaces]
    except (OSError, ValueError, KeyError) as error:
        parser.error(f"could not load base corpus ({type(error).__name__}: {error})")

    ws_estimates = [_estimate_workspace(c, profile, args.judge) for c in corpora]
    total_calls_by_stage = {}
    for item in ws_estimates:
        for stg, cnt in item["planned_calls"].items():
            total_calls_by_stage[stg] = total_calls_by_stage.get(stg, 0) + cnt
    planned_total = sum(total_calls_by_stage.values())
    cap = args.max_calls if args.max_calls is not None else max(planned_total * 2, planned_total + 12)
    if cap <= 0:
        parser.error("--max-calls must be positive")

    estimate = {
        "mode": "pilot" if args.pilot else "full",
        "prompt_version": PROMPT_VERSION,
        "render_version": RENDER_VERSION,
        "output": str(args.output),
        "workspaces": ws_estimates,
        "total_real_base_docs": sum(w["real_base_docs"] for w in ws_estimates),
        "total_real_base_records": sum(w["real_base_records"] for w in ws_estimates),
        "total_estimated_cases": sum(w["estimated_cases"] for w in ws_estimates),
        "planned_calls_by_stage": total_calls_by_stage,
        "planned_calls_total": planned_total,
        "max_new_model_calls": cap,
        "planned_max_completion_tokens": sum(cnt * TOKEN_LIMITS[stg] for stg, cnt in total_calls_by_stage.items()),
    }
    if args.plan:
        print(json.dumps(estimate, ensure_ascii=False, indent=2))
        return 0

    try:
        model, family = provider("SYNTH")
        judge, judge_family = provider("JUDGE") if args.judge else (None, None)
        if judge_family and judge_family in {family, "deepseek"}:
            raise ValueError("JUDGE_FAMILY must differ from SYNTH_FAMILY and deepseek")
    except ValueError as error:
        parser.error(str(error))

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".generation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "A generator is already running in this output directory.\n")
        config = {
            "model": model.name,
            "endpoint": model.endpoint,
            "family": family,
            "prompt_version": PROMPT_VERSION,
            "render_version": RENDER_VERSION,
            "pilot": args.pilot,
        }
        config_file = args.output / "run-config.json"
        if config_file.is_file() and read_json(config_file) != config:
            parser.exit(
                1,
                "This output directory has a different run configuration. Use its original flags or a new --output directory.\n",
            )
        write_json(config_file, config)

        checkpoint = Checkpoints(args.output / ".checkpoints", cap)
        summaries, errors = {}, {}
        for corpus in corpora:
            ws_id = corpus.id
            dest = args.output / ws_id
            try:
                frozen = args.output / ".checkpoints" / ws_id / "seed.json"
                if frozen.is_file() and read_json(frozen) != corpus.seed:
                    raise ValueError("base corpus snapshot changed; choose another --output directory")
                write_json(frozen, corpus.seed)
                if (dest / "generation.json").is_file():
                    summaries[ws_id] = (
                        audit_existing(dest, checkpoint, ws_id, judge)
                        if judge
                        else read_json(dest / "generation.json")
                    )
                    print(f"[{ws_id}] already complete ({summaries[ws_id]['cases']} cases)", flush=True)
                    continue
                summaries[ws_id] = generate_workspace(
                    corpus, args.output, checkpoint, model, pilot=args.pilot, judge=judge
                )
                print(
                    f"[{ws_id}] saved {summaries[ws_id]['cases']} cases "
                    f"({summaries[ws_id]['derived_sources']} real docs + {summaries[ws_id]['synthetic_sources']} overlay docs) "
                    f"to {dest}",
                    flush=True,
                )
            except (StoreError, ValueError, OSError, KeyError, TypeError, SchemaError) as error:
                if isinstance(error, ValidationError):
                    message = ", ".join(
                        f"{item['loc']} {item['type']}" for item in error.errors(include_input=False)
                    )
                elif isinstance(error, SchemaError):
                    message = f"invalid output schema at {list(error.path)}"
                else:
                    message = str(error)
                errors[ws_id] = f"{type(error).__name__}: {message[:500]}"
                print(f"[{ws_id}] failed: {errors[ws_id]}", flush=True)
                if getattr(error, "detail", "") in {"HTTP 401", "HTTP 402", "HTTP 403"} or checkpoint.calls >= cap:
                    break

        report = {
            "completed": summaries,
            "failed": errors,
            "pending": [w for w in workspaces if w not in summaries and w not in errors],
            "new_calls": checkpoint.calls,
            "checkpoint_hits": checkpoint.hits,
            "reported_tokens_this_invocation": dict(checkpoint.usage),
        }
        write_json(args.output / "last-run.json", report)
        print(f"Run report: {args.output / 'last-run.json'}", flush=True)
        return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
