"""CLI entrypoint for multi-turn Chat evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation.m4.judge import configured_judges, infer_model_family
from harness.qa.providers import EmbeddingUnavailable, configured_embedder, configured_model

from .runner import run_chat_multiturn_eval
from .suite import BUCKETS, build_chat_multiturn_suite


DEFAULT_DEV_BUNDLE = Path(".local/synthesis/zh-enterprise-v3-max/corp-ops-v3")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_DEV_BUNDLE)
    parser.add_argument("--allow-holdout", action="store_true")
    parser.add_argument("--bucket", action="append", choices=BUCKETS, default=[])
    parser.add_argument("--plan", action="store_true", help="list derived multi-turn scenarios without calling models")
    parser.add_argument("--judge", action="store_true", help="add independent semantic judgment on final turns")
    parser.add_argument(
        "--operating-memory",
        action="store_true",
        help="extract M1 operating memory on published/owners/sample docs before turns (pair with HARNESS_CHAT_MEMORY_CONTEXT=1)",
    )
    parser.add_argument("--operating-memory-noise-limit", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--judge-timeout", type=int, default=70)
    parser.add_argument("--output", type=Path, default=Path(".local/evaluation/chat-multiturn-dev"))
    args = parser.parse_args(argv)

    bundle = args.bundle.resolve()
    suite = json.loads((bundle / "suite.json").read_text(encoding="utf-8"))
    if suite.get("split_role") == "holdout" and not args.allow_holdout:
        parser.error("Holdout bundle requires --allow-holdout")
    buckets = tuple(args.bucket) if args.bucket else None
    scenarios = build_chat_multiturn_suite(suite, buckets=buckets)

    if args.plan:
        by_bucket = {}
        for item in scenarios:
            by_bucket[item["bucket"]] = by_bucket.get(item["bucket"], 0) + 1
        print(json.dumps({
            "dataset_id": suite.get("dataset_id"),
            "split_role": suite.get("split_role"),
            "scenarios": len(scenarios),
            "total_turns": sum(len(item["turns"]) for item in scenarios),
            "by_bucket": by_bucket,
            "scenario_ids": [item["id"] for item in scenarios],
        }, ensure_ascii=False, indent=2))
        return 0

    output = args.output.resolve()
    if output.is_relative_to(bundle):
        parser.error("--output must be outside the frozen dataset directory")

    model = configured_model()
    if model is None:
        parser.error("real evaluation requires DEEPSEEK_API_KEY and DEEPSEEK_MODEL")
    model.timeout = args.timeout

    judge = None
    if args.judge:
        judge, _ = configured_judges(timeout=args.judge_timeout)
        if judge is None:
            parser.error("--judge requires JUDGE_API_KEY, JUDGE_BASE_URL and JUDGE_MODEL")
        if judge.family == infer_model_family(model.name):
            parser.error("the judge and generator must use different model families")

    embedder = configured_embedder(output / "models")
    try:
        embedder.embed(["多轮对话上下文评测"])
    except EmbeddingUnavailable:
        parser.exit(1, "configured embedding provider is unavailable\n")

    report = run_chat_multiturn_eval(
        bundle,
        output,
        model,
        embedder,
        buckets=buckets,
        judge=judge,
        allow_holdout=args.allow_holdout,
        operating_memory=args.operating_memory,
        operating_memory_noise_limit=args.operating_memory_noise_limit,
    )
    print(f"Report: {output / 'report.json'}")
    print(f"Summary: {output / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
