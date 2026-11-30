"""Build, independently review, and freeze the Chinese mixed-source evaluation dataset."""

import argparse
from dataclasses import asdict
import fcntl
import json
from math import ceil
from pathlib import Path

from evaluation.m5_mixed.contract import DEFAULT_DATASET
from harness.backend.store import StoreError
from harness.synthesis.__main__ import provider
from harness.synthesis.v3.__main__ import _oracle_provider
from harness.synthesis.v3.corpus import DEFAULT_OP_ROOT, DEFAULT_WB_ROOT, load_v3_corpora

from .checkpoints import CallBudgetExceeded, Checkpoints
from .pipeline import QUESTION_BATCH_SIZE, RENDER_BATCH_SIZE, generate_dataset
from .profiles import FULL_PROFILE, profile_counts
from .scenario import container_slots, delivery_slot, evaluation_slots, seed_assignments


def _plan(corpus, output):
    assignments = seed_assignments(corpus, FULL_PROFILE)
    calls = {"plan": 0, "render": 0, "questions": 0}
    distribution = {"dev": {}, "holdout": {}}
    for index, chain in enumerate(FULL_PROFILE):
        specs = container_slots(chain, index)
        questions, writes = evaluation_slots(chain, specs)
        delivery = delivery_slot(chain, specs, questions, index)[0]
        calls["plan"] += 1
        calls["render"] += sum(ceil(len(spec["records"]) / RENDER_BATCH_SIZE) for spec in specs)
        calls["questions"] += ceil(len(questions) / QUESTION_BATCH_SIZE)
        categories = [row["checkpoint"]["category"] for row in questions]
        categories.extend(point["category"] for point, _ in writes)
        categories.append(delivery["category"])
        for name in categories:
            counter = distribution[chain.split]
            counter[name] = counter.get(name, 0) + 1
    calls["review"] = sum(calls.values())
    return {
        "output": str(output), "profile": {
            **profile_counts(FULL_PROFILE), "answer_checkpoints": sum(c.qa_checkpoints - 1 for c in FULL_PROFILE),
            "delivery_checkpoints": len(FULL_PROFILE),
        },
        "nominal_calls": calls, "minimum_calls": sum(calls.values()),
        "checkpoint_categories": distribution,
        "chains": [{
            **asdict(chain), "seed_sources": [source.source_id for source in assignments[chain.id].values()],
        } for chain in FULL_PROFILE],
    }


def _output_path(root):
    target = root.resolve()
    protected = (Path(__file__).resolve().parents[3] / ".local/synthesis/zh-enterprise-v3-max").resolve()
    if target == protected or target.is_relative_to(protected):
        raise ValueError("v4 output must be separate from the frozen v3 benchmark")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--wb-root", type=Path, default=DEFAULT_WB_ROOT)
    parser.add_argument("--op-root", type=Path, default=DEFAULT_OP_ROOT)
    parser.add_argument("--workers", type=int, default=4, help="parallel event chains, default 4 (1–8)")
    parser.add_argument("--max-calls", type=int, default=600, help="per-run model call cap including Oracle")
    parser.add_argument("--plan", action="store_true", help="offline seed, allocation, and budget preview")
    args = parser.parse_args()
    if not 1 <= args.workers <= 8 or args.max_calls < 1:
        parser.error("workers must be in 1–8 and the call cap must be positive")
    try:
        output = _output_path(args.output)
        if not args.plan and output.exists():
            raise FileExistsError(f"output already exists: {output}; use a new output path")
        if not args.plan:
            model, family = provider("SYNTH")
            reviewer, oracle_family = _oracle_provider()
            reviewer.timeout = max(getattr(reviewer, "timeout", 90), 120)
            if family == oracle_family:
                raise ValueError("Gate 3 Oracle model family must differ from generation family")
        corpus = load_v3_corpora(wb_root=args.wb_root, op_root=args.op_root)["corp-ops-v3"]
        if args.plan:
            print(json.dumps(_plan(corpus, output), ensure_ascii=False, indent=2))
            return 0
        staging = output.parent / f".{output.name}.checkpoints"
        staging.mkdir(parents=True, exist_ok=True)
        with (staging / "generation.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError(f"generation already running for {output}") from error
            checkpoints = Checkpoints(staging / "calls", args.max_calls)
            manifest = generate_dataset(corpus, output, checkpoints, model, reviewer,
                                        generator_family=family, reviewer_family=oracle_family, workers=args.workers)
        print(f"Frozen {output}, SHA-256 {manifest['bundle_sha256']}", flush=True)
        return 0
    except (OSError, ValueError, StoreError, CallBudgetExceeded) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
