"""Build the source-grounded 618 ecommerce demo bundle."""

import argparse
from contextlib import ExitStack
from fcntl import LOCK_EX, LOCK_NB, flock
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from harness.synthesis.__main__ import provider
from harness.synthesis.v3.__main__ import _oracle_provider

from .pipeline import generate, plan, reuse_existing
from .seeds import BLIND_DIRS, load_seeds

LOCAL = Path(".local/synthesis")
DEFAULT_V3 = LOCAL / "zh-enterprise-v3-max/corp-ops-v3"
DEFAULT_V4 = LOCAL / "corp-ops-v4-mixed-v2"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3-dev", type=Path, default=DEFAULT_V3)
    parser.add_argument("--v4-root", type=Path, default=DEFAULT_V4)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plan", action="store_true", help="check local seeds and print inventory without model calls")
    parser.add_argument("--pilot", action="store_true", help="exercise both lead projects with a small profile")
    parser.add_argument("--reuse-existing", action="store_true",
                        help="bundle archived Dev sources and accepted checkpoints without model calls")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-calls", type=int, default=800, help="maximum provider calls for this invocation")
    args = parser.parse_args(argv)
    if args.workers < 1 or args.max_calls < 1:
        parser.error("workers and max-calls must be positive")
    if args.reuse_existing and (args.pilot or args.plan):
        parser.error("--reuse-existing already builds the full project catalog")
    try:
        passages, digests = load_seeds(args.v3_dev, args.v4_root, reuse=args.reuse_existing)
        if args.plan:
            print(json.dumps({**plan(args.pilot), "seed_records": len(passages)}, ensure_ascii=False, indent=2))
            return
        suffix = "-reuse" if args.reuse_existing else "-pilot" if args.pilot else ""
        output = (args.output or LOCAL / f"ecommerce-618-demo{suffix}").resolve()
        cache = output.with_name(f".{output.name}.resume")
        for target in (output, cache.resolve()):
            protected = (args.v3_dev.resolve().parent, args.v4_root.resolve(),
                         DEFAULT_V3.resolve().parent, DEFAULT_V4.resolve())
            if BLIND_DIRS.intersection(target.parts) or any(
                target.is_relative_to(path) or path.is_relative_to(target) for path in protected
            ):
                raise ValueError("use an isolated output and checkpoint location outside the frozen inputs")
        if cache.is_symlink():
            raise ValueError("the checkpoint directory must not be a symlink")
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        with ExitStack() as lifetime:
            lock = lifetime.enter_context((cache / "lock").open("a"))
            flock(lock, LOCK_EX | LOCK_NB)
            if output.exists():
                raise ValueError(f"output already exists: {output}")
            scratch = Path(lifetime.enter_context(TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent)))
            if args.reuse_existing:
                writer = reviewer = None
                try:
                    writer, writer_family = provider("SYNTH")
                    lifetime.callback(writer.close)
                    reviewer, reviewer_family = _oracle_provider()
                    lifetime.callback(reviewer.close)
                    if writer_family == reviewer_family:
                        raise ValueError("cache review model family must differ")
                except ValueError:
                    print("No matching provider configuration; packaging archived Dev inputs only.", flush=True)
                    writer = reviewer = None
                source_cache = LOCAL / ".ecommerce-618-demo.resume" / "calls"
                inventory = reuse_existing(scratch, source_cache, passages, digests, writer, reviewer)
                print(json.dumps(inventory, ensure_ascii=False), flush=True)
            else:
                writer, writer_family = provider("SYNTH")
                lifetime.callback(writer.close)
                reviewer, reviewer_family = _oracle_provider()
                lifetime.callback(reviewer.close)
                if writer_family == reviewer_family:
                    raise ValueError("generation and independent review require different model families")
                generate(scratch, cache / "calls", passages, digests, writer, reviewer,
                         pilot=args.pilot, workers=args.workers, max_calls=args.max_calls)
            scratch.rename(output)
            (cache / "progress.json").unlink(missing_ok=True)
        print(f"Manifest: {output / 'manifest.json'}", flush=True)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
