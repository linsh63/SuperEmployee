"""CLI entrypoint: python -m evaluation.operating_memory --output <dir>."""

import argparse
from pathlib import Path

from .pilot import run_m1_pilot


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run controlled Phase M1 operating memory live pilot.")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for report.json and summary.md")
    parser.add_argument("--max-calls", type=int, default=100, help="Hard upper bound on LLM calls")
    parser.add_argument("--max-tokens", type=int, default=300_000, help="Hard upper bound on total tokens")
    args = parser.parse_args(argv)
    report = run_m1_pilot(args.output, max_calls=args.max_calls, max_tokens=args.max_tokens)
    print((args.output / "summary.md").read_text(encoding="utf-8"))
    print(f"Report: {args.output / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
