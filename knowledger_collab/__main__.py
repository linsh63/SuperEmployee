"""CLI entrypoint for local multi-agent PPT collaboration host (`python3 -m knowledger_collab`)."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys

from .channel import LocalConsoleAdapter
from .knowledger_client import KnowledgerClientError, KnowledgerMemberClient, load_saved_credentials
from .llm_client import configured_collab_llm
from .ppt_workflow import run_ppt_collab_workflow


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="knowledger_collab",
        description="Local multi-agent collaboration host calling Knowledger over MCP or A2A.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ppt = sub.add_parser("ppt", help="Run automated multi-agent PPT collaboration workflow")
    ppt.add_argument("topic", help="Project or presentation topic, e.g. '618大促上线'")
    ppt.add_argument("--goal", default=None, help="Optional custom user goal description")
    ppt.add_argument("--transport", choices=("mcp", "a2a"), default="mcp", help="Protocol used to talk to Knowledger")
    ppt.add_argument("--server", default=None, help="Knowledger server base URL (defaults to saved credentials)")
    ppt.add_argument("--token", default=None, help="Knowledger Bearer token (defaults to saved credentials or KNOWLEDGER_TOKEN)")
    ppt.add_argument("--credentials", default=None, help="Path to knowledger credentials.json")
    ppt.add_argument("--team-id", default=None, help="Optional team scope")
    ppt.add_argument("--project-id", action="append", dest="project_ids", help="Restrict to specific project ID(s)")
    ppt.add_argument("--limit", type=int, default=12, help="Max verified facts requested from brief")
    ppt.add_argument("--model", default=None, help="Optional LLM model override for PPT Author")
    ppt.add_argument("--offline-fallback", action="store_true", help="Skip external LLM and render deterministic grounded deck")
    ppt.add_argument("--output", default=None, help="Output directory for deck.html and group transcript")
    ppt.add_argument("--json", action="store_true", dest="as_json", help="Print compact summary JSON at the end")

    args = parser.parse_args(argv)
    if args.command != "ppt":
        parser.error(f"Unsupported command: {args.command}")

    saved = load_saved_credentials(args.credentials)
    server_url = (
        args.server
        or os.environ.get("KNOWLEDGER_SERVER_URL")
        or saved.get("server_url")
        or "http://127.0.0.1:8042"
    )
    token = (
        args.token
        or os.environ.get("KNOWLEDGER_TOKEN")
        or saved.get("access_token")
        or saved.get("token")
        or ""
    )
    if not token:
        sys.stderr.write(
            "Error: No Knowledger token found. Run `knowledger auth login --server <url> --domain all` "
            "or pass --token / KNOWLEDGER_TOKEN.\n"
        )
        return 2

    out_dir = Path(
        args.output or f".local/collab-ppt-{args.transport}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    )
    llm_client = None if args.offline_fallback else configured_collab_llm(model_override=args.model)
    client = KnowledgerMemberClient(
        server_url,
        token,
        transport=args.transport,
        team_id=args.team_id,
    )
    adapter = LocalConsoleAdapter(output_dir=out_dir)

    try:
        result = run_ppt_collab_workflow(
            client,
            args.topic,
            goal=args.goal,
            project_ids=args.project_ids,
            llm_client=llm_client,
            channel=adapter,
            output_dir=out_dir,
            brief_limit=args.limit,
        )
    except KnowledgerClientError as exc:
        sys.stderr.write(f"Knowledger {args.transport.upper()} error [{exc.code}]: {exc}\n")
        return 3

    if args.as_json:
        summary = {
            "ok": True,
            "topic": result.topic,
            "transport": result.transport,
            "slides": len(result.deck.get("slides") or []),
            "repair_rounds": result.repair_rounds,
            "verification": result.verification.to_dict(),
            "output_paths": result.output_paths,
        }
        sys.stdout.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
