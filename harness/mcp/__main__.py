"""CLI entrypoint to run SuperEmployee as a local stdio MCP Server (for Claude Code / Cursor / Codex).

Example Claude Code / Cursor MCP config:
{
  "mcpServers": {
    "super-employee": {
      "command": "/path/to/.venv/bin/python",
      "args": ["-m", "harness.mcp", "--data-dir", ".local/k3-experience", "--user", "k3-owner@example.com"]
    }
  }
}
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

from harness.backend.store import BackendStore
from harness.qa.providers import LocalBGE, configured_model
from harness.qa.service import AnswerService
from .server import SuperEmployeeMCPServer


def main(argv: list[str] | None = None) -> int:
    # Keep stdout strictly reserved for JSON-RPC 2.0 frames; route all logs to stderr.
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="Run SuperEmployee Enterprise Knowledge MCP Server over stdio.")
    parser.add_argument("--data-dir", required=True, help="Path to SuperEmployee backend data directory")
    parser.add_argument("--user", required=True, help="Email of the authenticated user whose ACL scope applies")
    parser.add_argument("--team-id", default=None, help="Optional team_id to restrict project scope")
    parser.add_argument("--allow-write", action="store_true", help="Enable Owner-gated staged write tools")
    args = parser.parse_args(argv)

    root = Path(args.data_dir)
    store = BackendStore(root)
    with store.database.connect() as conn:
        row = conn.execute("SELECT id, email, is_admin FROM users WHERE lower(email) = lower(?)", (args.user.strip(),)).fetchone()
    if row is None:
        print(f"User not found: {args.user}", file=sys.stderr)
        return 1
    actor = dict(row)

    embedder = LocalBGE(root / "models")
    qa = AnswerService(store, configured_model(), embedder)
    server = SuperEmployeeMCPServer(store, qa.retriever, qa=qa)
    server.serve_stdio(actor, team_id=args.team_id, allow_write_tools=args.allow_write)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
