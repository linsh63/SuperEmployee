"""Run an answer or baseline for a designated local test account."""

import argparse
from datetime import datetime
import json
from pathlib import Path

from harness.backend.store import BackendStore, StoreError
from .providers import configured_embedder, configured_model
from .service import AnswerService


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(".local/harness"))
    parser.add_argument("--email", required=True, help="Existing test account in the local database")
    parser.add_argument("--mode", choices=("direct", "rag", "harness", "all"), default="harness")
    scope_group = parser.add_mutually_exclusive_group(required=True)
    scope_group.add_argument("--project", action="append")
    scope_group.add_argument("--team-shared", action="store_true")
    parser.add_argument("--question", required=True)
    parser.add_argument("--knowledge-at", type=datetime.fromisoformat, help="Rule effective time with UTC offset")
    args = parser.parse_args()
    if args.knowledge_at is not None and args.knowledge_at.utcoffset() is None:
        parser.error("--knowledge-at requires a UTC offset")

    store = BackendStore(args.data_dir)
    with store.database.connect() as connection:
        actor = connection.execute("SELECT id, email, is_admin FROM users WHERE email = ?",
                                   (args.email.strip().casefold(),)).fetchone()
    if actor is None:
        parser.error("Local account does not exist")

    scope = {"kind": "team_shared"} if args.team_shared else {"kind": "projects", "project_ids": args.project}
    service = AnswerService(store, configured_model(), configured_embedder(args.data_dir / "models"))
    modes = ("direct", "rag", "harness") if args.mode == "all" else (args.mode,)
    completed = {}
    for mode in modes:
        try:
            options = {"knowledge_at": args.knowledge_at} if args.knowledge_at is not None else {}
            completed[mode] = service.answer(dict(actor), args.question, scope, mode=mode, **options)
        except StoreError as error:
            if completed:
                print(json.dumps(completed, ensure_ascii=False, indent=2), flush=True)
            parser.exit(1, f"{parser.prog}: {mode}: {error}\n")
    result = completed if args.mode == "all" else completed[args.mode]
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
