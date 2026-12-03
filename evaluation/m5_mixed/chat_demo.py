"""Serve one isolated Dev scenario for the local Chat demo."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path

import uvicorn

from harness.backend import create_app
from harness.qa.providers import LocalBGE, configured_model

from .current import ChainReplay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True, help="new directory for the demo workspace")
    parser.add_argument("--port", type=int, default=8019)
    args = parser.parse_args()
    runtime = json.loads((args.dev_dir / "runtime.json").read_text())
    if runtime["split"] != "dev":
        parser.error("the demo requires a Dev fixture")
    frozen_dir = args.dev_dir.resolve().parent
    if args.data_dir.resolve().is_relative_to(frozen_dir):
        parser.error("demo output must be outside the fixture")
    model = configured_model()
    if model is None:
        parser.error("configure DeepSeek before starting the demo")
    args.data_dir.mkdir(mode=0o700)
    chain_id = "mixed-01"
    containers = [row for row in runtime["containers"] if row["chain_id"] == chain_id]
    projects = {"shared", *(project for row in containers for project in row["project_ids"])}
    readers = {reader for container in containers for reader in container["reader_ids"]}
    runtime["projects"] = [row for row in runtime["projects"] if row["id"] in projects]
    runtime["actors"] = [
        {**row, "memberships": {key: value for key, value in row["memberships"].items() if key in projects}}
        for row in runtime["actors"]
        if row["id"] in readers
    ]
    latest = max(record["at"] for row in containers for record in row["records"])
    with ExitStack() as lifetime:
        lifetime.callback(model.close)
        embedder = LocalBGE(args.data_dir / "models")
        with ExitStack() as seed:
            demo = ChainReplay(seed, args.data_dir, runtime, chain_id, args.dev_dir, model, embedder, {}, "records")
            demo._advance({"at": latest})
            account = demo.actors["cross-ops"]
            token = demo.store.login(account["email"], demo.password)
            snapshot_time = demo.now
        lifetime.callback(demo.store.logout, token)
        print(f"Seeded through {snapshot_time.isoformat()}", flush=True)
        app = create_app(args.data_dir, qa_model=model, embedder=embedder, knowledge_clock=lambda: snapshot_time)
        token_path = args.data_dir / "chat.token"
        fd = os.open(token_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        lifetime.callback(token_path.unlink, missing_ok=True)
        with os.fdopen(fd, "w") as stream:
            stream.write(token + "\n")
        print(f"Chat demo ready on 127.0.0.1:{args.port}", flush=True)
        uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
