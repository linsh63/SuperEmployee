"""Run the single-node API, initialize its administrator, or process imports."""

import argparse
from getpass import getpass
import logging
import os
from pathlib import Path
import sqlite3
from time import sleep

from pydantic import ValidationError
import uvicorn

from harness.ingestion.service import MixedIngestion
from harness.qa.providers import EmbeddingUnavailable, LocalBGE, LocalReranker, RerankingUnavailable, configured_model, configured_embedder
from harness.qa.service import AnswerService
from .api import Credentials, create_app
from .inbox import InboxService
from .knowledge import ChangeService
from .matters import MatterService
from .regression import RegressionService
from .store import BackendStore, StoreError
from .tasks import TaskService


class BackgroundWorker:
    def __init__(self, store, qa):
        self.store, self.qa = store, qa
        changes = ChangeService(store, qa)
        self.tasks = TaskService(changes)
        self.inbox = InboxService(changes)
        from harness.schedule.personal import PersonalSchedules
        self.personal_schedules = PersonalSchedules(store,qa)
        if qa is not None:
            self.regressions = RegressionService(changes)
            self.mixed = MixedIngestion(store, qa.model)
            self.matters = MatterService(store, qa.model, inbox=self.inbox)
            from harness.schedule.writing import WritingService
            from harness.operating_memory.extractor import OperatingMemoryExtractor
            self.writing = WritingService(store,qa.model)
            self.operating_memory = OperatingMemoryExtractor(
                store, qa.model, embedder=qa.retriever.embedder
            )
            from harness.autonomy.gate import gate_for
            self.autonomy_gate = gate_for(store, self.writing.reviews)
            from harness.governance.live_docs import SpaceLiveDocService
            self.live_docs = SpaceLiveDocService(store,qa)

    def process_next(self):
        imported = self.store.process_next()
        dispatched = self.tasks.process_next()
        delivered = self.inbox.process_next()
        work = imported or dispatched or delivered
        scheduled = self.personal_schedules.process_next()
        work = work or scheduled
        if self.qa is not None:
            indexed = self.qa.retriever.index_next()
            auto_approved = self.autonomy_gate.execute_auto_approvals_next()
            attributed = self.mixed.process_next()
            linked = self.matters.process_next() if self.qa.model is not None else False
            written = self.writing.process_next()
            extracted = self.operating_memory.process_next() if self.qa.model is not None else False
            work = work or indexed or auto_approved or attributed or linked or written or extracted
            if not work:
                work = self.autonomy_gate.policies.replay_idle_next()
            if not work:
                work = self.live_docs.process_idle_next()
            if not work and self.qa.model is not None:
                work = self.regressions.process_next(self.qa)
        return work


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(".local/harness"))
    commands = parser.add_subparsers(dest="command", required=True)
    admin = commands.add_parser("bootstrap-admin")
    admin.add_argument("email")
    serve = commands.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", default=8000, type=int)
    worker = commands.add_parser("worker")
    worker.add_argument("--once", action="store_true")
    worker.add_argument("--qa-index", action="store_true")
    worker.add_argument("--retry-embeddings", action="store_true")
    prepare = commands.add_parser("prepare-embeddings")
    prepare.add_argument("--with-reranker", action="store_true")
    options = parser.parse_args()

    if options.command == "serve":
        logging.basicConfig(level=logging.INFO)
        uvicorn.run(create_app(options.data_dir), host=options.host, port=options.port, access_log=False)
        return

    if options.command == "prepare-embeddings":
        if options.with_reranker:
            os.environ["HF_HUB_DISABLE_XET"] = "1"
        try:
            model = LocalBGE(options.data_dir / "models", download=True)
            vector = model.embed(["中文证据检索"])[0]
        except EmbeddingUnavailable as error:
            parser.error(f"Could not load the local embedding model: {error}")
        print(f"{model.name} ready ({len(vector)} dimensions)")
        if options.with_reranker:
            try:
                reranker = LocalReranker(model.cache_dir, download=True)
                reranker.rerank("中文证据检索", ["按规则查找资料。"])
            except RerankingUnavailable as error:
                parser.error(f"Could not load the local reranker: {error}")
            print(f"{reranker.name} ready")
        return

    store = BackendStore(options.data_dir)
    if options.command == "bootstrap-admin":
        try:
            credentials = Credentials(email=options.email, password=getpass("Admin password: "))
            actor = store.bootstrap_admin(credentials.email, credentials.password.get_secret_value())
        except ValidationError:
            parser.error("Supply a valid email and a password of 8–128 characters.")
        except StoreError as error:
            parser.error(error.code)
        print(f'Administrator initialized: {actor["id"]}')
        return

    qa = AnswerService(store, configured_model(), configured_embedder(options.data_dir / "models")) if options.qa_index else None
    worker = BackgroundWorker(store, qa)
    if options.retry_embeddings:
        if qa is None:
            parser.error("--retry-embeddings requires --qa-index")
        qa.retriever.retry_incomplete()

    while True:
        try:
            work = worker.process_next()
        except sqlite3.OperationalError as error:
            code = getattr(error, "sqlite_errorcode", 0) & 0xFF
            if code not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise
            logging.warning("SQLite is busy; will retry after the current job lease expires")
            if options.once:
                return 1
            work = False
        if options.once:
            return
        if not work:
            sleep(1)


if __name__ == "__main__":
    raise SystemExit(main())
