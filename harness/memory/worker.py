"""Dedicated project-memory worker so LLM retention never blocks the ordinary import queue."""

import argparse
import logging
from pathlib import Path
import sqlite3
from time import sleep

from harness.backend.store import BackendStore
from .config import configured_memory


class MemoryWorker:
    def __init__(self,memory):
        self.memory=memory

    def process_next(self):
        reconciled=self.memory.reconcile_next()
        discovered=self.memory.discover_next()
        remembered=self.memory.process_next()
        return reconciled or discovered or remembered


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path('.local/harness'))
    parser.add_argument('--once',action='store_true')
    args=parser.parse_args(argv)
    memory=configured_memory(BackendStore(args.data_dir))
    if memory is None:
        parser.error('Explicitly enable HARNESS_PROJECT_MEMORY_ENABLED=1 for this worker')
    worker=MemoryWorker(memory)
    try:
        while True:
            try:
                work=worker.process_next()
            except sqlite3.OperationalError as error:
                if getattr(error,'sqlite_errorcode',0)&0xFF not in (sqlite3.SQLITE_BUSY,sqlite3.SQLITE_LOCKED):
                    raise
                logging.warning('Project-memory database busy; retrying without exposing credentials or content')
                if args.once:
                    return 1
                work=False
            if args.once:
                return 0
            if not work:
                sleep(1)
    finally:
        memory.close()


if __name__=='__main__':
    raise SystemExit(main())
