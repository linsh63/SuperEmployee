"""Backwards-compatible entry exports pointing to the v2 curated corpus loader."""

from .corpus import SCHEMA_DIR, WORKSPACE_IDS, WorkspaceCorpus, load_workspace_corpus, read_json

SEED_IDS = WORKSPACE_IDS
load_seed = load_workspace_corpus

__all__ = [
    "SCHEMA_DIR",
    "SEED_IDS",
    "WORKSPACE_IDS",
    "WorkspaceCorpus",
    "load_seed",
    "load_workspace_corpus",
    "read_json",
]
