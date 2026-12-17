"""Read-only long-term memory slot contract for Chat QA (M1/M2 ready, default off)."""

from __future__ import annotations

import os
from datetime import datetime
import math
from typing import Literal, Protocol

from pydantic import BaseModel, Field


MAX_MEMORY_ITEMS = 4
MAX_MEMORY_TOTAL_CHARS = 600


def memory_context_enabled() -> bool:
    return os.environ.get("HARNESS_CHAT_MEMORY_CONTEXT", "").strip().lower() in {"1", "true", "yes", "on"}


class MemoryItem(BaseModel):
    """Scoped, source-backed memory record injected read-only after project routing."""

    id: str = Field(min_length=1, max_length=128)
    scope_kind: Literal["team_shared", "project"]
    project_id: str = Field(min_length=1, max_length=128)
    category: Literal["state", "conflict", "playbook", "preference"]
    summary: str = Field(min_length=1, max_length=240)
    source_ids: list[str] = Field(default_factory=list)
    valid_from: str | None = None
    valid_to: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class MemoryContextProvider(Protocol):
    def fetch_context(
        self,
        actor: dict,
        project_ids: list[str],
        query: str,
        *,
        snapshot: tuple[int, float],
        role_ceiling: dict[str, str] | None = None,
    ) -> list[dict | MemoryItem]:
        ...


def filter_memory_items(
    raw_items: list[dict | MemoryItem],
    *,
    locked_project_ids: list[str],
    check_sources_visible,
    snapshot_at: float | None = None,
) -> list[dict]:
    """Enforce strict scope, source-ACL, and character-budget boundaries on memory items."""
    allowed = set(locked_project_ids)
    if not allowed or not raw_items:
        return []
    accepted: list[dict] = []
    seen_ids: set[str] = set()
    used_chars = 0
    for raw in raw_items:
        if len(accepted) >= MAX_MEMORY_ITEMS:
            break
        item = raw if isinstance(raw, MemoryItem) else MemoryItem.model_validate(raw)
        if item.id in seen_ids or item.project_id not in allowed:
            continue
        source_ids = [sid for sid in dict.fromkeys(item.source_ids) if isinstance(sid, str) and sid]
        if not source_ids and item.category != 'preference':
            continue
        try:
            bounds=[]
            for value in (item.valid_from,item.valid_to):
                if value is None:
                    bounds.append(None)
                    continue
                parsed=datetime.fromisoformat(value.replace('Z','+00:00'))
                if parsed.utcoffset() is None:
                    raise ValueError('timezone_required')
                bounds.append(parsed.timestamp())
            start,end=bounds
            if start is not None or end is not None:
                if snapshot_at is None or not math.isfinite(snapshot_at):
                    continue
                if (start is not None and snapshot_at<start) or (end is not None and snapshot_at>=end):
                    continue
        except (ValueError,TypeError,OverflowError,OSError):
            continue
        if source_ids and not check_sources_visible(item.project_id, source_ids):
            continue
        summary = " ".join(item.summary.split())
        if not summary:
            continue
        if used_chars + len(summary) > MAX_MEMORY_TOTAL_CHARS:
            continue
        seen_ids.add(item.id)
        used_chars += len(summary)
        entry = {
            "id": item.id,
            "scope_kind": item.scope_kind,
            "project_id": item.project_id,
            "category": item.category,
            "summary": summary,
            "source_ids": source_ids,
        }
        if item.valid_from:
            entry["valid_from"] = item.valid_from
        if item.valid_to:
            entry["valid_to"] = item.valid_to
        accepted.append(entry)
    return accepted
