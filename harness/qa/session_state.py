"""Cross-turn chat session state helpers with strict real-time scope validation."""

import json
import re
from unicodedata import category, normalize

from harness.backend.store import SHARED_PROJECT


SESSION_STATE_VERSION = 1
MAX_ROLLING_SUMMARY_CHARS = 400
RECENT_VERBATIM_TURNS = 3
MAX_HISTORY_ANSWER_CHARS = 360
_SEPARATORS = re.compile(r"\s*(?:、|，|,|/|&|\+|以及|还有|加上|和|与|跟|\band\b|\bvs\.?\b)\s*", re.IGNORECASE)
_LEADING_FILLERS = re.compile(
    r"^(?:请(?:帮我)?|帮我|我想|我要|麻烦|查一下|看一下|查询|查看|对比一下|比较一下|对比|比较|分别|选择|选|看|查|就是|是)\s*",
    re.IGNORECASE,
)
_TRAILING_FILLERS = re.compile(
    r"\s*(?:这两个(?:项目)?|这几个(?:项目)?|两个(?:项目)?|几个(?:项目)?|的项目|项目|吧|呢|啊|呀)$",
    re.IGNORECASE,
)


def _strip_edge_punctuation(text):
    text = text.strip()
    end = len(text)
    while end and (text[end - 1].isspace() or category(text[end - 1]).startswith("P")):
        end -= 1
    start = 0
    while start < end and (text[start].isspace() or category(text[start]).startswith("P")):
        start += 1
    return text[start:end]


def normalize_project_key(text):
    key = _strip_edge_punctuation(" ".join(normalize("NFKC", text).casefold().split()))
    return re.sub(r"(?<=[\u3400-\u9fff]) (?=\w)|(?<=\w) (?=[\u3400-\u9fff])", "", key)


def _exact_match(segment, catalog):
    key = normalize_project_key(segment)
    if not key:
        return None
    matches = [item for item in catalog if any(
        normalize_project_key(name) == key for name in [item["name"], *item.get("aliases", ())]
    )]
    return matches[0] if len(matches) == 1 else None


def _strip_selection_wrappers(text):
    cleaned = _strip_edge_punctuation(text)
    while True:
        updated = _LEADING_FILLERS.sub("", cleaned).strip()
        updated = _TRAILING_FILLERS.sub("", updated).strip()
        updated = _strip_edge_punctuation(updated)
        if updated == cleaned:
            return cleaned
        cleaned = updated


def _match_multi_project_sequence(text, catalog, allowed):
    """Match 2+ catalog project names separated only by connectors/punctuation.

    Matches longest catalog names first so punctuation or conjunctions inside
    real project names (e.g. '行政固资、物资采购与库存盘点专项') are never split.
    """
    norm_text = normalize_project_key(text)
    if not norm_text:
        return []
    key_to_items = {}
    for item in catalog:
        for raw_name in (item["name"], *item.get("aliases", ())):
            key = normalize_project_key(raw_name)
            if key:
                key_to_items.setdefault(key, []).append(item)
    unique_keys = sorted(key_to_items.keys(), key=len, reverse=True)

    matched = []
    seen = set()
    pos = 0
    length = len(norm_text)
    while pos < length:
        if matched:
            sep = _SEPARATORS.match(norm_text, pos)
            if not sep or sep.end() == pos:
                return []
            pos = sep.end()
            lead = _LEADING_FILLERS.match(norm_text, pos)
            if lead:
                pos = lead.end()
        found_key = None
        for key in unique_keys:
            if norm_text.startswith(key, pos):
                found_key = key
                break
        if found_key is None:
            return []
        candidates = key_to_items[found_key]
        if len(candidates) != 1:
            return []
        item = candidates[0]
        if allowed is not None and item["id"] not in allowed:
            return []
        pos += len(found_key)
        if item["id"] not in seen:
            seen.add(item["id"])
            matched.append(item)
        # Allow optional trailing punctuation/filler at the very end of the string.
        tail = norm_text[pos:]
        if tail and not _strip_selection_wrappers(tail):
            pos = length
    return matched if len(matched) >= 2 else []


def match_project_selection(question, catalog, *, candidate_project_ids=None):
    """Deterministically match a pure single- or multi-project selection reply."""
    if not question or not catalog:
        return []
    allowed = set(candidate_project_ids) if candidate_project_ids else None
    exact = _exact_match(question, catalog)
    if exact is not None:
        return [exact] if allowed is None or exact["id"] in allowed else []

    cleaned = _strip_selection_wrappers(question)
    if not cleaned:
        return []
    single = _exact_match(cleaned, catalog)
    if single is not None:
        return [single] if allowed is None or single["id"] in allowed else []

    return _match_multi_project_sequence(cleaned, catalog, allowed)


def format_resumed_question(projects, original_question, *, compare=False):
    if len(projects) == 1:
        return f"关于{projects[0]['name']}，{original_question}"
    names = "、".join(item["name"] for item in projects)
    prefix = "对比" if compare else "关于"
    return f"{prefix}{names}，{original_question}"


def derive_active_scope(projects, selected=()):
    unique = list(dict.fromkeys(projects))
    if not unique:
        return None
    if unique == [SHARED_PROJECT]:
        return {"kind": "team_shared", "project_ids": [SHARED_PROJECT]}
    if len(unique) == 1:
        return {"kind": "single", "project_ids": unique}
    non_shared_selected = [item for item in dict.fromkeys(selected) if item != SHARED_PROJECT]
    if non_shared_selected and set(unique) == set(non_shared_selected):
        return {"kind": "all_authorized", "project_ids": unique}
    return {"kind": "multi", "project_ids": unique}


def parse_session_state(raw):
    if not raw or not isinstance(raw, str):
        return None
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def serialize_session_state(state):
    if state is None:
        return None
    return json.dumps(state, ensure_ascii=False)


def compact_text(text, max_chars):
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max(1, max_chars - 1)].rstrip() + "…"


def build_rolling_summary(overflow_turns, *, revision):
    """Build a bounded, permission-tagged summary from turns older than the recent window."""
    if not overflow_turns:
        return None
    entries = []
    project_ids = []
    source_ids = []
    seen_projects = set()
    seen_sources = set()
    for turn in overflow_turns[-6:]:
        question = compact_text(turn.get("question") or "", 48)
        if not question:
            continue
        brief = compact_text(turn.get("summary") or turn.get("answer") or "", 56)
        status = turn.get("status")
        if brief:
            line = f"问：{question} → {brief}"
        elif status and status != "answered":
            line = f"问：{question}（{status}）"
        else:
            line = f"问：{question}"
        entries.append((line, turn))
    if not entries:
        return None
    # Keep the newest overflow entries that fit inside MAX_ROLLING_SUMMARY_CHARS.
    selected = []
    total = 0
    for line, turn in reversed(entries):
        extra = len(line) + (1 if selected else 0)
        if selected and total + extra > MAX_ROLLING_SUMMARY_CHARS:
            break
        if not selected and len(line) > MAX_ROLLING_SUMMARY_CHARS:
            line = compact_text(line, MAX_ROLLING_SUMMARY_CHARS)
            extra = len(line)
        selected.append((line, turn))
        total += extra
    selected.reverse()
    for _line, turn in selected:
        for pid in turn.get("projects") or turn.get("project_ids") or ():
            if isinstance(pid, str) and pid and pid not in seen_projects:
                seen_projects.add(pid)
                project_ids.append(pid)
        for ref in turn.get("context_refs") or ():
            sid = ref.get("source_id") if isinstance(ref, dict) else None
            if isinstance(sid, str) and sid and sid not in seen_sources:
                seen_sources.add(sid)
                source_ids.append(sid)
    return {
        "text": "\n".join(line for line, _ in selected),
        "project_ids": project_ids,
        "source_ids": source_ids,
        "turn_count": len(selected),
        "knowledge_revision": revision,
    }


def validate_session_state(state, visible_project_ids, *, current_revision=None):
    """Validate persisted session state against live membership and revision."""
    if not isinstance(state, dict):
        return None, None
    visible = set(visible_project_ids)
    cleaned = {
        "version": SESSION_STATE_VERSION,
        "phase": state.get("phase") or "idle",
        "active_scope": dict(state["active_scope"]) if isinstance(state.get("active_scope"), dict) else None,
        "pending": dict(state["pending"]) if isinstance(state.get("pending"), dict) else None,
        "working_refs": dict(state["working_refs"]) if isinstance(state.get("working_refs"), dict) else None,
        "rolling_summary": (
            dict(state["rolling_summary"]) if isinstance(state.get("rolling_summary"), dict) else None
        ),
    }
    reset_reason = None

    if cleaned["pending"] is not None:
        candidates = cleaned["pending"].get("candidate_project_ids") or []
        cleaned["pending"]["candidate_project_ids"] = [pid for pid in candidates if pid in visible]

    scope = cleaned["active_scope"]
    if scope is not None:
        scope_projects = scope.get("project_ids") or []
        if not scope_projects or any(pid not in visible for pid in scope_projects):
            cleaned["active_scope"] = None
            cleaned["working_refs"] = None
            cleaned["phase"] = "idle"
            reset_reason = "access_revoked"

    refs = cleaned["working_refs"]
    if refs is not None:
        ref_projects = refs.get("project_ids") or []
        stale_revision = current_revision is not None and refs.get("knowledge_revision") != current_revision
        if stale_revision or any(pid not in visible for pid in ref_projects):
            cleaned["working_refs"] = None

    summary = cleaned["rolling_summary"]
    if summary is not None:
        summary_projects = summary.get("project_ids") or []
        stale_summary = (
            current_revision is not None and summary.get("knowledge_revision") != current_revision
        )
        if (
            not summary.get("text")
            or stale_summary
            or any(pid not in visible for pid in summary_projects)
        ):
            cleaned["rolling_summary"] = None

    return cleaned, reset_reason


def next_session_state(
    previous,
    *,
    status,
    request_type,
    scope_issue,
    projects,
    selected,
    pending_question,
    run_id,
    knowledge_at,
    citations,
    revision,
    rolling_summary=None,
):
    if status == "failed":
        return previous
    base = previous if isinstance(previous, dict) else None
    summary = rolling_summary if rolling_summary is not None else (base.get("rolling_summary") if base else None)

    if request_type == "reply":
        if base is None:
            return None
        if base.get("pending") is not None or base.get("phase") == "awaiting_clarification":
            return {
                "version": SESSION_STATE_VERSION,
                "phase": "grounded" if base.get("active_scope") else "idle",
                "active_scope": base.get("active_scope"),
                "pending": None,
                "working_refs": base.get("working_refs"),
                "rolling_summary": summary,
            }
        return base

    if status == "clarify" and isinstance(scope_issue, dict):
        reason = scope_issue.get("reason")
        if reason == "work_scope_unresolved":
            kind = "work_scope"
        elif reason == "time_unresolved":
            kind = "time_anchor"
        else:
            kind = "project_scope"
        return {
            "version": SESSION_STATE_VERSION,
            "phase": "awaiting_clarification",
            "active_scope": base.get("active_scope") if base else None,
            "pending": {
                "kind": kind,
                "run_id": run_id,
                "original_question": pending_question,
                "candidate_project_ids": list(scope_issue.get("candidate_project_ids") or []),
                "knowledge_at": knowledge_at,
            },
            "working_refs": None,
            "rolling_summary": summary,
        }

    if status in {"answered", "insufficient_evidence", "pending_confirmation"} and projects:
        active_scope = derive_active_scope(projects, selected)
        working_refs = {
            "knowledge_revision": revision,
            "project_ids": list(dict.fromkeys(projects)),
            "chunk_ids": [item["id"] for item in citations],
            "source_ids": list(dict.fromkeys(item["source_id"] for item in citations)),
        }
        return {
            "version": SESSION_STATE_VERSION,
            "phase": "grounded",
            "active_scope": active_scope,
            "pending": None,
            "working_refs": working_refs,
            "rolling_summary": summary,
        }

    return base
