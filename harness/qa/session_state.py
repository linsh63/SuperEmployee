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
_NON_SELECTION_QUERY = re.compile(
    r"[？?]|(?:什么|多少|怎么|怎样|为何|为什么|是否|能否|能不能|有没有|何时|几点|什么时候|哪[个里些天次])|(?:吗|呢)$"
)
_META_NON_PROJECT_TOKENS = frozenset({
    "项目", "这个", "那个", "这些", "那些", "全部", "所有", "其他", "其它", "通用", "默认",
    "是的", "不是", "好的", "谢谢", "收到", "算了", "不用", "可以", "不行", "知道", "明白", "确认",
})
_ORDINAL_TOKEN = re.compile(r"^(?:第)?([1-9]|10|[一二两三四五六七八九十])(?:个|项|号)?$")
_CN_ORDINALS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
_ANCHOR_CODE_TOKEN = re.compile(r"(?:双\d{1,2}|[a-z0-9]*\d[a-z0-9_-]*)", re.IGNORECASE)
_ANCHOR_UNIT_SUFFIX = re.compile(r"^(?:年|月|日|号|点|时|分|秒|天|周|元|块|万|亿|千|百|人|个|次|条|篇|项|%|％)")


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


def _unique_substring_match(segment, pool):
    """Match a short project name/keyword only when strictly unique in pool."""
    if not segment or _NON_SELECTION_QUERY.search(segment):
        return None
    key = normalize_project_key(segment)
    if len(key) < 2 or len(key) > 28 or key in _META_NON_PROJECT_TOKENS:
        return None
    matches = [
        item for item in pool
        if any(
            key in normalize_project_key(name)
            for name in [item["name"], *item.get("aliases", ())]
            if name
        )
    ]
    return matches[0] if len(matches) == 1 else None


def _ordinal_selection(cleaned, catalog, candidate_project_ids):
    """Resolve pure ordinal selection replies ('1', '第一个', '1和2') against ordered candidate_project_ids."""
    if not cleaned or not candidate_project_ids or _NON_SELECTION_QUERY.search(cleaned):
        return []
    by_id = {item["id"]: item for item in catalog}
    ordered = [by_id[pid] for pid in candidate_project_ids if pid in by_id]
    if not ordered:
        return []
    raw_segments = [seg for seg in _SEPARATORS.split(cleaned) if seg.strip()]
    if not raw_segments or len(raw_segments) > len(ordered):
        return []
    matched = []
    seen = set()
    for seg in raw_segments:
        token = _strip_selection_wrappers(seg)
        m = _ORDINAL_TOKEN.match(token)
        if not m:
            return []
        raw_num = m.group(1)
        idx = _CN_ORDINALS[raw_num] if raw_num in _CN_ORDINALS else int(raw_num)
        if not (1 <= idx <= len(ordered)):
            return []
        item = ordered[idx - 1]
        if item["id"] not in seen:
            seen.add(item["id"])
            matched.append(item)
    return matched


def _match_multi_short_selection(cleaned, pool):
    """Resolve 2+ short project names separated by connectors ('618和直通车') only when every segment is unique."""
    if not cleaned or _NON_SELECTION_QUERY.search(cleaned) or not _SEPARATORS.search(cleaned):
        return []
    raw_segments = [seg.strip() for seg in _SEPARATORS.split(cleaned) if seg.strip()]
    if len(raw_segments) < 2 or len(raw_segments) > 6:
        return []
    matched = []
    seen = set()
    for seg in raw_segments:
        part = _strip_selection_wrappers(seg)
        if not part:
            return []
        item = _exact_match(part, pool) or _unique_substring_match(part, pool)
        if item is None:
            return []
        if item["id"] not in seen:
            seen.add(item["id"])
            matched.append(item)
    return matched if len(matched) >= 2 else []


def extract_named_projects(question, catalog):
    """Extract explicitly named projects from a full question (exact names/aliases + unique numeric/code anchors)."""
    if not question or not catalog:
        return set()
    project_names = {}
    for project in catalog:
        for name in [project["name"], *project.get("aliases", ())]:
            name = name.strip().casefold()
            if len(name) >= 2:
                project_names.setdefault(name, set()).add(project["id"])
    # Also register unique distinctive numeric/code anchors from canonical project names
    # (e.g. '618' in '618大促上线', 'Q2' in 'Q2预算评审'), excluding calendar years 1900..2099.
    anchor_owners = {}
    for project in catalog:
        raw_name = (project.get("name") or "").strip().casefold()
        for match in _ANCHOR_CODE_TOKEN.finditer(raw_name):
            tok = match.group(0).strip("-_")
            if len(tok) < 2:
                continue
            if tok.isdigit() and len(tok) == 4 and 1900 <= int(tok) <= 2099:
                continue
            anchor_owners.setdefault(tok, set()).add(project["id"])

    q_lower = question.casefold()
    matches = []
    for name, owners in project_names.items():
        if len(owners) != 1:
            continue
        prefix = r"(?<![a-z0-9])" if name[0].isascii() and name[0].isalnum() else ""
        suffix = r"(?![a-z0-9])" if name[-1].isascii() and name[-1].isalnum() else ""
        matches.extend(
            (m.start(), m.end(), next(iter(owners)))
            for m in re.finditer(prefix + re.escape(name) + suffix, q_lower)
        )
    for tok, owners in anchor_owners.items():
        if len(owners) != 1 or tok in project_names:
            continue
        prefix = r"(?<![a-z0-9])" if tok[0].isascii() and tok[0].isalnum() else ""
        suffix = r"(?![a-z0-9])" if tok[-1].isascii() and tok[-1].isalnum() else ""
        for m in re.finditer(prefix + re.escape(tok) + suffix, q_lower):
            # Ignore numeric anchors immediately followed by date/currency/count units (e.g. '10月', '100元').
            tail = q_lower[m.end():]
            if tok.isdigit() and _ANCHOR_UNIT_SUFFIX.match(tail):
                continue
            matches.append((m.start(), m.end(), next(iter(owners))))
    return {
        project
        for start, end, project in matches
        if not any(
            other_start <= start and end <= other_end and (other_end - other_start) > (end - start)
            for other_start, other_end, _ in matches
        )
    }


def match_project_selection(question, catalog, *, candidate_project_ids=None):
    """Deterministically match a pure single- or multi-project selection reply.

    3-tier unambiguous resolution (strictly respects candidate_project_ids when supplied):
    1. Exact full name / alias match (single or multi-project sequence);
    2. Pure ordinal selection ('1', '第一个', '1和2') against ordered candidate_project_ids;
    3. Unique short-name / substring match ('618' -> '618大促上线', '618和旗舰店'), strictly requiring
       a single unambiguous match per segment.
    """
    if not question or not catalog:
        return []
    allowed = set(candidate_project_ids) if candidate_project_ids else None
    pool = [item for item in catalog if allowed is None or item["id"] in allowed]
    if not pool:
        return []

    exact = _exact_match(question, catalog)
    if exact is not None:
        return [exact] if allowed is None or exact["id"] in allowed else []

    cleaned = _strip_selection_wrappers(question)
    if not cleaned:
        return []
    single = _exact_match(cleaned, catalog)
    if single is not None:
        return [single] if allowed is None or single["id"] in allowed else []

    multi_exact = _match_multi_project_sequence(cleaned, catalog, allowed)
    if multi_exact:
        return multi_exact

    if candidate_project_ids:
        ordinal = _ordinal_selection(cleaned, catalog, candidate_project_ids)
        if ordinal:
            return ordinal

    unique_sub = _unique_substring_match(cleaned, pool)
    if unique_sub is not None:
        return [unique_sub]

    return _match_multi_short_selection(cleaned, pool)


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
        raw_turns = cleaned["pending"].get("clarify_turns")
        if isinstance(raw_turns, list):
            cleaned["pending"]["clarify_turns"] = [
                {
                    "user": str(turn.get("user") or ""),
                    "assistant": str(turn.get("assistant") or ""),
                    "candidate_project_ids": [
                        pid for pid in (turn.get("candidate_project_ids") or []) if pid in visible
                    ],
                }
                for turn in raw_turns[-3:]
                if isinstance(turn, dict)
            ]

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
    clarify_message=None,
    user_message=None,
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
        prev_pending = base.get("pending") if (base and base.get("phase") == "awaiting_clarification") else None
        prior_turns = list(prev_pending.get("clarify_turns") or []) if isinstance(prev_pending, dict) else []
        new_candidates = list(scope_issue.get("candidate_project_ids") or [])
        if user_message or clarify_message:
            prior_turns.append({
                "user": compact_text(user_message or "", 200),
                "assistant": compact_text(clarify_message or "", 320),
                "candidate_project_ids": new_candidates,
            })
        pending_payload = {
            "kind": kind,
            "reason": reason or "scope_unresolved",
            "run_id": run_id,
            "original_question": pending_question,
            "candidate_project_ids": new_candidates,
            "knowledge_at": knowledge_at,
        }
        if clarify_message:
            pending_payload["last_prompt"] = compact_text(clarify_message, 320)
        if prior_turns:
            pending_payload["clarify_turns"] = prior_turns[-3:]
        return {
            "version": SESSION_STATE_VERSION,
            "phase": "awaiting_clarification",
            "active_scope": base.get("active_scope") if base else None,
            "pending": pending_payload,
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
