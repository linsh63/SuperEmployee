"""Build a timeline from final answer parts and their cited records."""

import re
from datetime import date, datetime, timezone

from harness.backend.knowledge import iso_time


_CHINESE_DATE = re.compile(r"([0-9]{4})年([0-9]{1,2})月([0-9]{1,2})[日号]")
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_ISO_TIMESTAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}:[0-9]{2}"
                            r"(?:\.[0-9]{1,6})?(?:Z|[+-][0-9]{2}:[0-9]{2})")
_FULL_DATE = re.compile(
    rf"(?<![0-9])(?:{_ISO_TIMESTAMP.pattern}|{_CHINESE_DATE.pattern}|"
    rf"{_ISO_DATE.pattern}(?!T| [0-9]{{2}}:))(?![0-9])"
)


def _parse_time(quote):
    try:
        if chinese := _CHINESE_DATE.fullmatch(quote):
            return date(*map(int, chinese.groups())).isoformat()
        if _ISO_DATE.fullmatch(quote):
            return date.fromisoformat(quote).isoformat()
        if _ISO_TIMESTAMP.fullmatch(quote):
            return datetime.fromisoformat(quote).astimezone(timezone.utc).isoformat()
    except (ValueError, OverflowError):
        pass
    return None


def _quoted_time(quote, sources):
    return _parse_time(quote) if quote and any(quote in source["text"] for source in sources) else None


def _time_in_fact(fact, sources):
    dates = {match.group() for match in _FULL_DATE.finditer(fact)}
    normalized = {instant for date_text in dates if (instant := _parse_time(date_text))}
    if len(normalized) == 1:
        return next((instant for date_text in dates if (instant := _quoted_time(date_text, sources))), None)
    return None


def _timeline_item(fact, citation_ids, evidence, time_quote=None):
    ids = list(dict.fromkeys(citation_ids))
    sources = [evidence[chunk] for chunk in ids]
    instant = _quoted_time(time_quote, sources) or _time_in_fact(fact, sources)
    origin = "source_text" if instant else None
    if instant is None:
        timestamps = {source.get("source_recorded_at") for source in sources}
        if len(timestamps) == 1 and None not in timestamps:
            instant = iso_time(timestamps.pop())
            origin = "record_metadata"
    return {"time": instant, "time_source": origin, "fact": fact, "citation_ids": ids}


def build_timeline(draft, evidence):
    if not draft or draft.status == "clarify":
        return []
    items = [_timeline_item(part.text, part.citation_ids, evidence, part.time_quote)
             for part in draft.answer_parts if part.citation_ids]
    if not draft.answer_parts and draft.status == "answered" and draft.citation_ids:
        items.append(_timeline_item(draft.answer, draft.citation_ids, evidence))
    items.sort(key=lambda item: (item["time"] is None, item["time"] or ""))
    return items
