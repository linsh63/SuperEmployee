"""Split indexed documents while retaining half-open offsets into the stored source."""

from dataclasses import dataclass
import json
from pathlib import PurePosixPath
import re


@dataclass(frozen=True)
class ChunkSpec:
    body: str
    search_text: str
    char_start: int
    char_end: int


_PROSE_TARGET = 500
_PROSE_LIMIT = 650
_OVERLAP = 100
_TABLE_TARGET = 600
_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})([^\r\n]*)")
_FENCE_LINE = re.compile(_FENCE.pattern + r"\r?$", re.MULTILINE)
_RECORD_TOKEN = re.compile(_FENCE_LINE.pattern + r"|<!--.*?-->", re.MULTILINE | re.DOTALL)
_SENTENCE = re.compile(r'(?:[。！？；!?;]+|\.(?=\s|$))[”’」』）》)\]]*|\n+')
_SOFT_BREAK = re.compile(r"[，、,：:]|[ \t]+")
_CELL_SEPARATOR = re.compile(r"(?<!\\)\|")
_ALIGNMENT = re.compile(r":?-{3,}:?")
_JSON_LABELS = {
    "speaker": "发言人", "at": "时间", "agenda": "议题", "actor_id": "发布人",
    "action": "操作", "version": "版本", "effective_from": "生效时间", "reply_to": "回复",
}


def _trim(text, start, end):
    part = text[start:end]
    return start + len(part) - len(part.lstrip()), start + len(part.rstrip())


def _sentence_ranges(text, start, end):
    boundaries = [match.end() for match in _SENTENCE.finditer(text, start, end)]
    for boundary in (*boundaries, end):
        lo, hi = _trim(text, start, boundary)
        start = boundary
        while hi - lo > _PROSE_LIMIT:
            # A single unusually long sentence can still break on whitespace or a clause.
            cutoff = lo + _PROSE_LIMIT
            cut = max((m.end() for m in _SOFT_BREAK.finditer(text, lo + _PROSE_TARGET // 2, cutoff)),
                      default=cutoff)
            yield _trim(text, lo, cut)
            lo, hi = _trim(text, cut, hi)
        if lo < hi:
            yield lo, hi


def _prose_ranges(text, start, end):
    sentences = list(_sentence_ranges(text, start, end))
    first = 0
    while first < len(sentences):
        stop = first + 1
        lo = sentences[first][0]
        while stop < len(sentences):
            size = sentences[stop - 1][1] - lo
            proposed = sentences[stop][1] - lo
            if proposed > _PROSE_LIMIT or (proposed > _PROSE_TARGET and size >= _PROSE_TARGET - _OVERLAP):
                break
            stop += 1
        hi = sentences[stop - 1][1]
        yield lo, hi
        if stop == len(sentences):
            break
        next_start = stop
        while next_start > first + 1:
            candidate = sentences[next_start - 1][0]
            if hi - candidate > _OVERLAP or sentences[stop][1] - candidate > _PROSE_LIMIT:
                break
            next_start -= 1
        first = next_start


def _context(filename, headings=()):
    parts = [f"文档：{filename}"] if filename else []
    if headings:
        parts.append("章节：" + " > ".join(headings))
    return f"[{' | '.join(parts)}]\n" if parts else ""


def _spec(prefix, content, start, end):
    body = prefix + content
    return ChunkSpec(body, body, start, end)


def _prose(text, start, end, prefix):
    return [_spec(prefix, text[lo:hi], lo, hi) for lo, hi in _prose_ranges(text, start, end)]


def _closes_fence(opening, token, suffix):
    return token[0] == opening[0] and len(token) >= len(opening) and not suffix.strip()


def _records(text):
    start = cursor = 0
    fence = None
    while match := (_RECORD_TOKEN if fence is None else _FENCE_LINE).search(text, cursor):
        cursor = match.end()
        token, suffix = match.groups()
        if token is None:
            yield start, match.start()
            start = cursor
        elif fence is None:
            fence = token
        elif _closes_fence(fence, token, suffix):
            fence = None
    yield start, len(text)


def _lines(text, start, end):
    for line in text[start:end].splitlines(keepends=True):
        yield start, start + len(line), line.rstrip("\r\n")
        start += len(line)


def _cells(line):
    cells = _CELL_SEPARATOR.split(line.strip())
    if cells[0] == "":
        cells.pop(0)
    if cells and cells[-1] == "":
        cells.pop()
    return [cell.strip() for cell in cells]


def _table_end(lines, index):
    if index + 2 >= len(lines):
        return index
    columns = _cells(lines[index][2])
    divider = _cells(lines[index + 1][2])
    if len(columns) < 2 or len(columns) != len(divider) or not all(_ALIGNMENT.fullmatch(c) for c in divider):
        return index
    cursor = index + 2
    while cursor < len(lines):
        row = lines[cursor][2]
        if _HEADING.fullmatch(row) or _FENCE.fullmatch(row) or len(_cells(row)) < 2:
            break
        cursor += 1
    return cursor if cursor > index + 2 else index


def _table_chunks(text, lines, prefix):
    header = text[lines[0][0]:lines[1][1]].strip()
    data_rows = lines[2:]
    overhead = len(prefix) + len(header) + 1
    first = 0
    while first < len(data_rows):
        start = data_rows[first][0]
        stop = first + 1
        while stop < len(data_rows) and overhead + data_rows[stop][1] - start <= _TABLE_TARGET:
            stop += 1
        lo, hi = _trim(text, start, data_rows[stop - 1][1])
        yield _spec(prefix + header + "\n", text[lo:hi], lines[0][0] if first == 0 else lo, hi)
        first = stop


def _markdown(text, filename):
    specs = []
    headings = {}
    for start, end in _records(text):
        lines = list(_lines(text, start, end))
        prefix = _context(filename, headings.values())
        prose_start = start
        fence = None
        last_heading = None
        existing = len(specs)
        index = 0
        while index < len(lines):
            lo, hi, line = lines[index]
            marker = _FENCE.fullmatch(line)
            if marker:
                token, suffix = marker.groups()
                if fence is None:
                    fence = token
                elif _closes_fence(fence, token, suffix):
                    fence = None
                index += 1
                continue
            if fence is not None:
                index += 1
                continue
            heading = _HEADING.fullmatch(line)
            if heading:
                specs.extend(_prose(text, prose_start, lo, prefix))
                level = len(heading[1])
                headings = {depth: name for depth, name in headings.items() if depth < level}
                headings[level] = heading[2]
                prefix = _context(filename, headings.values())
                prose_start = hi
                last_heading = (lo, hi)
            else:
                stop = _table_end(lines, index)
                if stop > index:
                    specs.extend(_prose(text, prose_start, lo, prefix))
                    specs.extend(_table_chunks(text, lines[index:stop], prefix))
                    prose_start = lines[stop - 1][1]
                    index = stop
                    continue
            index += 1
        specs.extend(_prose(text, prose_start, end, prefix))
        if len(specs) == existing and last_heading is not None:
            lo, hi = _trim(text, *last_heading)
            specs.append(_spec(prefix, text[lo:hi], lo, hi))
    return specs


def _skip_space(text, index):
    while index < len(text) and text[index] in " \r\n\t":
        index += 1
    return index


def json_record_ranges(text: str, field: str):
    """Locate a top-level JSON array's records in the original serialization."""
    decode = json.JSONDecoder().raw_decode
    start = _skip_space(text, 0)
    if not text.startswith("{", start):
        return
    cursor = _skip_space(text, start + 1)
    records = []
    while text[cursor] != "}":
        key, end = decode(text, cursor)
        start = _skip_space(text, _skip_space(text, end) + 1)
        if key == field:
            # Match json.loads, which keeps the last occurrence of a duplicate key.
            records = []
            if text[start] == "[":
                cursor = _skip_space(text, start + 1)
                while text[cursor] != "]":
                    row, end = decode(text, cursor)
                    records.append((row, cursor, end))
                    cursor = _skip_space(text, end)
                    if text[cursor] == ",":
                        cursor = _skip_space(text, cursor + 1)
                end = cursor + 1
            else:
                _, end = decode(text, start)
        else:
            _, end = decode(text, start)
        cursor = _skip_space(text, end)
        if text[cursor] == ",":
            cursor = _skip_space(text, cursor + 1)
    yield from records


def _structured_json(text, filename):
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict):
        return None
    field = next((key for key in ("messages", "minutes", "decisions")
                  if isinstance(data.get(key), list) and data[key]
                  and all(isinstance(row, dict) for row in data[key])), None)
    if field is None:
        return None
    title = data.get("title") or filename
    specs = []
    for row, start, end in json_record_ranges(text, field):
        metadata = [f"{_JSON_LABELS.get(key, key)}：{value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)}"
                    for key, value in row.items() if key not in {"id", "text"} and value not in (None, "")]
        prefix = _context(title) + (" | ".join(metadata) + "\n" if metadata else "")
        content = str(row["text"]) if row.get("text") is not None else ""
        if len(content) <= 700:
            specs.append(_spec(prefix, content or json.dumps(row, ensure_ascii=False), start, end))
        else:
            for lo, hi in _prose_ranges(content, 0, len(content)):
                specs.append(_spec(prefix, content[lo:hi], start, end))
    return specs


def chunk_document(text: str, *, filename: str = "") -> list[ChunkSpec]:
    name = PurePosixPath(filename).name if filename else ""
    extension = PurePosixPath(name).suffix.casefold()
    if (extension == ".json" or not extension) and text.lstrip().startswith("{"):
        structured = _structured_json(text, name)
        if structured:
            return structured
    if extension in {"", ".md", ".markdown"}:
        return _markdown(text, name)
    return _prose(text, 0, len(text), _context(name))
