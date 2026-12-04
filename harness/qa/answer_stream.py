"""Read public answer text from partial model JSON without exposing other fields."""

import json
import re


_DECODER = json.JSONDecoder()
_STRING_END = re.compile(r'(?<!\\)(?:\\\\)*"')


def _members(text):
    if not text.startswith("{"):
        return
    tail = text[1:].lstrip()
    while tail:
        try:
            key, end = _DECODER.raw_decode(tail)
            separator = tail[end:].lstrip()
            if not separator.startswith(":"):
                return
            value = separator[1:].lstrip()
            yield key, value
            _, end = _DECODER.raw_decode(value)
        except ValueError:
            return
        tail = value[end:].lstrip()
        if not tail.startswith(","):
            return
        tail = tail[1:].lstrip()


def _string_prefix(value):
    if not value.startswith('"'):
        return ""
    try:
        parsed, _ = _DECODER.raw_decode(value)
        parsed.encode("utf-8")
        return parsed
    except (ValueError, UnicodeError):
        content = value[1:]
    for cut in range(len(content), max(-1, len(content) - 14), -1):
        bit = content[:cut]
        if _STRING_END.search(bit):
            return ""
        try:
            parsed = json.loads('"' + bit + '"')
            parsed.encode("utf-8")
            return parsed
        except (ValueError, UnicodeError):
            continue
    return ""


def _parts_prefix(value):
    if not value.startswith("["):
        return ""
    tail = value[1:].lstrip()
    parts = []
    while tail.startswith("{"):
        try:
            part, end = _DECODER.raw_decode(tail)
        except ValueError:
            for key, raw in _members(tail):
                if key == "text" and (chunk := _string_prefix(raw).lstrip()):
                    parts.append(chunk)
                    break
            break
        text = part.get("text")
        if isinstance(text, str) and text.strip():
            try:
                text.encode("utf-8")
            except UnicodeError:
                break
            parts.append(text.strip())
        tail = tail[end:].lstrip()
        if not tail.startswith(","):
            break
        tail = tail[1:].lstrip()
    return "\n\n".join(parts)


class AnswerDelta:
    def __init__(self):
        self.buffer = ""
        self.sent = ""
        self.channel = None

    def push(self, fragment):
        self.buffer += fragment
        if len(self.buffer) > 100_000:
            raise ValueError("streamed model JSON exceeds the size limit")
        root = self.buffer.find("{")
        if root == -1:
            return ""
        for key, value in _members(self.buffer[root:]):
            if key == "answer" and self.channel in (None, key):
                answer = _string_prefix(value).lstrip()
            elif key == "answer_parts" and self.channel in (None, key):
                answer = _parts_prefix(value)
            else:
                continue
            if not answer or not answer.startswith(self.sent):
                continue
            self.channel = key
            delta = answer[len(self.sent):]
            self.sent = answer
            return delta
        return ""


class AnswerParts:
    """Yield complete structured paragraphs, with their evidence IDs in the same event."""

    def __init__(self):
        self.buffer = ""
        self.sent_count = 0

    def push(self, fragment):
        self.buffer += fragment
        if len(self.buffer) > 100_000:
            raise ValueError("streamed model JSON exceeds the size limit")
        root = self.buffer.find("{")
        if root == -1:
            return []
        for key, value in _members(self.buffer[root:]):
            if key != "answer_parts" or not value.startswith("["):
                continue
            parts = []
            tail = value[1:].lstrip()
            while tail.startswith("{"):
                try:
                    part, end = _DECODER.raw_decode(tail)
                except ValueError:
                    break
                parts.append(part)
                tail = tail[end:].lstrip()
                if not tail.startswith(","):
                    break
                tail = tail[1:].lstrip()
            ready = parts[self.sent_count:]
            self.sent_count = len(parts)
            return ready
        return []
