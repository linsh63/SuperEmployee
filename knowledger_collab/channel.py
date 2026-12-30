"""Pluggable front-stage group broadcast channel adapters (LocalConsole now, FeishuGroup later).

Architecture contract:
- Back-stage data exchange between agents stays invisible & structured (MCP / A2A JSON).
- Front-stage group channel receives ONLY concise role-attributed milestone broadcasts.
- Swapping LocalConsoleAdapter -> FeishuGroupAdapter requires implementing only `post_update`
  and `announce_deliverable` (e.g., via Feishu im/v1/messages interactive cards).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Protocol, TextIO


def _now_iso() -> str:
    return datetime.now(tz=timezone.utc).astimezone().isoformat(timespec="seconds")


@dataclass(frozen=True)
class GroupBroadcastEvent:
    role: str
    display_name: str
    stage: str
    summary: str
    highlights: list[str] = field(default_factory=list)
    status: str = "info"  # info | ok | warn | error
    timestamp: str = field(default_factory=_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ChannelAdapter(Protocol):
    """Minimal front-stage channel interface shared by LocalConsole and future Feishu group adapters."""

    def post_update(self, event: GroupBroadcastEvent) -> None: ...

    def announce_deliverable(self, title: str, paths: dict[str, str], summary: str) -> None: ...


class MemoryChannelAdapter:
    """In-memory channel adapter for deterministic TDD and programmatic inspection."""

    def __init__(self) -> None:
        self.events: list[GroupBroadcastEvent] = []
        self.deliverables: list[dict[str, Any]] = []

    def post_update(self, event: GroupBroadcastEvent) -> None:
        self.events.append(event)

    def announce_deliverable(self, title: str, paths: dict[str, str], summary: str) -> None:
        self.deliverables.append({"title": title, "paths": dict(paths), "summary": summary})
        self.events.append(
            GroupBroadcastEvent(
                role="coordinator",
                display_name="协调官",
                stage="delivered",
                summary=summary,
                highlights=[f"{k}: {v}" for k, v in paths.items()],
                status="ok",
            )
        )


_ANSI_ROLE_COLORS = {
    "coordinator": "\033[36m",  # cyan
    "knowledger": "\033[34m",   # blue
    "ppt_author": "\033[32m",   # green
    "verifier": "\033[33m",     # amber
}
_ANSI_RESET = "\033[0m"
_STATUS_ICON = {
    "info": "•",
    "ok": "✓",
    "warn": "!",
    "error": "✗",
}


class LocalConsoleAdapter:
    """Local group-chat simulator: prints concise milestone broadcasts and persists transcript files."""

    def __init__(
        self,
        *,
        output_dir: Path | None = None,
        stream: TextIO | None = None,
        use_color: bool | None = None,
    ) -> None:
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.stream = stream if stream is not None else sys.stdout
        if use_color is None:
            self.use_color = bool(getattr(self.stream, "isatty", lambda: False)())
        else:
            self.use_color = use_color
        self.events: list[GroupBroadcastEvent] = []
        self.deliverables: list[dict[str, Any]] = []

    def post_update(self, event: GroupBroadcastEvent) -> None:
        self.events.append(event)
        icon = _STATUS_ICON.get(event.status, "•")
        short_time = event.timestamp[11:19] if len(event.timestamp) >= 19 else event.timestamp
        tag = f"[{event.display_name}]"
        if self.use_color:
            color = _ANSI_ROLE_COLORS.get(event.role, "")
            tag = f"{color}{tag}{_ANSI_RESET}"
        self.stream.write(f"{short_time} {tag} {icon} {event.summary}\n")
        for item in event.highlights:
            self.stream.write(f"           - {item}\n")
        self.stream.flush()

    def announce_deliverable(self, title: str, paths: dict[str, str], summary: str) -> None:
        self.deliverables.append({"title": title, "paths": dict(paths), "summary": summary})
        self.post_update(
            GroupBroadcastEvent(
                role="coordinator",
                display_name="协调官",
                stage="delivered",
                summary=f"交付完成：{title} — {summary}",
                highlights=[f"{k}: {v}" for k, v in paths.items()],
                status="ok",
            )
        )
        self.flush_transcript()

    def flush_transcript(self) -> tuple[Path | None, Path | None]:
        if self.output_dir is None:
            return None, None
        self.output_dir.mkdir(parents=True, exist_ok=True)
        events_path = self.output_dir / "group_events.json"
        md_path = self.output_dir / "group_transcript.md"
        events_path.write_text(
            json.dumps([e.to_dict() for e in self.events], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        lines = ["# 多 Agent 协作群 · 前台关键动作播报记录", ""]
        for ev in self.events:
            icon = _STATUS_ICON.get(ev.status, "•")
            lines.append(f"### `{ev.timestamp}` · **{ev.display_name}** (`{ev.stage}`)")
            lines.append(f"{icon} {ev.summary}")
            for h in ev.highlights:
                lines.append(f"- {h}")
            lines.append("")
        md_path.write_text("\n".join(lines), encoding="utf-8")
        return md_path, events_path
