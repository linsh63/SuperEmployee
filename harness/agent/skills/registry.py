"""Three-layer Skill Progressive Disclosure: L1 compact index, L2 lazy body load, L3 priority & fallback."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import re
from typing import Literal


logger = logging.getLogger(__name__)

BUILTIN_SKILLS_DIR = Path(__file__).resolve().parent / "builtin"
MAX_SKILL_BODY_CHARS = 2800
MAX_SKILLS_PER_TURN = 2
_TIER_RANK = {"builtin": 0, "team": 1, "project": 2}
_SKILL_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def agent_skills_enabled() -> bool:
    """Feature flag for progressive-disclosure Skills (default on when Agent Loop runs)."""
    return os.environ.get("HARNESS_AGENT_SKILLS", "1").strip().lower() not in {"0", "false", "no", "off"}


@dataclass(frozen=True)
class SkillMetadata:
    name: str
    description: str
    triggers: tuple[str, ...]
    priority: int
    source_tier: Literal["builtin", "team", "project"]
    path: Path
    evidence_modes: tuple[str, ...] = ("records", "governed")
    recommended_tools: tuple[str, ...] = ()


@dataclass(frozen=True)
class SkillDocument:
    metadata: SkillMetadata
    body: str


def _parse_frontmatter(raw: str) -> tuple[dict[str, object], str] | None:
    """Minimal safe YAML-subset frontmatter parser (stdlib-only, fail-closed)."""
    text = raw.lstrip("\ufeff")
    if not text.startswith("---"):
        return None
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return None

    meta: dict[str, object] = {}
    current_list_key: str | None = None
    for line in lines[1:end_idx]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("- ") and current_list_key is not None:
            bucket = meta.setdefault(current_list_key, [])
            if isinstance(bucket, list):
                item = stripped[2:].strip().strip('"').strip("'")
                if item:
                    bucket.append(item)
            continue
        current_list_key = None
        if ":" not in stripped:
            continue
        key, raw_val = stripped.split(":", 1)
        key = key.strip()
        val = raw_val.strip()
        if not key:
            continue
        if not val:
            meta[key] = []
            current_list_key = key
        elif val.startswith("[") and val.endswith("]"):
            inner = val[1:-1].strip()
            items = [part.strip().strip('"').strip("'") for part in inner.split(",") if part.strip()]
            meta[key] = items
        else:
            unquoted = val.strip('"').strip("'")
            meta[key] = unquoted

    body = "\n".join(lines[end_idx + 1 :]).strip()
    return meta, body


def _as_str_tuple(value: object) -> tuple[str, ...]:
    if isinstance(value, list):
        return tuple(str(v).strip() for v in value if str(v).strip())
    if isinstance(value, str) and value.strip():
        return (value.strip(),)
    return ()


class SkillRegistry:
    """Discovers SKILL.md metadata at L1, lazy-loads SOP bodies at L2, arbitrates conflicts at L3."""

    def __init__(
        self,
        *,
        max_body_chars: int = MAX_SKILL_BODY_CHARS,
        max_skills_per_turn: int = MAX_SKILLS_PER_TURN,
    ) -> None:
        self.max_body_chars = max_body_chars
        self.max_skills_per_turn = max_skills_per_turn
        self._skills: dict[str, SkillMetadata] = {}
        self._body_cache: dict[tuple[Path, int], str] = {}

    def register_directory(
        self,
        directory: Path,
        *,
        source_tier: Literal["builtin", "team", "project"] = "builtin",
    ) -> int:
        """Scan `<directory>/*/SKILL.md` safely; malformed files silently degrade without crashing."""
        root = directory.resolve()
        if not root.is_dir():
            return 0
        loaded = 0
        for skill_file in sorted(root.glob("*/SKILL.md")):
            try:
                resolved = skill_file.resolve()
                if not resolved.is_relative_to(root):
                    logger.warning("skill_path_escape_blocked path=%s", skill_file)
                    continue
                raw = resolved.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as error:
                logger.warning("skill_read_failed path=%s err=%s", skill_file, type(error).__name__)
                continue
            parsed = _parse_frontmatter(raw)
            if parsed is None:
                logger.warning("skill_frontmatter_invalid path=%s", skill_file)
                continue
            meta_dict, body = parsed
            name = str(meta_dict.get("name") or "").strip()
            description = str(meta_dict.get("description") or "").strip()
            if not name or not _SKILL_NAME_RE.fullmatch(name) or not description or not body:
                logger.warning("skill_schema_invalid path=%s name=%s", skill_file, name or "-")
                continue
            try:
                priority = int(str(meta_dict.get("priority", 50)))
            except ValueError:
                priority = 50
            triggers = _as_str_tuple(meta_dict.get("triggers"))
            modes = _as_str_tuple(meta_dict.get("evidence_modes")) or ("records", "governed")
            rec_tools = _as_str_tuple(meta_dict.get("recommended_tools"))
            candidate = SkillMetadata(
                name=name,
                description=description,
                triggers=triggers,
                priority=priority,
                source_tier=source_tier,
                path=resolved,
                evidence_modes=modes,
                recommended_tools=rec_tools,
            )
            existing = self._skills.get(name)
            if existing is None or self._rank(candidate) >= self._rank(existing):
                self._skills[name] = candidate
                loaded += 1
        return loaded

    @staticmethod
    def _rank(meta: SkillMetadata) -> tuple[int, int]:
        return (_TIER_RANK.get(meta.source_tier, 0), meta.priority)

    def list_metadata(self, *, evidence_mode: str = "records") -> list[SkillMetadata]:
        items = [
            meta
            for meta in self._skills.values()
            if evidence_mode in meta.evidence_modes
        ]
        items.sort(key=lambda m: (-_TIER_RANK.get(m.source_tier, 0), -m.priority, m.name))
        return items

    def render_l1_index(self, *, evidence_mode: str = "records") -> str:
        """L1 compact metadata catalog (~150 tokens total) injected into System Prompt."""
        items = self.list_metadata(evidence_mode=evidence_mode)
        if not items:
            return ""
        lines = []
        for meta in items:
            trig = f"（触发：{'、'.join(meta.triggers[:4])}）" if meta.triggers else ""
            lines.append(f"- `{meta.name}`: {meta.description}{trig}")
        return "\n".join(lines)

    def load(self, name: str, *, evidence_mode: str = "records") -> SkillDocument | None:
        """L2 lazy load with mtime-keyed cache, bounded char budget, and silent fallback on I/O error."""
        meta = self._skills.get(name.strip())
        if meta is None or evidence_mode not in meta.evidence_modes:
            return None
        try:
            stat = meta.path.stat()
            cache_key = (meta.path, stat.st_mtime_ns)
            cached = self._body_cache.get(cache_key)
            if cached is None:
                raw = meta.path.read_text(encoding="utf-8")
                parsed = _parse_frontmatter(raw)
                if parsed is None:
                    return None
                _, body = parsed
                if len(body) > self.max_body_chars:
                    body = body[: self.max_body_chars].rstrip() + "\n…（Skill 内容已按预算截断）"
                # Drop stale mtime entries for same path.
                for key in [k for k in self._body_cache if k[0] == meta.path]:
                    self._body_cache.pop(key, None)
                self._body_cache[cache_key] = body
                cached = body
        except (OSError, UnicodeError) as error:
            logger.warning("skill_lazy_load_failed name=%s err=%s", name, type(error).__name__)
            return None
        return SkillDocument(metadata=meta, body=cached)

    def render_all_inline_for_ablation(self, *, evidence_mode: str = "records") -> str:
        """Render all Skill bodies eagerly for paired A/B ablation (HARNESS_AGENT_SKILLS=0)."""
        blocks = []
        for meta in self.list_metadata(evidence_mode=evidence_mode):
            doc = self.load(meta.name, evidence_mode=evidence_mode)
            if doc is not None:
                blocks.append(f"### [{meta.name}]\n{doc.body}")
        return "\n\n".join(blocks)


def build_default_skill_registry(
    *,
    data_dir: Path | None = None,
    extra_dirs: list[tuple[Path, Literal["builtin", "team", "project"]]] | None = None,
) -> SkillRegistry:
    registry = SkillRegistry()
    registry.register_directory(BUILTIN_SKILLS_DIR, source_tier="builtin")
    if data_dir is not None:
        registry.register_directory(Path(data_dir) / "skills", source_tier="team")
    env_dirs = os.environ.get("HARNESS_TEAM_SKILLS_DIR", "").strip()
    if env_dirs:
        for raw in env_dirs.split(os.pathsep):
            cleaned = raw.strip()
            if cleaned:
                registry.register_directory(Path(cleaned), source_tier="team")
    for path, tier in extra_dirs or ():
        registry.register_directory(path, source_tier=tier)
    return registry
