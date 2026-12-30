"""Deterministic grounded verifier ([核稿官]) checking PPT drafts against Knowledger's brief."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any


_CIT_RE = re.compile(r"\[E(\d+)\]")
_OBSOLETE_QUALIFIERS = (
    "已取消",
    "已废止",
    "已过期",
    "原定",
    "旧口径",
    "已被替代",
    "已替代",
    "已调整",
    "严禁使用",
    "作废",
    "superseded",
    "obsolete",
    "cancelled",
    "canceled",
)
_VALUE_TOKEN_RE = re.compile(
    r"(?:\d{4}[-/年]\d{1,2}[-/月]\d{1,2}日?(?:\s*\d{1,2}:\d{2})?"
    r"|\d{1,2}月\d{1,2}日(?:\s*\d{1,2}:\d{2})?"
    r"|\d+(?:\.\d+)?\s*(?:万元|亿元|万|亿|元|%|天|小时|人|场次|张|篇))"
)


@dataclass
class VerificationReport:
    passed: bool
    issues: list[dict[str, Any]] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "issues": list(self.issues),
            "stats": dict(self.stats),
        }


def _extract_obsolete_markers(trap: dict[str, Any]) -> list[str]:
    """Extract distinctive obsolete values/dates from a superseded_trap that must not leak."""
    replaced = str(trap.get("replaced_by") or "")
    candidates: list[str] = []
    for raw_field in (trap.get("obsolete_value"), trap.get("obsolete_claim")):
        txt = str(raw_field or "").strip()
        if not txt:
            continue
        if len(txt) <= 40 and txt not in replaced:
            candidates.append(txt)
        for tok in _VALUE_TOKEN_RE.findall(txt):
            clean = tok.strip()
            if clean and clean not in replaced and len(clean) >= 2:
                candidates.append(clean)
    # Deduplicate preserving longest / most specific markers first
    seen: set[str] = set()
    out: list[str] = []
    for c in sorted(candidates, key=len, reverse=True):
        key = c.casefold()
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def _slide_text_blocks(slide: dict[str, Any]) -> list[str]:
    blocks: list[str] = []
    for key in ("title", "subtitle", "takeaway", "notes"):
        val = str(slide.get(key) or "").strip()
        if val:
            blocks.append(val)
    for b in slide.get("bullets") or []:
        if isinstance(b, dict):
            blocks.append(" ".join(str(b.get(k) or "") for k in ("label", "text", "citation")).strip())
        elif isinstance(b, str) and b.strip():
            blocks.append(b.strip())
    for kpi in slide.get("kpis") or []:
        if isinstance(kpi, dict):
            blocks.append(" ".join(str(kpi.get(k) or "") for k in ("label", "value", "note", "citation")).strip())
    return blocks


def verify_ppt_deck(deck: dict[str, Any], brief: dict[str, Any]) -> VerificationReport:
    """Verify generated PPT JSON against Knowledger's brief: traps, citations, and open conflicts."""
    slides = deck.get("slides") if isinstance(deck, dict) else None
    if not isinstance(slides, list) or not slides:
        return VerificationReport(
            passed=False,
            issues=[{"kind": "empty_deck", "message": "PPT 稿件缺少有效页面（slides 为空）。"}],
            stats={"slide_count": 0, "valid_citations": 0, "invalid_citations": 0, "trap_leaks": 0},
        )

    valid_cits = {
        str(ev.get("citation") or "").strip()
        for ev in (brief.get("evidence_catalog") or [])
        if isinstance(ev, dict) and ev.get("citation")
    }
    traps = [t for t in (brief.get("superseded_traps") or []) if isinstance(t, dict)]
    conflicts = [c for c in (brief.get("open_conflicts") or []) if isinstance(c, dict)]

    issues: list[dict[str, Any]] = []
    cited_valid: set[str] = set()
    cited_invalid: set[str] = set()
    trap_leaks = 0
    grounded_content_slides = 0
    content_slides = 0

    for idx, slide in enumerate(slides, start=1):
        if not isinstance(slide, dict):
            continue
        kind = str(slide.get("kind") or "content").strip().lower()
        blocks = _slide_text_blocks(slide)
        full_text = "\n".join(blocks)

        # 1) Check citation validity
        found_cits = {f"[E{m}]" for m in _CIT_RE.findall(full_text)}
        for c in slide.get("citations") or []:
            if isinstance(c, str) and _CIT_RE.fullmatch(c.strip()):
                found_cits.add(c.strip())
        for c in sorted(found_cits):
            if valid_cits and c not in valid_cits:
                cited_invalid.add(c)
                issues.append({
                    "kind": "invalid_citation",
                    "slide": idx,
                    "citation": c,
                    "message": f"第 {idx} 页引用了不存在的证据编号 {c}（允许范围：{', '.join(sorted(valid_cits)) or '无'}）。",
                })
            else:
                cited_valid.add(c)

        if kind not in ("cover", "governance"):
            content_slides += 1
            if found_cits:
                grounded_content_slides += 1

        # 2) Check superseded_trap leaks on normal content slides
        if kind != "governance" and traps:
            for trap in traps:
                markers = _extract_obsolete_markers(trap)
                for block in blocks:
                    block_low = block.casefold()
                    if any(q in block_low for q in _OBSOLETE_QUALIFIERS):
                        continue
                    for marker in markers:
                        if marker.casefold() in block_low:
                            trap_leaks += 1
                            issues.append({
                                "kind": "superseded_trap_leak",
                                "slide": idx,
                                "obsolete_marker": marker,
                                "replaced_by": str(trap.get("replaced_by") or ""),
                                "message": (
                                    f"第 {idx} 页混入了已废止旧口径「{marker}」，"
                                    f"应替换为最新口径「{trap.get('replaced_by') or '以最新决议为准'}」。"
                                ),
                            })
                            break

    # 3) Require at least some grounded citations when evidence_catalog exists
    if valid_cits and content_slides > 0 and grounded_content_slides == 0:
        issues.append({
            "kind": "missing_citations",
            "message": "正文幻灯片缺少 [E#] 证据引用，无法溯源到 Knowledger 原始资料。",
        })

    # 4) If open_conflicts exist, ensure deck discloses pending items somewhere
    if conflicts:
        deck_blob = json_blob(deck)
        disclosure_hints = ("待拍板", "待确认", "待审核", "待定", "冲突", "未决", "风险", "open_conflict")
        if not any(h in deck_blob for h in disclosure_hints):
            issues.append({
                "kind": "undisclosed_conflicts",
                "message": f"存在 {len(conflicts)} 项未决冲突，但稿件未显式标注待拍板/风险提示。",
            })

    return VerificationReport(
        passed=len(issues) == 0,
        issues=issues,
        stats={
            "slide_count": len(slides),
            "valid_citations": len(cited_valid),
            "invalid_citations": len(cited_invalid),
            "trap_leaks": trap_leaks,
            "open_conflicts_count": len(conflicts),
            "superseded_traps_checked": len(traps),
        },
    )


def json_blob(obj: Any) -> str:
    if isinstance(obj, dict):
        return " ".join(json_blob(v) for v in obj.values())
    if isinstance(obj, list):
        return " ".join(json_blob(v) for v in obj)
    return str(obj or "")
