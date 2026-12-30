"""Automated 3-role multi-agent PPT collaboration workflow:
  [协调官] -> [Knowledger · 真值官 (MCP/A2A)] -> [PPT 创作官] -> [核稿官 (+1 bounded repair)] -> HTML Deck
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from .channel import ChannelAdapter, GroupBroadcastEvent, LocalConsoleAdapter
from .html_deck import render_html_deck
from .knowledger_client import KnowledgerMemberClient
from .verifier import VerificationReport, verify_ppt_deck


PPT_AUTHOR_SYSTEM_PROMPT = """你是企业汇报 PPT 创作官。请严格基于 Knowledger 真值官提供的结构化简报（verified_facts、superseded_traps、open_conflicts、stakeholders、evidence_catalog）以及权限内 Space 资料，输出一份简短、清晰、专业的高管汇报 PPT 结构化 JSON（共 4–6 页）。

硬性纪律：
1. **绝对禁止旧口径泄露**：`superseded_traps` 中列出的已取消/已废止数值或日期，严禁作为现行事实写入普通正文页；仅可在最后一页 `kind: "governance"` 中以“已拦截旧口径”说明避坑。
2. **严格引用溯源**：每条事实要点必须附带来自 `evidence_catalog` 的精确引用编号（如 `[E1]`），严禁编造不在 `evidence_catalog` 中的编号或数字。
3. **未决冲突诚实标注**：若 `open_conflicts` 非空，必须按保守已批口径出稿，并在 `kind: "governance"` 页显式列出待 Owner 拍板的冲突项（含“待拍板/待确认”字样）。
4. **简短精炼**：每页 3–5 条要点，每条不超过 45 字，直接讲核心数据、最新排期、玩法/进度与待拍板项。

输出严格 JSON（不得包含任何解释文字）：
{
  "title": "PPT 总标题",
  "subtitle": "一句话副标题",
  "slides": [
    {
      "kind": "cover",
      "title": "封面主标题",
      "subtitle": "封面副标题"
    },
    {
      "kind": "content",
      "title": "页面标题",
      "subtitle": "页面小副标题（可选）",
      "takeaway": "一句话核心结论 [E1]",
      "kpis": [
        {"label": "指标名", "value": "核心数值", "note": "简短口径说明", "citation": "[E1]"}
      ],
      "bullets": [
        {"label": "模块/事项", "text": "简洁事实陈述", "citation": "[E1]"}
      ]
    },
    {
      "kind": "governance",
      "title": "风险、待拍板项与口径核验",
      "takeaway": "已自动采用最新生效口径，以下事项待 Owner 拍板确认。",
      "bullets": [
        {"label": "待拍板", "text": "未决冲突摘要（待 Owner 确认）", "citation": "[E1]"}
      ]
    }
  ]
}"""


@dataclass
class CollabPPTResult:
    topic: str
    transport: str
    brief: dict[str, Any]
    space_files: list[dict[str, Any]]
    deck: dict[str, Any]
    verification: VerificationReport
    repair_rounds: int
    html_content: str
    output_paths: dict[str, str]


def _build_deterministic_fallback_deck(topic: str, brief: dict[str, Any], space_files: list[dict[str, Any]]) -> dict[str, Any]:
    """Structured fallback deck builder when running offline or without an external LLM key."""
    facts = [f for f in (brief.get("verified_facts") or []) if isinstance(f, dict)]
    traps = [t for t in (brief.get("superseded_traps") or []) if isinstance(t, dict)]
    conflicts = [c for c in (brief.get("open_conflicts") or []) if isinstance(c, dict)]
    ev_catalog = [e for e in (brief.get("evidence_catalog") or []) if isinstance(e, dict)]
    default_cit = str(ev_catalog[0].get("citation") or "") if ev_catalog else ""

    slides: list[dict[str, Any]] = [
        {
            "kind": "cover",
            "title": f"{topic} · 项目最新进展汇报",
            "subtitle": "由多 Agent 协同生成 · 全程基于 Knowledger 权威真值与实时权限",
        }
    ]

    # Slide 2: Verified facts overview
    fact_bullets = []
    for f in facts[:5]:
        subj = str(f.get("subject") or "核心口径").strip()
        val = str(f.get("value") or f.get("fact") or "").strip()
        cit = str(f.get("citation") or default_cit).strip()
        fact_bullets.append({"label": subj, "text": val[:60], "citation": cit})
    if not fact_bullets and ev_catalog:
        for ev in ev_catalog[:4]:
            title = str(ev.get("title") or "资料切片").strip()
            excerpt = str(ev.get("excerpt") or "").replace("\n", " ").strip()[:65]
            fact_bullets.append({"label": title[:20], "text": excerpt, "citation": str(ev.get("citation") or "")})

    slides.append({
        "kind": "content",
        "title": "最新权威口径与核心结论",
        "subtitle": f"共核验 {len(facts)} 条生效事实，已屏蔽过时记录",
        "takeaway": f"当前汇报严格采用 Knowledger 权威生效口径，剔除 {len(traps)} 条已废止旧口径 {default_cit}".strip(),
        "kpis": [
            {"label": "生效权威事实", "value": f"{len(facts)} 条", "note": "已通过双时态最新口径核验", "citation": default_cit},
            {"label": "拦截旧口径陷阱", "value": f"{len(traps)} 条", "note": "防止过时文档污染汇报", "citation": default_cit},
            {"label": "授权可见资料", "value": f"{len(space_files)} 份", "note": "严格按当前员工权限切片", "citation": default_cit},
        ],
        "bullets": fact_bullets,
    })

    # Slide 3: Additional verified facts / space docs
    if len(facts) > 5 or space_files:
        more_bullets = []
        for f in facts[5:10]:
            more_bullets.append({
                "label": str(f.get("subject") or "补充进展").strip(),
                "text": str(f.get("fact") or f.get("value") or "")[:65],
                "citation": str(f.get("citation") or default_cit).strip(),
            })
        for sf in space_files[:3]:
            more_bullets.append({
                "label": f"Space 文档 · {sf.get('governance_status', 'fresh')}",
                "text": str(sf.get("title") or sf.get("item_id") or ""),
                "citation": default_cit,
            })
        slides.append({
            "kind": "content",
            "title": "执行细节与授权资料清单",
            "subtitle": "源自当前员工权限范围内可见项目文档",
            "bullets": more_bullets[:5],
        })

    # Slide 4: Governance / Risks / Pending conflicts
    gov_bullets = []
    for c in conflicts[:4]:
        gov_bullets.append({
            "label": "待拍板冲突",
            "text": f"{c.get('summary') or c.get('topic') or '存在未决口径'}（待 Owner 审核确认，暂按保守口径）",
            "citation": str(c.get("citation") or default_cit).strip(),
        })
    for t in traps[:3]:
        gov_bullets.append({
            "label": "已拦截旧口径",
            "text": f"旧口径「{t.get('obsolete_value') or t.get('obsolete_claim')}」已废止，统一以「{t.get('replaced_by')}」为准",
            "citation": default_cit,
        })
    if not gov_bullets:
        gov_bullets.append({
            "label": "口径核验通过",
            "text": "当前授权范围内未发现待拍板冲突，所有引用均已溯源核验。",
            "citation": default_cit,
        })

    slides.append({
        "kind": "governance",
        "title": "风险提示、待拍板事项与旧口径避坑",
        "subtitle": "自动核稿防幻觉与治理护栏摘要",
        "takeaway": (
            f"检测到 {len(conflicts)} 项待确认冲突与 {len(traps)} 条已废止旧口径，已自动隔离并标注。"
            if (conflicts or traps)
            else "全部核心事实与引用编号核验通过。"
        ),
        "bullets": gov_bullets,
    })

    return {
        "title": f"{topic} · 项目最新进展汇报",
        "subtitle": "基于 Knowledger 权威真值与实时权限自动协同生成",
        "slides": slides,
    }


def _compact_brief_for_author(brief: dict[str, Any], space_files: list[dict[str, Any]]) -> dict[str, Any]:
    """Keep LLM prompt compact and high-signal so PPT generation is fast and grounded."""
    ev_compact = []
    for ev in (brief.get("evidence_catalog") or [])[:14]:
        if not isinstance(ev, dict):
            continue
        ev_compact.append({
            "citation": ev.get("citation"),
            "title": ev.get("title") or "",
            "governance_status": ev.get("governance_status") or "fresh",
            "excerpt": str(ev.get("excerpt") or "")[:500],
        })
    return {
        "topic": brief.get("topic"),
        "as_of": (brief.get("scope") or {}).get("as_of"),
        "verified_facts": (brief.get("verified_facts") or [])[:14],
        "superseded_traps": (brief.get("superseded_traps") or [])[:10],
        "open_conflicts": (brief.get("open_conflicts") or [])[:8],
        "stakeholders": (brief.get("stakeholders") or [])[:8],
        "evidence_catalog": ev_compact,
        "authorized_space_files": [
            {
                "title": f.get("title"),
                "governance_status": f.get("governance_status"),
                "updated_at": f.get("updated_at"),
            }
            for f in space_files[:6]
        ],
    }


def run_ppt_collab_workflow(
    knowledger: KnowledgerMemberClient,
    topic: str,
    *,
    goal: str | None = None,
    project_ids: list[str] | None = None,
    llm_client: Any | None = None,
    channel: ChannelAdapter | None = None,
    output_dir: str | Path | None = None,
    brief_limit: int = 12,
) -> CollabPPTResult:
    """Execute the automated multi-agent PPT collaboration flow over MCP or A2A."""
    out_path = Path(output_dir) if output_dir is not None else None
    chan: ChannelAdapter = channel if channel is not None else LocalConsoleAdapter(output_dir=out_path)
    user_goal = (goal or f"基于最新权威口径，制作一份「{topic}」简短项目进展汇报 PPT").strip()

    # Stage 1: Coordinator announces team & protocol
    discovery = knowledger.discover()
    chan.post_update(
        GroupBroadcastEvent(
            role="coordinator",
            display_name="协调官",
            stage="kickoff",
            summary=f"收到总目标：{user_goal}",
            highlights=[
                f"协作协议：{knowledger.transport.upper()}（端点：{discovery.get('endpoint')}）",
                "分工：Knowledger 真值官查口径与避坑 → PPT 创作官出稿 → 核稿官自动验真 → 交付 HTML 幻灯片",
            ],
            status="info",
        )
    )

    # Stage 2: Knowledger fetches structured truth brief + permission-filtered space files over MCP/A2A
    brief = knowledger.get_brief(topic, project_ids=project_ids, limit=brief_limit)
    space_res = knowledger.list_space_files(project_ids=project_ids, query=None, limit=12)
    space_files = [f for f in (space_res.get("files") or []) if isinstance(f, dict)]

    facts = brief.get("verified_facts") or []
    traps = brief.get("superseded_traps") or []
    conflicts = brief.get("open_conflicts") or []
    ev_catalog = brief.get("evidence_catalog") or []

    knw_highlights = [
        f"核验生效事实 {len(facts)} 条，附可溯源引文 {len(ev_catalog)} 条，权限内 Space 文档 {len(space_files)} 份",
    ]
    for t in traps[:2]:
        old_v = t.get("obsolete_value") or t.get("obsolete_claim") or "旧口径"
        new_v = t.get("replaced_by") or "新口径"
        knw_highlights.append(f"拦截旧口径陷阱：「{old_v}」已废止 → 请统一使用「{new_v}」")
    if conflicts:
        c0 = conflicts[0]
        knw_highlights.append(
            f"发现 {len(conflicts)} 项待拍板冲突（如：{c0.get('summary') or c0.get('topic')}）— 自动模式将按保守已批口径出稿并高亮标注"
        )

    chan.post_update(
        GroupBroadcastEvent(
            role="knowledger",
            display_name="Knowledger · 真值官",
            stage="truth_brief",
            summary=f"已通过 {knowledger.transport.upper()} 输出「{topic}」结构化真值包（读侧 0 额外 LLM 调用）",
            highlights=knw_highlights,
            status="warn" if (traps or conflicts) else "ok",
        )
    )

    # Stage 3: PPT Author creates structured slide deck JSON
    author_payload = {
        "goal": user_goal,
        "topic": topic,
        "brief": _compact_brief_for_author(brief, space_files),
    }
    if llm_client is not None:
        deck = llm_client.complete_json(PPT_AUTHOR_SYSTEM_PROMPT, author_payload)
        author_mode = getattr(llm_client, "model", "llm")
    else:
        deck = _build_deterministic_fallback_deck(topic, brief, space_files)
        author_mode = "deterministic-fallback"

    slide_titles = [
        f"P{i}. {s.get('title', '未命名')}"
        for i, s in enumerate(deck.get("slides") or [], start=1)
        if isinstance(s, dict)
    ]
    chan.post_update(
        GroupBroadcastEvent(
            role="ppt_author",
            display_name="PPT 创作官",
            stage="draft_ready",
            summary=f"已生成初稿，共 {len(slide_titles)} 页（引擎：{author_mode}）",
            highlights=slide_titles[:6],
            status="info",
        )
    )

    # Stage 4: Grounded Verifier checks for superseded traps, fake citations, and conflict disclosure
    report = verify_ppt_deck(deck, brief)
    repair_rounds = 0

    if not report.passed:
        chan.post_update(
            GroupBroadcastEvent(
                role="verifier",
                display_name="核稿官",
                stage="review_rejected",
                summary=f"初稿检出 {len(report.issues)} 项合规/口径问题，已退回 PPT 创作官自动修订 1 轮",
                highlights=[str(i.get("message") or i) for i in report.issues[:4]],
                status="warn",
            )
        )
        repair_rounds = 1
        if llm_client is not None:
            repair_payload = {
                "goal": user_goal,
                "topic": topic,
                "brief": author_payload["brief"],
                "previous_draft": deck,
                "verification_issues": report.issues,
                "instruction": "请逐条修复 verification_issues 中的全部问题，严禁在正文页保留已废止旧口径，严禁使用不存在的 [E#] 引文，并确保待拍板冲突在 governance 页显式标注。",
            }
            deck = llm_client.complete_json(PPT_AUTHOR_SYSTEM_PROMPT, repair_payload)
        else:
            deck = _build_deterministic_fallback_deck(topic, brief, space_files)
        report = verify_ppt_deck(deck, brief)

    chan.post_update(
        GroupBroadcastEvent(
            role="verifier",
            display_name="核稿官",
            stage="review_passed" if report.passed else "review_warn",
            summary=(
                f"终稿核验通过（共 {report.stats.get('slide_count', 0)} 页 · "
                f"{report.stats.get('valid_citations', 0)} 处有效引文 · 0 旧口径泄露）"
                if report.passed
                else f"修订后仍有 {len(report.issues)} 项提示，已附带风险说明放行"
            ),
            highlights=(
                [f"已校对 {report.stats.get('superseded_traps_checked', 0)} 条旧口径避坑项、{report.stats.get('open_conflicts_count', 0)} 项待拍板冲突"]
                if report.passed
                else [str(i.get("message") or i) for i in report.issues[:4]]
            ),
            status="ok" if report.passed else "warn",
        )
    )

    # Stage 5: Render self-contained HTML presentation & persist artifacts
    generated_at = datetime.now(tz=timezone.utc).astimezone().isoformat(timespec="seconds")
    html_content = render_html_deck(
        deck,
        brief,
        metadata={
            "transport": knowledger.transport,
            "generated_at": generated_at,
            "repair_rounds": repair_rounds,
            "verification": report.to_dict(),
        },
    )

    output_paths: dict[str, str] = {}
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        html_file = out_path / "deck.html"
        deck_file = out_path / "deck.json"
        brief_file = out_path / "brief_snapshot.json"
        verify_file = out_path / "verification.json"

        html_file.write_text(html_content, encoding="utf-8")
        deck_file.write_text(json.dumps(deck, ensure_ascii=False, indent=2), encoding="utf-8")
        brief_file.write_text(json.dumps(brief, ensure_ascii=False, indent=2), encoding="utf-8")
        verify_file.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

        output_paths = {
            "html_deck": str(html_file),
            "deck_json": str(deck_file),
            "brief_snapshot": str(brief_file),
            "verification": str(verify_file),
            "group_transcript": str(out_path / "group_transcript.md"),
        }

    chan.announce_deliverable(
        str(deck.get("title") or topic),
        output_paths,
        f"经 {knowledger.transport.upper()} 协同完成，共 {len(deck.get('slides') or [])} 页 HTML 幻灯片（修订 {repair_rounds} 轮）。",
    )

    return CollabPPTResult(
        topic=topic,
        transport=knowledger.transport,
        brief=brief,
        space_files=space_files,
        deck=deck,
        verification=report,
        repair_rounds=repair_rounds,
        html_content=html_content,
        output_paths=output_paths,
    )
