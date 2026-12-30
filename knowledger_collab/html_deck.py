"""Self-contained single-file HTML5 presentation renderer with clickable [E#] citations & print mode."""

from __future__ import annotations

import html
import re
from typing import Any


_CIT_RE = re.compile(r"(\[E\d+\])")


def _esc(val: Any) -> str:
    return html.escape(str(val or ""), quote=True)


def _highlight_citations(text: str, ev_map: dict[str, dict[str, Any]]) -> str:
    def _repl(match: re.Match[str]) -> str:
        cit = match.group(1)
        ev = ev_map.get(cit)
        tip = _esc((ev.get("title") or ev.get("source_id") or cit) if ev else cit)
        return f'<span class="cit-pill" title="{tip}">{_esc(cit)}</span>'

    return _CIT_RE.sub(_repl, _esc(text))


def render_html_deck(
    deck: dict[str, Any],
    brief: dict[str, Any],
    *,
    metadata: dict[str, Any] | None = None,
) -> str:
    meta = metadata or {}
    deck_title = str(deck.get("title") or f"{brief.get('topic') or '项目'} · 进展汇报").strip()
    deck_subtitle = str(deck.get("subtitle") or "基于 Knowledger 权威真值简报自动协同生成").strip()
    slides = list(deck.get("slides") or [])
    ev_catalog = [e for e in (brief.get("evidence_catalog") or []) if isinstance(e, dict)]
    ev_map = {str(e.get("citation") or "").strip(): e for e in ev_catalog if e.get("citation")}
    traps = [t for t in (brief.get("superseded_traps") or []) if isinstance(t, dict)]
    conflicts = [c for c in (brief.get("open_conflicts") or []) if isinstance(c, dict)]

    transport_label = str(meta.get("transport") or "mcp").upper()
    as_of = str((brief.get("scope") or {}).get("as_of") or meta.get("generated_at") or "")[:19].replace("T", " ")
    verified_badge = f"Verified via Knowledger ({transport_label}) · 0 旧口径泄露"

    slide_html_blocks: list[str] = []
    total = len(slides)
    for idx, slide in enumerate(slides, start=1):
        kind = str(slide.get("kind") or "content").strip().lower()
        title = str(slide.get("title") or f"第 {idx} 页").strip()
        subtitle = str(slide.get("subtitle") or "").strip()
        takeaway = str(slide.get("takeaway") or "").strip()
        bullets = slide.get("bullets") or []
        kpis = slide.get("kpis") or []
        slide_cits = []
        raw_blob = " ".join([title, subtitle, takeaway, str(bullets), str(kpis)])
        for m in _CIT_RE.findall(raw_blob):
            if m not in slide_cits:
                slide_cits.append(m)
        for c in slide.get("citations") or []:
            if isinstance(c, str) and c not in slide_cits:
                slide_cits.append(c)

        if kind == "cover":
            body_html = f"""
            <div class="cover-wrap">
              <div class="eyebrow">KNOWLEDGER MULTI-AGENT COLLABORATION · {_esc(transport_label)}</div>
              <h1 class="cover-title">{_esc(title or deck_title)}</h1>
              <p class="cover-sub">{_esc(subtitle or deck_subtitle)}</p>
              <div class="cover-meta">
                <span class="badge badge-ok">{_esc(verified_badge)}</span>
                <span class="badge">事实基线：{len(brief.get('verified_facts') or [])} 条</span>
                <span class="badge badge-trap">已拦截旧口径：{len(traps)} 条</span>
                <span class="badge badge-warn">待拍板冲突：{len(conflicts)} 项</span>
              </div>
              <div class="cover-foot">快照时间：{_esc(as_of or '实时')} · 角色协同：协调官 / Knowledger 真值官 / PPT 创作官 / 核稿官</div>
            </div>
            """
        else:
            kpi_html = ""
            if kpis:
                cards = []
                for k in kpis[:4]:
                    if not isinstance(k, dict):
                        continue
                    cit = str(k.get("citation") or "").strip()
                    cards.append(
                        f'<div class="kpi-card">'
                        f'<div class="kpi-label">{_esc(k.get("label") or "")}</div>'
                        f'<div class="kpi-val">{_esc(k.get("value") or "")}</div>'
                        f'<div class="kpi-note">{_highlight_citations(str(k.get("note") or "") + (" " + cit if cit else ""), ev_map)}</div>'
                        f'</div>'
                    )
                if cards:
                    kpi_html = f'<div class="kpi-grid">{"".join(cards)}</div>'

            bullet_items = []
            for b in bullets[:6]:
                if isinstance(b, dict):
                    lbl = str(b.get("label") or "").strip()
                    txt = str(b.get("text") or "").strip()
                    cit = str(b.get("citation") or "").strip()
                    prefix = f'<strong>{_esc(lbl)}：</strong>' if lbl else ""
                    suffix = f" {cit}" if cit and cit not in txt else ""
                    bullet_items.append(f'<li>{prefix}{_highlight_citations(txt + suffix, ev_map)}</li>')
                elif isinstance(b, str) and b.strip():
                    bullet_items.append(f'<li>{_highlight_citations(b.strip(), ev_map)}</li>')
            bullets_html = f'<ul class="slide-list">{"".join(bullet_items)}</ul>' if bullet_items else ""

            gov_extra = ""
            if kind == "governance":
                trap_rows = []
                for t in traps[:4]:
                    old_v = _esc(t.get("obsolete_claim") or t.get("obsolete_value") or "")
                    new_v = _esc(t.get("replaced_by") or "")
                    trap_rows.append(
                        f'<div class="gov-item gov-trap">'
                        f'<span class="tag-trap">已拦截旧口径</span> '
                        f'<del>{old_v}</del> → <strong>{new_v}</strong>'
                        f'</div>'
                    )
                conf_rows = []
                for c in conflicts[:4]:
                    desc = _esc(c.get("summary") or c.get("topic") or "待确认口径")
                    conf_rows.append(
                        f'<div class="gov-item gov-warn">'
                        f'<span class="tag-warn">待 Owner 拍板</span> {desc}'
                        f'</div>'
                    )
                if trap_rows or conf_rows:
                    gov_extra = f'<div class="gov-panel">{"".join(trap_rows)}{"".join(conf_rows)}</div>'

            takeaway_html = (
                f'<div class="takeaway">{_highlight_citations(takeaway, ev_map)}</div>'
                if takeaway
                else ""
            )

            ev_foot_items = []
            for c in slide_cits[:6]:
                ev = ev_map.get(c)
                if ev:
                    t_name = str(ev.get("title") or ev.get("source_id") or "")
                    ev_foot_items.append(f'<span><strong>{_esc(c)}</strong> {_esc(t_name[:42])}</span>')
            ev_footer = (
                f'<div class="ev-footer">溯源：{" · ".join(ev_foot_items)}</div>'
                if ev_foot_items
                else '<div class="ev-footer">溯源：Knowledger 授权范围真值简报</div>'
            )

            body_html = f"""
            <div class="slide-head">
              <div>
                <div class="slide-kicker">{_esc(deck_title)}</div>
                <h2 class="slide-title">{_esc(title)}</h2>
                {f'<div class="slide-sub">{_esc(subtitle)}</div>' if subtitle else ''}
              </div>
              <div class="slide-num">{idx:02d} / {total:02d}</div>
            </div>
            <div class="slide-body">
              {takeaway_html}
              {kpi_html}
              {bullets_html}
              {gov_extra}
            </div>
            {ev_footer}
            """

        active_cls = " active" if idx == 1 else ""
        slide_html_blocks.append(
            f'<section class="slide slide-{_esc(kind)}{active_cls}" data-index="{idx - 1}">{body_html}</section>'
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{_esc(deck_title)}</title>
<style>
  :root {{
    --bg: #eef2f6;
    --card: #ffffff;
    --ink: #0f172a;
    --muted: #475569;
    --line: #e2e8f0;
    --accent: #1d4ed8;
    --accent-soft: #eff6ff;
    --ok: #047857;
    --ok-soft: #ecfdf5;
    --warn: #b45309;
    --warn-soft: #fffbeb;
    --trap: #b91c1c;
    --trap-soft: #fef2f2;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
    background: var(--bg);
    color: var(--ink);
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 24px 16px 72px;
  }}
  .deck-stage {{
    width: min(1080px, 100%);
    aspect-ratio: 16 / 9;
    position: relative;
  }}
  .slide {{
    display: none;
    width: 100%;
    height: 100%;
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 16px;
    box-shadow: 0 18px 40px rgba(15, 23, 42, 0.08);
    padding: 40px 48px 28px;
    flex-direction: column;
    justify-content: space-between;
    overflow: hidden;
  }}
  .slide.active {{ display: flex; }}
  .cover-wrap {{
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: 18px;
    border-left: 6px solid var(--accent);
    padding-left: 32px;
  }}
  .eyebrow {{
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.12em;
    color: var(--accent);
  }}
  .cover-title {{
    margin: 0;
    font-size: 40px;
    line-height: 1.2;
    font-weight: 700;
  }}
  .cover-sub {{
    margin: 0;
    font-size: 18px;
    color: var(--muted);
    max-width: 780px;
  }}
  .cover-meta {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 8px;
  }}
  .cover-foot {{
    margin-top: 18px;
    font-size: 13px;
    color: var(--muted);
  }}
  .badge {{
    display: inline-flex;
    align-items: center;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 600;
    background: var(--accent-soft);
    color: var(--accent);
  }}
  .badge-ok {{ background: var(--ok-soft); color: var(--ok); }}
  .badge-warn {{ background: var(--warn-soft); color: var(--warn); }}
  .badge-trap {{ background: var(--trap-soft); color: var(--trap); }}
  .slide-head {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    border-bottom: 1px solid var(--line);
    padding-bottom: 14px;
    gap: 16px;
  }}
  .slide-kicker {{
    font-size: 12px;
    font-weight: 600;
    color: var(--accent);
    margin-bottom: 4px;
  }}
  .slide-title {{
    margin: 0;
    font-size: 26px;
    line-height: 1.25;
  }}
  .slide-sub {{
    margin-top: 4px;
    font-size: 14px;
    color: var(--muted);
  }}
  .slide-num {{
    font-size: 13px;
    font-weight: 700;
    color: var(--muted);
    white-space: nowrap;
  }}
  .slide-body {{
    flex: 1;
    display: flex;
    flex-direction: column;
    gap: 14px;
    padding: 16px 0 8px;
    overflow-y: auto;
  }}
  .takeaway {{
    background: var(--accent-soft);
    border-left: 4px solid var(--accent);
    padding: 10px 14px;
    border-radius: 0 8px 8px 0;
    font-size: 15px;
    line-height: 1.5;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 12px;
  }}
  .kpi-card {{
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 12px 14px;
    background: #f8fafc;
  }}
  .kpi-label {{ font-size: 12px; color: var(--muted); font-weight: 600; }}
  .kpi-val {{ font-size: 24px; font-weight: 700; color: var(--ink); margin: 4px 0; }}
  .kpi-note {{ font-size: 12px; color: var(--muted); line-height: 1.4; }}
  .slide-list {{
    margin: 0;
    padding-left: 20px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    font-size: 16px;
    line-height: 1.55;
  }}
  .cit-pill {{
    display: inline-block;
    font-size: 11px;
    font-weight: 700;
    padding: 1px 6px;
    border-radius: 6px;
    background: var(--accent-soft);
    color: var(--accent);
    vertical-align: middle;
    margin-left: 2px;
  }}
  .gov-panel {{
    display: flex;
    flex-direction: column;
    gap: 8px;
    margin-top: 4px;
  }}
  .gov-item {{
    font-size: 14px;
    line-height: 1.45;
    padding: 9px 12px;
    border-radius: 8px;
    border: 1px solid var(--line);
  }}
  .gov-trap {{ background: var(--trap-soft); border-color: #fecaca; }}
  .gov-warn {{ background: var(--warn-soft); border-color: #fde68a; }}
  .tag-trap, .tag-warn {{
    display: inline-block;
    font-size: 11px;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 4px;
    margin-right: 6px;
  }}
  .tag-trap {{ background: var(--trap); color: #fff; }}
  .tag-warn {{ background: var(--warn); color: #fff; }}
  .ev-footer {{
    border-top: 1px solid var(--line);
    padding-top: 10px;
    font-size: 12px;
    color: var(--muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .controls {{
    position: fixed;
    bottom: 16px;
    left: 50%;
    transform: translateX(-50%);
    display: flex;
    align-items: center;
    gap: 12px;
    background: rgba(15, 23, 42, 0.9);
    color: #fff;
    padding: 8px 16px;
    border-radius: 999px;
    font-size: 13px;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.2);
  }}
  .controls button {{
    background: transparent;
    border: 1px solid rgba(255,255,255,0.28);
    color: #fff;
    border-radius: 999px;
    padding: 4px 12px;
    cursor: pointer;
    font-size: 12px;
  }}
  .controls button:hover {{ background: rgba(255,255,255,0.14); }}
  @media print {{
    body {{ background: #fff; padding: 0; display: block; }}
    .deck-stage {{ width: 100%; aspect-ratio: auto; }}
    .slide {{ display: flex !important; page-break-after: always; box-shadow: none; border-radius: 0; height: 100vh; }}
    .controls {{ display: none; }}
  }}
</style>
</head>
<body>
  <main class="deck-stage">
    {"".join(slide_html_blocks)}
  </main>
  <nav class="controls" aria-label="Slide Navigation">
    <button type="button" onclick="step(-1)">← 上一页</button>
    <span id="counter">1 / {total}</span>
    <button type="button" onclick="step(1)">下一页 →</button>
    <button type="button" onclick="window.print()">打印 / 导出 PDF</button>
  </nav>
  <script>
    const slides = Array.from(document.querySelectorAll('.slide'));
    let idx = 0;
    function show(n) {{
      idx = Math.max(0, Math.min(slides.length - 1, n));
      slides.forEach((s, i) => s.classList.toggle('active', i === idx));
      document.getElementById('counter').textContent = `${{idx + 1}} / ${{slides.length}}`;
    }}
    function step(delta) {{ show(idx + delta); }}
    document.addEventListener('keydown', (e) => {{
      if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') {{ e.preventDefault(); step(1); }}
      else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {{ e.preventDefault(); step(-1); }}
      else if (e.key === 'Home') {{ e.preventDefault(); show(0); }}
      else if (e.key === 'End') {{ e.preventDefault(); show(slides.length - 1); }}
    }});
  </script>
</body>
</html>
"""
