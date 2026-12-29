"""Bounded Tool-Calling Agent Loop with spin detection, force-finalize, and grounded citation extraction."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import os
import re
from typing import Any, Callable, Literal

from harness.backend.knowledge import iso_time
from harness.backend.store import SHARED_PROJECT, StoreError
from harness.qa.providers import ChatModel, ModelRequestError, ToolCallItem, ToolTurnResult
from .cancellation import TurnCancelledError
from .executor import ToolExecutionRecord, ToolExecutor, canonical_args_signature
from .skills import build_default_skill_registry
from .tools import ToolContext, ToolRegistry, build_default_tool_registry


AGENT_PROMPT_VERSION = "agent-runtime-v1-skills"
_CITATION_BRACKET = re.compile(r"\[([^\[\]\n]{1,120})\]")
_REF_TOKEN = re.compile(r"\bE(\d+)\b|([A-Za-z0-9._:-]+:\d+)")
_LIST_ITEM_PREFIX = re.compile(r"^\s*(?:\d{1,2}[.、)）]|[-*•])\s+")
_DECORATIVE_HEADING = re.compile(
    r"^\s*(?:#{1,6}\s*|\*\*)?(?:核心结论|简要结论|结论|回答|详细说明|详情|具体说明|具体要点|要点|分点说明|依据|参考依据|总结|答案)(?:\*\*)?\s*[:：]?\s*$"
)
_BLOCK_MARKDOWN_MARKER = re.compile(r"^\s*(?:```|~~~|\|.*\||>|#{1,6}\s)")


def agent_loop_enabled() -> bool:
    return os.environ.get("HARNESS_AGENT_LOOP", "0").strip().lower() in {"1", "true", "yes", "on"}


def agent_write_tools_enabled() -> bool:
    return os.environ.get("HARNESS_AGENT_WRITE_TOOLS", "0").strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class AgentLoopConfig:
    max_steps: int = 6
    max_total_tokens: int = 24_000
    max_duplicate_calls: int = 2
    max_consecutive_empty_steps: int = 2
    max_output_tokens: int = 1800
    max_workers: int = 4


@dataclass(frozen=True)
class AgentLoopResult:
    status: Literal["answered", "clarify", "insufficient_evidence", "conversational", "pending_confirmation"]
    answer: str
    citation_ids: list[str]
    answer_parts: list[dict[str, Any]]
    projects_touched: list[str]
    tool_trace: list[dict[str, Any]]
    stop_reason: str
    steps: int
    llm_calls: int
    usage: dict[str, int]
    evidence: list[dict[str, Any]]
    retrieval: list[dict[str, Any]]
    memory_sources: list[str]
    processing_steps: list[dict[str, Any]] = field(default_factory=list)
    clarify_candidates: list[str] = field(default_factory=list)
    clarify_reason: str = "scope_unresolved"
    insufficient_project_ids: list[str] = field(default_factory=list)
    loaded_skills: list[str] = field(default_factory=list)
    governance_refs: dict[str, dict[str, Any]] = field(default_factory=dict)


def _merge_usage(target: dict[str, int], usage: dict | None) -> None:
    if not isinstance(usage, dict):
        return
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        val = usage.get(key)
        if type(val) is int and val >= 0:
            target[key] = target.get(key, 0) + val


def _assistant_tool_message(result: ToolTurnResult) -> dict[str, Any]:
    msg: dict[str, Any] = {
        "role": "assistant",
        "content": result.content or "",
    }
    if result.tool_calls:
        msg["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            }
            for call in result.tool_calls
        ]
    return msg


def _split_answer_blocks(raw_text: str) -> list[tuple[str, bool]]:
    """Parse raw model text into atomic presentation blocks.

    Returns a list of (block_text, is_plain_paragraph) tuples:
    - Preserves Markdown tables, fenced code blocks, and blockquotes intact (is_plain_paragraph=False).
    - Splits flat ordered/unordered single-newline list items into individual plain paragraphs so
      each point keeps its own inline citation and CitedAnswer renders clean 1./2. numbering.
    - Strips purely decorative wrapper headings (e.g. '## 结论' / '### 详细说明') that clash with
      the UI's bold top summary.
    """
    text = (raw_text or "").replace("\r\n", "\n").strip()
    if not text:
        return []
    blocks: list[tuple[str, bool]] = []
    lines = text.split("\n")
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        # Fenced code block
        if stripped.startswith(("```", "~~~")):
            fence = stripped[:3]
            buf = [line]
            i += 1
            while i < n:
                buf.append(lines[i])
                if lines[i].strip().startswith(fence):
                    i += 1
                    break
                i += 1
            blocks.append(("\n".join(buf).strip(), False))
            continue
        # Markdown table block
        if stripped.startswith("|") and "|" in stripped[1:]:
            buf = [line]
            i += 1
            while i < n and lines[i].strip().startswith("|"):
                buf.append(lines[i])
                i += 1
            blocks.append(("\n".join(buf).strip(), False))
            continue
        # Pure decorative heading line
        if _DECORATIVE_HEADING.match(stripped):
            i += 1
            continue
        # Non-decorative markdown heading or blockquote
        if stripped.startswith(("#", ">")):
            buf = [line]
            i += 1
            if stripped.startswith(">"):
                while i < n and lines[i].strip().startswith(">"):
                    buf.append(lines[i])
                    i += 1
            blocks.append(("\n".join(buf).strip(), False))
            continue
        # Flat list items (1. / - / * / •) -> each item becomes an atomic plain paragraph
        if _LIST_ITEM_PREFIX.match(line):
            item_lines = [_LIST_ITEM_PREFIX.sub("", line, count=1).strip()]
            i += 1
            while i < n:
                nxt = lines[i]
                nxt_s = nxt.strip()
                if not nxt_s or _LIST_ITEM_PREFIX.match(nxt) or _BLOCK_MARKDOWN_MARKER.match(nxt) or _DECORATIVE_HEADING.match(nxt_s):
                    break
                item_lines.append(nxt_s)
                i += 1
            item_text = " ".join(part for part in item_lines if part).strip()
            if item_text:
                blocks.append((item_text, True))
            continue
        # Regular paragraph lines up to blank line or next structural block
        para_lines = [stripped]
        i += 1
        while i < n:
            nxt = lines[i]
            nxt_s = nxt.strip()
            if not nxt_s or _LIST_ITEM_PREFIX.match(nxt) or _BLOCK_MARKDOWN_MARKER.match(nxt) or _DECORATIVE_HEADING.match(nxt_s):
                break
            para_lines.append(nxt_s)
            i += 1
        para_text = " ".join(para_lines).strip()
        if para_text:
            blocks.append((para_text, True))
    return blocks


def _scrub_internal_project_ids(text: str, project_ids: set[str] | None) -> str:
    """Strip leaked internal project IDs/UUIDs (e.g. ' (2d62d530...)') from user-facing prose."""
    if not text or not project_ids:
        return text
    cleaned = text
    for pid in project_ids:
        if not pid or pid == SHARED_PROJECT or len(pid) < 16 or pid not in cleaned:
            continue
        cleaned = re.sub(rf"\s*[（(]\s*(?:id\s*=\s*)?{re.escape(pid)}\s*[)）]", "", cleaned)
        cleaned = re.sub(rf"(?<![A-Za-z0-9_-]){re.escape(pid)}(?![A-Za-z0-9_-])", "", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"[ \t]+([。！？，；：.,;:])", r"\1", cleaned)
    return cleaned.strip()


def _extract_grounded_parts(
    raw_text: str,
    evidence_pool: dict[str, dict],
    ref_to_chunk_id: dict[str, str] | None = None,
    *,
    internal_project_ids: set[str] | None = None,
) -> tuple[str, list[str], list[dict[str, Any]]]:
    """Validate [E1] aliases and [chunk_id] tags against evidence_pool and produce clean prose + answer_parts."""
    known = set(evidence_pool.keys())
    ref_map = ref_to_chunk_id or {}
    all_citations: list[str] = []
    parts: list[dict[str, Any]] = []
    plain_flags: list[bool] = []
    cleaned_paragraphs: list[str] = []

    def _resolve_bracket(match: re.Match, cited_bucket: list[str]) -> str:
        inner = match.group(1).strip()
        tokens = list(_REF_TOKEN.finditer(inner))
        if not tokens:
            return match.group(0)
        # Only treat bracket as a citation tag if its content consists solely of ref/chunk tokens and delimiters.
        remainder = _REF_TOKEN.sub("", inner)
        if re.sub(r"[\s,，、;；/]+", "", remainder):
            return match.group(0)
        for tok in tokens:
            if tok.group(1) is not None:
                cid = ref_map.get(f"E{tok.group(1)}")
            else:
                cid = tok.group(2)
            if cid and cid in known:
                if cid not in cited_bucket:
                    cited_bucket.append(cid)
                if cid not in all_citations:
                    all_citations.append(cid)
        return ""

    for block_text, is_plain in _split_answer_blocks(raw_text):
        cited: list[str] = []
        clean_text = _CITATION_BRACKET.sub(lambda m: _resolve_bracket(m, cited), block_text)
        if is_plain:
            clean_text = re.sub(r"[ \t]{2,}", " ", clean_text).strip()
        else:
            clean_text = "\n".join(re.sub(r"[ \t]{2,}", " ", ln).rstrip() for ln in clean_text.split("\n")).strip()
        clean_text = re.sub(r"[ \t]+([。！？，；：.,;:])", r"\1", clean_text)
        clean_text = _scrub_internal_project_ids(clean_text, internal_project_ids)
        if not clean_text:
            continue
        cleaned_paragraphs.append(clean_text)
        parts.append({"text": clean_text, "citation_ids": cited})
        plain_flags.append(is_plain)

    # Strip hollow uncited colon lead-in phrases (e.g. "现行规则如下：") before cited points
    # so they can never be promoted or rendered bold as a top conclusion.
    if (
        len(parts) >= 2
        and plain_flags[0]
        and not parts[0]["citation_ids"]
        and parts[0]["text"].rstrip().endswith((":", "："))
        and any(p["citation_ids"] for p in parts[1:])
    ):
        parts = parts[1:]
        plain_flags = plain_flags[1:]
        cleaned_paragraphs = cleaned_paragraphs[1:]

    final_answer = "\n\n".join(cleaned_paragraphs)
    # Assign explicit presentation roles consistently so CitedAnswer's
    # `described ? part.role === 'point' : ...` contract never drops list numbering.
    # Never exempt an uncited first paragraph as a top conclusion; top summaries are
    # derived separately by Chat._summarize strictly from citation-verified prose.
    cited_plain_indices = [
        idx for idx, part in enumerate(parts)
        if plain_flags[idx] and part["citation_ids"]
    ]
    if len(cited_plain_indices) >= 2:
        for idx in cited_plain_indices:
            parts[idx]["presentation_role"] = "point"
    return final_answer, all_citations, parts


def _build_system_prompt(
    *,
    catalog: list[dict],
    server_time_cst: str,
    knowledge_at_cst: str | None,
    max_catalog_items: int = 40,
    recent_turns: list[dict] | None = None,
    rolling_summary: dict | None = None,
    active_projects: list[dict] | None = None,
    named_projects: list[dict] | None = None,
    confirmed_projects: list[dict] | None = None,
    pending_question: str | None = None,
    pending_clarify_turns: list[dict] | None = None,
    scope_reset_reason: str | None = None,
    evidence_mode: Literal["governed", "records"] = "records",
    skill_registry=None,
    extra_instructions: str | None = None,
) -> str:
    catalog_by_id = {item["id"]: item for item in catalog}
    catalog_lines = []
    for item in catalog[:max_catalog_items]:
        aliases = item.get("aliases") or ()
        alias_part = f", 别称: {'/'.join(aliases[:6])}" if aliases else ""
        catalog_lines.append(f"- {item['name']} (id={item['id']}{alias_part}, role={item.get('role', 'member')})")
    catalog_block = "\n".join(catalog_lines) if catalog_lines else "（暂无已授权项目，可先调用 list_authorized_projects 确认）"
    if len(catalog) > max_catalog_items:
        catalog_block += f"\n（共 {len(catalog)} 个项目，以上为前 {max_catalog_items} 个，可用 list_authorized_projects 按关键词检索）"

    # Prefix-Cache friendly Static-First ordering: keep the invariant role prompt, protocol rules,
    # and L1 Skill catalog at the very top of the system message so cross-turn & cross-user LLM
    # requests maximize automatic Prefix / KV Cache hits, and place per-turn dynamic runtime state
    # (clock, authorized catalog, active scope, history, rolling summary) strictly after the static prefix.
    lines = [
        "你是 SuperEmployee 企业知识问答与治理数字员工，运行在受严格权限、实时版本与引用约束的 Agent Harness 中。",
        f"当前证据模式：{evidence_mode}",
        "",
        "【核心规则与显式终态协议】",
        "1. 只回答用户的**最新一条提问**，绝不重复回答历史已答问题。",
        "2. 显式终态协议：",
        "   - 纯寒暄、致谢、确认收到或取消提问 → 直接调用 `reply_conversational` 结束，严禁检索；",
        "   - 范围不确定时区分处理：若是纯泛指/代词且无活跃范围（如“这个项目的预算多少”“咱们这边怎么定”），或历史时间含糊无法落到具体日期 → 直接调用 `ask_clarification` 反问确认，禁止盲搜；若用户未点名项目但询问具体业务对象、活动玩法或公司通用制度（如“满减券几点发？”“差旅报销标准？”）→ 可先调用轻量探针 `locate_relevant_projects` 定位：唯一命中 1 个具体项目（或 `shared`）立即检索作答，命中多个具体项目则将真实命中的候选交给 `ask_clarification(reason=\"evidence_conflict\")`。若当前处于澄清上下文中，且用户回复确认了上一轮提出的唯一候选项目（如“是的/对”）或给出了在授权目录中唯一对应的简称，直接锁定该项目并检索回答【待澄清原始问题】，禁止二次反问确认；",
        "   - 检索后授权范围内确无足够依据 → 必须调用 `report_insufficient_evidence` 传入实际目标 `project_ids` 并用 **1–2 句简明直白说明缺失的关键数据/规定**（不要把无关的计划书细节、渠道清单或指标堆成长段），严禁编造；",
        "   - 有充分实时证据可作答 → 直接自然语言作答：按要点分段输出（空行分隔，每段独立陈述一个事实/维度，严禁写无引用的开头总结段、“## 结论”等冗余标题、“……分别是：”冒号过渡句或手工“1./-”序号，前端会自动基于有据正文生成顶部加粗总览与分点编号；仅表格/代码保留 Markdown），并在**每一段正文句末精确标注 `[E1]`、`[E2]`**（精确复制证据卡片的 `ref`）；**严禁在回复正文中输出任何内部项目 ID / UUID（如 32 位十六进制 ID）或 chunk_id**，只使用人类可读的项目名和文档名。",
        "   - 紧扣提问、答完即止与精简引用：只回答用户明确问到的核心事实，答完立即结束；**严禁主动追加**未问到的其他字段/方法（如问新增删除却附带 PUT/GET）、文档出处介绍、未问及的待核实/待确认事项、泛泛建议或“如需……我可以再查”式客套；仅当冲突、过时或未定稿状态**直接影响当前所问结论**时才说明。同一事实在主文档与群聊复述中一致时仅引用主文档或最新权威依据，严禁引用与本轮问题无关的检索片段。",
        "3. 实时取证与范围铁律：凡涉及数字、条款、指标、评分或规则的实质提问，本轮必须先调用查询工具获取实时证据；范围优先级为【已确定锁定目标项目】>【显式点名/别称对应项目】>【待澄清合并】>【活跃项目代词延续】；非显式多项目对比时仅检索本轮新问题涉及的项目，单项目查无结果直接报缺失不盲扩。",
        "4. 权威与时态底线：优先采信已生效正式发布（`rule_publication`）与已核验 Owner 决策；`superseded`/`expired_ttl`/`rejected` 严禁当作现行口径；`pending`/`unclassified_chat` 属于尚未正式生效内容；`stale_recheck` 须提示下游复核；若指定具体历史日期可向检索工具传 `as_of`。",
    ]
    if evidence_mode == "governed":
        lines.append(
            "5. [governed 模式] 检索到未决阻塞性规则变更冲突（`suspected_rule_change` 且未消解）时，调用 `report_pending_confirmation` 给出双方依据。"
        )
    if skill_registry is not None:
        l1_index = skill_registry.render_l1_index(evidence_mode=evidence_mode)
        if l1_index:
            lines.extend([
                "",
                "【按需专业 Skill 目录（L1 渐进披露）】",
                "遇到跨项目对比/范围切换、规则变更与审核冲突、截断表格/多行台账核对、或活文档治理等复杂场景时，可调用 `load_skill(name)` 按需加载详细操作规程（可与检索工具并行调用；普通简单查询无需加载；系统权限、实时版本与引用约束始终高于 Skill 规程）：",
                l1_index,
            ])
    else:
        # Monolithic eager SOP fallback for paired A/B ablation (HARNESS_AGENT_SKILLS=0).
        inline_sops = build_default_skill_registry().render_all_inline_for_ablation(evidence_mode=evidence_mode)
        if inline_sops:
            lines.extend(["", "【内置业务操作规程（全量注入模式）】", inline_sops])
    if extra_instructions:
        lines.extend(["", extra_instructions.strip()])

    # Dynamic per-turn runtime context appended after the cacheable static prefix.
    lines.extend([
        "",
        f"当前时间（CST）：{server_time_cst}",
    ])
    if knowledge_at_cst:
        lines.append(f"用户指定查询历史时点（CST）：{knowledge_at_cst}")
    lines.extend([
        "",
        "【当前用户授权项目目录】",
        catalog_block,
    ])
    if active_projects:
        active_desc = "、".join(f"{p['name']} (id={p['id']})" for p in active_projects)
        lines.extend(["", f"【当前会话活跃项目范围】{active_desc}"])
    else:
        lines.extend(["", "【当前会话活跃项目范围】尚未锁定具体项目"])
    if confirmed_projects:
        conf_desc = "、".join(f"{p['name']} (id={p['id']})" for p in confirmed_projects)
        lines.append(f"【本轮已确定锁定的目标项目】{conf_desc}（请严格仅在这些项目范围内检索作答）")
    elif named_projects:
        named_desc = "、".join(f"{p['name']} (id={p['id']})" for p in named_projects)
        lines.append(f"【本轮问句显式点名项目】{named_desc}")
    if pending_question:
        lines.append(f"【待澄清原始问题】上一轮正在等待用户明确项目以回答：{pending_question}")
        if pending_clarify_turns:
            clarify_lines = []
            for idx, cturn in enumerate(pending_clarify_turns[-3:], 1):
                u_msg = (cturn.get("user") or "").strip()
                a_msg = (cturn.get("assistant") or "").strip()
                cand_ids = cturn.get("candidate_project_ids") or ()
                cand_desc = "、".join(
                    f"{catalog_by_id[pid]['name']} (id={pid})"
                    for pid in cand_ids
                    if pid in catalog_by_id
                )
                cand_tag = f" [候选: {cand_desc}]" if cand_desc else ""
                if u_msg or a_msg:
                    clarify_lines.append(f"{idx}. 用户：{u_msg} → 助手澄清：{a_msg}{cand_tag}")
            if clarify_lines:
                lines.extend(["【当前未决澄清对话（用于承接“是的/第一个/简称”等确认回复）】", *clarify_lines])
    if scope_reset_reason:
        lines.append(f"【权限状态提示】此前会话关联项目的访问权限已变更或撤销（{scope_reset_reason}），严禁沿用或复述任何无权项目的历史内容。")

    # Inject read-only history inside the system prompt (never as tool-less assistant turns in messages)
    # so the model resolves coreferences without mimicking tool-free direct answering or repeating stale answers.
    if recent_turns:
        hist_lines = []
        for idx, turn in enumerate(recent_turns[-4:], 1):
            q_text = (turn.get("question") or "").strip()
            if not q_text:
                continue
            pnames = [
                catalog_by_id[pid]["name"] if pid in catalog_by_id else pid
                for pid in (turn.get("project_ids") or ())
            ]
            proj_tag = f" [项目: {'、'.join(pnames)}]" if pnames else ""
            if turn.get("stale_by_revision"):
                hist_lines.append(f"{idx}. 问：{q_text}{proj_tag} → （知识库此后已发生实时更新，旧答复已作废，严禁沿用旧结论，须重新调用工具查最新口径）")
            else:
                turn_status = turn.get("status")
                ans_brief = (turn.get("answer") or "").strip()
                if turn_status == "insufficient_evidence":
                    hist_lines.append(f"{idx}. 问：{q_text}{proj_tag} → （此前未能查到足够依据）")
                elif ans_brief:
                    hist_lines.append(f"{idx}. 问：{q_text}{proj_tag} → 已答主题摘要：{ans_brief[:160]}")
                else:
                    hist_lines.append(f"{idx}. 问：{q_text}{proj_tag} → （已回复）")
        if hist_lines:
            lines.extend([
                "",
                "【本会话已答历史（仅用于理解代词指代，均已回答完毕；绝不重复回答，也绝不可直接当作本轮事实证据）】",
                *hist_lines,
            ])

    if rolling_summary and rolling_summary.get("text"):
        lines.extend(["", "【本会话早期摘要（仅作主题衔接，非事实证据，须以实时检索结果为准）】", rolling_summary["text"]])

    return "\n".join(lines)


class BoundedAgentLoop:
    """Minimal production Agent Loop with parallel tools, spin protection, and force finalize."""

    def __init__(
        self,
        model: ChatModel,
        registry: ToolRegistry | None = None,
        *,
        config: AgentLoopConfig | None = None,
    ) -> None:
        self.model = model
        self.registry = registry or build_default_tool_registry()
        self.config = config or AgentLoopConfig()
        self.executor = ToolExecutor(self.registry, max_workers=self.config.max_workers)

    def run(
        self,
        ctx: ToolContext,
        question: str,
        *,
        catalog: list[dict],
        server_time_cst: str,
        knowledge_at_cst: str | None = None,
        recent_turns: list[dict] | None = None,
        rolling_summary: dict | None = None,
        active_projects: list[dict] | None = None,
        named_projects: list[dict] | None = None,
        confirmed_projects: list[dict] | None = None,
        pending_question: str | None = None,
        pending_clarify_turns: list[dict] | None = None,
        scope_reset_reason: str | None = None,
        summary_refs: dict | None = None,
        history_refs: dict | list[dict] | None = None,
        evidence_mode: Literal["governed", "records"] = "records",
        extra_instructions: str | None = None,
        allowed_tool_names: set[str] | None = None,
        on_event: Callable[[str, dict], None] | None = None,
        http_client=None,
        partial_stats: dict[str, Any] | None = None,
    ) -> AgentLoopResult:
        ctx.raise_if_cancelled()
        system_prompt = _build_system_prompt(
            catalog=catalog,
            server_time_cst=server_time_cst,
            knowledge_at_cst=knowledge_at_cst,
            max_catalog_items=ctx.runtime_config.max_catalog_items,
            recent_turns=recent_turns,
            rolling_summary=rolling_summary,
            active_projects=active_projects,
            named_projects=named_projects,
            confirmed_projects=confirmed_projects,
            pending_question=pending_question,
            pending_clarify_turns=pending_clarify_turns,
            scope_reset_reason=scope_reset_reason,
            evidence_mode=evidence_mode,
            skill_registry=ctx.skill_registry,
            extra_instructions=extra_instructions,
        )
        # Keep messages strictly to [system, user(current_question)] so historical turns never
        # create tool-less (user, assistant) few-shot demonstrations that induce tool skipping.
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]

        signature_counts: Counter[str] = Counter()
        tool_error_counts: Counter[str] = Counter()
        tool_trace: list[dict[str, Any]] = partial_stats["tool_trace"] if partial_stats is not None else []
        processing_steps: list[dict[str, Any]] = partial_stats["processing_steps"] if partial_stats is not None else []
        usage: dict[str, int] = partial_stats["usage"] if partial_stats is not None else {}
        llm_calls = 0
        consecutive_empty_steps = 0
        final_text = ""
        stop_reason = "completed"
        steps_taken = 0
        reading_emitted = False
        terminal_event: dict[str, Any] | None = None
        direct_tool_answers: list[str] = []
        grounding_guard_fired = False
        citation_repair_fired = False

        def emit_progress(step_data: dict[str, Any]) -> None:
            if on_event is not None:
                on_event("progress", step_data)

        def _has_grounding_call() -> bool:
            return any(
                t["ok"]
                and (spec := self.registry.get(t["tool_name"])) is not None
                and spec.satisfies_grounding
                for t in tool_trace
            )

        def _has_direct_answer_tool() -> bool:
            return any(
                t["ok"]
                and (spec := self.registry.get(t["tool_name"])) is not None
                and spec.direct_answer_capable
                for t in tool_trace
            )

        for step in range(1, self.config.max_steps + 1):
            ctx.raise_if_cancelled()
            # R3: Re-verify live ACL visibility of all accumulated evidence, memory, governance,
            # rolling_summary, and recent_turns history_refs BEFORE every LLM request so mid-turn
            # revocation immediately aborts before model invocation.
            ctx.verify_live_context(summary_refs=summary_refs, history_refs=history_refs)
            steps_taken = step
            if usage.get("total_tokens", 0) >= self.config.max_total_tokens:
                stop_reason = "token_budget"
                break

            has_grounding = _has_grounding_call()
            step_tools = self.registry.to_openai_tools(
                ctx,
                allowed_names=allowed_tool_names,
                has_prior_tool_calls=has_grounding,
            )
            # Protocol-first Step 1 enforcement: force a tool call (either knowledge retrieval or
            # an explicit terminal control tool) until at least one grounding tool has run.
            requested_choice = "required" if (not has_grounding and step_tools) else "auto"
            try:
                result = self.model.complete_with_tools(
                    "agent_loop",
                    messages,
                    tools=step_tools,
                    tool_choice=requested_choice,
                    max_tokens=self.config.max_output_tokens,
                    cancel_token=ctx.cancel_token,
                    client=http_client,
                )
            except (ModelRequestError, StoreError):
                if requested_choice == "required":
                    # Graceful fallback if a specific OpenAI-compatible gateway rejects tool_choice="required".
                    result = self.model.complete_with_tools(
                        "agent_loop",
                        messages,
                        tools=step_tools,
                        tool_choice="auto",
                        max_tokens=self.config.max_output_tokens,
                        cancel_token=ctx.cancel_token,
                        client=http_client,
                    )
                else:
                    raise
            llm_calls += 1
            if partial_stats is not None:
                partial_stats["calls"] = llm_calls
            _merge_usage(usage, result.usage)
            ctx.raise_if_cancelled()

            if not result.tool_calls:
                # Structural protocol guard (zero regexes): never skip grounding tools when tools are declared.
                if not has_grounding and step_tools:
                    if not grounding_guard_fired and step < self.config.max_steps:
                        grounding_guard_fired = True
                        # Persist in backend audit steps (not emitted to user SSE stream; frontend also hides it).
                        processing_steps.append({
                            "stage": "grounding_guard",
                            "status": "triggered",
                            "step": step,
                            "reason": "zero_tool_step1_reply",
                        })
                        messages.append({
                            "role": "user",
                            "content": (
                                "【系统协议校验】请使用已声明的工具响应本轮请求："
                                "纯寒暄/致谢/取消请调用 reply_conversational；"
                                "缺项目范围或时间含糊请调用 ask_clarification；"
                                "其余业务查询必须先调用检索/查询工具获取实时证据，严禁直接作答。"
                            ),
                        })
                        continue
                    final_text = "当前授权范围内未找到足够依据回答该问题。"
                    stop_reason = "grounding_guard_blocked"
                    break
                # R1: One-shot citation repair when knowledge evidence was retrieved but model omitted [E#] tags.
                candidate_text = result.content or ""
                if (
                    candidate_text.strip()
                    and ctx.evidence_pool
                    and not _has_direct_answer_tool()
                    and not citation_repair_fired
                    and step < self.config.max_steps
                ):
                    _, cand_cids, _ = _extract_grounded_parts(
                        candidate_text, ctx.evidence_pool, ctx.ref_to_chunk_id
                    )
                    if not cand_cids:
                        citation_repair_fired = True
                        messages.append(_assistant_tool_message(result))
                        messages.append({
                            "role": "user",
                            "content": (
                                "【引用校验】您的答复缺少有效的证据短编号（如 [E1]、[E2]）。"
                                "请仅为上述真实证据直接支持的每条结论补齐句末 [E#] 引用；"
                                "若授权证据不足以回答问题，请调用 report_insufficient_evidence 明确说明缺失依据，严禁编造。"
                            ),
                        })
                        continue
                final_text = candidate_text
                stop_reason = "length_limit" if result.finish_reason == "length" else "completed"
                break

            # Spin / duplicate tool-call loop protection before executing repeated calls.
            incoming_sigs = [canonical_args_signature(tc.name, tc.arguments) for tc in result.tool_calls]
            all_duplicates = all(signature_counts[sig] >= 1 for sig in incoming_sigs)
            any_excessive = any(signature_counts[sig] + 1 > self.config.max_duplicate_calls for sig in incoming_sigs)
            if all_duplicates or any_excessive:
                stop_reason = "duplicate_tool_loop"
                break

            messages.append(_assistant_tool_message(result))

            # Emit running events only for user-visible tools (keep internal control/skill tools in tool_trace).
            for tc in result.tool_calls:
                spec = self.registry.get(tc.name)
                if spec is None or spec.user_visible:
                    emit_progress({
                        "stage": f"tool:{tc.name}",
                        "status": "running",
                        "tool_name": tc.name,
                        "step": step,
                    })

            records = self.executor.execute_batch(result.tool_calls, ctx, allowed_names=allowed_tool_names)
            step_new_evidence = 0
            any_retryable_fix = False
            for rec in records:
                signature_counts[rec.canonical_args_hash] += 1
                step_new_evidence += rec.new_evidence_count
                spec = self.registry.get(rec.tool_name)
                if rec.ok:
                    tool_error_counts[rec.tool_name] = 0
                    if spec is not None and spec.terminal_status is not None:
                        try:
                            obs_payload = json.loads(rec.observation_text)
                        except ValueError:
                            obs_payload = {}
                        if isinstance(obs_payload, dict) and obs_payload.get("terminal"):
                            terminal_event = {"status": spec.terminal_status, **obs_payload}
                    if (
                        spec is not None
                        and spec.direct_answer_capable
                        and rec.structured_answer
                        and rec.structured_answer not in direct_tool_answers
                    ):
                        direct_tool_answers.append(rec.structured_answer)
                else:
                    tool_error_counts[rec.tool_name] += 1
                    if rec.retryable and tool_error_counts[rec.tool_name] <= 2:
                        any_retryable_fix = True

                trace_entry = {"step": step, **rec.to_trace_dict()}
                tool_trace.append(trace_entry)
                if spec is None or spec.user_visible:
                    step_event = {
                        "stage": f"tool:{rec.tool_name}",
                        "status": "completed" if rec.ok else "failed",
                        "tool_name": rec.tool_name,
                        "step": step,
                        "ok": rec.ok,
                        "elapsed_ms": round(rec.elapsed_ms, 1),
                        "evidence_count": rec.new_evidence_count,
                        **({"error_code": rec.error_code} if rec.error_code else {}),
                    }
                    processing_steps.append(step_event)
                    emit_progress(step_event)

                obs_content = rec.observation_text
                if not rec.ok and tool_error_counts[rec.tool_name] >= 2:
                    obs_content = json.dumps({
                        "ok": False,
                        "error_code": rec.error_code,
                        "error": f"工具 {rec.tool_name} 已连续失败 {tool_error_counts[rec.tool_name]} 次，请勿继续重复调用，改用其他工具或基于现有证据收敛作答。",
                        "retryable": False,
                    }, ensure_ascii=False)
                messages.append({
                    "role": "tool",
                    "tool_call_id": rec.tool_call_id,
                    "content": obs_content,
                })

            if terminal_event is not None:
                final_text = str(terminal_event.get("message") or "")
                stop_reason = f"terminal:{terminal_event['status']}"
                break

            if not reading_emitted and ctx.evidence_pool:
                reading_emitted = True
                source_ids = list(dict.fromkeys(
                    ev["source_id"] for ev in ctx.evidence_pool.values() if ev.get("source_id")
                ))[:4]
                if source_ids:
                    processing_steps.append({
                        "stage": "reading_sources",
                        "status": "completed",
                        "source_ids": source_ids,
                    })
                    if on_event is not None:
                        on_event("reading", {"source_ids": source_ids})

            if step_new_evidence == 0 and not any_retryable_fix:
                consecutive_empty_steps += 1
                if consecutive_empty_steps >= self.config.max_consecutive_empty_steps:
                    stop_reason = "no_new_evidence"
                    break
            else:
                consecutive_empty_steps = 0
        else:
            stop_reason = "max_steps"

        # Force Finalize when loop exited due to budget / spin protection without a final text reply.
        # Expose ONLY terminal control tools (zero retrieval tools) so the model cannot spin again
        # yet can still cleanly declare insufficient_evidence / pending_confirmation via protocol.
        if (
            not final_text.strip()
            and terminal_event is None
            and stop_reason not in ("completed", "grounding_guard_blocked")
        ):
            ctx.raise_if_cancelled()
            # R3: Also enforce live ACL re-verification (including recent history_refs) before Force Finalize.
            ctx.verify_live_context(summary_refs=summary_refs, history_refs=history_refs)
            has_grounding = _has_grounding_call()
            terminal_specs = [
                spec
                for spec in self.registry.list_specs(
                    ctx,
                    allowed_names=allowed_tool_names,
                    has_prior_tool_calls=has_grounding,
                )
                if spec.terminal_status is not None
            ]
            terminal_names = {spec.name for spec in terminal_specs}
            finalize_tools = [spec.to_openai_tool() for spec in terminal_specs] or None
            messages.append({
                "role": "user",
                "content": (
                    f"已触发循环保护（{stop_reason}），请立即停止继续检索。"
                    "若上述已获取的真实证据足以回答问题，请直接输出带 [E1]/[E2] 引用的最终答复；"
                    "若授权范围内确实证据不足无法回答，请调用 report_insufficient_evidence 明确说明缺失依据，不要编造。"
                ),
            })
            final_turn = self.model.complete_with_tools(
                "agent_finalize",
                messages,
                tools=finalize_tools,
                tool_choice="auto",
                max_tokens=self.config.max_output_tokens,
                cancel_token=ctx.cancel_token,
                client=http_client,
            )
            llm_calls += 1
            if partial_stats is not None:
                partial_stats["calls"] = llm_calls
            _merge_usage(usage, final_turn.usage)
            if final_turn.tool_calls and terminal_names:
                allowed_final_calls = [tc for tc in final_turn.tool_calls if tc.name in terminal_names]
                if allowed_final_calls:
                    f_records = self.executor.execute_batch(allowed_final_calls, ctx, allowed_names=terminal_names)
                    for rec in f_records:
                        spec = self.registry.get(rec.tool_name)
                        tool_trace.append({"step": steps_taken + 1, **rec.to_trace_dict()})
                        if rec.ok and spec is not None and spec.terminal_status is not None:
                            try:
                                obs_payload = json.loads(rec.observation_text)
                            except ValueError:
                                obs_payload = {}
                            if isinstance(obs_payload, dict) and obs_payload.get("terminal"):
                                terminal_event = {"status": spec.terminal_status, **obs_payload}
                                final_text = str(terminal_event.get("message") or "")
            if not final_text.strip():
                final_text = final_turn.content or ""

        catalog_ids = {item["id"] for item in catalog if item.get("id")}
        answer, citation_ids, answer_parts = _extract_grounded_parts(
            final_text, ctx.evidence_pool, ctx.ref_to_chunk_id,
            internal_project_ids=catalog_ids,
        )
        # Merge explicit citation_refs from terminal tools (e.g. pending_confirmation) via whitelist.
        if terminal_event is not None and isinstance(terminal_event.get("citation_refs"), list):
            for raw_ref in terminal_event["citation_refs"]:
                cid = ctx.ref_to_chunk_id.get(raw_ref, raw_ref)
                if cid in ctx.evidence_pool and cid not in citation_ids:
                    citation_ids.append(cid)

        if terminal_event is not None:
            status: Literal["answered", "clarify", "insufficient_evidence", "conversational", "pending_confirmation"] = terminal_event["status"]
        elif stop_reason == "grounding_guard_blocked":
            status = "insufficient_evidence"
        else:
            status = self._classify_status(citation_ids, tool_trace, ctx, direct_tool_answers=direct_tool_answers)

        if status in ("clarify", "conversational", "insufficient_evidence"):
            citation_ids = []

        # R1 strictness:
        # 1) Never persist unverified model prose when downgraded to insufficient_evidence without an
        #    explicit report_insufficient_evidence terminal tool call.
        # 2) For zero-citation direct_answer_capable tools (e.g. governance queue/draft tools), bind the
        #    answer strictly to the tool's deterministic structured_answer — never accept free-form LLM
        #    prose that could smuggle ungrounded business assertions.
        # 3) For chunk-grounded answers, require verified citations on EVERY persisted part (never exempt
        #    an uncited first paragraph as a top conclusion; Chat._summarize derives top summaries strictly
        #    from citation-verified prose).
        if status == "insufficient_evidence" and terminal_event is None:
            answer = "当前授权范围内未找到足够依据回答该问题。"
            answer_parts = []
        elif status == "answered" and not citation_ids and terminal_event is None:
            if direct_tool_answers:
                answer = "\n\n".join(direct_tool_answers)
                answer_parts = [{"text": block, "citation_ids": []} for block in direct_tool_answers]
            else:
                status = "insufficient_evidence"
                answer = "当前授权范围内未找到足够依据回答该问题。"
                answer_parts = []
        elif status == "answered" and citation_ids and answer_parts:
            kept_parts = [part for part in answer_parts if part["citation_ids"]]
            if kept_parts and len(kept_parts) != len(answer_parts):
                answer_parts = kept_parts
                cited_points = [p for p in answer_parts if p.get("presentation_role") == "point"]
                if len(cited_points) < 2:
                    for p in answer_parts:
                        if p.get("presentation_role") == "point":
                            p.pop("presentation_role", None)
                answer = "\n\n".join(p["text"] for p in answer_parts)

        projects_touched = [] if status in ("clarify", "conversational") else self._collect_projects_touched(ctx, citation_ids)

        if not answer and status == "insufficient_evidence":
            answer = "当前授权范围内未找到足够依据回答该问题。"

        # Ensure persisted reading_sources prioritizes actually cited documents (up to 4)
        # and append a clean user-facing answer_generation milestone for answered turns.
        if ctx.evidence_pool:
            cited_source_ids = [
                ctx.evidence_pool[cid]["source_id"]
                for cid in citation_ids
                if cid in ctx.evidence_pool and ctx.evidence_pool[cid].get("source_id")
            ]
            all_source_ids = list(dict.fromkeys([
                *cited_source_ids,
                *(ev["source_id"] for ev in ctx.evidence_pool.values() if ev.get("source_id")),
            ]))[:4]
            if all_source_ids:
                existing_reading = next(
                    (s for s in processing_steps if s.get("stage") == "reading_sources"),
                    None,
                )
                if existing_reading is not None:
                    existing_reading["source_ids"] = all_source_ids
                else:
                    processing_steps.append({
                        "stage": "reading_sources",
                        "status": "completed",
                        "source_ids": all_source_ids,
                    })
        if status == "answered" and answer:
            gen_step = {"stage": "answer_generation", "status": "completed"}
            processing_steps.append(gen_step)
            emit_progress(gen_step)

        return AgentLoopResult(
            status=status,
            answer=answer,
            citation_ids=citation_ids,
            answer_parts=answer_parts,
            projects_touched=projects_touched,
            tool_trace=tool_trace,
            stop_reason=stop_reason,
            steps=steps_taken,
            llm_calls=llm_calls,
            usage=usage,
            evidence=list(ctx.evidence_pool.values()),
            retrieval=list(ctx.retrieval_traces),
            memory_sources=sorted(ctx.memory_sources),
            processing_steps=processing_steps,
            clarify_candidates=list((terminal_event or {}).get("candidate_project_ids") or ()),
            clarify_reason=str((terminal_event or {}).get("reason") or "scope_unresolved"),
            insufficient_project_ids=list((terminal_event or {}).get("project_ids") or ()) if status == "insufficient_evidence" else [],
            loaded_skills=list(ctx.loaded_skills),
            governance_refs=dict(ctx.governance_refs),
        )

    def _classify_status(
        self,
        citation_ids: list[str],
        tool_trace: list[dict[str, Any]],
        ctx: ToolContext,
        *,
        direct_tool_answers: list[str] | None = None,
    ) -> Literal["answered", "clarify", "insufficient_evidence", "conversational", "pending_confirmation"]:
        if not tool_trace and not ctx.evidence_pool:
            return "conversational"
        if citation_ids:
            return "answered"
        # Non-chunk structured tools may answer without document citations ONLY via their deterministic
        # structured_answer contract (never arbitrary unverified LLM prose).
        if direct_tool_answers:
            return "answered"
        return "insufficient_evidence"

    @staticmethod
    def _collect_projects_touched(ctx: ToolContext, citation_ids: list[str]) -> list[str]:
        projects: list[str] = []
        for trace in ctx.retrieval_traces:
            for pid in trace.get("project_ids") or ():
                if pid not in projects:
                    projects.append(pid)
        for cid in citation_ids:
            item = ctx.evidence_pool.get(cid)
            pid = item.get("project_id") if item else None
            if pid and pid != SHARED_PROJECT and pid not in projects:
                projects.append(pid)
        if len(projects) > 1 and SHARED_PROJECT in projects:
            projects = [p for p in projects if p != SHARED_PROJECT]
        return projects
