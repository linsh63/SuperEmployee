"""Bounded Tool-Calling Agent Loop with spin detection, force-finalize, and grounded citation extraction."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import os
import re
from typing import Any, Callable, Literal

from harness.backend.knowledge import iso_time
from harness.backend.store import SHARED_PROJECT
from harness.qa.providers import ChatModel, ToolCallItem, ToolTurnResult
from .cancellation import TurnCancelledError
from .executor import ToolExecutionRecord, ToolExecutor, canonical_args_signature
from .tools import ToolContext, ToolRegistry, build_default_tool_registry


_CITATION_BRACKET = re.compile(r"\[([^\[\]\n]{1,120})\]")
_REF_TOKEN = re.compile(r"\bE(\d+)\b|([A-Za-z0-9._:-]+:\d+)")
_CLARIFY_HINT = re.compile(
    r"(?:请确认|请问您.*哪|哪一个项目|哪几个项目|请指定具体项目|请说明.*项目|先跟您确认|你指的是.*哪|方便的话请告诉我.*哪|您看是指以下哪)"
)
_INSUFFICIENT_HINT = re.compile(
    r"(?:证据不足|未找到(?:相关|对应|任何|关于)|没有找到(?:相关|对应|任何|关于)|暂无.*记录|无法确认|无法给出结论|未查到|不包含.*信息)"
)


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
    status: Literal["answered", "clarify", "insufficient_evidence", "conversational"]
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


def _extract_grounded_parts(
    raw_text: str,
    evidence_pool: dict[str, dict],
    ref_to_chunk_id: dict[str, str] | None = None,
) -> tuple[str, list[str], list[dict[str, Any]]]:
    """Validate [E1] aliases and [chunk_id] tags against evidence_pool and produce clean prose + answer_parts."""
    known = set(evidence_pool.keys())
    ref_map = ref_to_chunk_id or {}
    all_citations: list[str] = []
    parts: list[dict[str, Any]] = []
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

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", (raw_text or "").strip()) if p.strip()]
    for para in paragraphs:
        cited: list[str] = []
        clean_text = _CITATION_BRACKET.sub(lambda m: _resolve_bracket(m, cited), para)
        clean_text = re.sub(r"[ \t]{2,}", " ", clean_text).strip()
        clean_text = re.sub(r"\s+([。！？，；：.,;:])", r"\1", clean_text)
        if not clean_text:
            continue
        cleaned_paragraphs.append(clean_text)
        parts.append({"text": clean_text, "citation_ids": cited})

    final_answer = "\n\n".join(cleaned_paragraphs)
    if parts and len(parts) > 1 and not parts[0]["citation_ids"]:
        parts[0]["presentation_role"] = "conclusion"
    return final_answer, all_citations, parts


def _fallback_ground_citations(answer: str, evidence_pool: dict[str, dict], limit: int = 3) -> list[str]:
    """Deterministic fallback grounding when a grounded answer omits inline [E1] tags."""
    if not answer or not evidence_pool:
        return []
    ans_nums = set(re.findall(r"\d+(?:\.\d+)?%?", answer))
    ans_cjk = {w[i:i + 2] for w in re.findall(r"[\u4e00-\u9fff]+", answer) for i in range(max(0, len(w) - 1))}
    ans_en = {w.casefold() for w in re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", answer)}
    scored: list[tuple[int, str]] = []
    for cid, item in evidence_pool.items():
        text = item.get("text") or ""
        if not text:
            continue
        gov = item.get("governance") or {}
        if gov.get("status") in {"superseded", "expired_ttl"}:
            continue
        ev_nums = set(re.findall(r"\d+(?:\.\d+)?%?", text))
        ev_cjk = {w[i:i + 2] for w in re.findall(r"[\u4e00-\u9fff]+", text) for i in range(max(0, len(w) - 1))}
        ev_en = {w.casefold() for w in re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", text)}
        score = 4 * len(ans_nums & ev_nums) + 3 * len(ans_en & ev_en) + len(ans_cjk & ev_cjk)
        if score >= 6:
            scored.append((score, cid))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [cid for _, cid in scored[:limit]]


def _build_system_prompt(
    *,
    catalog: list[dict],
    server_time_cst: str,
    knowledge_at_cst: str | None,
    rolling_summary: dict | None,
    active_projects: list[dict] | None = None,
    pending_question: str | None = None,
    scope_reset_reason: str | None = None,
    extra_instructions: str | None = None,
) -> str:
    catalog_lines = [
        f"- {item['name']} (id={item['id']}, role={item.get('role', 'member')})"
        for item in catalog[:40]
    ]
    catalog_block = "\n".join(catalog_lines) if catalog_lines else "（暂无已授权项目，可先调用 list_authorized_projects 确认）"
    if len(catalog) > 40:
        catalog_block += f"\n（共 {len(catalog)} 个项目，以上为前 40 个，可用 list_authorized_projects 按关键词检索）"

    lines = [
        "你是 SuperEmployee 企业知识问答与治理数字员工，运行在受严格权限与引用约束的 Agent Harness 中。",
        f"当前时间（CST）：{server_time_cst}",
    ]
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
    if pending_question:
        lines.append(f"【待澄清原始问题】上一轮正在等待用户明确项目以回答：{pending_question}")
    if scope_reset_reason:
        lines.append(f"【权限状态提示】此前会话关联项目的访问权限已变更或撤销（{scope_reset_reason}），严禁沿用或复述任何无权项目的历史内容。")

    lines.extend([
        "",
        "【执行规则】",
        "1. 只回答用户的**最新一条提问**，绝不重复回答之前已经回答过的历史问题。",
        "2. 纯寒暄、致谢、确认收到或放弃提问（如“好的谢谢”“我知道了”“算了先不查了”）：**严禁调用任何工具**，直接一句简短礼貌回复即可。",
        "3. 项目范围定位（极其重要）：",
        "   - 若问句包含明确业务对象、专项简称或领域词（例如“法务合同合规专项”→商业合同审批、印章与风控合规专项，“供应商/采购寻源投标”→供应商准入与年度考核专项，“618专项”→年中618促销与用户运营专项），**直接锁定最匹配的单个 project_id 检索，不要多余反问**；",
        "   - 若有【待澄清原始问题】且本轮用户给出了项目名（单选或多选对比），直接将项目名与原始问题合并检索并作答；",
        "   - 若有【当前会话活跃项目范围】且用户使用代词追问（如“那这个方案里”“同一套标准里”），默认沿用当前活跃项目检索；",
        "   - **只检索本轮新问题真正涉及的项目**：若本轮问题明确要求同时对比/汇总多个项目，才并行检索这些项目；若本轮切换或新增项目后，具体提问只针对新项目（即使口头提到“范围再加上某项目”或“前一个先放一边”），**仅检索新项目，严禁重复检索上一轮已回答过的旧项目**；",
        "   - 仅当问句是无明确项目归属的泛指（如“咱们这边广告投放预算总共批了多少？”）、且当前会话**尚未锁定活跃项目**、授权目录中多个项目同样可能命中时，**禁止挨个项目盲搜**，必须调用 `ask_clarification` 工具列出 2-4 个候选项目向用户确认。",
        "4. 查证企业知识时，可在一轮内并行调用只读工具（例如跨项目对比并行查 search_knowledge，涉及规则变更/覆盖/依赖时并行查 lookup_entity_memory）；若切片截断表格或条款，调用 read_source_section 按偏移补读完整内容。",
        "5. 严守双时态治理标记：governance.status 为 'superseded' 或 'expired_ttl' 的片段属于历史失效口径，绝不可当作当前生效规则引用；若存在 'stale_recheck'，须明确指出受上游变更影响需复核。",
        "6. 事实与引用规范（极其重要）：回答中**每一条事实断言句末都必须标注简短引用标记 `[E1]`、`[E2]`**（精确复制工具返回证据卡片中的 `ref` 字段）。严禁编造不存在的编号、数字或未证实的审批状态；若授权范围内确实找不到依据，直接明确说明“未找到相关规定/证据不足”及缺失内容。",
    ])
    if rolling_summary and rolling_summary.get("text"):
        lines.extend(["", "【本会话早期摘要（仅供衔接上下文，事实仍须以实时检索证据为准）】", rolling_summary["text"]])
    if extra_instructions:
        lines.extend(["", extra_instructions.strip()])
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
        pending_question: str | None = None,
        scope_reset_reason: str | None = None,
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
            rolling_summary=rolling_summary,
            active_projects=active_projects,
            pending_question=pending_question,
            scope_reset_reason=scope_reset_reason,
            extra_instructions=extra_instructions,
        )
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for turn in (recent_turns or [])[-4:]:
            q_text = (turn.get("question") or "").strip()
            a_text = (turn.get("answer") or "").strip()
            if not q_text:
                continue
            messages.append({"role": "user", "content": q_text})
            # Always pair every historical user turn with an assistant reply so the model
            # never mistakes answered history turns for pending unanswered questions.
            if not a_text:
                turn_status = turn.get("status") or "answered"
                a_text = "（上一轮未能找到足够依据，已向用户说明。）" if turn_status == "insufficient_evidence" else "（上一轮已回复。）"
            messages.append({"role": "assistant", "content": a_text[:600]})
        messages.append({"role": "user", "content": question})

        openai_tools = self.registry.to_openai_tools(ctx, allowed_names=allowed_tool_names)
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
        explicit_clarify: dict[str, Any] | None = None

        def emit_progress(step_data: dict[str, Any]) -> None:
            if on_event is not None:
                on_event("progress", step_data)

        for step in range(1, self.config.max_steps + 1):
            ctx.raise_if_cancelled()
            steps_taken = step
            if usage.get("total_tokens", 0) >= self.config.max_total_tokens:
                stop_reason = "token_budget"
                break

            result = self.model.complete_with_tools(
                "agent_loop",
                messages,
                tools=openai_tools,
                tool_choice="auto",
                max_tokens=self.config.max_output_tokens,
                cancel_token=ctx.cancel_token,
                client=http_client,
            )
            llm_calls += 1
            if partial_stats is not None:
                partial_stats["calls"] = llm_calls
            _merge_usage(usage, result.usage)
            ctx.raise_if_cancelled()

            if not result.tool_calls:
                final_text = result.content or ""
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

            # Emit running events for frontend visibility.
            for tc in result.tool_calls:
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
                if rec.ok:
                    tool_error_counts[rec.tool_name] = 0
                    if rec.tool_name == "ask_clarification":
                        try:
                            c_obs = json.loads(rec.observation_text)
                        except ValueError:
                            c_obs = {}
                        if isinstance(c_obs, dict) and c_obs.get("clarify"):
                            explicit_clarify = c_obs
                else:
                    tool_error_counts[rec.tool_name] += 1
                    if rec.retryable and tool_error_counts[rec.tool_name] <= 2:
                        any_retryable_fix = True

                trace_entry = {"step": step, **rec.to_trace_dict()}
                tool_trace.append(trace_entry)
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

            if explicit_clarify is not None:
                final_text = str(explicit_clarify.get("message") or "")
                stop_reason = "clarify"
                break

            if not reading_emitted and ctx.evidence_pool and on_event is not None:
                reading_emitted = True
                source_ids = list(dict.fromkeys(ev["source_id"] for ev in ctx.evidence_pool.values() if ev.get("source_id")))
                if source_ids:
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
        if not final_text.strip() and stop_reason not in ("completed", "clarify"):
            ctx.raise_if_cancelled()
            messages.append({
                "role": "user",
                "content": (
                    f"已触发循环保护（{stop_reason}），请立即停止调用工具，仅基于上述已获取的真实证据给出严谨、带 [E1]/[E2] 引用的最终答复；"
                    "若证据不足请明确说明缺失内容，不要编造。"
                ),
            })
            final_turn = self.model.complete_with_tools(
                "agent_finalize",
                messages,
                tools=None,
                max_tokens=self.config.max_output_tokens,
                cancel_token=ctx.cancel_token,
                client=http_client,
            )
            llm_calls += 1
            if partial_stats is not None:
                partial_stats["calls"] = llm_calls
            _merge_usage(usage, final_turn.usage)
            final_text = final_turn.content or ""

        answer, citation_ids, answer_parts = _extract_grounded_parts(
            final_text, ctx.evidence_pool, ctx.ref_to_chunk_id
        )
        lead_text = re.split(r"\n{2,}", answer, maxsplit=1)[0] if answer else ""
        if (
            explicit_clarify is None
            and not citation_ids
            and ctx.evidence_pool
            and not _CLARIFY_HINT.search(answer)
            and not _INSUFFICIENT_HINT.search(lead_text)
        ):
            fallback_cids = _fallback_ground_citations(answer, ctx.evidence_pool)
            if fallback_cids:
                citation_ids = fallback_cids
                if answer_parts:
                    answer_parts[-1]["citation_ids"] = list(fallback_cids)
        status = (
            "clarify"
            if explicit_clarify is not None
            else self._classify_status(answer, citation_ids, tool_trace, ctx)
        )
        if status in ("clarify", "insufficient_evidence") and not ctx.evidence_pool:
            citation_ids = []
        elif status == "insufficient_evidence" and _INSUFFICIENT_HINT.search(lead_text):
            # When the lead conclusion explicitly reports missing evidence, avoid presenting
            # tangential background chunks as positive citations.
            citation_ids = []
        projects_touched = [] if status == "clarify" else self._collect_projects_touched(ctx, citation_ids)

        if not answer and status == "insufficient_evidence":
            answer = "当前授权范围内未找到足够依据回答该问题。"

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
            clarify_candidates=list((explicit_clarify or {}).get("candidate_project_ids") or ()),
        )

    @staticmethod
    def _classify_status(
        answer: str,
        citation_ids: list[str],
        tool_trace: list[dict[str, Any]],
        ctx: ToolContext,
    ) -> Literal["answered", "clarify", "insufficient_evidence", "conversational"]:
        lead = re.split(r"\n{2,}", answer or "", maxsplit=1)[0]
        if not tool_trace and not ctx.evidence_pool:
            if _CLARIFY_HINT.search(answer):
                return "clarify"
            return "conversational"
        if _CLARIFY_HINT.search(answer) and not citation_ids:
            return "clarify"
        if _INSUFFICIENT_HINT.search(lead):
            return "insufficient_evidence"
        if citation_ids:
            return "answered"
        if _INSUFFICIENT_HINT.search(answer):
            return "insufficient_evidence"
        # Non-chunk structured tools (project list / entity memory / stale docs / draft proposal) can answer directly.
        if any(
            t["ok"] and t["tool_name"] in {
                "list_authorized_projects", "lookup_entity_memory", "list_stale_docs", "propose_doc_revision"
            }
            for t in tool_trace
        ):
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
