"""Bounded Tool-Calling Agent Loop with spin detection, force-finalize, and grounded citation extraction."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import os
import re
from typing import Any, Callable, Literal

from harness.backend.knowledge import iso_time
from harness.qa.providers import ChatModel, ToolCallItem, ToolTurnResult
from .cancellation import TurnCancelledError
from .executor import ToolExecutionRecord, ToolExecutor, canonical_args_signature
from .tools import ToolContext, ToolRegistry, build_default_tool_registry


_CITATION_TAG = re.compile(r"\[([A-Za-z0-9._:-]+:\d+)\]")
_CLARIFY_HINT = re.compile(r"(?:请确认|请问您问的是哪个项目|哪一个项目|请指定具体项目|请说明.*项目)")
_INSUFFICIENT_HINT = re.compile(r"(?:证据不足|未找到相关|暂无.*记录|无法确认|没有找到.*依据)")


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
    raw_text: str, evidence_pool: dict[str, dict]
) -> tuple[str, list[str], list[dict[str, Any]]]:
    """Validate every [chunk_id] against ctx.evidence_pool and produce clean prose + answer_parts."""
    known = set(evidence_pool.keys())
    all_citations: list[str] = []
    parts: list[dict[str, Any]] = []
    cleaned_paragraphs: list[str] = []

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", (raw_text or "").strip()) if p.strip()]
    for para in paragraphs:
        cited: list[str] = []
        for match in _CITATION_TAG.finditer(para):
            cid = match.group(1)
            if cid in known:
                if cid not in cited:
                    cited.append(cid)
                if cid not in all_citations:
                    all_citations.append(cid)
        # Strip valid and hallucinated [chunk_id] markers from displayed prose.
        clean_text = _CITATION_TAG.sub("", para)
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


def _build_system_prompt(
    *,
    catalog: list[dict],
    server_time_cst: str,
    knowledge_at_cst: str | None,
    rolling_summary: dict | None,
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
        "",
        "【执行规则】",
        "1. 纯寒暄/闲聊或无需查企业资料的问题，直接简短回复，不要调用工具。",
        "2. 若用户提到项目简称（如“618大促”对应“618大促上线”）或上下文已明确项目范围，直接锁定对应项目 ID 检索，不要反复反问；仅当确实存在多个候选且无法判断时才向用户澄清。",
        "3. 查证企业知识时，可在一轮内并行调用多个只读工具（例如跨项目对比并行查 search_knowledge，涉及规则变更/覆盖/依赖时并行查 lookup_entity_memory）。",
        "4. 若检索切片被截断、表格缺少表头或总计行，必须调用 read_source_section 按偏移补读完整表格或条款后再作答。",
        "5. 严守双时态治理标记：governance.status 为 'superseded' 或 'expired_ttl' 的片段属于历史失效口径，绝不可当作当前生效规则引用；若存在 'stale_recheck'，须明确指出受上游变更影响需复核。",
        "6. 事实与引用规范：回答中的每一条事实断言都必须在句末标注来自工具结果的精确引用标记 [chunk_id]（例如 [src_abc:1]）。严禁编造不存在的 chunk_id、数字或未证实的审批状态；若证据不足，诚实说明缺失内容。",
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
            extra_instructions=extra_instructions,
        )
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for turn in (recent_turns or [])[-4:]:
            q_text = (turn.get("question") or "").strip()
            a_text = (turn.get("answer") or "").strip()
            if q_text:
                messages.append({"role": "user", "content": q_text})
            if a_text:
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
        if not final_text.strip() and stop_reason != "completed":
            ctx.raise_if_cancelled()
            messages.append({
                "role": "user",
                "content": (
                    f"已触发循环保护（{stop_reason}），请立即停止调用工具，仅基于上述已获取的真实证据给出严谨、带 [chunk_id] 引用的最终答复；"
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

        answer, citation_ids, answer_parts = _extract_grounded_parts(final_text, ctx.evidence_pool)
        status = self._classify_status(answer, citation_ids, tool_trace, ctx)
        projects_touched = self._collect_projects_touched(ctx, citation_ids)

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
        )

    @staticmethod
    def _classify_status(
        answer: str,
        citation_ids: list[str],
        tool_trace: list[dict[str, Any]],
        ctx: ToolContext,
    ) -> Literal["answered", "clarify", "insufficient_evidence", "conversational"]:
        if not tool_trace and not ctx.evidence_pool:
            if _CLARIFY_HINT.search(answer):
                return "clarify"
            return "conversational"
        if citation_ids:
            return "answered"
        if _CLARIFY_HINT.search(answer):
            return "clarify"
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
        for cid in citation_ids:
            item = ctx.evidence_pool.get(cid)
            if item and item.get("project_id") and item["project_id"] not in projects:
                projects.append(item["project_id"])
        for trace in ctx.retrieval_traces:
            for pid in trace.get("project_ids") or ():
                if pid not in projects:
                    projects.append(pid)
        return projects
