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
from .tools import ToolContext, ToolRegistry, build_default_tool_registry


_CITATION_BRACKET = re.compile(r"\[([^\[\]\n]{1,120})\]")
_REF_TOKEN = re.compile(r"\bE(\d+)\b|([A-Za-z0-9._:-]+:\d+)")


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
    max_catalog_items: int = 40,
    recent_turns: list[dict] | None = None,
    rolling_summary: dict | None = None,
    active_projects: list[dict] | None = None,
    named_projects: list[dict] | None = None,
    confirmed_projects: list[dict] | None = None,
    pending_question: str | None = None,
    scope_reset_reason: str | None = None,
    evidence_mode: Literal["governed", "records"] = "records",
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

    lines = [
        "你是 SuperEmployee 企业知识问答与治理数字员工，运行在受严格权限、实时版本与引用约束的 Agent Harness 中。",
        f"当前时间（CST）：{server_time_cst}",
        f"当前证据模式：{evidence_mode}",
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
    if confirmed_projects:
        conf_desc = "、".join(f"{p['name']} (id={p['id']})" for p in confirmed_projects)
        lines.append(f"【本轮已确定锁定的目标项目】{conf_desc}（请严格仅在这些项目范围内检索作答）")
    elif named_projects:
        named_desc = "、".join(f"{p['name']} (id={p['id']})" for p in named_projects)
        lines.append(f"【本轮问句显式点名项目】{named_desc}")
    if pending_question:
        lines.append(f"【待澄清原始问题】上一轮正在等待用户明确项目以回答：{pending_question}")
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

    lines.extend([
        "",
        "【执行规则与协议】",
        "1. 只回答用户的**最新一条提问**，绝不重复回答历史已答问题。",
        "2. 显式终态协议（极其重要）：",
        "   - 纯寒暄、致谢、确认收到或放弃/取消提问（如“好的谢谢，我知道了”“算了先不查了”）：**直接调用 `reply_conversational` 结束本轮，严禁检索**；",
        "   - 缺少项目归属且无活跃范围、或历史时间表述含糊无法定位日期：**直接调用 `ask_clarification` 反问确认，禁止盲搜多个项目**；",
        "   - 检索后授权范围内确无足够依据回答用户问题：**必须调用 `report_insufficient_evidence` 说明缺失内容并传入实际目标 `project_ids`，严禁编造或强行拼凑答案**；",
        "   - 拿到充分实时证据可以准确作答时：直接以自然语言输出答复，并在**每条事实断言句末标注 `[E1]`、`[E2]`**（精确复制证据卡片的 `ref` 字段）。",
        "3. 实时取证铁律：**凡是涉及任何具体数字、条款、指标、评分、流程、状态或规则的实质提问，本轮必须先调用检索/查询工具获取实时证据**，严禁跳过工具凭记忆、常识或历史摘要直接作答。",
        "4. 项目范围定位：",
        "   - 若【本轮已确定锁定的目标项目】已给出，严格仅检索这些 project_id；",
        "   - 若【本轮问句显式点名项目】已给出，或问句包含明确业务对象、专项简称或别称（请对照目录中的正式名与别称），**直接锁定最匹配的项目检索，不要多余反问**；若在该专项内未找到所需规定，直接调用 `report_insufficient_evidence` 说明缺失，**不要盲目扩搜其他无关项目**；",
        "   - 若有【待澄清原始问题】且本轮用户给出了项目名（单选或多选对比），直接将项目名与原始问题合并检索并作答；",
        "   - 若有【当前会话活跃项目范围】且用户使用代词追问（如“那这个方案里”“同一套标准里”），默认沿用当前活跃项目检索；",
        "   - **只检索本轮新问题真正涉及的项目**：仅当本轮明确要求同时对比/汇总多个项目时，才并行检索多个项目；若本轮切换或新增项目后，具体提问只针对新项目（即使口头提到“范围再加上某项目”或“前一个先放一边”），**仅检索新项目，严禁重复检索上一轮旧项目**。",
        "5. 历史时点查询：若问句明确要求查某一具体历史日期/时点的生效口径（如“截至 2025年3月1日”），向 `search_knowledge` / `lookup_entity_memory` 传入 `as_of` 参数（ISO 8601）；若问句询问历史时点但时间表述含糊无法落到具体日期，调用 `ask_clarification(reason='time_unresolved', ...)`。",
        "6. 实时权威口径与审核状态铁律：",
        "   - 优先采信已生效正式发布（含 `rule_publication` 且 `rule_effective_status='effective_at_requested_time'`）与已核验 Owner 决策（`change_evidence.kind='owner_decision'` 且 `owner_verified=true`）；若 `rule_effective_status='scheduled_for_requested_time'`，须说明该版本尚未到生效时间；",
        "   - `governance.status` 为 `superseded` / `expired_ttl` 或 `event_state='superseded'` 的片段属于已失效旧口径，**严禁当作现行规则引用**；存在 `replacement_refs` / `resolved_by_ref` 时以最新替代证据为准；`stale_recheck` 须明确指出受上游变更影响需复核；",
        "   - `team_reviews` 中 `status='pending'` 或 `source_review_state='unclassified_chat'` 的群聊/变更属于**尚未通过审核生效的内容**，不可冒充现行正式规则；`status='rejected'` 已被团队否决，**不可采信**。",
        "7. 查证技巧：可在一轮内并行调用只读工具（跨项目对比并行查 `search_knowledge`，涉及规则覆盖/因果依赖时并行查 `lookup_entity_memory`）；若切片截断表格或条款，调用 `read_source_section` 按偏移补读完整内容。",
    ])
    if evidence_mode == "governed":
        lines.append(
            "8. [governed 严格治理模式] 若检索到阻塞性的未决规则变更（`change_evidence.kind='suspected_rule_change'` 且无 `event_state='superseded'`）与现行口径冲突，调用 `report_pending_confirmation` 给出冲突双方依据，绝不擅自替团队拍板。"
        )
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
        named_projects: list[dict] | None = None,
        confirmed_projects: list[dict] | None = None,
        pending_question: str | None = None,
        scope_reset_reason: str | None = None,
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
            scope_reset_reason=scope_reset_reason,
            evidence_mode=evidence_mode,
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
        grounding_guard_fired = False

        def emit_progress(step_data: dict[str, Any]) -> None:
            if on_event is not None:
                on_event("progress", step_data)

        for step in range(1, self.config.max_steps + 1):
            ctx.raise_if_cancelled()
            steps_taken = step
            if usage.get("total_tokens", 0) >= self.config.max_total_tokens:
                stop_reason = "token_budget"
                break

            has_prior_calls = bool(tool_trace)
            step_tools = self.registry.to_openai_tools(
                ctx,
                allowed_names=allowed_tool_names,
                has_prior_tool_calls=has_prior_calls,
            )
            # Protocol-first Step 1 enforcement: force a tool call (either knowledge retrieval or
            # an explicit terminal control tool) so zero-tool factual fabrication is impossible.
            requested_choice = "required" if (not has_prior_calls and step_tools) else "auto"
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
                # Structural protocol guard (zero regexes): Step 1 must never skip all tools
                # when tools are declared (fallback if a provider ignored tool_choice="required").
                if not tool_trace and step_tools:
                    if not grounding_guard_fired and step < self.config.max_steps:
                        grounding_guard_fired = True
                        guard_event = {
                            "stage": "grounding_guard",
                            "status": "triggered",
                            "step": step,
                            "reason": "zero_tool_step1_reply",
                        }
                        processing_steps.append(guard_event)
                        emit_progress(guard_event)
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
                    final_text = "当前未能从授权知识库检索到可验证的实时证据，请明确项目范围后重试。"
                    stop_reason = "grounding_guard_blocked"
                    break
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

            if terminal_event is not None:
                final_text = str(terminal_event.get("message") or "")
                stop_reason = f"terminal:{terminal_event['status']}"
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
        if (
            not final_text.strip()
            and terminal_event is None
            and stop_reason not in ("completed", "grounding_guard_blocked")
        ):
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
        # Merge explicit citation_refs from terminal tools (e.g. pending_confirmation) via whitelist.
        if terminal_event is not None and isinstance(terminal_event.get("citation_refs"), list):
            for raw_ref in terminal_event["citation_refs"]:
                cid = ctx.ref_to_chunk_id.get(raw_ref, raw_ref)
                if cid in ctx.evidence_pool and cid not in citation_ids:
                    citation_ids.append(cid)

        if (
            terminal_event is None
            and stop_reason != "grounding_guard_blocked"
            and not citation_ids
            and ctx.evidence_pool
        ):
            fallback_cids = _fallback_ground_citations(answer, ctx.evidence_pool)
            if fallback_cids:
                citation_ids = fallback_cids
                if answer_parts:
                    answer_parts[-1]["citation_ids"] = list(fallback_cids)

        if terminal_event is not None:
            status: Literal["answered", "clarify", "insufficient_evidence", "conversational", "pending_confirmation"] = terminal_event["status"]
        elif stop_reason == "grounding_guard_blocked":
            status = "insufficient_evidence"
        else:
            status = self._classify_status(citation_ids, tool_trace, ctx)

        if status in ("clarify", "conversational", "insufficient_evidence"):
            citation_ids = []
        projects_touched = [] if status in ("clarify", "conversational") else self._collect_projects_touched(ctx, citation_ids)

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
            clarify_candidates=list((terminal_event or {}).get("candidate_project_ids") or ()),
            clarify_reason=str((terminal_event or {}).get("reason") or "scope_unresolved"),
            insufficient_project_ids=list((terminal_event or {}).get("project_ids") or ()) if status == "insufficient_evidence" else [],
            governance_refs=dict(ctx.governance_refs),
        )

    def _classify_status(
        self,
        citation_ids: list[str],
        tool_trace: list[dict[str, Any]],
        ctx: ToolContext,
    ) -> Literal["answered", "clarify", "insufficient_evidence", "conversational", "pending_confirmation"]:
        if not tool_trace and not ctx.evidence_pool:
            return "conversational"
        if citation_ids:
            return "answered"
        # Non-chunk structured tools declare direct_answer_capable=True on ToolSpec (zero hardcoded names).
        if any(
            t["ok"]
            and (spec := self.registry.get(t["tool_name"])) is not None
            and spec.direct_answer_capable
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
