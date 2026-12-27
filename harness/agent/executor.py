"""Parallel-safe, ACL-verified, self-healing Tool Executor with cancellation propagation."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from hashlib import sha256
import json
import logging
from time import perf_counter
from typing import Sequence

from pydantic import ValidationError

from harness.backend.store import StoreError
from harness.qa.providers import ToolCallItem
from .cancellation import TurnCancelledError
from .tools import ToolContext, ToolRegistry, ToolResult, ToolSpec


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolExecutionRecord:
    tool_call_id: str
    tool_name: str
    arguments_raw: str
    canonical_args_hash: str
    ok: bool
    error_code: str | None
    retryable: bool
    parallel_batch_size: int
    elapsed_ms: float
    truncated: bool
    new_evidence_count: int
    observation_text: str

    def to_trace_dict(self) -> dict:
        return {
            "tool_call_id": self.tool_call_id,
            "tool_name": self.tool_name,
            "ok": self.ok,
            "error_code": self.error_code,
            "parallel_batch_size": self.parallel_batch_size,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "truncated": self.truncated,
            "new_evidence_count": self.new_evidence_count,
        }


def canonical_args_signature(tool_name: str, raw_arguments: str) -> str:
    """Compute a deterministic signature for duplicate / spin-loop detection."""
    try:
        parsed = json.loads(raw_arguments or "{}")
        normalized = json.dumps(parsed, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except ValueError:
        normalized = (raw_arguments or "").strip()
    return sha256(f"{tool_name}\0{normalized}".encode("utf-8")).hexdigest()[:16]


def _serialize_observation(result: ToolResult, max_chars: int) -> tuple[str, bool]:
    payload = result.to_payload()
    text = json.dumps(payload, ensure_ascii=False)
    if len(text) <= max_chars:
        return text, False
    preview_limit = max(256, max_chars - 240)
    wrapped = {
        "ok": result.ok,
        "truncated": True,
        "original_chars": len(text),
        "preview": text[:preview_limit],
        "hint": "工具输出超出长度上限已截断，请缩小查询范围或调用 read_source_section 分段读取。",
    }
    return json.dumps(wrapped, ensure_ascii=False), True


class ToolExecutor:
    """Dispatches read-only concurrency-safe tools in parallel and mutating tools serially."""

    def __init__(self, registry: ToolRegistry, *, max_workers: int = 4) -> None:
        self.registry = registry
        self.max_workers = max(1, int(max_workers))

    def execute_batch(
        self,
        tool_calls: Sequence[ToolCallItem],
        ctx: ToolContext,
        *,
        allowed_names: set[str] | None = None,
    ) -> list[ToolExecutionRecord]:
        ctx.raise_if_cancelled()
        if not tool_calls:
            return []

        results_by_index: dict[int, ToolExecutionRecord] = {}
        parallel_indices: list[int] = []
        serial_indices: list[int] = []

        for idx, call in enumerate(tool_calls):
            spec = self.registry.get(call.name)
            if spec is not None and spec.concurrency_safe and (allowed_names is None or spec.name in allowed_names):
                parallel_indices.append(idx)
            else:
                serial_indices.append(idx)

        # 1. Execute concurrency-safe read tools in parallel while tracking cancellation.
        if len(parallel_indices) == 1:
            idx = parallel_indices[0]
            results_by_index[idx] = self._execute_single(
                tool_calls[idx], ctx, allowed_names=allowed_names, parallel_batch_size=1
            )
        elif len(parallel_indices) > 1:
            self._run_parallel(tool_calls, parallel_indices, ctx, allowed_names, results_by_index)

        # 2. Execute write / side-effect / invalid tools strictly serially.
        for idx in serial_indices:
            ctx.raise_if_cancelled()
            results_by_index[idx] = self._execute_single(
                tool_calls[idx], ctx, allowed_names=allowed_names, parallel_batch_size=1
            )

        # 3. Restore strict original tool_calls order so tool_call_id mapping is exact.
        return [results_by_index[idx] for idx in range(len(tool_calls))]

    def _run_parallel(
        self,
        tool_calls: Sequence[ToolCallItem],
        indices: list[int],
        ctx: ToolContext,
        allowed_names: set[str] | None,
        out: dict[int, ToolExecutionRecord],
    ) -> None:
        batch_size = len(indices)
        pool = ThreadPoolExecutor(max_workers=min(self.max_workers, batch_size), thread_name_prefix="agent-tool")
        future_meta: dict[Future, tuple[int, ToolCallItem, float, float, object]] = {}
        detach_callbacks = []
        try:
            for idx in indices:
                ctx.raise_if_cancelled()
                call = tool_calls[idx]
                spec = self.registry.get(call.name)
                timeout_s = spec.timeout_s if spec is not None else 15.0
                if ctx.cancel_token is not None:
                    child_token, detach = ctx.cancel_token.child()
                    detach_callbacks.append(detach)
                    child_ctx = self._child_context(ctx, child_token)
                else:
                    child_token = None
                    child_ctx = ctx
                started = perf_counter()
                fut = pool.submit(
                    self._execute_single,
                    call,
                    child_ctx,
                    allowed_names=allowed_names,
                    parallel_batch_size=batch_size,
                )
                future_meta[fut] = (idx, call, started, timeout_s, child_token)

            pending = set(future_meta.keys())
            while pending:
                ctx.raise_if_cancelled()
                done, pending = wait(pending, timeout=0.05, return_when=FIRST_COMPLETED)
                for fut in done:
                    idx, call, _started, _timeout_s, _child_token = future_meta[fut]
                    try:
                        out[idx] = fut.result()
                    except TurnCancelledError:
                        raise
                    except Exception as error:
                        logger.warning("parallel tool failed name=%s err=%s", call.name, type(error).__name__)
                        out[idx] = self._error_record(
                            call,
                            ToolResult(ok=False, error_code="tool_failed", error_message="工具并发执行异常", retryable=True),
                            parallel_batch_size=batch_size,
                            elapsed_ms=0.0,
                        )
                # Enforce per-tool timeout without blocking cancellation.
                now = perf_counter()
                timed_out = []
                for fut in list(pending):
                    idx, call, started, timeout_s, child_token = future_meta[fut]
                    if now - started >= timeout_s:
                        timed_out.append(fut)
                        if child_token is not None:
                            child_token.cancel("tool_timeout")
                        fut.cancel()
                        out[idx] = self._error_record(
                            call,
                            ToolResult(
                                ok=False,
                                error_code="tool_timeout",
                                error_message=f"工具 {call.name} 执行超时（>{timeout_s:.1f}s），请缩小范围或换用其他方式。",
                                retryable=True,
                            ),
                            parallel_batch_size=batch_size,
                            elapsed_ms=(now - started) * 1000.0,
                        )
                pending -= set(timed_out)
        except TurnCancelledError:
            for fut, (_idx, _call, _started, _timeout_s, child_token) in future_meta.items():
                if child_token is not None:
                    child_token.cancel(ctx.cancel_token.reason if ctx.cancel_token else "cancelled")
                fut.cancel()
            raise
        finally:
            for detach in detach_callbacks:
                detach()
            # Do not block caller thread indefinitely if a cancelled/timed-out worker is unwinding.
            pool.shutdown(wait=False, cancel_futures=True)

    @staticmethod
    def _child_context(parent: ToolContext, child_token) -> ToolContext:
        return ToolContext(
            store=parent.store,
            retriever=parent.retriever,
            actor=parent.actor,
            snapshot=parent.snapshot,
            qa=parent.qa,
            team_id=parent.team_id,
            allowed_projects=parent.allowed_projects,
            role_ceiling=parent.role_ceiling,
            cancel_token=child_token,
            allow_write_tools=parent.allow_write_tools,
            evidence_pool=parent.evidence_pool,
            ref_to_chunk_id=parent.ref_to_chunk_id,
            chunk_id_to_ref=parent.chunk_id_to_ref,
            memory_sources=parent.memory_sources,
            retrieval_traces=parent.retrieval_traces,
            _lock=parent._lock,
        )

    def _execute_single(
        self,
        call: ToolCallItem,
        ctx: ToolContext,
        *,
        allowed_names: set[str] | None,
        parallel_batch_size: int,
    ) -> ToolExecutionRecord:
        started = perf_counter()
        ctx.raise_if_cancelled()
        spec = self.registry.get(call.name)
        if spec is None or (allowed_names is not None and spec.name not in allowed_names):
            return self._error_record(
                call,
                ToolResult(
                    ok=False,
                    error_code="unknown_tool",
                    error_message=f"工具 {call.name} 不存在或当前不可用，请仅调用 tools 列表中的工具。",
                    retryable=True,
                ),
                parallel_batch_size=parallel_batch_size,
                elapsed_ms=(perf_counter() - started) * 1000.0,
            )

        # Layer 2 ACL check right before execution.
        allowed, deny_reason = self.registry.check_execution_permission(spec, ctx)
        if not allowed:
            return self._error_record(
                call,
                ToolResult(
                    ok=False,
                    error_code="permission_denied",
                    error_message=deny_reason or "无权执行该工具。",
                    retryable=False,
                ),
                parallel_batch_size=parallel_batch_size,
                elapsed_ms=(perf_counter() - started) * 1000.0,
            )

        # Strict JSON + Pydantic validation returning self-healing error hints to the LLM.
        try:
            raw_obj = json.loads(call.arguments or "{}")
            if not isinstance(raw_obj, dict):
                raise ValueError("工具参数必须是 JSON 对象")
            validated = spec.args_model.model_validate(raw_obj)
        except (ValueError, ValidationError) as error:
            detail = self._format_validation_error(error)
            return self._error_record(
                call,
                ToolResult(
                    ok=False,
                    error_code="invalid_arguments",
                    error_message=f"参数校验失败：{detail}。请修正参数后重试。",
                    retryable=True,
                ),
                parallel_batch_size=parallel_batch_size,
                elapsed_ms=(perf_counter() - started) * 1000.0,
            )

        try:
            result = spec.handler(ctx, validated)
        except TurnCancelledError:
            raise
        except StoreError as error:
            if ctx.cancel_token is not None and ctx.cancel_token.is_cancelled():
                raise TurnCancelledError(ctx.cancel_token.reason or "cancelled") from error
            code = "permission_denied" if error.status == 403 else ("not_found" if error.status == 404 else error.code)
            result = ToolResult(
                ok=False,
                error_code=code,
                error_message=f"服务端拒绝或未找到资源（{error.code}）。",
                retryable=error.status in (408, 429, 502, 503),
            )
        except Exception as error:
            if ctx.cancel_token is not None and ctx.cancel_token.is_cancelled():
                raise TurnCancelledError(ctx.cancel_token.reason or "cancelled") from error
            logger.warning("tool handler error name=%s err=%s", spec.name, type(error).__name__)
            result = ToolResult(
                ok=False,
                error_code="tool_failed",
                error_message=f"工具执行异常（{type(error).__name__}），请换用其他查询或基于已有证据回答。",
                retryable=False,
            )

        ctx.raise_if_cancelled()
        elapsed_ms = (perf_counter() - started) * 1000.0
        obs, truncated = _serialize_observation(result, spec.max_output_chars)
        return ToolExecutionRecord(
            tool_call_id=call.id,
            tool_name=call.name,
            arguments_raw=call.arguments,
            canonical_args_hash=canonical_args_signature(call.name, call.arguments),
            ok=result.ok,
            error_code=result.error_code,
            retryable=result.retryable,
            parallel_batch_size=parallel_batch_size,
            elapsed_ms=elapsed_ms,
            truncated=truncated,
            new_evidence_count=len(result.new_evidence_ids),
            observation_text=obs,
        )

    @staticmethod
    def _error_record(
        call: ToolCallItem,
        result: ToolResult,
        *,
        parallel_batch_size: int,
        elapsed_ms: float,
    ) -> ToolExecutionRecord:
        obs, truncated = _serialize_observation(result, 1500)
        return ToolExecutionRecord(
            tool_call_id=call.id,
            tool_name=call.name,
            arguments_raw=call.arguments,
            canonical_args_hash=canonical_args_signature(call.name, call.arguments),
            ok=False,
            error_code=result.error_code,
            retryable=result.retryable,
            parallel_batch_size=parallel_batch_size,
            elapsed_ms=elapsed_ms,
            truncated=truncated,
            new_evidence_count=0,
            observation_text=obs,
        )

    @staticmethod
    def _format_validation_error(error: Exception) -> str:
        if isinstance(error, ValidationError):
            parts = []
            for err in error.errors()[:4]:
                loc = ".".join(str(x) for x in err.get("loc") or ()) or "root"
                parts.append(f"{loc}: {err.get('msg')}")
            return "; ".join(parts)
        return str(error)[:200]
