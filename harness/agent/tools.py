"""Production Tool Registry wrapping SuperEmployee's ACL-governed retrieval, memory, and live-doc services."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
import os
from threading import Lock
from time import time
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field

from harness.backend.knowledge import iso_time
from harness.backend.store import SHARED_PROJECT, StoreError
from harness.backend.teams import directory_profile
from harness.operating_memory.catalog import CanonicalCatalog
from harness.operating_memory.service import OperatingMemoryService, _fts_match_expr
from .cancellation import CancellationToken


MAX_READ_SECTION_CHARS = 4000
_PENDING_CHANGE_KINDS = frozenset({"proposal", "suspected_rule_change"})
_RESOLVING_CHANGE_KINDS = frozenset({"owner_decision", "cancellation"})


def _int_env(name: str, default: int, *, minimum: int | None = None, maximum: int | None = None) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError:
        return default
    if minimum is not None:
        val = max(minimum, val)
    if maximum is not None:
        val = min(maximum, val)
    return val


@dataclass(frozen=True)
class ToolRuntimeConfig:
    """Configurable runtime limits and display timezone (defaults keep CST/4000/40)."""

    display_tz_offset_hours: int = 8
    max_read_section_chars: int = MAX_READ_SECTION_CHARS
    max_catalog_items: int = 40

    @property
    def display_tz(self) -> timezone:
        return timezone(timedelta(hours=self.display_tz_offset_hours))

    @classmethod
    def from_env(cls) -> "ToolRuntimeConfig":
        return cls(
            display_tz_offset_hours=_int_env("HARNESS_DISPLAY_TZ_OFFSET_HOURS", 8, minimum=-12, maximum=14),
            max_read_section_chars=_int_env("HARNESS_MAX_READ_SECTION_CHARS", MAX_READ_SECTION_CHARS, minimum=500, maximum=16000),
            max_catalog_items=_int_env("HARNESS_MAX_CATALOG_ITEMS", 40, minimum=5, maximum=200),
        )


def _display_time(timestamp: float, config: ToolRuntimeConfig | None = None) -> str:
    tz = config.display_tz if config is not None else timezone(timedelta(hours=8))
    return datetime.fromtimestamp(timestamp, tz).isoformat()


def _parse_as_of_timestamp(as_of: str, config: ToolRuntimeConfig | None = None) -> float:
    tz = config.display_tz if config is not None else timezone(timedelta(hours=8))
    raw = as_of.strip()
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if dt.utcoffset() is None:
        dt = dt.replace(tzinfo=tz)
    ts = dt.timestamp()
    iso_time(ts)
    _display_time(ts, config)
    return ts


def _resolve_tool_snapshot(ctx: "ToolContext", as_of: str | None) -> tuple[tuple[int, float] | None, str | None]:
    if not as_of or not as_of.strip():
        # Inherit single established historical as_of across follow-up tools in the same turn
        # so search_knowledge(as_of=T) -> lookup_entity_memory()/read_source_section() never drifts to "now".
        if ctx.requested_time:
            return ctx.snapshot, None
        inherited = ctx.inherited_as_of
        if inherited is not None:
            return (ctx.snapshot[0], inherited), None
        return ctx.snapshot, None
    # Explicit caller-locked historical snapshot takes precedence over tool-level overrides.
    if ctx.requested_time:
        return ctx.snapshot, None
    try:
        ts = _parse_as_of_timestamp(as_of, ctx.runtime_config)
    except (ValueError, OverflowError, OSError):
        return None, "as_of 时间格式无效，请使用 ISO 8601 格式（如 2025-03-01 或 2025-03-01T12:00:00+08:00）。"
    ctx.record_as_of(ts)
    return (ctx.snapshot[0], ts), None


def _mark_superseded_proposals(evidence: list[dict]) -> list[dict]:
    """Deterministic port of AnswerService._resolve_changes (zero LLM calls).

    Marks pending proposals superseded by a later verified owner decision or cancellation
    so the Agent never mistakes a resolved/overridden chat proposal for a live rule.
    """
    by_id = {item["id"]: item for item in evidence if item.get("id")}
    authorities = [
        item for item in evidence
        if item.get("change_evidence", {}).get("kind") in _RESOLVING_CHANGE_KINDS
        and item["change_evidence"].get("owner_verified")
    ]
    if not authorities:
        return evidence
    superseded_by: dict[str, str] = {}
    for item in evidence:
        pending = item.get("change_evidence") or {}
        if pending.get("kind") not in _PENDING_CHANGE_KINDS:
            continue
        res_ids = set(item.get("resolution_ids") or ())
        resolvers = [
            cand for cand in authorities
            if cand["project_id"] == item["project_id"]
            and cand["change_evidence"]["occurred_at"] >= pending["occurred_at"]
            and (cand["id"] in res_ids or item["id"] in (cand.get("linked_evidence_ids") or ()))
        ]
        if resolvers:
            best = max(
                resolvers,
                key=lambda row: (row["change_evidence"]["occurred_at"], row["change_evidence"]["kind"] == "cancellation"),
            )
            superseded_by[item["id"]] = best["id"]
    if not superseded_by:
        return evidence
    out = []
    for item in evidence:
        resolver_id = superseded_by.get(item["id"])
        if resolver_id and resolver_id in by_id:
            out.append({**item, "event_state": "superseded", "resolved_by_chunk_id": resolver_id})
        else:
            out.append(item)
    return out


@dataclass
class ToolContext:
    """Per-turn execution context shared across tools with thread-safe evidence accumulation."""

    store: Any
    retriever: Any
    actor: dict
    snapshot: tuple[int, float]
    qa: Any = None
    team_id: str | None = None
    allowed_projects: frozenset[str] | None = None
    role_ceiling: dict[str, str] | None = None
    cancel_token: CancellationToken | None = None
    conversation_id: str | None = None
    lease_token: str | None = None
    allow_write_tools: bool = False
    now: float = field(default_factory=time)
    requested_time: bool = False
    evidence_mode: Literal["governed", "records"] = "records"
    runtime_config: ToolRuntimeConfig = field(default_factory=ToolRuntimeConfig.from_env)
    skill_registry: Any = None
    auth_ctx: Any = None
    knowledger: Any = None
    _as_of_box: list[float] = field(default_factory=list, repr=False)
    loaded_skills: list[str] = field(default_factory=list)
    evidence_pool: dict[str, dict] = field(default_factory=dict)
    ref_to_chunk_id: dict[str, str] = field(default_factory=dict)
    chunk_id_to_ref: dict[str, str] = field(default_factory=dict)
    memory_sources: set[str] = field(default_factory=set)
    governance_refs: dict[str, dict] = field(default_factory=dict)
    retrieval_traces: list[dict] = field(default_factory=list)
    _lock: Lock = field(default_factory=Lock, repr=False)

    def raise_if_cancelled(self) -> None:
        if self.cancel_token is not None:
            self.cancel_token.raise_if_cancelled()

    @contextmanager
    def connect(self, *, write: bool = False):
        """Open a SQLite connection wired to cancel_token via sqlite3 conn.interrupt()."""
        self.raise_if_cancelled()
        with self.store.database.connect(write=write) as connection:
            if self.cancel_token is None:
                yield connection
            else:
                def _interrupt() -> None:
                    try:
                        connection.interrupt()
                    except Exception:
                        pass

                with self.cancel_token.register(_interrupt):
                    self.raise_if_cancelled()
                    yield connection

    def register_evidence(self, items: list[dict], *, snapshot: tuple[int, float] | None = None) -> list[str]:
        """Thread-safely record retrieved evidence items, preserving richer governance/review metadata."""
        new_ids: list[str] = []
        list_merge_fields = ("applicable_project_ids", "linked_evidence_ids", "resolution_ids")
        with self._lock:
            for item in items:
                cid = item.get("id")
                if not cid:
                    continue
                incoming = dict(item)
                if snapshot is not None and "_snapshot" not in incoming:
                    incoming["_snapshot"] = snapshot
                if cid not in self.evidence_pool:
                    new_ids.append(cid)
                    self.evidence_pool[cid] = incoming
                else:
                    merged = dict(self.evidence_pool[cid])
                    for key, value in incoming.items():
                        if value is None:
                            continue
                        if key in list_merge_fields and isinstance(value, list):
                            prev = merged.get(key) or []
                            merged[key] = list(dict.fromkeys([*prev, *value]))
                        elif key == "governance" and isinstance(value, dict) and isinstance(merged.get(key), dict):
                            merged[key] = {**merged[key], **value}
                        elif key in ("governance", "team_reviews", "change_evidence", "rule_publication", "source_review_state", "event_state", "resolved_by_chunk_id"):
                            # Preserve richer existing metadata unless incoming explicitly supplies it.
                            if value or key not in merged:
                                merged[key] = value
                        else:
                            merged[key] = value
                    self.evidence_pool[cid] = merged
                if cid not in self.chunk_id_to_ref:
                    ref = f"E{len(self.chunk_id_to_ref) + 1}"
                    self.chunk_id_to_ref[cid] = ref
                    self.ref_to_chunk_id[ref] = cid
        return new_ids

    def ref_for(self, chunk_id: str) -> str | None:
        with self._lock:
            return self.chunk_id_to_ref.get(chunk_id)

    def register_memory_sources(self, source_ids: list[str] | set[str]) -> None:
        with self._lock:
            for sid in source_ids:
                if isinstance(sid, str) and sid:
                    self.memory_sources.add(sid)

    def register_governance_refs(self, refs: list[dict] | None) -> None:
        if not refs:
            return
        with self._lock:
            for ref in refs:
                sid = ref.get("source_id") if isinstance(ref, dict) else None
                if isinstance(sid, str) and sid:
                    self.governance_refs[sid] = dict(ref)

    @property
    def inherited_as_of(self) -> float | None:
        """Single unambiguous historical as_of timestamp in this turn (None if 0 or multi-point)."""
        with self._lock:
            distinct = list(dict.fromkeys(self._as_of_box))
            return distinct[0] if len(distinct) == 1 else None

    @property
    def requested_as_of(self) -> float | None:
        """Record-level single historical timestamp (None during multi-timestamp comparisons)."""
        return self.inherited_as_of

    def record_as_of(self, ts: float) -> None:
        with self._lock:
            self._as_of_box.append(ts)

    def verify_live_context(
        self,
        *,
        summary_refs: dict | None = None,
        history_refs: dict | list[dict] | None = None,
    ) -> None:
        """Re-verify live ACL visibility of all accumulated tool evidence, memory, governance, summary, and history refs.

        Called before every LLM step (when prior context exists) and before Force Finalize so mid-turn
        revocation immediately halts model invocation instead of passing revoked context to the next step.
        """
        self.raise_if_cancelled()
        with self._lock:
            ev_items = list(self.evidence_pool.values())
            mem_sids = list(self.memory_sources)
            gov_refs = dict(self.governance_refs)
            traces = list(self.retrieval_traces)
        has_refs = bool(ev_items or mem_sids or gov_refs or traces or summary_refs or history_refs)
        if not has_refs:
            return
        with self.connect() as conn:
            roles = self.effective_roles(conn)
            for trace in traces:
                pids = trace.get("project_ids") or ()
                if any(pid not in roles for pid in pids):
                    raise StoreError(404, "not_found")
            if summary_refs:
                s_projects = list(summary_refs.get("project_ids") or ())
                s_sources = list(summary_refs.get("source_ids") or ())
                if s_projects and any(pid not in roles for pid in s_projects):
                    raise StoreError(404, "not_found")
                if s_sources and s_projects and not self.retriever.evidence_visible(
                    conn, self.actor, s_projects, [{"source_id": sid} for sid in s_sources],
                    snapshot=self.snapshot, role_ceiling=self.role_ceiling,
                ):
                    raise StoreError(404, "not_found")
            if history_refs:
                if isinstance(history_refs, dict):
                    h_projects = list(history_refs.get("project_ids") or ())
                    h_items = list(history_refs.get("refs") or ())
                else:
                    h_projects = []
                    h_items = list(history_refs)
                if h_projects and any(pid not in roles for pid in h_projects):
                    raise StoreError(404, "not_found")
                if h_items:
                    vis_projects = list(dict.fromkeys([
                        *(h_projects or list(roles.keys())),
                        *([SHARED_PROJECT] if SHARED_PROJECT in roles else []),
                    ]))
                    if not vis_projects or not self.retriever.evidence_visible(
                        conn, self.actor, vis_projects, h_items,
                        snapshot=self.snapshot, role_ceiling=self.role_ceiling,
                    ):
                        raise StoreError(404, "not_found")
            for item in ev_items:
                pid = item.get("project_id")
                if not pid or pid not in roles:
                    raise StoreError(404, "not_found")
                item_snap = item.get("_snapshot") or self.snapshot
                applicable = [p for p in (item.get("applicable_project_ids") or ()) if p in roles]
                check_projects = list(dict.fromkeys([pid, *applicable]))
                if not self.retriever.evidence_visible(
                    conn, self.actor, check_projects, [item],
                    snapshot=item_snap, role_ceiling=self.role_ceiling,
                ):
                    raise StoreError(404, "not_found")
            all_sids = list(dict.fromkeys([*mem_sids, *gov_refs.keys()]))
            if all_sids:
                ph = ", ".join("?" for _ in all_sids)
                rows = conn.execute(
                    f"SELECT id, project_id FROM sources WHERE id IN ({ph})",
                    tuple(all_sids),
                ).fetchall()
                by_id = {row["id"]: row["project_id"] for row in rows}
                app_rows = conn.execute(
                    f"SELECT source_id, project_id FROM source_applicability WHERE source_id IN ({ph})",
                    tuple(all_sids),
                ).fetchall()
                app_by_id: dict[str, list[str]] = {}
                for arow in app_rows:
                    app_by_id.setdefault(arow["source_id"], []).append(arow["project_id"])
                avail_rows = conn.execute(
                    f"SELECT source_id, revision FROM qa_index_availability WHERE source_id IN ({ph})",
                    tuple(all_sids),
                ).fetchall()
                avail_by_id = {row["source_id"]: row["revision"] for row in avail_rows}
                for sid in all_sids:
                    pid = by_id.get(sid)
                    if not pid or pid not in roles:
                        raise StoreError(404, "not_found")
                    if sid in avail_by_id and avail_by_id[sid] > self.snapshot[0]:
                        raise StoreError(404, "not_found")
                    if pid == SHARED_PROJECT:
                        raw_app = app_by_id.get(sid) or []
                        if raw_app:
                            app_pids = [p for p in raw_app if p in roles]
                            if not app_pids:
                                raise StoreError(404, "not_found")
                            check_projects = app_pids
                        else:
                            check_projects = [SHARED_PROJECT]
                    else:
                        check_projects = [pid]
                    gov = gov_refs.get(sid)
                    ref_item = {"source_id": sid}
                    if isinstance(gov, dict) and gov.get("source_digest"):
                        ref_item["source_digest"] = gov["source_digest"]
                    # Verify live ACL, status='ready', PROJECTION_ACCESS (recall/retire/Space version),
                    # and source_digest without rejecting superseded/historical versions legitimately
                    # disclosed by lookup_entity_memory or read_source_section(as_of=...).
                    if not self.retriever.evidence_visible(
                        conn, self.actor, check_projects, [ref_item],
                        snapshot=None, role_ceiling=self.role_ceiling,
                    ):
                        raise StoreError(404, "not_found")

    def record_loaded_skill(self, name: str) -> bool:
        """Thread-safely record a newly loaded skill name; returns False if already loaded."""
        with self._lock:
            if name in self.loaded_skills:
                return False
            self.loaded_skills.append(name)
            return True

    def record_retrieval_trace(self, trace: dict) -> None:
        with self._lock:
            self.retrieval_traces.append(trace)

    def effective_roles(self, connection) -> dict[str, str]:
        roles = self.store._effective_project_roles(connection, self.actor, role_ceiling=self.role_ceiling)
        if self.allowed_projects is not None:
            roles = {pid: role for pid, role in roles.items() if pid in self.allowed_projects}
        return roles

    def actor_has_owner_role(self) -> bool:
        with self.connect() as conn:
            roles = self.effective_roles(conn)
            return any(role == "owner" for role in roles.values())


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    data: dict[str, Any] = field(default_factory=dict)
    error_code: str | None = None
    error_message: str | None = None
    retryable: bool = False
    new_evidence_ids: tuple[str, ...] = ()
    structured_answer: str | None = None

    def to_payload(self) -> dict[str, Any]:
        if self.ok:
            return {"ok": True, **self.data}
        return {
            "ok": False,
            "error_code": self.error_code or "tool_failed",
            "error": self.error_message or "工具执行失败",
            "retryable": self.retryable,
        }


def _clean_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Strip Pydantic title noise while preserving types, enums, descriptions, and bounds."""
    cleaned = {k: v for k, v in schema.items() if k != "title"}
    if "properties" in cleaned and isinstance(cleaned["properties"], dict):
        cleaned["properties"] = {
            prop: _clean_json_schema(val) if isinstance(val, dict) else val
            for prop, val in cleaned["properties"].items()
        }
    if "items" in cleaned and isinstance(cleaned["items"], dict):
        cleaned["items"] = _clean_json_schema(cleaned["items"])
    return cleaned


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[ToolContext, BaseModel], ToolResult]
    concurrency_safe: bool = True
    read_only: bool = True
    requires_owner: bool = False
    timeout_s: float = 15.0
    max_output_chars: int = 3500
    raw_parameters_schema: dict[str, Any] | None = None
    mcp_exposed: bool = True
    loop_exposed: bool = True
    required_scope: str | None = None
    terminal_status: Literal["answered", "clarify", "insufficient_evidence", "conversational", "pending_confirmation"] | None = None
    direct_answer_capable: bool = False
    governed_only: bool = False
    first_step_only: bool = False
    requires_prior_tool_call: bool = False
    satisfies_grounding: bool = True
    requires_skill_registry: bool = False
    user_visible: bool = True

    def parameters_schema(self) -> dict[str, Any]:
        if self.raw_parameters_schema is not None:
            return dict(self.raw_parameters_schema)
        return _clean_json_schema(self.args_model.model_json_schema())

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema(),
            },
        }


class ToolRegistry:
    """Registry with two-layer authorization: list-time filtering and live execution verification."""

    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._specs[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def all_specs(self) -> list[ToolSpec]:
        return list(self._specs.values())

    def list_specs(
        self,
        ctx: ToolContext,
        *,
        allowed_names: set[str] | None = None,
        has_prior_tool_calls: bool | None = None,
        include_mcp_only: bool = False,
    ) -> list[ToolSpec]:
        """Layer 1 ACL + protocol phase filtering before sending tool schemas to the LLM."""
        has_owner = None
        visible: list[ToolSpec] = []
        for spec in self._specs.values():
            if not include_mcp_only and not spec.loop_exposed:
                continue
            if allowed_names is not None and spec.name not in allowed_names:
                continue
            if ctx.auth_ctx is not None and spec.required_scope is not None:
                if spec.required_scope not in ctx.auth_ctx.scopes:
                    continue
            if spec.governed_only and ctx.evidence_mode != "governed":
                continue
            if spec.requires_skill_registry and ctx.skill_registry is None:
                continue
            if has_prior_tool_calls is not None:
                if spec.first_step_only and has_prior_tool_calls:
                    continue
                if spec.requires_prior_tool_call and not has_prior_tool_calls:
                    continue
            if not spec.read_only and not ctx.allow_write_tools:
                continue
            if spec.requires_owner:
                if has_owner is None:
                    has_owner = ctx.actor_has_owner_role()
                if not has_owner:
                    continue
            visible.append(spec)
        return visible

    def to_openai_tools(
        self,
        ctx: ToolContext,
        *,
        allowed_names: set[str] | None = None,
        has_prior_tool_calls: bool | None = None,
    ) -> list[dict[str, Any]]:
        return [
            spec.to_openai_tool()
            for spec in self.list_specs(
                ctx,
                allowed_names=allowed_names,
                has_prior_tool_calls=has_prior_tool_calls,
            )
        ]

    def check_execution_permission(self, spec: ToolSpec, ctx: ToolContext) -> tuple[bool, str | None]:
        """Layer 2 ACL: re-verify live authorization right before executing any tool call."""
        if ctx.auth_ctx is not None and spec.required_scope is not None:
            if spec.required_scope not in ctx.auth_ctx.scopes:
                return False, f"Token 缺少所需权限 scope '{spec.required_scope}'"
        if spec.governed_only and ctx.evidence_mode != "governed":
            return False, "该控制工具仅在 governed 模式下可用"
        if spec.requires_skill_registry and ctx.skill_registry is None:
            return False, "当前会话未开启 Skill 渐进加载能力"
        if not spec.read_only and not ctx.allow_write_tools:
            return False, "当前会话未开启写工具权限"
        if spec.requires_owner and not ctx.actor_has_owner_role():
            return False, "仅项目 Owner 可调用该治理写入工具"
        return True, None


# ---------------------------------------------------------------------------
# Tool argument schemas (strict Pydantic validation for LLM self-healing)
# ---------------------------------------------------------------------------

class ListProjectsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    keyword: str | None = Field(default=None, max_length=120, description="可选的项目名称关键词过滤")


class LocateRelevantProjectsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=2, max_length=300, description="包含具体业务对象、活动玩法或制度关键词的探针查询")
    limit_projects: int = Field(default=5, ge=1, le=8, description="最多返回的候选项目数量（1-8）")


class SearchKnowledgeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=500, description="检索问题或关键词")
    project_ids: list[str] = Field(min_length=1, max_length=20, description="目标项目 ID 列表（须来自授权目录）")
    channel: Literal["all", "knowledge", "decisions", "pending_changes", "discussion"] = Field(
        default="all",
        description="检索通道：all(综合)、knowledge(正式文档与已生效审核结论)、decisions(已确认决策)、pending_changes(待审变更)、discussion(群聊讨论)",
    )
    limit: int = Field(default=8, ge=1, le=12, description="返回证据切片数量上限（1-12）")
    as_of: str | None = Field(
        default=None,
        max_length=64,
        description="可选的历史查询时点（ISO 8601，如 '2025-03-01' 或 '2025-03-01T12:00:00+08:00'）；留空则查当前实时快照",
    )


class LookupEntityMemoryArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=300, description="要查询的规范实体名、规则或变更主题")
    project_ids: list[str] = Field(min_length=1, max_length=20, description="限定查询的项目 ID 列表")
    include_hops: int = Field(default=2, ge=0, le=2, description="因果依赖图扩展跳数（0-2）")
    limit: int = Field(default=6, ge=1, le=10, description="最多返回的实体数（1-10）")
    as_of: str | None = Field(
        default=None,
        max_length=64,
        description="可选的历史查询时点（ISO 8601）；留空则查当前实时快照",
    )


class ReadSourceSectionArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_id: str = Field(min_length=1, max_length=128, description="资料 source_id")
    char_start: int = Field(default=0, ge=0, description="起始字符偏移（含）")
    char_end: int | None = Field(default=None, ge=1, description="结束字符偏移（不含），单次最多读取 4000 字符")
    as_of: str | None = Field(
        default=None,
        max_length=64,
        description="可选的历史查询时点（ISO 8601）；留空则沿用本轮已设定的历史时点或当前实时快照",
    )


class ListStaleDocsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    project_id: str | None = Field(default=None, max_length=128, description="可选的项目 ID 过滤")
    limit: int = Field(default=10, ge=1, le=20, description="返回过时文档数量上限")


class ProposeDocRevisionArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    item_id: str = Field(min_length=1, max_length=128, description="待修订 Space 文档的 item_id 或 source_id")
    reason: str = Field(default="", max_length=500, description="简短的修订背景说明")


class AskClarificationArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=800, description="向用户提出的简明澄清问题（可列出 2-4 个最可能的候选项目名，或请用户确认具体历史日期）")
    candidate_project_ids: list[str] = Field(
        default_factory=list, max_length=10, description="最可能相关的候选项目 ID 列表（须来自授权目录）"
    )
    reason: Literal["scope_unresolved", "time_unresolved", "evidence_conflict"] = Field(
        default="scope_unresolved",
        description="澄清原因：scope_unresolved(缺少项目归属)、time_unresolved(历史时间表述含糊)、evidence_conflict(多个项目均命中冲突)",
    )


class ReplyConversationalArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=400, description="简短礼貌的寒暄、致谢或取消确认回复")


class ReportInsufficientEvidenceArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=1600, description="向用户明确说明已检索范围及缺失的关键依据（严禁编造结论）")
    missing_points: list[str] = Field(default_factory=list, max_length=10, description="缺失的具体规则或数据项")
    project_ids: list[str] = Field(default_factory=list, max_length=10, description="本次提问实际针对的目标项目 ID 列表（须来自授权目录）")


class ReportPendingConfirmationArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=1800, description="说明现行口径与待审/未决规则变更之间的冲突及双方依据（句末带 [E1]/[E2] 引用）")
    citation_refs: list[str] = Field(default_factory=list, max_length=12, description="支撑双方依据的证据短编号列表（如 ['E1', 'E2']）")


class LoadSkillArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=64, description="要按需加载的 Skill 名称（须来自系统目录中列出的 Skill 列表）")


class AskVerifiedKnowledgeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=4000, description="要核实的具体业务问题（如口径、截止时间、审批规则或历史快照）")
    project_ids: list[str] | None = Field(default=None, max_length=20, description="可选的项目 ID 列表；留空则按当前授权范围检索")
    team_id: str | None = Field(default=None, max_length=128, description="可选的团队 ID")
    as_of: str | None = Field(default=None, max_length=64, description="可选的历史时间点（ISO 8601，含时区偏移）")
    evidence_mode: Literal["governed", "records"] = Field(default="governed", description="问答模式：governed(受治理最新口径) 或 records(仅原始记录)")


class GetVerifiedBriefArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    topic: str = Field(min_length=1, max_length=1000, description="需要汇总可信事实的主题（如 618上线日期与预算上限），面向 PPT/文档等外部 Agent")
    project_ids: list[str] | None = Field(default=None, max_length=20, description="可选的项目 ID 列表；留空则按当前授权范围聚合")
    team_id: str | None = Field(default=None, max_length=128, description="可选的团队 ID")
    as_of: str | None = Field(default=None, max_length=64, description="可选的历史时间点（ISO 8601，含时区偏移）")
    limit: int = Field(default=8, ge=1, le=16, description="检索参考切片上限（1-16）")


class ListSpaceFilesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    team_id: str | None = Field(default=None, max_length=128, description="可选的团队 ID")
    project_ids: list[str] | None = Field(default=None, max_length=20, description="可选的项目 ID 列表过滤")
    query: str | None = Field(default=None, max_length=200, description="按标题、标签或来源过滤的关键词")
    kind: str | None = Field(default=None, max_length=64, description="按类型过滤：document / meeting / group_chat")
    limit: int = Field(default=30, ge=1, le=100, description="返回文件数量上限（1-100）")


class ReadSpaceFileArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    item_id: str = Field(min_length=1, max_length=128, description="Space 文件 item_id（来自 list_space_files）")
    offset: int = Field(default=0, ge=0, description="起始字符偏移（含）")
    max_chars: int = Field(default=12000, ge=200, le=40000, description="单次读取最大字符数（200-40000）")


# ---------------------------------------------------------------------------
# Tool handlers (wrapping real SuperEmployee production services + live ACL)
# ---------------------------------------------------------------------------

def _handle_list_projects(ctx: ToolContext, args: ListProjectsArgs) -> ToolResult:
    ctx.raise_if_cancelled()
    with ctx.connect() as conn:
        roles = ctx.effective_roles(conn)
        if not roles:
            return ToolResult(ok=True, data={"projects": [], "total": 0})
        ph = ", ".join("?" for _ in roles)
        rows = conn.execute(
            f"SELECT id, name FROM projects WHERE id IN ({ph}) ORDER BY name ASC, id ASC",
            tuple(roles.keys()),
        ).fetchall()
        aliases_map: dict[str, set[str]] = {}
        for arow in conn.execute(
            """
            SELECT DISTINCT cp.project_id, cp.aliases FROM container_projects AS cp
            JOIN containers AS c ON c.id = cp.container_id
            WHERE c.actor_id = ? OR EXISTS (
                SELECT 1 FROM container_readers AS r WHERE r.container_id = c.id AND r.user_id = ?
            )
            """,
            (ctx.actor["id"], ctx.actor["id"]),
        ).fetchall():
            pid = arow["project_id"]
            if pid in roles:
                try:
                    aliases_map.setdefault(pid, set()).update(json.loads(arow["aliases"] or "[]"))
                except ValueError:
                    pass
    keyword = (args.keyword or "").strip().casefold()
    projects = []
    for row in rows:
        aliases = sorted(aliases_map.get(row["id"], ()))
        item: dict[str, Any] = {"id": row["id"], "name": row["name"], "role": roles[row["id"]]}
        if aliases:
            item["aliases"] = aliases
        if keyword and not (
            keyword in row["name"].casefold()
            or keyword in row["id"].casefold()
            or any(keyword in alias.casefold() for alias in aliases)
        ):
            continue
        projects.append(item)
    return ToolResult(ok=True, data={"projects": projects, "total": len(projects)})


def _handle_locate_relevant_projects(ctx: ToolContext, args: LocateRelevantProjectsArgs) -> ToolResult:
    """Lightweight cross-project scope probe with global relevance filtering (titles/metadata only, never leaks body text)."""
    ctx.raise_if_cancelled()
    with ctx.connect() as conn:
        roles = ctx.effective_roles(conn)
        if not roles:
            return ToolResult(ok=True, data={"matched_projects": [], "total_matched": 0})
        ph = ", ".join("?" for _ in roles)
        name_map = {
            row["id"]: row["name"]
            for row in conn.execute(f"SELECT id, name FROM projects WHERE id IN ({ph})", tuple(roles.keys())).fetchall()
        }
    prepared = ctx.retriever.prepare_query(args.query)
    per_project: dict[str, dict[str, Any]] = {}
    pool_candidates: list[dict[str, Any]] = []
    base_scores: dict[str, float] = {}
    seen_cids: set[str] = set()

    for pid in sorted(roles.keys(), key=lambda p: (p == SHARED_PROJECT, name_map.get(p, p))):
        ctx.raise_if_cancelled()
        evidence, trace = ctx.retriever.search(
            ctx.actor,
            [pid],
            args.query,
            limit=2,
            snapshot=ctx.snapshot,
            channel="all",
            prepared=prepared,
            probe=True,
            role_ceiling=ctx.role_ceiling,
        )
        # Only attribute direct hits owned by `pid` (never let inherited shared clauses falsely claim a specific project).
        direct = [item for item in evidence if item.get("project_id") == pid]
        if not direct:
            continue
        lexical_set = set(trace.get("lexical_ids") or ())
        lex_hits = [item for item in direct if item["id"] in lexical_set]
        per_project[pid] = {
            "project_id": pid,
            "project_name": name_map.get(pid, pid),
            "direct": direct,
            "lexical_hits": len(lex_hits),
        }
        for item in direct:
            cid = item["id"]
            if cid not in seen_cids:
                seen_cids.add(cid)
                pool_candidates.append(item)
                base_scores[cid] = 1.0 if cid in lexical_set else 0.2

    if not per_project:
        return ToolResult(ok=True, data={"query": args.query, "total_matched": 0, "matched_projects": []})

    # Globally rank candidate chunks across projects so irrelevant projects with weak dense hits are dropped.
    # Prioritize lexical hits if total probe candidates exceed 28.
    pool_candidates.sort(key=lambda item: (-base_scores[item["id"]], item["id"]))
    rerank_slice = pool_candidates[:28]
    _ranked, scores, reranked = ctx.retriever._rerank(args.query, rerank_slice, base_scores)

    scored_projects: list[dict[str, Any]] = []
    any_lexical = any(entry["lexical_hits"] > 0 for entry in per_project.values())
    for pid, entry in per_project.items():
        if not reranked and any_lexical and entry["lexical_hits"] == 0:
            continue
        best_score = max((scores.get(item["id"], base_scores.get(item["id"], 0.0)) for item in entry["direct"]), default=0.0)
        if reranked and best_score < 0.45 and entry["lexical_hits"] == 0:
            continue
        ordered_direct = sorted(
            entry["direct"],
            key=lambda item: (-scores.get(item["id"], base_scores.get(item["id"], 0.0)), item["id"]),
        )
        titles = list(dict.fromkeys(
            (item.get("name") or item.get("locator") or "").split("#", 1)[0].strip()
            for item in ordered_direct
            if (item.get("name") or item.get("locator"))
        ))[:2]
        scored_projects.append({
            "project_id": pid,
            "project_name": entry["project_name"],
            "hit_count": len(entry["direct"]),
            "lexical_hits": entry["lexical_hits"],
            "relevance_score": round(best_score, 3),
            "matched_titles": titles,
        })

    scored_projects.sort(
        key=lambda item: (-item["relevance_score"], -item["lexical_hits"], item["project_id"] == SHARED_PROJECT, item["project_name"])
    )
    if reranked and len(scored_projects) > 1 and scored_projects[0]["relevance_score"] >= 0.65:
        floor = max(0.45, scored_projects[0]["relevance_score"] - 0.30)
        scored_projects = [item for item in scored_projects if item["relevance_score"] >= floor]

    top_hits = scored_projects[: args.limit_projects]
    return ToolResult(
        ok=True,
        data={
            "query": args.query,
            "total_matched": len(scored_projects),
            "matched_projects": top_hits,
            "note": "此探针仅用于定位项目范围，未加载正文证据；锁定唯一项目后请调用 search_knowledge 检索取证，若多个具体项目均相关请调用 ask_clarification。",
        },
    )


def _format_governance_for_agent(gov: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    out = dict(gov)
    for key in ("replacement_chunk_ids", "upstream_chunk_ids"):
        if key in out and isinstance(out[key], list):
            refs = [ctx.ref_for(cid) for cid in out[key] if ctx.ref_for(cid)]
            out.pop(key, None)
            if refs:
                out[key.replace("_chunk_ids", "_refs")] = refs
    for clause_key, id_key in (("superseded_clauses", "replacement_chunk_ids"), ("stale_clauses", "upstream_chunk_ids")):
        if clause_key in out and isinstance(out[clause_key], list):
            formatted_clauses = []
            for clause in out[clause_key]:
                if not isinstance(clause, dict):
                    continue
                item = {k: v for k, v in clause.items() if k != id_key}
                refs = [ctx.ref_for(cid) for cid in clause.get(id_key, ()) if ctx.ref_for(cid)]
                if refs:
                    item[id_key.replace("_chunk_ids", "_refs")] = refs
                formatted_clauses.append(item)
            out[clause_key] = formatted_clauses
    return out


def _handle_search_knowledge(ctx: ToolContext, args: SearchKnowledgeArgs) -> ToolResult:
    ctx.raise_if_cancelled()
    snapshot, err_msg = _resolve_tool_snapshot(ctx, args.as_of)
    if snapshot is None:
        return ToolResult(ok=False, error_code="invalid_arguments", error_message=err_msg, retryable=True)
    requested = list(dict.fromkeys(args.project_ids))
    with ctx.connect() as conn:
        roles = ctx.effective_roles(conn)
        unauthorized = [pid for pid in requested if pid not in roles]
    if unauthorized:
        return ToolResult(
            ok=False,
            error_code="permission_denied",
            error_message="包含无权访问或不存在的项目 ID，请先调用 list_authorized_projects 核对授权项目列表。",
            retryable=True,
        )
    ctx.raise_if_cancelled()
    evidence, trace = ctx.retriever.search(
        ctx.actor,
        requested,
        args.query,
        limit=args.limit,
        snapshot=snapshot,
        channel=args.channel,
        role_ceiling=ctx.role_ceiling,
    )
    ctx.raise_if_cancelled()
    evidence = _mark_superseded_proposals(evidence)
    new_ids = ctx.register_evidence(evidence, snapshot=snapshot)
    ctx.record_retrieval_trace({
        "query": args.query,
        "channel": args.channel,
        "knowledge_at_cst": _display_time(snapshot[1], ctx.runtime_config),
        **trace,
    })
    if trace.get("memory_sources"):
        ctx.register_memory_sources(trace["memory_sources"])
    if trace.get("governance_refs"):
        ctx.register_governance_refs(trace["governance_refs"])

    # Attach character span info when available so Agent can follow up with read_source_section.
    spans: dict[str, tuple[int | None, int | None]] = {}
    if evidence:
        chunk_ids = [item["id"] for item in evidence]
        with ctx.connect() as conn:
            ph = ", ".join("?" for _ in chunk_ids)
            for row in conn.execute(
                f"SELECT id, char_start, char_end FROM qa_chunks WHERE id IN ({ph})",
                tuple(chunk_ids),
            ).fetchall():
                spans[row["id"]] = (row["char_start"], row["char_end"])

    rule_status = (
        "scheduled_for_requested_time" if snapshot[1] > ctx.now else "effective_at_requested_time"
    )
    has_team_reviews = False
    cards = []
    for item in evidence:
        char_start, char_end = spans.get(item["id"], (None, None))
        card: dict[str, Any] = {
            "ref": ctx.ref_for(item["id"]) or item["id"],
            "chunk_id": item["id"],
            "source_id": item["source_id"],
            "project_id": item["project_id"],
            "name": item.get("name") or "",
            "locator": item.get("locator") or "",
            "text": (item.get("text") or "")[:900],
        }
        if item.get("origin_kind"):
            card["source_kind"] = item["origin_kind"]
        if char_start is not None and char_end is not None:
            card["char_start"] = char_start
            card["char_end"] = char_end
        occurred_ts = (
            item.get("record_occurred_at")
            or item.get("source_recorded_at")
            or (item.get("change_evidence") or {}).get("occurred_at")
        )
        if occurred_ts is not None:
            card["occurred_at_cst"] = _display_time(occurred_ts, ctx.runtime_config)
        if item.get("knowledge_version_id"):
            card["rule_effective_status"] = rule_status
            if pub := item.get("rule_publication"):
                pub_card: dict[str, Any] = {
                    "rule_key": pub["rule_key"],
                    "published_at_cst": _display_time(pub["published_at"], ctx.runtime_config),
                    "effective_at_cst": _display_time(pub["effective_at"], ctx.runtime_config),
                }
                if pub.get("authority") == "member_vote":
                    pub_card["authority"] = "member_vote"
                    pub_card["review_id"] = pub["review_id"]
                    has_team_reviews = True
                card["rule_publication"] = pub_card
        if item.get("team_reviews"):
            has_team_reviews = True
            card["team_reviews"] = [
                {
                    "id": rev["id"],
                    "status": rev["status"],
                    "statement": (rev.get("statement") or "")[:200],
                }
                for rev in item["team_reviews"][:4]
            ]
        if item.get("source_review_state"):
            card["source_review_state"] = item["source_review_state"]
        if ce := item.get("change_evidence"):
            ce_card: dict[str, Any] = {
                "kind": ce["kind"],
                "owner_verified": bool(ce.get("owner_verified")),
            }
            if ce.get("occurred_at") is not None:
                ce_card["occurred_at_cst"] = _display_time(ce["occurred_at"], ctx.runtime_config)
            if item.get("matter_state"):
                ce_card["matter_state"] = item["matter_state"]
            card["change_evidence"] = ce_card
        if item.get("event_state"):
            card["event_state"] = item["event_state"]
            if item.get("resolved_by_chunk_id"):
                res_ref = ctx.ref_for(item["resolved_by_chunk_id"])
                if res_ref:
                    card["resolved_by_ref"] = res_ref
        if isinstance(item.get("governance"), dict):
            card["governance"] = _format_governance_for_agent(item["governance"], ctx)
        cards.append(card)
    payload: dict[str, Any] = {
        "project_ids": requested,
        "channel": args.channel,
        "knowledge_at_cst": _display_time(snapshot[1], ctx.runtime_config),
        "count": len(cards),
        "evidence": cards,
    }
    if has_team_reviews:
        payload["team_review_policy"] = {"method": "member_net_votes", "required_net_votes": 2}
    return ToolResult(
        ok=True,
        data=payload,
        new_evidence_ids=tuple(new_ids),
    )


def _load_governed_evidence_chunks(
    conn,
    ctx: ToolContext,
    roles: dict[str, str],
    project_ids: list[str],
    chunk_ids: list[str],
    snapshot: tuple[int, float],
) -> list[dict[str, Any]]:
    """Unified evidence serializer shared by read_source_section and lookup_entity_memory.

    Preserves full rule_publication, team_reviews, change_evidence, source_review_state, and
    governance (superseded/expired_ttl/stale_recheck) metadata identically to search_knowledge.
    """
    ordered = list(dict.fromkeys(cid for cid in chunk_ids if isinstance(cid, str) and ":" in cid))
    if not ordered or not project_ids:
        return []
    items = ctx.retriever._evidence(conn, ordered, roles, project_ids, snapshot, ctx.actor["id"], "all")
    if not items:
        return []
    from harness.qa.governance_rag import (
        apply_governance_assembly,
        collect_governance_replacements,
        governance_rag_enabled,
    )
    from harness.qa.retrieval import _indexed_scope

    if governance_rag_enabled():
        scope_sql, scope_args = _indexed_scope(roles, project_ids, snapshot, ctx.actor["id"], "all")
        edge_map, replacement_ids = collect_governance_replacements(
            conn,
            ctx.store,
            ctx.actor,
            project_ids,
            [item["id"] for item in items],
            snapshot=snapshot,
            scope_sql=scope_sql,
            scope_args=scope_args,
            role_ceiling=ctx.role_ceiling,
        )
        if replacement_ids:
            known = {item["id"] for item in items}
            extra = ctx.retriever._evidence(conn, replacement_ids, roles, project_ids, snapshot, ctx.actor["id"], "all")
            items = [*items, *(item for item in extra if item["id"] not in known)]
        if edge_map:
            scores = {item["id"]: 1.0 for item in items}
            items, _scores, gov_trace = apply_governance_assembly(
                items, scores, edge_map, graph_reasons={}, replacement_ids=replacement_ids
            )
            gov_sids = list(dict.fromkeys(
                sid for sids in (gov_trace.get("governance_sources_by_chunk") or {}).values() for sid in sids
            ))
            if gov_sids:
                ph = ", ".join("?" for _ in gov_sids)
                gov_rows = conn.execute(
                    f"SELECT id, digest FROM sources WHERE id IN ({ph})",
                    tuple(gov_sids),
                ).fetchall()
                ctx.register_governance_refs([
                    {"source_id": r["id"], "source_digest": r["digest"]} for r in gov_rows
                ])
    return _mark_superseded_proposals(items)


def _handle_lookup_entity_memory(ctx: ToolContext, args: LookupEntityMemoryArgs) -> ToolResult:
    ctx.raise_if_cancelled()
    snapshot, err_msg = _resolve_tool_snapshot(ctx, args.as_of)
    if snapshot is None:
        return ToolResult(ok=False, error_code="invalid_arguments", error_message=err_msg, retryable=True)
    requested = list(dict.fromkeys(args.project_ids))
    snap_revision, snap_at = snapshot
    service = OperatingMemoryService(ctx.store)
    catalog = CanonicalCatalog(ctx.store, service)
    embedder = getattr(ctx.retriever, "embedder", None)

    entities_out: list[dict[str, Any]] = []
    conflicts_out: list[dict[str, Any]] = []
    impact_edges_out: list[dict[str, Any]] = []
    roles_out: list[dict[str, Any]] = []
    disclosed_sources: set[str] = set()
    referenced_chunk_ids: list[str] = []
    seen_entity_ids: set[str] = set()
    seen_conflict_ids: set[str] = set()
    seen_role_ids: set[str] = set()

    with ctx.connect() as conn:
        roles = ctx.effective_roles(conn)
        unauthorized = [pid for pid in requested if pid not in roles]
        if unauthorized:
            return ToolResult(
                ok=False,
                error_code="permission_denied",
                error_message="包含无权访问的项目 ID，请先调用 list_authorized_projects 确认范围。",
                retryable=True,
            )

        for pid in requested:
            ctx.raise_if_cancelled()
            role = roles[pid]
            for vis in service._allowed_visibilities(role):
                hits = catalog.search_entities(
                    conn,
                    ctx.actor,
                    pid,
                    vis,
                    args.query,
                    embedder=embedder,
                    limit=args.limit,
                    snapshot_at=snap_at,
                    role_ceiling=ctx.role_ceiling,
                    snapshot_revision=snap_revision,
                )
                for ent in hits:
                    eid = ent["id"]
                    if eid in seen_entity_ids:
                        continue
                    seen_entity_ids.add(eid)
                    # Collect live + superseded history edges strictly visible at snapshot.
                    edge_rows = conn.execute(
                        """
                        SELECT * FROM memory_edges
                        WHERE project_id = ? AND visibility = ?
                          AND (subject_entity_id = ? OR object_entity_id = ?)
                          AND created_revision <= ?
                          AND (expired_revision IS NULL OR expired_revision > ?)
                        ORDER BY CASE authority_status WHEN 'approved' THEN 0 WHEN 'proposed' THEN 1 ELSE 2 END,
                                 valid_at DESC, created_at DESC
                        LIMIT 16
                        """,
                        (pid, vis, eid, eid, snap_revision, snap_revision),
                    ).fetchall()
                    states = []
                    matched_edge_ids = []
                    for edge in edge_rows:
                        if edge["valid_at"] > snap_at:
                            continue
                        vis_sources = service._edge_sources_visible(
                            conn, ctx.actor["id"], edge, snapshot_revision=snap_revision
                        )
                        if not vis_sources:
                            continue
                        src_ids = [s["source_id"] for s in vis_sources]
                        chunk_ids: list[str] = []
                        for s in vis_sources:
                            chunk_ids.extend(json.loads(s.get("chunk_ids_json") or "[]"))
                        disclosed_sources.update(src_ids)
                        dedup_cids = list(dict.fromkeys(chunk_ids))[:4]
                        referenced_chunk_ids.extend(dedup_cids)
                        matched_edge_ids.append(edge["id"])
                        effective = edge["authority_status"]
                        if edge["valid_until"] is not None and snap_at >= edge["valid_until"]:
                            effective = "expired_ttl"
                        elif edge["invalid_at"] is not None and snap_at >= edge["invalid_at"]:
                            effective = "superseded"
                        elif edge["dependency_state"] == "stale_recheck":
                            effective = "stale_recheck"
                        state_entry: dict[str, Any] = {
                            "edge_id": edge["id"],
                            "relation": edge["relation"],
                            "predicate_kind": edge["predicate_kind"],
                            "value": edge["value_text"][:200],
                            "status": effective,
                            "valid_at": iso_time(edge["valid_at"]),
                            "source_ids": list(dict.fromkeys(src_ids)),
                            "chunk_ids": dedup_cids,
                        }
                        if edge["condition_text"]:
                            state_entry["condition"] = edge["condition_text"][:120]
                        if edge["valid_until"] is not None:
                            state_entry["valid_until"] = iso_time(edge["valid_until"])
                        if edge["supersedes_edge_id"]:
                            state_entry["supersedes_edge_id"] = edge["supersedes_edge_id"]
                        states.append(state_entry)

                    entities_out.append({
                        "entity_id": eid,
                        "project_id": pid,
                        "name": ent["name"],
                        "entity_type": ent["entity_type"],
                        "lifecycle_status": ent.get("lifecycle_status", "active"),
                        "aliases": ent.get("aliases", [])[:6],
                        "states": states[:8],
                    })

                    # Pull open conflicts linked to these visible edges (strictly valid_at <= snap_at).
                    if matched_edge_ids:
                        ph = ", ".join("?" for _ in matched_edge_ids)
                        crows = conn.execute(
                            f"""
                            SELECT * FROM memory_conflicts
                            WHERE project_id = ? AND visibility = ? AND status = 'open'
                              AND created_at <= ?
                              AND (trigger_edge_id IN ({ph}) OR affected_edge_id IN ({ph}))
                            ORDER BY hop_distance ASC, created_at DESC
                            LIMIT 8
                            """,
                            (pid, vis, snap_at, *matched_edge_ids, *matched_edge_ids),
                        ).fetchall()
                        for crow in crows:
                            if crow["id"] in seen_conflict_ids:
                                continue
                            pair = service._conflict_visible(
                                conn, ctx.actor["id"], crow, snapshot_revision=snap_revision
                            )
                            if pair is None:
                                continue
                            trig_edge, aff_edge = pair
                            if trig_edge["valid_at"] > snap_at or (aff_edge is not None and aff_edge["valid_at"] > snap_at):
                                continue
                            trig_srcs = service._edge_sources_visible(
                                conn, ctx.actor["id"], trig_edge, snapshot_revision=snap_revision
                            )
                            if not trig_srcs:
                                continue
                            seen_conflict_ids.add(crow["id"])
                            src_ids = list(dict.fromkeys([*(s["source_id"] for s in trig_srcs), crow["affected_source_id"]]))
                            disclosed_sources.update(src_ids)
                            for s in trig_srcs:
                                referenced_chunk_ids.extend(json.loads(s.get("chunk_ids_json") or "[]")[:2])
                            conflicts_out.append({
                                "conflict_id": crow["id"],
                                "project_id": pid,
                                "kind": crow["conflict_kind"],
                                "hop_distance": crow["hop_distance"],
                                "summary": crow["summary"][:240],
                                "source_ids": src_ids,
                            })

                    # Optional 1-2 hop downstream dependency walk strictly valid at snapshot (bitemporal).
                    if args.include_hops > 0:
                        frontier = {eid}
                        visited_hop = {eid}
                        for hop in range(1, args.include_hops + 1):
                            if not frontier:
                                break
                            fph = ", ".join("?" for _ in frontier)
                            dep_rows = conn.execute(
                                f"""
                                SELECT e.*, subj.name AS subject_name, obj.name AS object_name
                                FROM memory_edges e
                                JOIN memory_entities subj ON subj.id = e.subject_entity_id
                                LEFT JOIN memory_entities obj ON obj.id = e.object_entity_id
                                WHERE e.project_id = ? AND e.visibility = ?
                                  AND e.predicate_kind = 'depends_on'
                                  AND e.authority_status IN ('approved', 'proposed')
                                  AND e.created_revision <= ?
                                  AND (e.expired_revision IS NULL OR e.expired_revision > ?)
                                  AND e.valid_at <= ?
                                  AND (e.invalid_at IS NULL OR e.invalid_at > ?)
                                  AND (e.valid_until IS NULL OR e.valid_until > ?)
                                  AND e.object_entity_id IN ({fph})
                                LIMIT 12
                                """,
                                (pid, vis, snap_revision, snap_revision, snap_at, snap_at, snap_at, *frontier),
                            ).fetchall()
                            next_frontier = set()
                            for dep in dep_rows:
                                vis_srcs = service._edge_sources_visible(
                                    conn, ctx.actor["id"], dep, snapshot_revision=snap_revision
                                )
                                if not vis_srcs:
                                    continue
                                src_ids = [s["source_id"] for s in vis_srcs]
                                dep_cids: list[str] = []
                                for s in vis_srcs:
                                    dep_cids.extend(json.loads(s.get("chunk_ids_json") or "[]")[:2])
                                referenced_chunk_ids.extend(dep_cids)
                                disclosed_sources.update(src_ids)
                                impact_edges_out.append({
                                    "hop": hop,
                                    "project_id": pid,
                                    "dependent_entity": dep["subject_name"],
                                    "depends_on": dep["object_name"] or dep["value_text"][:80],
                                    "dependency_state": dep["dependency_state"],
                                    "valid_at": iso_time(dep["valid_at"]),
                                    "value": dep["value_text"][:160],
                                    "source_ids": list(dict.fromkeys(src_ids)),
                                    "chunk_ids": list(dict.fromkeys(dep_cids))[:4],
                                })
                                if dep["subject_entity_id"] not in visited_hop:
                                    visited_hop.add(dep["subject_entity_id"])
                                    next_frontier.add(dep["subject_entity_id"])
                            frontier = next_frontier
                    if len(entities_out) >= args.limit:
                        break
            if len(entities_out) >= args.limit:
                break

        # Pull active, source-backed project_role_memories strictly within authorized (project, visibility, snapshot).
        role_candidate_ids: list[str] = []
        role_expr = _fts_match_expr(service._terms(args.query))
        if role_expr:
            pph = ", ".join("?" for _ in requested)
            for frow in conn.execute(
                f"""
                SELECT item_id, project_id, visibility FROM memory_fts
                WHERE memory_fts MATCH ? AND item_kind = 'role' AND project_id IN ({pph})
                ORDER BY bm25(memory_fts) ASC
                LIMIT 16
                """,
                (role_expr, *requested),
            ).fetchall():
                if frow["visibility"] in service._allowed_visibilities(roles.get(frow["project_id"])):
                    if frow["item_id"] not in role_candidate_ids:
                        role_candidate_ids.append(frow["item_id"])

        q_lower = (args.query or "").casefold()
        broad_role_intent = any(
            kw in q_lower for kw in ("负责", "职责", "分工", "找谁", "谁管", "谁来", "对接", "owner", "role", "responsib")
        )
        if broad_role_intent and len(role_candidate_ids) < 8:
            for pid in requested:
                allowed_vis = list(service._allowed_visibilities(roles[pid]))
                vph = ", ".join("?" for _ in allowed_vis)
                for rrow in conn.execute(
                    f"""
                    SELECT id FROM project_role_memories
                    WHERE project_id = ? AND visibility IN ({vph})
                      AND status = 'active' AND expired_at IS NULL
                      AND created_revision <= ? AND created_at <= ?
                      AND (expired_revision IS NULL OR expired_revision > ?)
                    ORDER BY CASE origin WHEN 'user_corrected' THEN 0 ELSE 1 END, updated_at DESC
                    LIMIT 8
                    """,
                    (pid, *allowed_vis, snap_revision, snap_at, snap_revision),
                ).fetchall():
                    if rrow["id"] not in role_candidate_ids:
                        role_candidate_ids.append(rrow["id"])

        for rid in role_candidate_ids:
            if len(roles_out) >= 6:
                break
            if rid in seen_role_ids:
                continue
            rrow = conn.execute(
                """
                SELECT * FROM project_role_memories
                WHERE id = ? AND status = 'active' AND expired_at IS NULL
                  AND created_revision <= ? AND created_at <= ?
                  AND (expired_revision IS NULL OR expired_revision > ?)
                """,
                (rid, snap_revision, snap_at, snap_revision),
            ).fetchone()
            if rrow is None or rrow["project_id"] not in roles:
                continue
            if rrow["visibility"] not in service._allowed_visibilities(roles[rrow["project_id"]]):
                continue
            rsources = service._role_sources_visible(
                conn, ctx.actor["id"], rrow, snapshot_revision=snap_revision
            )
            if not rsources:
                continue
            seen_role_ids.add(rid)
            r_src_ids = list(dict.fromkeys(s["source_id"] for s in rsources))
            disclosed_sources.update(r_src_ids)
            user_row = conn.execute("SELECT email FROM users WHERE id = ?", (rrow["user_id"],)).fetchone()
            profile = directory_profile(conn, rrow["user_id"], ctx.team_id or None)
            member_name = (
                profile["display_name"]
                if profile and profile.get("display_name")
                else (user_row["email"].split("@", 1)[0] if user_row else rrow["user_id"])
            )
            roles_out.append({
                "role_memory_id": rid,
                "project_id": rrow["project_id"],
                "user_id": rrow["user_id"],
                "member_name": member_name,
                "facet": rrow["facet"],
                "domain": rrow["domain_key"],
                "summary": rrow["summary"][:220],
                "origin": rrow["origin"],
                "source_ids": r_src_ids,
            })

        # Register underlying evidence chunks so entity-memory claims cite grounded [E#] refs.
        # Fall back to chunk #1 of each disclosed source if chunk_ids_json was empty.
        if disclosed_sources:
            covered_sources = {cid.rsplit(":", 1)[0] for cid in referenced_chunk_ids if ":" in cid}
            missing_sources = sorted(disclosed_sources - covered_sources)
            if missing_sources:
                mph = ", ".join("?" for _ in missing_sources)
                for row in conn.execute(
                    f"SELECT id FROM qa_chunks WHERE source_id IN ({mph}) AND ordinal = 1",
                    tuple(missing_sources),
                ).fetchall():
                    referenced_chunk_ids.append(row["id"])
        governed_items = _load_governed_evidence_chunks(
            conn, ctx, roles, requested, referenced_chunk_ids[:24], snapshot
        )

    new_ev_ids = ctx.register_evidence(governed_items, snapshot=snapshot)
    ctx.register_memory_sources(disclosed_sources)
    for ent in entities_out:
        for st in ent["states"]:
            refs = [r for cid in st["chunk_ids"] if (r := ctx.ref_for(cid))]
            if not refs:
                # Map via source_id if edge didn't store explicit chunk_ids
                for sid in st["source_ids"]:
                    if r := ctx.ref_for(f"{sid}:1"):
                        refs.append(r)
            if refs:
                st["refs"] = list(dict.fromkeys(refs))
    for dep in impact_edges_out:
        refs = [r for cid in dep.get("chunk_ids", ()) if (r := ctx.ref_for(cid))]
        if refs:
            dep["refs"] = list(dict.fromkeys(refs))
    for role_item in roles_out:
        refs = [r for sid in role_item["source_ids"] if (r := ctx.ref_for(f"{sid}:1"))]
        if refs:
            role_item["refs"] = list(dict.fromkeys(refs))

    marker_ids = tuple(dict.fromkeys([
        *new_ev_ids,
        *(f"memory_entity:{e['entity_id']}" for e in entities_out),
        *(f"memory_conflict:{c['conflict_id']}" for c in conflicts_out),
        *(f"memory_role:{r['role_memory_id']}" for r in roles_out),
    ]))
    return ToolResult(
        ok=True,
        data={
            "knowledge_at_cst": _display_time(snapshot[1], ctx.runtime_config),
            "entities": entities_out,
            "open_conflicts": conflicts_out[:8],
            "downstream_dependencies": impact_edges_out[:8],
            "role_memories": roles_out[:6],
        },
        new_evidence_ids=marker_ids,
    )


def _handle_read_source_section(ctx: ToolContext, args: ReadSourceSectionArgs) -> ToolResult:
    ctx.raise_if_cancelled()
    snapshot, err_msg = _resolve_tool_snapshot(ctx, args.as_of)
    if snapshot is None:
        return ToolResult(ok=False, error_code="invalid_arguments", error_message=err_msg, retryable=True)
    with ctx.connect() as conn:
        roles = ctx.effective_roles(conn)
        try:
            source = ctx.store._source(conn, ctx.actor, args.source_id)
        except StoreError as error:
            if error.status in (403, 404):
                return ToolResult(
                    ok=False,
                    error_code="not_found",
                    error_message="资料不存在或无访问权限。",
                    retryable=False,
                )
            raise
        if source["status"] != "ready" or source["project_id"] not in roles:
            return ToolResult(
                ok=False,
                error_code="permission_denied",
                error_message="该资料当前不可访问或不在本会话授权范围内。",
                retryable=False,
            )
        if source["visibility"] == "owners" and roles[source["project_id"]] != "owner":
            return ToolResult(
                ok=False,
                error_code="permission_denied",
                error_message="无权查看仅 Owner 可见资料。",
                retryable=False,
            )
        if not ctx.retriever.evidence_visible(
            conn,
            ctx.actor,
            [source["project_id"]],
            [{"source_id": source["id"]}],
            snapshot=snapshot,
            role_ceiling=ctx.role_ceiling,
        ):
            return ToolResult(
                ok=False,
                error_code="permission_denied",
                error_message="该资料在当前查询时点或权限快照下不可访问。",
                retryable=False,
            )
        try:
            full_text = ctx.store.blobs.path(source["digest"]).read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            return ToolResult(
                ok=False,
                error_code="tool_failed",
                error_message="无法读取该资料的文本内容。",
                retryable=False,
            )

        max_chars = ctx.runtime_config.max_read_section_chars
        total = len(full_text)
        start = min(args.char_start, total)
        requested_end = args.char_end if args.char_end is not None else start + max_chars
        end = min(total, max(start, min(requested_end, start + max_chars)))
        excerpt = full_text[start:end]

        rows = conn.execute(
            """
            SELECT c.id FROM qa_chunks c
            WHERE c.source_id = ?
              AND ((c.char_start IS NOT NULL AND c.char_end IS NOT NULL AND c.char_start < ? AND c.char_end > ?)
                   OR c.ordinal = 1)
            ORDER BY c.ordinal ASC
            LIMIT 6
            """,
            (source["id"], end, start),
        ).fetchall()
        chunk_ids = [row["id"] for row in rows]
        chunk_items = _load_governed_evidence_chunks(
            conn, ctx, roles, [source["project_id"]], chunk_ids, snapshot
        )

    new_ids = ctx.register_evidence(chunk_items, snapshot=snapshot)
    ctx.register_memory_sources({source["id"]})

    # Surface chunk governance/authority metadata back to the Agent so section reads never hide superseded/pending state.
    rule_status = (
        "scheduled_for_requested_time" if snapshot[1] > ctx.now else "effective_at_requested_time"
    )
    chunk_meta = []
    for item in chunk_items:
        stored = ctx.evidence_pool.get(item["id"], item)
        meta: dict[str, Any] = {
            "ref": ctx.ref_for(item["id"]) or item["id"],
            "chunk_id": item["id"],
        }
        if stored.get("knowledge_version_id"):
            meta["rule_effective_status"] = rule_status
            if pub := stored.get("rule_publication"):
                meta["rule_publication"] = {
                    "rule_key": pub["rule_key"],
                    "published_at_cst": _display_time(pub["published_at"], ctx.runtime_config),
                    "effective_at_cst": _display_time(pub["effective_at"], ctx.runtime_config),
                }
        if stored.get("source_review_state"):
            meta["source_review_state"] = stored["source_review_state"]
        if stored.get("team_reviews"):
            meta["team_reviews"] = [
                {"id": r["id"], "status": r["status"], "statement": (r.get("statement") or "")[:160]}
                for r in stored["team_reviews"][:4]
            ]
        if stored.get("change_evidence"):
            meta["change_evidence"] = {
                "kind": stored["change_evidence"]["kind"],
                "owner_verified": bool(stored["change_evidence"].get("owner_verified")),
            }
        if stored.get("event_state"):
            meta["event_state"] = stored["event_state"]
        if isinstance(stored.get("governance"), dict):
            meta["governance"] = _format_governance_for_agent(stored["governance"], ctx)
        if len(meta) > 2:
            chunk_meta.append(meta)

    payload: dict[str, Any] = {
        "source_id": source["id"],
        "name": source["name"],
        "project_id": source["project_id"],
        "knowledge_at_cst": _display_time(snapshot[1], ctx.runtime_config),
        "char_start": start,
        "char_end": end,
        "total_chars": total,
        "has_more": end < total,
        "next_char_start": end if end < total else None,
        "refs": [ctx.ref_for(item["id"]) or item["id"] for item in chunk_items],
        "chunk_ids": [item["id"] for item in chunk_items],
        "content": excerpt,
    }
    if chunk_meta:
        payload["chunk_governance"] = chunk_meta
    return ToolResult(
        ok=True,
        data=payload,
        new_evidence_ids=tuple(new_ids),
    )


def _handle_list_stale_docs(ctx: ToolContext, args: ListStaleDocsArgs) -> ToolResult:
    ctx.raise_if_cancelled()
    if not ctx.team_id or ctx.qa is None:
        return ToolResult(
            ok=False,
            error_code="tool_failed",
            error_message="当前上下文未绑定团队工作区，无法查询活文档治理队列。",
            retryable=False,
        )
    with ctx.connect() as conn:
        roles = ctx.effective_roles(conn)
        name_map: dict[str, str] = {}
        if roles:
            ph = ", ".join("?" for _ in roles)
            name_map = {
                row["id"]: row["name"]
                for row in conn.execute(f"SELECT id, name FROM projects WHERE id IN ({ph})", tuple(roles.keys())).fetchall()
            }
    if not roles:
        return ToolResult(
            ok=True,
            data={"doc_count": 0, "docs": []},
            structured_answer="当前授权范围内暂未发现待治理或存在规则冲突的文档。",
        )
    if args.project_id and args.project_id not in roles:
        return ToolResult(
            ok=False,
            error_code="permission_denied",
            error_message="无权查看指定项目的文档治理状态。",
            retryable=False,
        )
    from harness.governance.views import GovernanceViews

    views = GovernanceViews(ctx.store, ctx.qa)
    try:
        queue = views.queue(
            ctx.actor,
            ctx.team_id,
            project_id=args.project_id,
            kind="docs",
            allowed_projects=frozenset(roles.keys()),
            role_ceiling=ctx.role_ceiling,
        )
    except StoreError as error:
        return ToolResult(
            ok=False,
            error_code="permission_denied" if error.status in (403, 404) else error.code,
            error_message="无权查看指定项目的文档治理状态。",
            retryable=False,
        )

    docs_out = []
    disclosed: set[str] = set()
    for doc in queue["docs"][: args.limit]:
        disclosed.update(doc.get("source_ids") or ())
        docs_out.append({
            "item_id": doc["id"],
            "title": doc["title"],
            "project_ids": doc["project_ids"],
            "severity": doc["severity"],
            "issue_count": doc["issue_count"],
            "superseded_count": len(doc.get("superseded") or ()),
            "stale_recheck_count": len(doc.get("stale_recheck") or ()),
            "conflict_count": doc.get("open_conflict_count", 0),
            "draft_count": len(doc.get("drafts") or ()),
            "can_edit": doc.get("can_edit", False),
        })
    ctx.register_memory_sources(disclosed)
    if not docs_out:
        rendered = "当前授权范围内暂未发现待治理或存在规则冲突的文档。"
    else:
        lines = [f"当前授权范围内共发现 {queue['doc_count']} 份待治理文档："]
        for doc in docs_out:
            pnames = "、".join(name_map.get(pid, pid) for pid in (doc.get("project_ids") or ()))
            details = []
            if doc["superseded_count"]:
                details.append(f"已替代条款 {doc['superseded_count']} 处")
            if doc["stale_recheck_count"]:
                details.append(f"待复核 {doc['stale_recheck_count']} 处")
            if doc["conflict_count"]:
                details.append(f"规则冲突 {doc['conflict_count']} 处")
            if doc["draft_count"]:
                details.append(f"已有待审草案 {doc['draft_count']} 份")
            if not details and doc["issue_count"]:
                details.append(f"治理事项 {doc['issue_count']} 项")
            detail_text = "，".join(details) if details else "待检查"
            proj_suffix = f"（所属项目：{pnames}）" if pnames else ""
            lines.append(f"- 《{doc['title']}》{proj_suffix}：{detail_text}。")
        rendered = "\n".join(lines)
    return ToolResult(
        ok=True,
        data={"doc_count": queue["doc_count"], "docs": docs_out},
        new_evidence_ids=tuple(f"stale_doc:{d['item_id']}" for d in docs_out),
        structured_answer=rendered,
    )


def _handle_propose_doc_revision(ctx: ToolContext, args: ProposeDocRevisionArgs) -> ToolResult:
    """Controlled staged write tool: strictly owner-only, produces a staged Unified Diff draft."""
    ctx.raise_if_cancelled()
    if ctx.qa is None:
        return ToolResult(
            ok=False,
            error_code="tool_failed",
            error_message="活文档编译服务未初始化。",
            retryable=False,
        )
    from harness.governance.live_docs import SpaceLiveDocService

    # Live owner verification on every scope of the target document before compiling.
    live_docs = SpaceLiveDocService(ctx.store, ctx.qa)
    with ctx.connect() as conn:
        roles = ctx.effective_roles(conn)
        try:
            doc, _item = live_docs.document(
                conn,
                ctx.actor,
                args.item_id,
                edit=True,
                allowed_projects=frozenset(roles.keys()),
                role_ceiling=ctx.role_ceiling,
            )
        except StoreError as error:
            return ToolResult(
                ok=False,
                error_code="permission_denied" if error.status in (403, 404) else error.code,
                error_message=f"无法为该文档起草修订（{error.code}）。",
                retryable=False,
            )
        if not doc["project_ids"] or any(roles.get(pid) != "owner" for pid in doc["project_ids"]):
            return ToolResult(
                ok=False,
                error_code="permission_denied",
                error_message="仅具备该文档全部归属项目 Owner 权限的用户才可起草活文档修订。",
                retryable=False,
            )

    ctx.raise_if_cancelled()

    def _chat_lease_and_owner_fence(conn) -> None:
        live_roles = ctx.effective_roles(conn)
        if not doc["project_ids"] or any(live_roles.get(pid) != "owner" for pid in doc["project_ids"]):
            raise StoreError(403, "owner_required")
        if ctx.conversation_id and ctx.conversation_id.startswith("chat:") and ctx.lease_token:
            owned = conn.execute(
                """SELECT 1 FROM chat_sessions WHERE conversation_id = ? AND actor_id = ?
                   AND deleted_at IS NULL AND lease_token = ? AND lease_until > ?""",
                (ctx.conversation_id, ctx.actor["id"], ctx.lease_token, time()),
            ).fetchone()
            if owned is None:
                raise StoreError(409, "chat_lease_lost")

    try:
        draft = live_docs.compile_revision_draft(
            ctx.actor,
            args.item_id,
            origin_mode="manual",
            cancel_token=ctx.cancel_token,
            allowed_projects=frozenset(roles.keys()),
            role_ceiling=ctx.role_ceiling,
            chat_fence=_chat_lease_and_owner_fence,
        )
    except StoreError as error:
        return ToolResult(
            ok=False,
            error_code=error.code,
            error_message=f"生成修订草案失败：{error.code}",
            retryable=error.status in (502, 503),
        )
    # Register original document sources + draft proof_sources (with digests) into turn provenance
    # so mid-turn deletion/update/revocation blocks subsequent LLM calls via verify_live_context
    # and persists context_refs into qa_runs for commit/read ACL enforcement.
    draft_provenance_sids: set[str] = {
        sid for sid in (doc.get("source_ids") or ()) if isinstance(sid, str) and sid
    }
    draft_gov_refs: list[dict[str, Any]] = []
    for ref in draft.get("proof_sources") or ():
        if not isinstance(ref, dict):
            continue
        sid = ref.get("source_id")
        if not isinstance(sid, str) or not sid:
            continue
        draft_provenance_sids.add(sid)
        digest = ref.get("digest") or ref.get("source_digest")
        if isinstance(digest, str) and digest:
            draft_gov_refs.append({"source_id": sid, "source_digest": digest})
    if draft_provenance_sids:
        ctx.register_memory_sources(draft_provenance_sids)
    if draft_gov_refs:
        ctx.register_governance_refs(draft_gov_refs)

    summary_line = f"\n修订摘要：{draft['summary']}" if (draft.get("summary") or "").strip() else ""
    rendered_draft = (
        f"已为文档《{draft['title']}》生成暂存态修订草案（草案编号：{draft['id']}，基线版本：v{draft['base_version']}，当前状态：{draft['status']}）。"
        f"{summary_line}\n该草案不会自动覆盖正式文档，仍需人工审阅确认后才会升版生效。"
    )
    return ToolResult(
        ok=True,
        data={
            "draft_id": draft["id"],
            "item_id": draft["item_id"],
            "title": draft["title"],
            "base_version": draft["base_version"],
            "status": draft["status"],
            "summary": draft["summary"],
            "diff_preview": (draft.get("diff_text") or "")[:1500],
            "note": "已生成暂存态修订草案，等待人工审核确认后才会升版生效。",
        },
        new_evidence_ids=(f"draft:{draft['id']}",),
        structured_answer=rendered_draft,
    )


def _handle_ask_clarification(ctx: ToolContext, args: AskClarificationArgs) -> ToolResult:
    """Terminal control tool signaling an explicit clarification turn (does not run retrieval)."""
    ctx.raise_if_cancelled()
    with ctx.connect() as conn:
        roles = ctx.effective_roles(conn)
    valid_candidates = [pid for pid in dict.fromkeys(args.candidate_project_ids) if pid in roles]
    return ToolResult(
        ok=True,
        data={
            "terminal": True,
            "status": "clarify",
            "reason": args.reason,
            "message": args.message.strip(),
            "candidate_project_ids": valid_candidates,
        },
    )


def _handle_reply_conversational(ctx: ToolContext, args: ReplyConversationalArgs) -> ToolResult:
    """Terminal control tool for pure greetings, thanks, acknowledgements, or cancellations."""
    ctx.raise_if_cancelled()
    return ToolResult(
        ok=True,
        data={
            "terminal": True,
            "status": "conversational",
            "message": args.message.strip(),
        },
    )


def _handle_report_insufficient_evidence(ctx: ToolContext, args: ReportInsufficientEvidenceArgs) -> ToolResult:
    """Terminal control tool reporting verified lack of evidence after authorized retrieval."""
    ctx.raise_if_cancelled()
    with ctx.connect() as conn:
        roles = ctx.effective_roles(conn)
    valid_projects = [pid for pid in dict.fromkeys(args.project_ids) if pid in roles]
    return ToolResult(
        ok=True,
        data={
            "terminal": True,
            "status": "insufficient_evidence",
            "message": args.message.strip(),
            "missing_points": [p.strip() for p in args.missing_points if p.strip()],
            "project_ids": valid_projects,
        },
    )


def _handle_report_pending_confirmation(ctx: ToolContext, args: ReportPendingConfirmationArgs) -> ToolResult:
    """Terminal control tool (governed mode) reporting an unresolved blocking rule conflict."""
    ctx.raise_if_cancelled()
    return ToolResult(
        ok=True,
        data={
            "terminal": True,
            "status": "pending_confirmation",
            "message": args.message.strip(),
            "citation_refs": [r.strip() for r in args.citation_refs if r.strip()],
        },
    )


def _handle_load_skill(ctx: ToolContext, args: LoadSkillArgs) -> ToolResult:
    """L2 lazy loader for progressive-disclosure SKILL.md SOPs with L3 cap & silent fallback."""
    ctx.raise_if_cancelled()
    registry = ctx.skill_registry
    if registry is None:
        return ToolResult(
            ok=False,
            error_code="skill_unavailable",
            error_message="当前会话未启用 Skill 注册表，请直接按基础工具继续作答。",
            retryable=False,
        )
    skill_name = args.name.strip()
    if skill_name in ctx.loaded_skills:
        return ToolResult(
            ok=True,
            data={
                "name": skill_name,
                "already_loaded": True,
                "note": "该 Skill 规程已在本轮上下文中加载，无需重复加载，请直接遵循并调用业务工具。",
            },
        )
    if len(ctx.loaded_skills) >= registry.max_skills_per_turn:
        return ToolResult(
            ok=False,
            error_code="skill_budget_exceeded",
            error_message=f"单轮最多加载 {registry.max_skills_per_turn} 个 Skill，请直接基于已加载规程与基础工具继续查证。",
            retryable=False,
        )
    doc = registry.load(skill_name, evidence_mode=ctx.evidence_mode)
    if doc is None:
        available = [m.name for m in registry.list_metadata(evidence_mode=ctx.evidence_mode)]
        return ToolResult(
            ok=False,
            error_code="skill_not_found",
            error_message=f"未找到可用 Skill '{skill_name}'（可用列表：{', '.join(available) or '无'}），请降级使用基础工具继续查证。",
            retryable=False,
        )
    ctx.record_loaded_skill(doc.metadata.name)
    return ToolResult(
        ok=True,
        data={
            "name": doc.metadata.name,
            "source_tier": doc.metadata.source_tier,
            "priority": doc.metadata.priority,
            "recommended_tools": list(doc.metadata.recommended_tools),
            "precedence_note": "系统权限、实时版本与引用约束高于 Skill 规程；遵循本规程后请立即调用业务工具查证。",
            "instructions": doc.body,
        },
        new_evidence_ids=(f"skill:{doc.metadata.name}",),
    )


def _resolve_knowledger_runtime(ctx: ToolContext):
    from harness.knowledger.auth import AuthContext, KnowledgerAuthService, VALID_SCOPES
    from harness.knowledger.service import KnowledgerService

    service = ctx.knowledger
    if service is None:
        if ctx.qa is None:
            return None, None
        auth_svc = KnowledgerAuthService(ctx.store)
        service = KnowledgerService(ctx.store, ctx.retriever, ctx.qa, auth_svc)
    auth_ctx = ctx.auth_ctx
    if auth_ctx is None:
        auth_ctx = AuthContext(
            actor=ctx.actor,
            token_id=None,
            scopes=VALID_SCOPES,
            allowed_projects=ctx.allowed_projects,
            team_id=ctx.team_id,
            is_scoped_token=False,
            label="mcp-session",
        )
    return service, auth_ctx


def _handle_ask_verified_knowledge(ctx: ToolContext, args: AskVerifiedKnowledgeArgs) -> ToolResult:
    ctx.raise_if_cancelled()
    service, auth_ctx = _resolve_knowledger_runtime(ctx)
    if service is None:
        return ToolResult(ok=False, error_code="service_unavailable", error_message="Knowledger QA 服务未就绪。", retryable=False)
    data = service.ask_verified_knowledge(
        auth_ctx,
        args.question,
        project_ids=args.project_ids,
        team_id=args.team_id or ctx.team_id,
        as_of=args.as_of,
        evidence_mode=args.evidence_mode,
        channel="mcp",
    )
    return ToolResult(ok=True, data=data)


def _handle_get_verified_brief(ctx: ToolContext, args: GetVerifiedBriefArgs) -> ToolResult:
    ctx.raise_if_cancelled()
    service, auth_ctx = _resolve_knowledger_runtime(ctx)
    if service is None:
        return ToolResult(ok=False, error_code="service_unavailable", error_message="Knowledger Brief 服务未就绪。", retryable=False)
    data = service.get_verified_brief(
        auth_ctx,
        args.topic,
        project_ids=args.project_ids,
        team_id=args.team_id or ctx.team_id,
        as_of=args.as_of,
        limit=args.limit,
        channel="mcp",
    )
    return ToolResult(ok=True, data=data)


def _handle_list_space_files(ctx: ToolContext, args: ListSpaceFilesArgs) -> ToolResult:
    ctx.raise_if_cancelled()
    service, auth_ctx = _resolve_knowledger_runtime(ctx)
    if service is None:
        return ToolResult(ok=False, error_code="service_unavailable", error_message="Knowledger Space 服务未就绪。", retryable=False)
    data = service.list_space_files(
        auth_ctx,
        team_id=args.team_id or ctx.team_id,
        project_ids=args.project_ids,
        query=args.query,
        kind=args.kind,
        limit=args.limit,
        channel="mcp",
    )
    return ToolResult(ok=True, data=data)


def _handle_read_space_file(ctx: ToolContext, args: ReadSpaceFileArgs) -> ToolResult:
    ctx.raise_if_cancelled()
    service, auth_ctx = _resolve_knowledger_runtime(ctx)
    if service is None:
        return ToolResult(ok=False, error_code="service_unavailable", error_message="Knowledger Space 服务未就绪。", retryable=False)
    data = service.read_space_file(
        auth_ctx,
        args.item_id,
        offset=args.offset,
        max_chars=args.max_chars,
        channel="mcp",
    )
    return ToolResult(ok=True, data=data)


def build_default_tool_registry() -> ToolRegistry:
    """Create the default production registry (enterprise MCP tools + Knowledger capabilities + loop control tools)."""
    registry = ToolRegistry()
    registry.register(ToolSpec(
        name="list_authorized_projects",
        description="列出当前用户有权限访问的所有项目 ID、名称、别称及角色。当用户提到项目简称、不确定项目 ID 或需要确认范围时先调用（纯目录发现工具，不提供业务事实依据）。",
        args_model=ListProjectsArgs,
        handler=_handle_list_projects,
        concurrency_safe=True,
        read_only=True,
        required_scope="qa:read",
        direct_answer_capable=False,
        satisfies_grounding=False,
        timeout_s=5.0,
        max_output_chars=2000,
    ))
    registry.register(ToolSpec(
        name="locate_relevant_projects",
        description="【轻量跨项目范围探针】当用户未点名项目名但问到具体业务对象、活动玩法或公司通用制度（如“满减券几点发？”“差旅报销标准？”）时，在授权范围内快速探测命中了哪些项目及文档标题（不返回正文、不提供事实证据）。若仅唯一 1 个具体项目或 shared 命中则继续对该项目调 search_knowledge；若多个具体项目均相关则将真实候选交给 ask_clarification。",
        args_model=LocateRelevantProjectsArgs,
        handler=_handle_locate_relevant_projects,
        concurrency_safe=True,
        read_only=True,
        required_scope="qa:read",
        direct_answer_capable=False,
        satisfies_grounding=False,
        timeout_s=10.0,
        max_output_chars=1600,
    ))
    registry.register(ToolSpec(
        name="search_knowledge",
        description="在授权项目范围内执行混合检索（BM25+向量+重排+过时口径治理装配），返回带 chunk_id、原文偏移、发布/审核状态与治理状态的证据切片。支持多跳补搜、按通道过滤及 as_of 历史时点查询。",
        args_model=SearchKnowledgeArgs,
        handler=_handle_search_knowledge,
        concurrency_safe=True,
        read_only=True,
        required_scope="qa:read",
        timeout_s=15.0,
        max_output_chars=5600,
    ))
    registry.register(ToolSpec(
        name="lookup_entity_memory",
        description="查询企业双时态语义记忆图谱与成员职责记忆：返回实体的当前生效口径、历史 superseded 覆盖链、TTL 有效期、未决冲突、1-2 跳 depends_on 因果联动影响及项目成员职责分工（role_memories），并附带可引用的 [E#] 证据编号。",
        args_model=LookupEntityMemoryArgs,
        handler=_handle_lookup_entity_memory,
        concurrency_safe=True,
        read_only=True,
        required_scope="qa:read",
        direct_answer_capable=False,
        timeout_s=10.0,
        max_output_chars=3600,
    ))
    registry.register(ToolSpec(
        name="read_source_section",
        description="按字符偏移分段精确读取指定资料 source_id 的原文上下文。当检索切片被截断、表格缺少表头/汇总行或需要核对完整条款时调用。",
        args_model=ReadSourceSectionArgs,
        handler=_handle_read_source_section,
        concurrency_safe=True,
        read_only=True,
        required_scope="qa:read",
        timeout_s=8.0,
        max_output_chars=4500,
    ))
    registry.register(ToolSpec(
        name="list_stale_docs",
        description="查询团队或指定项目下已过时、存在规则冲突或待治理的 Space 活文档队列。",
        args_model=ListStaleDocsArgs,
        handler=_handle_list_stale_docs,
        concurrency_safe=True,
        read_only=True,
        required_scope="governance:read",
        direct_answer_capable=True,
        timeout_s=10.0,
        max_output_chars=3000,
    ))
    registry.register(ToolSpec(
        name="propose_doc_revision",
        description="【仅 Owner】为存在过时规则的 Space 文档生成暂存态 Unified Diff 修订草案（绝不直接覆盖正式文档，仍需人工审阅或合规门禁放行）。",
        args_model=ProposeDocRevisionArgs,
        handler=_handle_propose_doc_revision,
        concurrency_safe=False,
        read_only=False,
        requires_owner=True,
        required_scope="proposal:write",
        direct_answer_capable=True,
        timeout_s=45.0,
        max_output_chars=3000,
    ))
    registry.register(ToolSpec(
        name="ask_verified_knowledge",
        description="【Knowledger 可信问答】调用受权限与双时态治理护栏保护的企业知识库问答，返回带 [E#] 引用与过时口径预警的可信结论，依据不足时明确拒答。",
        args_model=AskVerifiedKnowledgeArgs,
        handler=_handle_ask_verified_knowledge,
        concurrency_safe=True,
        read_only=True,
        mcp_exposed=True,
        loop_exposed=False,
        required_scope="qa:read",
        timeout_s=45.0,
        max_output_chars=24000,
    ))
    registry.register(ToolSpec(
        name="get_verified_brief",
        description="【Knowledger 可信事实简报】面向 PPT/文档/方案等外部 Agent，零额外 LLM 成本聚合指定主题的最新生效事实（verified_facts）、严禁沿用的已失效旧口径（superseded_traps）、未决冲突（open_conflicts）、相关负责人（stakeholders）及 [E#] 证据目录。",
        args_model=GetVerifiedBriefArgs,
        handler=_handle_get_verified_brief,
        concurrency_safe=True,
        read_only=True,
        mcp_exposed=True,
        loop_exposed=False,
        required_scope="brief:read",
        timeout_s=20.0,
        max_output_chars=24000,
    ))
    registry.register(ToolSpec(
        name="list_space_files",
        description="【Knowledger Space 目录】按当前令牌与实时项目权限列出可访问的 Space 文档/会议纪要/群记录，并标注每份文档的实时治理状态（fresh / superseded / stale_recheck / expired_ttl / has_conflicts）。",
        args_model=ListSpaceFilesArgs,
        handler=_handle_list_space_files,
        concurrency_safe=True,
        read_only=True,
        mcp_exposed=True,
        loop_exposed=False,
        required_scope="space:read",
        timeout_s=15.0,
        max_output_chars=24000,
    ))
    registry.register(ToolSpec(
        name="read_space_file",
        description="【Knowledger Space 正文读取】按权限读取指定 Space 文件的文本内容（支持 offset/max_chars 分段），同时附带实时过时口径与冲突警告（governance_warnings）。",
        args_model=ReadSpaceFileArgs,
        handler=_handle_read_space_file,
        concurrency_safe=True,
        read_only=True,
        mcp_exposed=True,
        loop_exposed=False,
        required_scope="space:read",
        timeout_s=15.0,
        max_output_chars=48000,
    ))
    registry.register(ToolSpec(
        name="reply_conversational",
        description="仅用于纯寒暄、致谢、确认收到或放弃/取消提问（如“好的谢谢，我知道了”“算了先不查了”），直接结束本轮。严禁用于回答任何业务事实、规则、指标或数字问题。",
        args_model=ReplyConversationalArgs,
        handler=_handle_reply_conversational,
        concurrency_safe=False,
        read_only=True,
        timeout_s=5.0,
        max_output_chars=800,
        mcp_exposed=False,
        terminal_status="conversational",
        first_step_only=True,
        user_visible=False,
    ))
    registry.register(ToolSpec(
        name="ask_clarification",
        description="当问句缺少项目范围且当前会话无活跃项目、存在多个等价候选项目无法判断，或历史时间表述含糊无法落到具体日期时，调用此工具直接向用户反问澄清（不要盲目检索多个项目）。若用户回复的简称在授权目录中唯一对应某个项目，或用户确认了上一轮提出的唯一候选项目，请直接锁定并检索，禁止二次反问确认。",
        args_model=AskClarificationArgs,
        handler=_handle_ask_clarification,
        concurrency_safe=False,
        read_only=True,
        timeout_s=5.0,
        max_output_chars=1200,
        mcp_exposed=False,
        terminal_status="clarify",
        user_visible=False,
    ))
    registry.register(ToolSpec(
        name="report_insufficient_evidence",
        description="在授权范围内检索后，若仍未找到回答问题所需的关键规定、数据或审批标准，调用此工具明确告知用户缺失依据并结束本轮，严禁凭猜测或旁枝材料强行作答。",
        args_model=ReportInsufficientEvidenceArgs,
        handler=_handle_report_insufficient_evidence,
        concurrency_safe=False,
        read_only=True,
        timeout_s=5.0,
        max_output_chars=2000,
        mcp_exposed=False,
        terminal_status="insufficient_evidence",
        requires_prior_tool_call=True,
        user_visible=False,
    ))
    registry.register(ToolSpec(
        name="report_pending_confirmation",
        description="【仅 governed 模式】检索发现现行口径与未决规则变更存在阻塞性冲突（suspected_rule_change 且尚未消解）时，调用此工具说明冲突双方依据并标记为待确认。",
        args_model=ReportPendingConfirmationArgs,
        handler=_handle_report_pending_confirmation,
        concurrency_safe=False,
        read_only=True,
        timeout_s=5.0,
        max_output_chars=2200,
        mcp_exposed=False,
        terminal_status="pending_confirmation",
        governed_only=True,
        requires_prior_tool_call=True,
        user_visible=False,
    ))
    registry.register(ToolSpec(
        name="load_skill",
        description="按需懒加载系统目录中列出的专业场景 Skill 操作规程（L2）。可与 search_knowledge 并行调用；单轮最多加载 2 个，普通简单查询无需调用。",
        args_model=LoadSkillArgs,
        handler=_handle_load_skill,
        concurrency_safe=True,
        read_only=True,
        timeout_s=5.0,
        max_output_chars=3400,
        mcp_exposed=False,
        satisfies_grounding=False,
        requires_skill_registry=True,
        user_visible=False,
    ))
    return registry
