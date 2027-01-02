"""Selective, lease-fenced async extractor for M1 bi-temporal operating memory."""

from __future__ import annotations

from array import array
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
import math
import os
from time import perf_counter, time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from harness.backend.knowledge import iso_time
from harness.backend.store import StoreError, identifier
from harness.backend.teams import directory_profile
from .catalog import _entity_index_document, infer_predicate_kind
from .service import OperatingMemoryService, _fts_match_expr, _quote_in_text, normalize_key


EXTRACT_PROMPT_VERSION = "operating-memory-k2-v4"
RECONCILE_PROMPT_VERSION = "operating-memory-reconcile-v3"
EXTRACT_MAX_TOKENS = 6000
RECONCILE_MAX_TOKENS = 3600
RECONCILE_MAX_CANDIDATE_EDGES = 28
EXTRACT_WINDOW_CHARS = 10000
EXTRACT_WINDOW_OVERLAP = 600
EXTRACT_MAX_WINDOWS = 8
EXTRACT_WINDOW_WORKERS = 3
LEASE_SECONDS = 300


def _extract_window_workers() -> int:
    raw = os.environ.get("HARNESS_EXTRACT_WINDOW_WORKERS", "").strip()
    if raw:
        try:
            return max(1, min(4, int(raw)))
        except ValueError:
            pass
    return EXTRACT_WINDOW_WORKERS


def _coerce_text_field(val, *, max_len: int | None = None):
    if isinstance(val, list):
        parts: list[str] = []
        for item in val:
            if item is None or isinstance(item, (dict, list)):
                continue
            text = str(item).strip()
            if text:
                parts.append(text)
        joined = ", ".join(parts)
        return joined[:max_len] if max_len is not None else joined
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    return val

EXTRACTION_PROMPT = """你是结构化运行记忆提取器。请从给定的单份资料、事实记录、会议纪要或对话文本中，抽取明确陈述的【实体事实、属性状态、实体间关系、依赖规则与状态变更】以及【明确成员职责】，用于后台语义图谱构建、冲突覆写与多跳关联检索。

硬性规则：
1. **忠实抽取所有明确陈述的客观事实与状态变更**（支持中文与英文原文；严禁脑补原文未写的细节）：
   - **必须抽取**：文档、事实清单、会议或对话中明确陈述的实体属性（地点、时间、数值、额度、人选、归属、偏好、配置、角色、关系）、业务规则、决策承诺，以及发言人对既有状态的**更新/变更**。
   - **严禁误抽噪音**：**绝不要**把单纯的提问、尚未拍板的假设、寒暄客套、或助手给出的通用建议/模板/选项清单抽成既定事实。
2. **逐字引文与同语言忠实原则**：
   - 每条 assertion 和 role_memory 必须携带 `quote`，且必须是原文中的**逐字连续片段**（英文原文必须保留英文原句，不得翻译改写 `quote`）。
   - **同语言输出**：`subject`、`value`、`object`、`condition`、`fact` 和 `subject_aliases` 必须与原文主体语言保持一致（中文原文用中文，英文原文保留英文原词与短语，中英混排保留原文实体名称）；**严禁把英文原文中的实体名、状态值或事实陈述翻译成中文**（`relation` 可统一使用简短规范的英文蛇形标识符如 `current_address` / `depends_on` / `screen_time_limit`）。
3. 严格执行规范实体对齐（EDC）与**实体名洁净原则**：
   - 先核对 `existing_entities`（含 `id`、`name`、`aliases`、`description`、`relations`、`active_states`）。
   - 若原文主体与 `existing_entities` 中某条目语义一致（包括同义词、简称或别称），**必须将 `reuse_entity_id` 填为该条目的精确 `id`**，并尽量复用其规范 `name` 与 `relation`（把原文新出现的简称或别称填入 `subject_aliases`）。
   - 若 `object` 与 `existing_entities` 中某条目语义一致，**同样必须将 `reuse_object_entity_id` 填为该条目的精确 `id`** 并尽量复用其规范 `name`，防止关系与依赖断链。
   - **主体名与可变值剥离**：`subject` 必须命名**稳定的实体、概念或属性归属**（如 `"总部办公地址"`、`"采购免审额度"`、`"Boeing"`、`"当前工作岗位"`），**严禁把当前可变数值、期限或具体取值焊死在 `subject` 名称中**（具体数值/状态应放在 `value` 字段）。
   - 若确属新实体，对应 `reuse_entity_id` / `reuse_object_entity_id` 填 `null`。严禁编造不在 `existing_entities` 中的实体 ID。
4. 明确标注【实体间关系】与【因果/引用依赖】，使用受控 `predicate_kind`：
   - **因果/引用依赖**：当某项规则、配置或文档**依赖或引用**另一实体的值（一旦后者变更前者需同步核对）时，`relation` **统一填 `"depends_on"`**，`predicate_kind` 填 `"depends_on"`，并在 `object` 填写被依赖的规范实体名、`object_type` 填其类型。
   - **实体间关系（利于多跳关联）**：当事实明确连接两个命名实体（例如某公司的 CEO/创始人、某作品的作者/发布方、某项目负责人、某城市所属国家、某服务调用的组件），将目标实体填入 `object` 与 `object_type`，同时将核心取值填入 `value`；若仅为静态成员隶属或地理归属，可使用 `predicate_kind: "membership_or_location"`，其余属性/关系/职位/作者等使用 `predicate_kind: "state_value"` 或 `"owned_by"` / `"effective_window"`；纯标量数值/日期无指向实体时 `object` 与 `object_type` 填 `null`。
5. **最小条件原则（`condition` 洁净）与有效期**：
   - `condition` **仅**用于保留真正的适用范围、分组前提或例外条件（如 `"外包类除外"`、`"仅限上海团队"`）；**严禁**把背景故事、变更原因或对话铺垫塞进 `condition`，无明确限定条件时必须填 `""`。
   - 若原文明确给出临时规则或阶段口径的失效/截止时间，在 `valid_until` 填带时区的 ISO-8601 时间（如 `"2026-12-31T23:59:59+08:00"`），否则填 `null`。
6. `role_memories` 仅当原文明确指明某成员的职责/任务/流程分工，且能对应到 `project_members` 中的真实 `user_id` 时才输出；无对应 `user_id` 时输出空数组。
7. 用 `operation` 区分具体状态写入与“维持不变”声明：
   - `"upsert"`（默认）：原文明确给出具体事实值、关系、修订后新值、条件变化或废止结论，`value` 必填具体内容。
   - `"keep_unchanged"`：原文仅声明既有规则维持原状且未给出新值；建议直接省略，若输出则标 `"keep_unchanged"`。
8. 面对较长资料或密集事实清单，尽量完整提炼当前窗口中所有明确陈述的实体事实、关系与状态更新（单窗最多 24 条），陈述精炼；仅当文本完全不含可沉淀事实时（例如纯寒暄、纯提问或泛泛建议）才返回 `{"assertions": [], "role_memories": []}`。

输出严格 JSON：
{
  "assertions": [
    {
      "operation": "upsert|keep_unchanged（默认 upsert；仅声明维持原状时填 keep_unchanged）",
      "reuse_entity_id": "可选：若与 existing_entities 中条目为同一实体，精确复制其 id，否则 null",
      "subject": "规范稳定主体名（不含可变数值）",
      "subject_type": "policy|resource|location|schedule|metric|deliverable|person|organization|other",
      "subject_description": "可选：新实体的一句话定义，无则空字符串",
      "subject_aliases": ["可选：原文中出现的简称或别称"],
      "predicate_kind": "state_value|depends_on|owned_by|membership_or_location|effective_window|other",
      "relation": "简短规范属性或关系，依赖必须填 depends_on；属性如 current_address / threshold / deadline / rule_value；普通归属如 belongs_to / located_in",
      "object": "可选：被依赖或指向的规范实体名，无则 null",
      "reuse_object_entity_id": "可选：若 object 与 existing_entities 中条目为同一实体，精确复制其 id，否则 null",
      "object_type": "当 object 非空时必填（policy|resource|location|schedule|metric|deliverable|person|organization|other），无 object 时填 null",
      "value": "当 operation=upsert 时必填核心值或结论摘要；operation=keep_unchanged 时可为空字符串或 null",
      "condition": "仅填真正适用范围或例外条件，无则空字符串",
      "valid_until": "可选：仅当原文明确给出临时规则到期时间时填带时区 ISO-8601 字符串，否则 null",
      "fact": "不超过200字的完整客观陈述（含条件）",
      "quote": "原文逐字片段",
      "confidence": 0.9
    }
  ],
  "role_memories": [
    {
      "user_id": "必须来自 project_members 中的真实 user_id",
      "facet": "role|tasks|workflow|knowhow",
      "domain": "职责领域简称，如 财务采购 / 发版运维",
      "summary": "不超过200字的职责陈述",
      "quote": "原文逐字片段",
      "confidence": 0.8
    }
  ]
}"""


def split_extraction_windows(
    raw_text: str,
    *,
    max_chars: int = EXTRACT_WINDOW_CHARS,
    overlap_chars: int = EXTRACT_WINDOW_OVERLAP,
    max_windows: int = EXTRACT_MAX_WINDOWS,
) -> list[str]:
    """Split long texts along paragraph/line boundaries with overlap; every slice is verbatim."""
    if not raw_text:
        return [""]
    limit = max(256, int(max_chars))
    overlap = max(0, min(int(overlap_chars), limit // 3))
    cap = max(1, int(max_windows))
    n = len(raw_text)
    if n <= limit:
        return [raw_text]

    windows: list[str] = []
    start = 0
    while start < n and len(windows) < cap:
        if n - start <= limit:
            windows.append(raw_text[start:n])
            break
        hard_end = start + limit
        min_end = start + (limit // 2)
        end = hard_end
        for sep in ("\n\n", "\n", "。", "！", "？", ". ", " "):
            pos = raw_text.rfind(sep, min_end, hard_end)
            if pos != -1:
                end = pos + len(sep)
                break
        if end <= start or end > hard_end:
            end = hard_end
        windows.append(raw_text[start:end])
        if end >= n:
            break
        if overlap > 0:
            raw_next = max(start + 1, end - overlap)
            nl = raw_text.find("\n", raw_next, max(raw_next, end - 64))
            next_start = (nl + 1) if (nl != -1 and nl + 1 < end) else raw_next
        else:
            next_start = end
        start = max(start + 1, next_start)
    return windows


def _window_catalog_query(window_text: str) -> str:
    """Build a representative entity-recall query covering both head and tail of a window."""
    if len(window_text) <= 4000:
        return window_text
    return window_text[:2400] + "\n" + window_text[-1600:]


def _merge_usage(acc: dict | None, delta: dict | None) -> dict:
    base = acc or {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
        "seconds": 0.0,
        "prompt_version": EXTRACT_PROMPT_VERSION,
    }
    if not delta:
        return dict(base)
    return {
        "prompt_tokens": int(base.get("prompt_tokens", 0)) + int(delta.get("prompt_tokens", 0)),
        "completion_tokens": int(base.get("completion_tokens", 0)) + int(delta.get("completion_tokens", 0)),
        "reasoning_tokens": int(base.get("reasoning_tokens", 0)) + int(delta.get("reasoning_tokens", 0)),
        "total_tokens": int(base.get("total_tokens", 0)) + int(delta.get("total_tokens", 0)),
        "seconds": round(float(base.get("seconds", 0.0)) + float(delta.get("seconds", 0.0)), 4),
        "prompt_version": base.get("prompt_version") or EXTRACT_PROMPT_VERSION,
    }


def auto_extract_enabled() -> bool:
    return os.environ.get("HARNESS_OPERATING_MEMORY_AUTO_EXTRACT", "").strip().lower() in {
        "1", "true", "yes", "on",
    }


_VALID_ENTITY_TYPES = frozenset({
    "policy", "resource", "location", "schedule", "metric",
    "deliverable", "person", "organization", "other",
})
_VALID_PREDICATE_KINDS = frozenset({
    "state_value", "depends_on", "owned_by",
    "membership_or_location", "effective_window", "other",
})


class ExtractedAssertion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation: Literal["upsert", "keep_unchanged"] | None = "upsert"
    reuse_entity_id: str | None = Field(default=None, max_length=128)
    subject: str = Field(min_length=1, max_length=120)
    subject_type: Literal[
        "policy", "resource", "location", "schedule", "metric",
        "deliverable", "person", "organization", "other",
    ] = "other"
    subject_description: str = Field(default="", max_length=240)
    subject_aliases: list[str] = Field(default_factory=list, max_length=8)
    predicate_kind: Literal[
        "state_value", "depends_on", "owned_by",
        "membership_or_location", "effective_window", "other",
    ] | None = None
    relation: str = Field(min_length=1, max_length=80)
    object: str | None = Field(default=None, max_length=120)
    reuse_object_entity_id: str | None = Field(default=None, max_length=128)
    object_type: Literal[
        "policy", "resource", "location", "schedule", "metric",
        "deliverable", "person", "organization", "other",
    ] | None = None
    value: str | None = Field(default=None, max_length=240)
    condition: str = Field(default="", max_length=240)
    valid_until: str | None = Field(default=None, max_length=64)
    fact: str = Field(default="", max_length=240)
    quote: str = Field(min_length=1, max_length=4000)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)

    @model_validator(mode="before")
    @classmethod
    def _coerce_model_inputs(cls, data):
        if not isinstance(data, dict):
            return data
        out = dict(data)
        for field_name in ("value", "condition", "fact"):
            if field_name in out and out[field_name] is not None:
                out[field_name] = _coerce_text_field(out[field_name], max_len=240)
        raw_st = out.get("subject_type")
        if raw_st is None or str(raw_st).strip().lower() not in _VALID_ENTITY_TYPES:
            out["subject_type"] = "other"
        else:
            out["subject_type"] = str(raw_st).strip().lower()
        raw_ot = out.get("object_type")
        if raw_ot is not None:
            norm_ot = str(raw_ot).strip().lower()
            out["object_type"] = norm_ot if norm_ot in _VALID_ENTITY_TYPES else ("other" if norm_ot else None)
        raw_pk = out.get("predicate_kind")
        if raw_pk is not None:
            norm_pk = str(raw_pk).strip().lower()
            out["predicate_kind"] = norm_pk if norm_pk in _VALID_PREDICATE_KINDS else ("other" if norm_pk else None)
        if "subject_aliases" in out and out["subject_aliases"] is not None:
            raw_aliases = out["subject_aliases"]
            if isinstance(raw_aliases, str):
                cleaned = raw_aliases.strip()
                out["subject_aliases"] = [cleaned] if cleaned else []
            elif isinstance(raw_aliases, list):
                cleaned_list: list[str] = []
                for alias in raw_aliases:
                    if alias is None or isinstance(alias, (dict, list)):
                        continue
                    text = str(alias).strip()
                    if text and text not in cleaned_list:
                        cleaned_list.append(text)
                out["subject_aliases"] = cleaned_list[:8]
        return out

    @model_validator(mode="after")
    def _validate_fields(self):
        if self.operation is None:
            self.operation = "upsert"
        self.reuse_entity_id = (self.reuse_entity_id or "").strip() or None
        self.reuse_object_entity_id = (self.reuse_object_entity_id or "").strip() or None
        self.subject_description = (self.subject_description or "").strip()
        self.valid_until = (self.valid_until or "").strip() or None
        if self.object is None or not self.object.strip():
            if self.reuse_object_entity_id:
                raise ValueError('object is required when reuse_object_entity_id is supplied')
            self.object = None
            self.reuse_object_entity_id = None
            self.object_type = "other"
        elif self.object_type is None:
            raise ValueError("object_type is required when object is non-empty")
        cleaned_value = (self.value or "").strip()
        if self.operation == "upsert":
            if not cleaned_value:
                raise ValueError("value is required when operation is upsert")
            self.value = cleaned_value
        else:
            self.value = cleaned_value
        return self


class ExtractedRoleMemory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(min_length=1, max_length=128)
    facet: Literal["role", "tasks", "workflow", "knowhow"]
    domain: str = Field(min_length=1, max_length=120)
    summary: str = Field(min_length=1, max_length=240)
    quote: str = Field(min_length=1, max_length=4000)
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)


class ExtractionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    assertions: list[ExtractedAssertion] = Field(default_factory=list, max_length=24)
    role_memories: list[ExtractedRoleMemory] = Field(default_factory=list, max_length=12)


def parse_extraction_output(raw: dict) -> ExtractionOutput:
    if not isinstance(raw, dict):
        raise ValueError("extraction output must be a JSON object")
    cleaned = dict(raw)
    # Guard against DeepSeek json_object protocol echo (same compatibility safeguard as BC-02).
    if cleaned.get("type") == "json_object" and set(cleaned.keys()).issubset({"type", "assertions", "role_memories"}):
        cleaned.pop("type", None)
    return ExtractionOutput.model_validate(cleaned)


RECONCILE_PROMPT = """你是运行记忆图谱的分区内语义冲突裁决器（支持中英文事实）。你会收到同一权限隔离分区内：
- `candidate_assertions`：刚从最新资料/对话中抽出的候选事实列表（带编号 `idx`）；
- `existing_active_edges`：同分区当前仍在生效的已有状态边（带精确 `edge_id` 与 `subject_entity_id`）。

请为每条 `candidate_assertions[idx]` 判定它与 `existing_active_edges` 的语义关系，四选一：
1. `"equivalent"`：与某条已有边表达**实质相同的现行事实/取值/条件**（仅措辞、单位格式或简称不同，例如 `"800元"` 与 `"人民币800元"`），没有发生状态变化。`target_edge_ids` 必须填该条已有边的精确 `edge_id`（仅 1 个）。
2. `"scoped_coexist"`：属于**不同适用范围、不同群体/地区或并行特批例外**（例如“上海团队加班餐补100元”与“北京团队加班餐补100元”，或“VIP客户特例”与“通用规则”），不应覆盖旧边。`target_edge_ids` 可填相关共存旧边的 `edge_id`（或空数组）。
3. `"supersede"`：新事实**更新、取代、推翻或反转**了某条/某些已有边（同语言下即使主体措辞或 `relation` 名称不同，例如中文“公司办公地点搬到上海”覆盖“总部办公地址为北京”、英文 `"evening screen time rule"` 覆盖 `"bedtime phone limit"`、`"Alice moved to Berlin"` 覆盖 `"Alice lives in Paris"`，或“外包类也适用”反转“外包类除外”）。`target_edge_ids` 必须填被覆盖旧边的精确 `edge_id`（至少 1 个）；若新旧指代同一底层实体，**请把 `reuse_entity_id` 填为被覆盖旧边的精确 `subject_entity_id`** 以统一实体时间线。
4. `"add"`：与所有已有边无关的全新独立事实，`target_edge_ids` 填 `[]`。

硬性约束：
- 只能使用 `existing_active_edges` 中真实存在的 `edge_id` 和 `subject_entity_id`，严禁编造 ID。
- 若不确定是否矛盾，宁可判 `"add"` 或 `"scoped_coexist"`，不要盲目误杀无关规则。

输出严格 JSON：
{
  "decisions": [
    {
      "idx": 0,
      "action": "add|equivalent|scoped_coexist|supersede",
      "target_edge_ids": ["精确复制自 existing_active_edges 的 edge_id"],
      "reuse_entity_id": "可选：精确复制自 existing_active_edges 的 subject_entity_id，否则 null",
      "reason": "不超过120字的简要裁决理由"
    }
  ]
}"""


class ReconcileDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    idx: int = Field(ge=0)
    action: Literal["add", "equivalent", "scoped_coexist", "supersede"]
    target_edge_ids: list[str] = Field(default_factory=list, max_length=8)
    reuse_entity_id: str | None = Field(default=None, max_length=128)
    reason: str = Field(default="", max_length=200)

    @model_validator(mode="after")
    def _clean(self):
        self.target_edge_ids = list(dict.fromkeys(str(e).strip() for e in self.target_edge_ids if str(e).strip()))
        self.reuse_entity_id = (self.reuse_entity_id or "").strip() or None
        return self


class ReconcileOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decisions: list[ReconcileDecision] = Field(default_factory=list, max_length=32)


def parse_reconcile_output(raw: dict) -> ReconcileOutput:
    if not isinstance(raw, dict):
        raise ValueError("reconcile output must be a JSON object")
    cleaned = dict(raw)
    if cleaned.get("type") == "json_object" and set(cleaned.keys()).issubset({"type", "decisions"}):
        cleaned.pop("type", None)
    return ReconcileOutput.model_validate(cleaned)


def _normalize_usage(usage: dict | None, seconds: float) -> dict:
    raw = usage if isinstance(usage, dict) else {}
    prompt = int(raw.get("prompt_tokens") or raw.get("input_tokens") or 0)
    completion = int(raw.get("completion_tokens") or raw.get("output_tokens") or 0)
    reasoning = int(
        raw.get("reasoning_tokens")
        or (raw.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
        or (raw.get("output_tokens_details") or {}).get("reasoning_tokens", 0)
        or 0
    )
    reported_total = int(raw.get("total_tokens") or 0)
    # Ensure reasoning tokens are never silently dropped from total token accounting.
    total = max(reported_total, prompt + completion + reasoning)
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "reasoning_tokens": reasoning,
        "total_tokens": total,
        "seconds": round(seconds, 3),
        "prompt_version": EXTRACT_PROMPT_VERSION,
    }


class OperatingMemoryExtractor:
    """Selective background worker that extracts M1/K1 operating memory for approved changes and key docs."""

    def __init__(
        self,
        store,
        model,
        service: OperatingMemoryService | None = None,
        *,
        clock=time,
        embedder=None,
    ):
        self.store = store
        self.model = model
        self.service = service if service is not None else OperatingMemoryService(store, clock=clock)
        self.clock = clock
        self.embedder = embedder

    def _sync_partition_vectors_nonblocking(
        self,
        *,
        team_id: str,
        project_id: str,
        visibility: str,
        entity_ids: list[str] | None = None,
    ) -> int:
        """Compute entity embeddings outside SQLite write locks, then upsert in a short transaction."""
        if self.embedder is None:
            return 0
        with self.store.database.connect() as connection:
            if entity_ids is not None:
                unique_ids = list(dict.fromkeys(eid for eid in entity_ids if eid))
                if not unique_ids:
                    return 0
                ph = ", ".join("?" for _ in unique_ids)
                rows = connection.execute(
                    f"""
                    SELECT * FROM memory_entities
                    WHERE id IN ({ph}) AND team_id = ? AND project_id = ? AND visibility = ?
                    """,
                    (*unique_ids, team_id, project_id, visibility),
                ).fetchall()
                existing_digests = {
                    r["entity_id"]: r["content_digest"]
                    for r in connection.execute(
                        f"""
                        SELECT entity_id, content_digest FROM memory_entity_vectors
                        WHERE embedding_model = ? AND entity_id IN ({ph})
                        """,
                        (self.embedder.name, *unique_ids),
                    ).fetchall()
                }
            else:
                rows = connection.execute(
                    """
                    SELECT * FROM memory_entities
                    WHERE team_id = ? AND project_id = ? AND visibility = ?
                    """,
                    (team_id, project_id, visibility),
                ).fetchall()
                existing_digests = {
                    r["entity_id"]: r["content_digest"]
                    for r in connection.execute(
                        """
                        SELECT v.entity_id, v.content_digest FROM memory_entity_vectors AS v
                        JOIN memory_entities AS e ON e.id = v.entity_id
                        WHERE v.embedding_model = ? AND e.team_id = ? AND e.project_id = ? AND e.visibility = ?
                        """,
                        (self.embedder.name, team_id, project_id, visibility),
                    ).fetchall()
                }
            to_embed: list[tuple[str, str, str]] = []
            for row in rows:
                doc = _entity_index_document(connection, row)
                if not doc:
                    continue
                digest = sha256(doc.encode("utf-8")).hexdigest()
                if existing_digests.get(row["id"]) != digest:
                    to_embed.append((row["id"], doc, digest))
        if not to_embed:
            return 0
        encoded: list[tuple[str, bytes, str]] = []
        for start in range(0, len(to_embed), 32):
            batch = to_embed[start:start + 32]
            try:
                vectors = self.embedder.embed([item[1] for item in batch])
            except Exception:
                break
            if vectors is None or len(vectors) != len(batch):
                break
            for (eid, _doc, digest), raw_vec in zip(batch, vectors):
                try:
                    vec = array("f", raw_vec)
                except (TypeError, ValueError, OverflowError):
                    continue
                if vec and any(vec) and all(map(math.isfinite, vec)):
                    encoded.append((eid, vec.tobytes(), digest))
        if not encoded:
            return 0
        now = self.clock()
        written = 0
        with self.store.database.connect(write=True) as connection:
            for eid, blob, digest in encoded:
                current = connection.execute("SELECT * FROM memory_entities WHERE id=? AND team_id=? AND project_id=? AND visibility=?",
                    (eid,team_id,project_id,visibility)).fetchone()
                if current is None or sha256(_entity_index_document(connection,current).encode('utf-8')).hexdigest()!=digest:
                    continue
                connection.execute(
                    """
                    INSERT INTO memory_entity_vectors(entity_id, embedding_model, vector, content_digest, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(entity_id, embedding_model) DO UPDATE SET
                        vector = excluded.vector,
                        content_digest = excluded.content_digest,
                        updated_at = excluded.updated_at
                    """,
                    (eid, self.embedder.name, blob, digest, now),
                )
                written += 1
        return written

    def _reuse_is_live(self, connection, actor, job, entity_id, now):
        entity=connection.execute('''SELECT id FROM memory_entities WHERE id=? AND team_id=? AND project_id=?
            AND visibility=? AND lifecycle_status IN ('active','verified')''',
            (entity_id,job['team_id'],job['project_id'],job['visibility'])).fetchone()
        if entity is None:return False
        edges=connection.execute('''SELECT * FROM memory_edges WHERE team_id=? AND project_id=? AND visibility=?
            AND expired_at IS NULL AND authority_status IN ('approved','proposed') AND valid_at<=?
            AND (valid_until IS NULL OR valid_until>?) AND (subject_entity_id=? OR object_entity_id=?)''',
            (job['team_id'],job['project_id'],job['visibility'],now,now,entity_id,entity_id))
        return any(self.service._edge_sources_visible(connection,actor['id'],edge) is not None for edge in edges)

    @staticmethod
    def _format_catalog_entity(ent: dict) -> dict:
        active_relations = list(dict.fromkeys(st["relation"] for st in ent.get("active_states") or []))[:6]
        formatted_states = []
        for st in ent.get("active_states") or []:
            entry = {
                "relation": st["relation"],
                "value": st["value"][:120],
            }
            if st.get("condition"):
                entry["condition"] = st["condition"][:100]
            if st.get("authority_status") and st.get("authority_status") != "approved":
                entry["status"] = st["authority_status"]
            if st.get("valid_until"):
                entry["valid_until"] = st["valid_until"]
            formatted_states.append(entry)
        item = {
            "id": ent["id"],
            "name": ent["name"],
            "type": ent["entity_type"],
            "aliases": ent["aliases"],
            "relations": active_relations,
            "active_states": formatted_states,
        }
        if ent.get("description"):
            item["description"] = ent["description"][:200]
        if ent.get("canonical_rule_key"):
            item["canonical_rule_key"] = ent["canonical_rule_key"]
        return item

    def _recall_candidate_edges_in_partition(
        self,
        connection,
        actor: dict,
        job: dict,
        items: list[ExtractedAssertion],
        *,
        snap_at: float,
    ) -> tuple[list[dict], set[str], set[str]]:
        """Recall live active edges strictly inside (team_id, project_id, visibility) for adjudication."""
        team_id = job["team_id"]
        project_id = job["project_id"]
        visibility = job["visibility"]
        candidate_edge_ids: list[str] = []
        seen_eids: set[str] = set()
        seed_entity_ids: list[str] = []
        seen_ent_ids: set[str] = set()

        def _add_entity(eid: str | None) -> None:
            if eid and eid not in seen_ent_ids:
                seen_ent_ids.add(eid)
                seed_entity_ids.append(eid)

        def _add_edge(eid: str | None) -> None:
            if eid and eid not in seen_eids:
                seen_eids.add(eid)
                candidate_edge_ids.append(eid)

        for item in items:
            _add_entity(item.reuse_entity_id)
            _add_entity(item.reuse_object_entity_id)

        # Signal 1: Per-assertion concise entity recall (dense + FTS + exact alias) strictly in partition.
        catalog = self.service.catalog
        for item in items[:12]:
            query = " ".join(
                part for part in (item.subject, item.relation, item.object or "", item.value or "", item.fact) if part
            )[:320]
            if not query.strip():
                continue
            try:
                hits = catalog.search_entities(
                    connection,
                    actor,
                    project_id,
                    visibility,
                    query,
                    embedder=self.embedder,
                    limit=4,
                    snapshot_at=snap_at,
                )
            except StoreError:
                continue
            for ent in hits:
                _add_entity(ent["id"])

        # Collect live edges attached to all matched same-partition entities.
        if seed_entity_ids:
            eph = ", ".join("?" for _ in seed_entity_ids[:24])
            for row in connection.execute(
                f"""
                SELECT id FROM memory_edges
                WHERE team_id = ? AND project_id = ? AND visibility = ?
                  AND authority_status IN ('approved', 'proposed')
                  AND expired_at IS NULL
                  AND (valid_until IS NULL OR valid_until > ?)
                  AND (subject_entity_id IN ({eph}) OR object_entity_id IN ({eph}))
                ORDER BY CASE authority_status WHEN 'approved' THEN 0 ELSE 1 END, valid_at DESC, created_at DESC
                LIMIT 32
                """,
                (team_id, project_id, visibility, snap_at, *seed_entity_ids[:24], *seed_entity_ids[:24]),
            ).fetchall():
                _add_edge(row["id"])

        # Signal 2: Direct edge FTS recall strictly scoped to (project_id, visibility).
        combined_text = " ".join(
            f"{it.subject} {it.relation} {it.value or ''} {it.fact}" for it in items[:12]
        )
        expr = _fts_match_expr(self.service._terms(combined_text)[:24])
        if expr:
            for row in connection.execute(
                """
                SELECT item_id FROM memory_fts
                WHERE memory_fts MATCH ? AND item_kind = 'edge'
                  AND project_id = ? AND visibility = ?
                ORDER BY bm25(memory_fts) ASC
                LIMIT 16
                """,
                (expr, project_id, visibility),
            ).fetchall():
                _add_edge(row["item_id"])

        if not candidate_edge_ids:
            return [], set(), set()

        ph = ", ".join("?" for _ in candidate_edge_ids)
        rows = connection.execute(
            f"""
            SELECT e.*, subj.name AS subject_name, obj.name AS object_name
            FROM memory_edges AS e
            JOIN memory_entities AS subj ON subj.id = e.subject_entity_id
            LEFT JOIN memory_entities AS obj ON obj.id = e.object_entity_id
            WHERE e.id IN ({ph})
              AND e.team_id = ? AND e.project_id = ? AND e.visibility = ?
              AND e.authority_status IN ('approved', 'proposed')
              AND e.expired_at IS NULL
              AND (e.valid_until IS NULL OR e.valid_until > ?)
            ORDER BY CASE e.authority_status WHEN 'approved' THEN 0 ELSE 1 END, e.valid_at DESC, e.created_at DESC
            """,
            (*candidate_edge_ids, team_id, project_id, visibility, snap_at),
        ).fetchall()

        formatted: list[dict] = []
        valid_edge_ids: set[str] = set()
        valid_entity_ids: set[str] = set()
        for row in rows:
            if self.service._edge_sources_visible(connection, actor["id"], row) is None:
                continue
            valid_edge_ids.add(row["id"])
            valid_entity_ids.add(row["subject_entity_id"])
            if row["object_entity_id"]:
                valid_entity_ids.add(row["object_entity_id"])
            entry = {
                "edge_id": row["id"],
                "subject_entity_id": row["subject_entity_id"],
                "subject": row["subject_name"],
                "relation": row["relation"],
                "predicate_kind": row["predicate_kind"],
                "value": row["value_text"][:200],
                "condition": row["condition_text"][:140],
                "fact": row["fact_text"][:220],
                "authority_status": row["authority_status"],
                "valid_at": iso_time(row["valid_at"]),
            }
            if row["object_name"]:
                entry["object"] = row["object_name"]
            formatted.append(entry)
            if len(formatted) >= RECONCILE_MAX_CANDIDATE_EDGES:
                break
        return formatted, valid_edge_ids, valid_entity_ids

    def enqueue_in_transaction(
        self,
        connection,
        actor_id: str,
        source_id: str,
        *,
        trigger_kind: str,
        review_id: str | None = None,
        version_id: str | None = None,
    ) -> str | None:
        if trigger_kind not in ("review_approved", "publication", "document_ready", "manual"):
            raise StoreError(422, "invalid_memory_trigger")
        source = connection.execute("SELECT * FROM sources WHERE id = ?", (source_id,)).fetchone()
        if source is None or source["status"] != "ready":
            return None
        # Skip raw unapproved chat messages unless manually requested (controls background Token burn).
        if trigger_kind != "manual":
            if connection.execute("SELECT 1 FROM unclassified_chat_sources WHERE source_id = ?", (source_id,)).fetchone():
                return None
        team_id, _ = self.service._scope_partition(connection, source["project_id"])
        # Automatic publications may be submitted by the final member voter.
        # Extraction writes require a currently authorized project owner; never
        # borrow the voter's identity or grant it additional permissions.
        actor=self.store.actor_by_id(connection,actor_id)
        if self.store._project_roles(connection,actor).get(source['project_id'])!='owner':
            owner=None
            for row in connection.execute("SELECT user_id FROM memberships WHERE project_id=? AND role='owner' ORDER BY user_id",
                    (source['project_id'],)):
                candidate=self.store.actor_by_id(connection,row['user_id'])
                if (self.store._project_roles(connection,candidate).get(source['project_id'])=='owner'
                        and self.service._source_visible(connection,candidate['id'],source_id,source['digest'],
                            expected_project_id=source['project_id'],expected_visibility=source['visibility'])):
                    owner=candidate['id'];break
            if owner is None:return None
            actor_id=owner
        job_id = identifier()
        changed = connection.execute(
            """
            INSERT OR IGNORE INTO memory_extract_jobs (
                id, team_id, project_id, visibility, trigger_kind,
                source_id, source_digest, review_id, version_id,
                actor_id, status, attempts, queued_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', 0, ?)
            """,
            (
                job_id, team_id, source["project_id"], source["visibility"], trigger_kind,
                source_id, source["digest"], review_id, version_id, actor_id, self.clock(),
            ),
        ).rowcount
        if changed:
            return job_id
        existing = connection.execute(
            "SELECT id FROM memory_extract_jobs WHERE source_id = ? AND source_digest = ? AND trigger_kind = ?",
            (source_id, source["digest"], trigger_kind),
        ).fetchone()
        return existing["id"] if existing else None

    def enqueue_manual(self, actor: dict, project_id: str, source_id: str) -> dict:
        with self.store.database.connect(write=True) as connection:
            self.service._require_project_access(connection,actor,project_id,owner_required=True)
            source = self.store._source(connection, actor, source_id)
            if source["status"] != "ready" or source["project_id"] != project_id:
                raise StoreError(404, "not_found")
            job_id = self.enqueue_in_transaction(connection, actor["id"], source_id, trigger_kind="manual")
            row = connection.execute("SELECT * FROM memory_extract_jobs WHERE id = ?", (job_id,)).fetchone()
            return self._serialize_job(row)

    @staticmethod
    def _serialize_job(row) -> dict:
        return {
            "id": row["id"],
            "project_id": row["project_id"],
            "visibility": row["visibility"],
            "trigger_kind": row["trigger_kind"],
            "source_id": row["source_id"],
            "status": row["status"],
            "attempts": row["attempts"],
            "usage": json.loads(row["usage_json"]) if row["usage_json"] else None,
            "error": row["error"],
        }

    def process_next(self) -> bool:
        if self.model is None:
            return False
        now = self.clock()
        lease_token = identifier()
        with self.store.database.connect(write=True) as connection:
            job = connection.execute(
                """
                SELECT * FROM memory_extract_jobs
                WHERE status = 'queued' OR (status = 'running' AND lease_until IS NOT NULL AND lease_until < ?)
                ORDER BY queued_at ASC, id ASC LIMIT 1
                """,
                (now,),
            ).fetchone()
            if job is None:
                return False
            updated = connection.execute(
                """
                UPDATE memory_extract_jobs
                SET status = 'running', attempts = attempts + 1,
                    lease_token = ?, lease_until = ?, error = NULL
                WHERE id = ? AND (status = 'queued' OR (status = 'running' AND lease_until < ?))
                """,
                (lease_token, now + LEASE_SECONDS, job["id"], now),
            ).rowcount
            if not updated:
                return False
            job = dict(connection.execute("SELECT * FROM memory_extract_jobs WHERE id = ?", (job["id"],)).fetchone())

            # Validate source liveness & gather same-partition context strictly inside (team_id, project_id, visibility).
            actor = self.store.actor_by_id(connection, job["actor_id"])
            if self.store._project_roles(connection,actor).get(job['project_id'])!='owner':
                connection.execute("""UPDATE memory_extract_jobs SET status='skipped',completed_at=?,
                    error='memory_owner_required',lease_token=NULL,lease_until=NULL WHERE id=? AND lease_token=?""",
                    (self.clock(),job['id'],lease_token))
                return True
            if not self.service._source_visible(
                connection,
                actor["id"],
                job["source_id"],
                job["source_digest"],
                expected_project_id=job["project_id"],
                expected_visibility=job["visibility"],
            ):
                connection.execute(
                    """
                    UPDATE memory_extract_jobs
                    SET status = 'skipped', completed_at = ?, error = 'source_unavailable', lease_token = NULL, lease_until = NULL
                    WHERE id = ? AND lease_token = ?
                    """,
                    (self.clock(), job["id"], lease_token),
                )
                return True

            source_row = dict(connection.execute("SELECT * FROM sources WHERE id = ?", (job["source_id"],)).fetchone())
            raw_text = self.store.blobs.path(job["source_digest"]).read_text(encoding="utf-8")
            members = []
            for m in connection.execute(
                "SELECT m.user_id, m.role, u.email FROM memberships m JOIN users u ON u.id = m.user_id WHERE m.project_id = ?",
                (job["project_id"],),
            ).fetchall():
                profile = directory_profile(connection, m["user_id"], job["team_id"] or None)
                display = (profile["display_name"] if profile and profile["display_name"] else m["email"].split("@", 1)[0])
                members.append({"user_id": m["user_id"], "name": display, "role": m["role"]})

        # Sync missing partition entity vectors & run windowed extraction strictly outside write locks.
        self._sync_partition_vectors_nonblocking(
            team_id=job["team_id"],
            project_id=job["project_id"],
            visibility=job["visibility"],
        )
        windows = split_extraction_windows(raw_text)
        window_entities_list: list[list[dict]] = []
        supplied_entity_ids: set[str] = set()
        try:
            with self.store.database.connect() as connection:
                actor = self.store.actor_by_id(connection, job["actor_id"])
                catalog = self.service.catalog
                snap_at = self.clock()
                recent_cache = catalog.search_entities(
                    connection,
                    actor,
                    job["project_id"],
                    job["visibility"],
                    "",
                    embedder=None,
                    limit=10,
                    snapshot_at=snap_at,
                )
                for win_text in windows:
                    win_entities: list[dict] = []
                    win_seen: set[str] = set()
                    matched = catalog.search_entities(
                        connection,
                        actor,
                        job["project_id"],
                        job["visibility"],
                        _window_catalog_query(win_text),
                        embedder=self.embedder,
                        limit=20,
                        snapshot_at=snap_at,
                    )
                    for ent in matched:
                        if ent["id"] not in win_seen:
                            win_seen.add(ent["id"])
                            win_entities.append(self._format_catalog_entity(ent))
                    if len(win_entities) < 24:
                        for ent in recent_cache:
                            if ent["id"] not in win_seen:
                                win_seen.add(ent["id"])
                                win_entities.append(self._format_catalog_entity(ent))
                                if len(win_entities) >= 24:
                                    break
                    supplied_entity_ids.update(win_seen)
                    window_entities_list.append(win_entities)
        except StoreError:
            with self.store.database.connect(write=True) as connection:
                connection.execute(
                    """
                    UPDATE memory_extract_jobs
                    SET status = 'skipped', completed_at = ?, error = 'source_unavailable',
                        lease_token = NULL, lease_until = NULL
                    WHERE id = ? AND lease_token = ?
                    """,
                    (self.clock(), job["id"], lease_token),
                )
            return True

        # Model extraction calls strictly outside write locks (parallel across independent windows,
        # merged strictly in window-index order for deterministic deduplication and tie-breaking).
        def _extract_one_window(win_idx: int, win_text: str, win_entities: list[dict]):
            started = perf_counter()
            payload = {
                "source_name": source_row["name"],
                "trigger_kind": job["trigger_kind"],
                "existing_entities": win_entities,
                "project_members": members,
                "content": win_text,
            }
            if len(windows) > 1:
                payload["window_index"] = win_idx + 1
                payload["window_total"] = len(windows)
            try:
                raw_out, raw_usage = self.model.complete_json(
                    "extract_operating_memory", EXTRACTION_PROMPT, payload, max_tokens=EXTRACT_MAX_TOKENS
                )
                win_usage = _normalize_usage(raw_usage, perf_counter() - started)
                win_parsed = parse_extraction_output(raw_out)
                return win_idx, win_parsed, win_usage, None
            except (ValidationError, ValueError) as exc:
                return win_idx, None, _normalize_usage(None, perf_counter() - started), f"extraction_invalid:{str(exc)[:180]}"
            except Exception as exc:
                return win_idx, None, _normalize_usage(None, perf_counter() - started), f"extraction_failed:{type(exc).__name__}"

        worker_cap = _extract_window_workers()
        if len(windows) > 1 and worker_cap > 1:
            with ThreadPoolExecutor(max_workers=min(worker_cap, len(windows))) as pool:
                futures = [
                    pool.submit(_extract_one_window, win_idx, win_text, win_entities)
                    for win_idx, (win_text, win_entities) in enumerate(zip(windows, window_entities_list))
                ]
                window_results = [fut.result() for fut in futures]
        else:
            window_results = [
                _extract_one_window(win_idx, win_text, win_entities)
                for win_idx, (win_text, win_entities) in enumerate(zip(windows, window_entities_list))
            ]
        window_results.sort(key=lambda item: item[0])

        merged_assertions: dict[tuple, ExtractedAssertion] = {}
        merged_roles: dict[tuple, ExtractedRoleMemory] = {}
        usage_dict: dict | None = None
        error_code: str | None = None
        succeeded_windows = 0
        for _win_idx, win_parsed, win_usage, win_error in window_results:
            usage_dict = _merge_usage(usage_dict, win_usage)
            if win_error is not None or win_parsed is None:
                error_code = win_error
                continue
            succeeded_windows += 1
            for item in win_parsed.assertions:
                akey = (
                    item.operation,
                    item.reuse_entity_id or normalize_key(item.subject),
                    normalize_key(item.relation),
                    normalize_key(item.value or ""),
                    normalize_key(item.condition),
                    item.reuse_object_entity_id or normalize_key(item.object or ""),
                )
                prev = merged_assertions.get(akey)
                if prev is None or item.confidence > prev.confidence or (
                    item.reuse_entity_id and not prev.reuse_entity_id
                ):
                    merged_assertions[akey] = item
            for ritem in win_parsed.role_memories:
                rkey = (
                    ritem.user_id,
                    ritem.facet,
                    normalize_key(ritem.domain),
                    normalize_key(ritem.summary),
                )
                prev_r = merged_roles.get(rkey)
                if prev_r is None or ritem.confidence > prev_r.confidence:
                    merged_roles[rkey] = ritem

        parsed: ExtractionOutput | None = None
        if succeeded_windows > 0:
            error_code = None
            parsed = ExtractionOutput(
                assertions=list(merged_assertions.values())[:24],
                role_memories=list(merged_roles.values())[:12],
            )

        # Stage 2 (outside write locks): Partition-isolated semantic conflict adjudication.
        kept_pre: list[ExtractedAssertion] = (
            [
                item for item in parsed.assertions
                if item.operation != "keep_unchanged" and _quote_in_text(item.quote, raw_text)
            ]
            if parsed is not None
            else []
        )
        reconcile_by_idx: dict[int, ReconcileDecision] = {}
        reconcile_candidate_edge_ids: set[str] = set()
        if kept_pre:
            candidate_edges: list[dict] = []
            candidate_entity_ids: set[str] = set()
            try:
                with self.store.database.connect() as connection:
                    actor = self.store.actor_by_id(connection, job["actor_id"])
                    candidate_edges, reconcile_candidate_edge_ids, candidate_entity_ids = (
                        self._recall_candidate_edges_in_partition(
                            connection, actor, job, kept_pre, snap_at=self.clock()
                        )
                    )
            except StoreError:
                candidate_edges = []
                reconcile_candidate_edge_ids = set()
                candidate_entity_ids = set()

            if candidate_edges:
                reconcile_payload = {
                    "source_name": source_row["name"],
                    "candidate_assertions": [
                        {
                            "idx": idx,
                            "subject": it.subject,
                            "relation": it.relation,
                            "predicate_kind": infer_predicate_kind(it.relation, it.predicate_kind),
                            "object": it.object,
                            "value": it.value,
                            "condition": it.condition,
                            "fact": it.fact,
                            "quote": it.quote[:300],
                        }
                        for idx, it in enumerate(kept_pre)
                    ],
                    "existing_active_edges": candidate_edges,
                }
                rec_started = perf_counter()
                try:
                    raw_rec, rec_usage = self.model.complete_json(
                        "reconcile_operating_memory",
                        RECONCILE_PROMPT,
                        reconcile_payload,
                        max_tokens=RECONCILE_MAX_TOKENS,
                    )
                    usage_dict = _merge_usage(usage_dict, _normalize_usage(rec_usage, perf_counter() - rec_started))
                    if isinstance(raw_rec, dict) and raw_rec.get("decisions"):
                        rec_parsed = parse_reconcile_output(raw_rec)
                        supplied_entity_ids.update(candidate_entity_ids)
                        for dec in rec_parsed.decisions:
                            if not (0 <= dec.idx < len(kept_pre)):
                                continue
                            clean_targets = [
                                eid for eid in dec.target_edge_ids if eid in reconcile_candidate_edge_ids
                            ]
                            clean_reuse = (
                                dec.reuse_entity_id
                                if dec.reuse_entity_id in candidate_entity_ids
                                else None
                            )
                            if dec.action in ("equivalent", "supersede") and not clean_targets:
                                continue
                            reconcile_by_idx[dec.idx] = ReconcileDecision(
                                idx=dec.idx,
                                action=dec.action,
                                target_edge_ids=clean_targets,
                                reuse_entity_id=clean_reuse,
                                reason=dec.reason,
                            )
                except Exception:
                    # Graceful fail-safe: fall back to deterministic slot matching without failing extraction.
                    usage_dict = _merge_usage(usage_dict, _normalize_usage(None, perf_counter() - rec_started))
                    reconcile_by_idx = {}

        # Commit fenced by lease_token so an expired worker can never overwrite newer state.
        with self.store.database.connect(write=True) as connection:
            current_job = connection.execute(
                "SELECT status, lease_token, lease_until FROM memory_extract_jobs WHERE id = ?",
                (job["id"],),
            ).fetchone()
            if current_job is None or current_job["lease_token"] != lease_token or current_job['status']!='running':
                return True
            if current_job['lease_until'] is None or current_job['lease_until']<=self.clock():
                connection.execute("""UPDATE memory_extract_jobs SET status='failed',error='lease_expired',
                    completed_at=?,lease_token=NULL,lease_until=NULL,usage_json=? WHERE id=? AND lease_token=?""",
                    (self.clock(),json.dumps(usage_dict),job['id'],lease_token))
                return True
            if error_code is not None or parsed is None:
                connection.execute(
                    """
                    UPDATE memory_extract_jobs
                    SET status = 'failed', error = ?, usage_json = ?, completed_at = ?,
                        lease_token = NULL, lease_until = NULL
                    WHERE id = ? AND lease_token = ?
                    """,
                    (error_code, json.dumps(usage_dict, ensure_ascii=False), self.clock(), job["id"], lease_token),
                )
                return True

            # Re-verify source liveness immediately before commit (protects against mid-flight recall!).
            actor = self.store.actor_by_id(connection, job["actor_id"])
            if not self.service._source_visible(
                connection,
                actor["id"],
                job["source_id"],
                job["source_digest"],
                expected_project_id=job["project_id"],
                expected_visibility=job["visibility"],
            ):
                connection.execute(
                    """
                    UPDATE memory_extract_jobs
                    SET status = 'skipped', error = 'source_unavailable_at_commit', usage_json = ?,
                        completed_at = ?, lease_token = NULL, lease_until = NULL
                    WHERE id = ? AND lease_token = ?
                    """,
                    (json.dumps(usage_dict, ensure_ascii=False), self.clock(), job["id"], lease_token),
                )
                return True

            # Filter items with invalid quotes or non-member user_ids gracefully instead of discarding valid items.
            review_rule_key = None
            if job["review_id"]:
                rev_row = connection.execute(
                    "SELECT rule_key FROM schedule_reviews WHERE id = ? AND project_id = ?",
                    (job["review_id"], job["project_id"]),
                ).fetchone()
                if rev_row is not None:
                    review_rule_key = rev_row["rule_key"]

            commit_now = self.clock()
            kept_items = kept_pre
            slot_counts = Counter(
                (normalize_key(item.subject), infer_predicate_kind(item.relation, item.predicate_kind))
                for item in kept_items
            )
            valid_member_ids = {m["user_id"] for m in members}
            valid_assertions = []
            evaluated_edge_list = sorted(reconcile_candidate_edge_ids)
            for idx, item in enumerate(kept_items):
                if item.reuse_entity_id and (item.reuse_entity_id not in supplied_entity_ids
                        or not self._reuse_is_live(connection,actor,job,item.reuse_entity_id,commit_now)):
                    continue
                if item.reuse_object_entity_id and (item.reuse_object_entity_id not in supplied_entity_ids
                        or not self._reuse_is_live(connection,actor,job,item.reuse_object_entity_id,commit_now)):
                    continue
                pkind = infer_predicate_kind(item.relation, item.predicate_kind)
                safe_valid_until = None
                if item.valid_until:
                    try:
                        parsed_until = self.service._parse_valid_until(item.valid_until, commit_now)
                        if parsed_until is not None:
                            safe_valid_until = item.valid_until
                    except StoreError:
                        # An explicit, parseable expiry in the past must never become permanent.
                        try:
                            expiry=datetime.fromisoformat(item.valid_until.replace('Z','+00:00'))
                            if expiry.utcoffset() is not None and expiry.timestamp()<=commit_now:
                                continue
                        except ValueError:
                            pass
                        safe_valid_until = None
                aliases = list(item.subject_aliases)
                entry = {
                    "operation": item.operation,
                    "subject": item.subject,
                    "subject_type": item.subject_type,
                    "subject_description": item.subject_description,
                    "subject_aliases": aliases,
                    "predicate_kind": pkind,
                    "relation": item.relation,
                    "object": item.object,
                    "object_type": item.object_type or "other",
                    "value": item.value,
                    "condition": item.condition,
                    "fact": item.fact,
                    "quote": item.quote,
                    "confidence": item.confidence,
                    "authority_status": "approved",
                }
                if item.reuse_entity_id and item.reuse_entity_id in supplied_entity_ids:
                    entry["subject_entity_id"] = item.reuse_entity_id
                if item.reuse_object_entity_id and item.reuse_object_entity_id in supplied_entity_ids:
                    entry["object_entity_id"] = item.reuse_object_entity_id
                if safe_valid_until is not None:
                    entry["valid_until"] = safe_valid_until
                if review_rule_key and slot_counts[(normalize_key(item.subject), pkind)] == 1:
                    entry["rule_key"] = review_rule_key
                dec = reconcile_by_idx.get(idx)
                if dec is not None:
                    entry["reconcile_action"] = dec.action
                    entry["reconcile_target_edge_ids"] = list(dec.target_edge_ids)
                    entry["reconcile_evaluated_edge_ids"] = evaluated_edge_list
                    if (
                        dec.reuse_entity_id
                        and not entry.get("subject_entity_id")
                        and self._reuse_is_live(connection, actor, job, dec.reuse_entity_id, commit_now)
                    ):
                        entry["subject_entity_id"] = dec.reuse_entity_id
                        if item.subject and item.subject not in aliases:
                            aliases.append(item.subject)
                valid_assertions.append(entry)
            valid_roles = []
            for ritem in parsed.role_memories:
                if ritem.user_id not in valid_member_ids or not _quote_in_text(ritem.quote, raw_text):
                    continue
                valid_roles.append({
                    "user_id": ritem.user_id,
                    "facet": ritem.facet,
                    "domain": ritem.domain,
                    "summary": ritem.summary,
                    "quote": ritem.quote,
                    "confidence": ritem.confidence,
                    "origin": "extracted",
                })

            touched_entity_ids: list[str] = []
            if valid_assertions:
                rec = self.service.record_assertions_in_transaction(
                    connection,
                    actor,
                    job["project_id"],
                    job["source_id"],
                    valid_assertions,
                    visibility=job["visibility"],
                    trigger_review_id=job["review_id"],
                    trigger_version_id=job["version_id"],
                )
                edge_ids = list(dict.fromkeys([
                    *(rec.get("created_edge_ids") or []),
                    *(rec.get("deduped_edge_ids") or []),
                    *(rec.get("superseded_edge_ids") or []),
                ]))
                if edge_ids:
                    ph = ", ".join("?" for _ in edge_ids)
                    for erow in connection.execute(
                        f"SELECT subject_entity_id, object_entity_id FROM memory_edges WHERE id IN ({ph})",
                        tuple(edge_ids),
                    ).fetchall():
                        touched_entity_ids.append(erow["subject_entity_id"])
                        if erow["object_entity_id"]:
                            touched_entity_ids.append(erow["object_entity_id"])
            if valid_roles:
                self.service.record_role_memories_in_transaction(
                    connection,
                    actor,
                    job["project_id"],
                    job["source_id"],
                    valid_roles,
                    visibility=job["visibility"],
                )
            if job['review_id']:
                from harness.autonomy.gate import bot_automation_enabled, gate_for
                if bot_automation_enabled():
                    from harness.schedule.reviews import ReviewService
                    gate_for(self.store, ReviewService(self.store, clock=self.clock)).notify_post_approval_conflicts_in_transaction(
                        connection, actor, job['review_id'])
            connection.execute(
                """
                UPDATE memory_extract_jobs
                SET status = 'completed', usage_json = ?, completed_at = ?,
                    lease_token = NULL, lease_until = NULL
                WHERE id = ? AND lease_token = ?
                """,
                (json.dumps(usage_dict, ensure_ascii=False), self.clock(), job["id"], lease_token),
            )

        if touched_entity_ids:
            self._sync_partition_vectors_nonblocking(
                team_id=job["team_id"],
                project_id=job["project_id"],
                visibility=job["visibility"],
                entity_ids=touched_entity_ids,
            )
        return True
