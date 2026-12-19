"""Selective, lease-fenced async extractor for M1 bi-temporal operating memory."""

from __future__ import annotations

import json
import os
from time import perf_counter, time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from harness.backend.store import StoreError, identifier
from harness.backend.teams import directory_profile
from .service import OperatingMemoryService, _quote_in_text


EXTRACT_PROMPT_VERSION = "operating-memory-m1-v4"
EXTRACT_MAX_TOKENS = 2800
LEASE_SECONDS = 300

EXTRACTION_PROMPT = """你是企业项目运行记忆提取器。仅从给定的单份项目资料中抽取结构化的【业务状态/依赖关系】与【明确成员职责】，用于后台冲突检测和状态跟踪。

硬性规则：
1. 只能输出资料原文中明确出现的事实，严禁脑补或推断原文未写的细节。
2. 每条 assertion 和 role_memory 必须携带 `quote`，且必须是原文中的逐字连续片段。
3. 参考 `existing_entities` 中已有实体名称及其当前活跃的 `relations` / `active_states`：如语义一致，复用完全相同的规范名称与 `relation`（避免同类属性换词导致断链）；若原文同时出现该主体的常见简称或别称，填入 `subject_aliases`。
4. 严格区分【因果/引用依赖】与【普通归属关系】：
   - 当某项规则、配置或文档**依赖或引用**另一实体的值（例如“快递收货地址默认使用总部办公地址”“供应商模板引用快递收货地址”，一旦后者变更前者需同步核对）时，`relation` **必须统一填 `"depends_on"`**，并在 `object` 填写被依赖的规范实体名、`object_type` 填其类型。
   - 若仅为**普通归属、成员隶属或静态位置**（例如“老王属于研发部”“A项目位于北京”，对方变更并不直接导致本条失效），`relation` 使用 `belongs_to` / `member_of` / `located_in`，**禁止使用 `depends_on`**。
   - 若无指向实体，`object` 与 `object_type` 均填 `null`。
5. 完整保留适用范围与例外条件到 `condition`（例如“外包采购不适用”），禁止丢弃限定条件。
6. `role_memories` 仅当原文明确指明某成员的职责/任务/流程分工，且能对应到 `project_members` 中的真实 `user_id` 时才输出；无法匹配真实 `user_id` 时不得编造。
7. 用 `operation` 严格区分具体状态写入与“维持不变”声明：
   - `"upsert"`（默认）：原文明确给出具体的业务状态值、修订后新值、条件变化、依赖关系或废止结论，`value` 必须填写具体内容。
   - `"keep_unchanged"`：原文仅声明某项既有规则保持不变、沿用原口径或暂不调整且未给出新值；建议直接省略，如确需输出必须标记 `operation: "keep_unchanged"`，严禁把“不变/维持原状”作为 `upsert` 的 `value` 覆盖 `active_states` 中的旧值。
8. 面对较长手册或综合制度文档，最多提炼 10 条最核心的长期业务状态或依赖关系，保持陈述精炼；若资料无值得沉淀的长期状态或职责，返回空数组 `{"assertions": [], "role_memories": []}`。

输出严格 JSON：
{
  "assertions": [
    {
      "operation": "upsert|keep_unchanged（默认 upsert；仅声明维持原状时填 keep_unchanged）",
      "subject": "规范主体名",
      "subject_type": "policy|resource|location|schedule|metric|deliverable|person|organization|other",
      "subject_aliases": ["可选：原文中出现的简称或别称"],
      "relation": "简短规范属性或关系，依赖必须填 depends_on；属性如 current_address / threshold / deadline / rule_value；普通归属如 belongs_to / located_in",
      "object": "可选：被依赖或指向的规范实体名，无则 null",
      "object_type": "当 object 非空时必填（policy|resource|location|schedule|metric|deliverable|person|organization|other），无 object 时填 null",
      "value": "当 operation=upsert 时必填核心值或结论摘要；operation=keep_unchanged 时可为空字符串或 null",
      "condition": "适用范围或例外条件，无则空字符串",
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


def auto_extract_enabled() -> bool:
    return os.environ.get("HARNESS_OPERATING_MEMORY_AUTO_EXTRACT", "").strip().lower() in {
        "1", "true", "yes", "on",
    }


class ExtractedAssertion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation: Literal["upsert", "keep_unchanged"] | None = "upsert"
    subject: str = Field(min_length=1, max_length=120)
    subject_type: Literal[
        "policy", "resource", "location", "schedule", "metric",
        "deliverable", "person", "organization", "other",
    ] = "other"
    subject_aliases: list[str] = Field(default_factory=list, max_length=8)
    relation: str = Field(min_length=1, max_length=80)
    object: str | None = Field(default=None, max_length=120)
    object_type: Literal[
        "policy", "resource", "location", "schedule", "metric",
        "deliverable", "person", "organization", "other",
    ] | None = None
    value: str | None = Field(default=None, max_length=240)
    condition: str = Field(default="", max_length=240)
    fact: str = Field(default="", max_length=240)
    quote: str = Field(min_length=1, max_length=4000)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_fields(self):
        if self.operation is None:
            self.operation = "upsert"
        if self.object is None or not self.object.strip():
            self.object = None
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
    """Selective background worker that extracts M1 operating memory for approved changes and key docs."""

    def __init__(self, store, model, service: OperatingMemoryService | None = None, *, clock=time):
        self.store = store
        self.model = model
        self.service = service if service is not None else OperatingMemoryService(store, clock=clock)
        self.clock = clock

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

            source_row = connection.execute("SELECT * FROM sources WHERE id = ?", (job["source_id"],)).fetchone()
            raw_text = self.store.blobs.path(job["source_digest"]).read_text(encoding="utf-8")
            # Entity catalog strictly scoped to the SAME (team_id, project_id, visibility) partition!
            entities = []
            for r in connection.execute(
                """
                SELECT id, name, entity_type, aliases_json FROM memory_entities
                WHERE team_id = ? AND project_id = ? AND visibility = ?
                ORDER BY updated_at DESC LIMIT 40
                """,
                (job["team_id"], job["project_id"], job["visibility"]),
            ).fetchall():
                live_edges = [
                    edge
                    for edge in connection.execute(
                        """
                        SELECT * FROM memory_edges
                        WHERE team_id = ? AND project_id = ? AND visibility = ?
                          AND expired_at IS NULL
                          AND (subject_entity_id = ? OR object_entity_id = ?)
                        ORDER BY CASE WHEN authority_status = 'approved' THEN 0 ELSE 1 END,
                                 valid_at DESC, created_at DESC, id DESC
                        """,
                        (job["team_id"], job["project_id"], job["visibility"], r["id"], r["id"]),
                    ).fetchall()
                    if self.service._edge_sources_visible(connection, actor["id"], edge) is not None
                ]
                if not live_edges:
                    continue
                subj_edges = [
                    edge for edge in live_edges
                    if edge["subject_entity_id"] == r["id"] and edge["authority_status"] in ("approved", "proposed")
                ]
                active_relations = list(dict.fromkeys(edge["relation"] for edge in subj_edges))[:6]
                active_states = []
                seen_states = set()
                for edge in subj_edges:
                    state_key = (edge["relation"], edge["value_text"], edge["condition_text"])
                    if state_key in seen_states:
                        continue
                    seen_states.add(state_key)
                    state_entry = {
                        "relation": edge["relation"],
                        "value": edge["value_text"][:120],
                    }
                    if edge["condition_text"]:
                        state_entry["condition"] = edge["condition_text"][:100]
                    if edge["authority_status"] != "approved":
                        state_entry["status"] = edge["authority_status"]
                    active_states.append(state_entry)
                    if len(active_states) >= 6:
                        break
                entities.append({
                    "name": r["name"],
                    "type": r["entity_type"],
                    "aliases": json.loads(r["aliases_json"]),
                    "relations": active_relations,
                    "active_states": active_states,
                })
            members = []
            for m in connection.execute(
                "SELECT m.user_id, m.role, u.email FROM memberships m JOIN users u ON u.id = m.user_id WHERE m.project_id = ?",
                (job["project_id"],),
            ).fetchall():
                profile = directory_profile(connection, m["user_id"], job["team_id"] or None)
                display = (profile["display_name"] if profile and profile.get("display_name") else m["email"].split("@", 1)[0])
                members.append({"user_id": m["user_id"], "name": display, "role": m["role"]})

        # Model call strictly outside write lock.
        started = perf_counter()
        payload = {
            "source_name": source_row["name"],
            "trigger_kind": job["trigger_kind"],
            "existing_entities": entities,
            "project_members": members,
            "content": raw_text[:12000],
        }
        parsed: ExtractionOutput | None = None
        usage_dict: dict | None = None
        error_code: str | None = None
        try:
            raw_out, raw_usage = self.model.complete_json(
                "extract_operating_memory", EXTRACTION_PROMPT, payload, max_tokens=EXTRACT_MAX_TOKENS
            )
            usage_dict = _normalize_usage(raw_usage, perf_counter() - started)
            parsed = parse_extraction_output(raw_out)
        except (ValidationError, ValueError) as exc:
            usage_dict = usage_dict or _normalize_usage(None, perf_counter() - started)
            error_code = f"extraction_invalid:{str(exc)[:180]}"
        except Exception as exc:
            usage_dict = usage_dict or _normalize_usage(None, perf_counter() - started)
            error_code = f"extraction_failed:{type(exc).__name__}"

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
            valid_member_ids = {m["user_id"] for m in members}
            valid_assertions = []
            for item in parsed.assertions:
                if item.operation == "keep_unchanged" or not _quote_in_text(item.quote, raw_text):
                    continue
                valid_assertions.append({
                    "operation": item.operation,
                    "subject": item.subject,
                    "subject_type": item.subject_type,
                    "subject_aliases": item.subject_aliases,
                    "relation": item.relation,
                    "object": item.object,
                    "object_type": item.object_type or "other",
                    "value": item.value,
                    "condition": item.condition,
                    "fact": item.fact,
                    "quote": item.quote,
                    "confidence": item.confidence,
                    "authority_status": "approved",
                })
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

            if valid_assertions:
                self.service.record_assertions_in_transaction(
                    connection,
                    actor,
                    job["project_id"],
                    job["source_id"],
                    valid_assertions,
                    visibility=job["visibility"],
                    trigger_review_id=job["review_id"],
                    trigger_version_id=job["version_id"],
                )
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
            return True
