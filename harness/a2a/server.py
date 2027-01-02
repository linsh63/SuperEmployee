"""Read-only A2A JSON-RPC 2.0 server backed by KnowledgerAuthService & KnowledgerService."""

from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
import logging
from threading import Lock
from time import time
from typing import Any
from uuid import uuid4

from harness.agent.cancellation import CancellationToken, TurnCancelledError
from harness.backend.store import StoreError
from harness.knowledger.auth import AuthContext, KnowledgerAuthError, KnowledgerAuthService
from harness.knowledger.service import KnowledgerService


logger = logging.getLogger(__name__)

A2A_PROTOCOL_VERSION = "0.2.1"
READ_ONLY_SKILLS = ("verified-brief", "verified-qa", "space-files", "stale-audit")


def _iso_utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def _rpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _rpc_error(req_id: Any, code: int, message: str, *, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def _extract_message_inputs(message: Any) -> tuple[str, dict[str, Any]]:
    """Extract concatenated text and merged structured data from an A2A Message."""
    if not isinstance(message, dict):
        return "", {}
    parts = message.get("parts")
    if not isinstance(parts, list):
        return "", {}
    texts: list[str] = []
    merged_data: dict[str, Any] = {}
    for part in parts:
        if not isinstance(part, dict):
            continue
        ptype = str(part.get("type") or part.get("kind") or "").strip().lower()
        if ptype == "text" or ("text" in part and ptype == ""):
            txt = str(part.get("text") or "").strip()
            if txt:
                texts.append(txt)
        elif ptype == "data" or ("data" in part and isinstance(part.get("data"), dict)):
            data = part.get("data")
            if isinstance(data, dict):
                merged_data.update(data)
    return "\n".join(texts).strip(), merged_data


def _summarize_brief(brief: dict[str, Any]) -> str:
    facts = brief.get("verified_facts") or []
    traps = brief.get("superseded_traps") or []
    conflicts = brief.get("open_conflicts") or []
    ev = brief.get("evidence_catalog") or []
    return (
        f"主题「{brief.get('topic', '')}」真值简报已就绪："
        f"已验证事实 {len(facts)} 条，已拦截旧口径陷阱 {len(traps)} 条，"
        f"待拍板冲突 {len(conflicts)} 条，可溯源引文 {len(ev)} 条。"
    )


class KnowledgerA2AServer:
    """Stateless-auth, owner-isolated A2A JSON-RPC 2.0 server exposing Knowledger read-only skills."""

    def __init__(
        self,
        auth: KnowledgerAuthService,
        service: KnowledgerService,
        *,
        max_tasks: int = 256,
        clock=time,
    ) -> None:
        self.auth = auth
        self.service = service
        self.max_tasks = max(16, int(max_tasks))
        self.clock = clock
        self._lock = Lock()
        self._tasks: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def agent_card(self, base_url: str) -> dict[str, Any]:
        root = (base_url or "").rstrip("/")
        return {
            "name": "Knowledger",
            "description": (
                "Enterprise verified-truth and bi-temporal knowledge governance sub-agent. "
                "Read-only external boundary enforcing live per-user Feishu/project ACLs."
            ),
            "url": f"{root}/api/v1/a2a",
            "version": "1.0.0",
            "protocolVersion": A2A_PROTOCOL_VERSION,
            "provider": {
                "organization": "Knowledger",
            },
            "capabilities": {
                "streaming": False,
                "pushNotifications": False,
                "stateTransitionHistory": True,
            },
            "authentication": {
                "schemes": ["Bearer"],
                "credentials": "Scoped user token (knw_...) issued via Feishu Device OAuth or PAT.",
            },
            "defaultInputModes": ["text", "data"],
            "defaultOutputModes": ["text", "data"],
            "skills": [
                {
                    "id": "verified-brief",
                    "name": "Verified Fact Brief",
                    "description": (
                        "Return structured verified_facts, superseded_traps, open_conflicts, stakeholders, "
                        "and [E#] evidence_catalog for downstream PPT/Doc/Workflow agents (0 extra LLM calls)."
                    ),
                    "tags": ["truth", "brief", "ppt", "governance", "read-only"],
                    "inputModes": ["text", "data"],
                    "outputModes": ["data", "text"],
                    "requiredScope": "brief:read",
                },
                {
                    "id": "verified-qa",
                    "name": "Verified Knowledge QA",
                    "description": (
                        "Answer enterprise questions with bi-temporal conflict resolution, [E#] citations, "
                        "and strict refusal when evidence is insufficient."
                    ),
                    "tags": ["qa", "citations", "read-only"],
                    "inputModes": ["text", "data"],
                    "outputModes": ["data", "text"],
                    "requiredScope": "qa:read",
                },
                {
                    "id": "space-files",
                    "name": "Permission-Filtered Space Files",
                    "description": (
                        "List or read authorized Space documents with governance freshness & superseded warnings."
                    ),
                    "tags": ["space", "documents", "read-only"],
                    "inputModes": ["data", "text"],
                    "outputModes": ["data", "text"],
                    "requiredScope": "space:read",
                },
                {
                    "id": "stale-audit",
                    "name": "Stale & Conflict Governance Audit",
                    "description": "Inspect stale, superseded, or conflicted governed documents within user ACL.",
                    "tags": ["governance", "stale", "read-only"],
                    "inputModes": ["data", "text"],
                    "outputModes": ["data", "text"],
                    "requiredScope": "governance:read",
                },
            ],
        }

    def _public_task(self, rec: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": rec["id"],
            "sessionId": rec.get("sessionId"),
            "status": dict(rec["status"]),
            "artifacts": list(rec.get("artifacts") or []),
            "history": list(rec.get("history") or []),
            "metadata": dict(rec.get("metadata") or {}),
        }

    def _store_task(self, rec: dict[str, Any]) -> None:
        with self._lock:
            tid = rec["id"]
            self._tasks[tid] = rec
            self._tasks.move_to_end(tid)
            while len(self._tasks) > self.max_tasks:
                self._tasks.popitem(last=False)

    def _get_owned_task(self, task_id: str, owner_user_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec is None or rec.get("owner_user_id") != owner_user_id:
                return None
            return rec

    @staticmethod
    def _resolve_skill(data: dict[str, Any], metadata: dict[str, Any], text: str) -> str:
        explicit = str(metadata.get("skill") or data.get("skill") or "").strip().lower()
        if explicit in READ_ONLY_SKILLS:
            return explicit
        if explicit:
            raise KnowledgerAuthError(
                422,
                "unsupported_skill",
                message=f"Unsupported A2A skill '{explicit}'. Allowed read-only skills: {', '.join(READ_ONLY_SKILLS)}.",
            )
        if data.get("item_id") or data.get("action") in ("list_space_files", "read_space_file"):
            return "space-files"
        if data.get("action") == "list_stale_docs":
            return "stale-audit"
        if "topic" in data:
            return "verified-brief"
        if "question" in data:
            return "verified-qa"
        if text:
            return "verified-qa"
        raise KnowledgerAuthError(422, "empty_message", message="A2A message must include non-empty text or data parts.")

    def _execute_skill(
        self,
        skill: str,
        auth_ctx: AuthContext,
        *,
        text: str,
        data: dict[str, Any],
        metadata: dict[str, Any],
        team_id: str | None,
    ) -> tuple[str, dict[str, Any], str]:
        req_team = data.get("team_id") or metadata.get("team_id") or team_id
        project_ids = data.get("project_ids") if "project_ids" in data else metadata.get("project_ids")
        if project_ids is not None and not isinstance(project_ids, list):
            raise KnowledgerAuthError(422, "invalid_project_ids", message="project_ids must be a list of strings.")

        if skill == "verified-brief":
            topic = str(data.get("topic") or text or "").strip()
            limit = int(data.get("limit") or metadata.get("limit") or 8)
            as_of = data.get("as_of") or metadata.get("as_of")
            payload = self.service.get_verified_brief(
                auth_ctx,
                topic,
                project_ids=project_ids,
                team_id=req_team,
                as_of=as_of,
                limit=limit,
                channel="a2a",
            )
            return "verified-brief", payload, _summarize_brief(payload)

        if skill == "verified-qa":
            question = str(data.get("question") or text or "").strip()
            as_of = data.get("as_of") or metadata.get("as_of")
            evidence_mode = str(data.get("evidence_mode") or metadata.get("evidence_mode") or "governed")
            payload = self.service.ask_verified_knowledge(
                auth_ctx,
                question,
                project_ids=project_ids,
                team_id=req_team,
                as_of=as_of,
                evidence_mode=evidence_mode,
                channel="a2a",
            )
            summary = str(payload.get("answer") or payload.get("status") or "")
            return "verified-answer", payload, summary

        if skill == "space-files":
            item_id = str(data.get("item_id") or "").strip()
            if item_id:
                offset = int(data.get("offset") or 0)
                max_chars = int(data.get("max_chars") or 12000)
                payload = self.service.read_space_file(
                    auth_ctx,
                    item_id,
                    offset=offset,
                    max_chars=max_chars,
                    channel="a2a",
                )
                summary = f"已读取文档「{payload.get('title') or item_id}」（治理状态：{payload.get('governance_status')}）。"
                return "space-file", payload, summary
            query = data.get("query") if "query" in data else (text or None)
            kind = data.get("kind")
            limit = int(data.get("limit") or 30)
            payload = self.service.list_space_files(
                auth_ctx,
                team_id=req_team,
                project_ids=project_ids,
                query=query,
                kind=kind,
                limit=limit,
                channel="a2a",
            )
            summary = f"已列出权限范围内 {payload.get('total', 0)} 份 Space 文档。"
            return "space-files", payload, summary

        if skill == "stale-audit":
            payload = self.service.list_stale_docs(
                auth_ctx,
                team_id=req_team,
                project_ids=project_ids,
                channel="a2a",
            )
            summary = f"共检测到 {payload.get('total', 0)} 份需关注治理状态的文档。"
            return "stale-audit", payload, summary

        raise KnowledgerAuthError(422, "unsupported_skill", message=f"Unsupported skill: {skill}")

    def handle_rpc(
        self,
        payload: Any,
        auth_ctx: AuthContext,
        *,
        team_id: str | None = None,
        cancel_token: CancellationToken | None = None,
    ) -> dict[str, Any]:
        if not isinstance(payload, dict) or payload.get("jsonrpc") != "2.0" or not isinstance(payload.get("method"), str):
            req_id = payload.get("id") if isinstance(payload, dict) else None
            return _rpc_error(req_id, -32600, "Invalid Request")

        req_id = payload.get("id")
        method = payload["method"]
        params = payload.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return _rpc_error(req_id, -32602, "Invalid params: expected JSON object")

        if method == "tasks/get":
            task_id = str(params.get("id") or "").strip()
            if not task_id:
                return _rpc_error(req_id, -32602, "Invalid params: 'id' is required")
            rec = self._get_owned_task(task_id, auth_ctx.actor["id"])
            if rec is None:
                return _rpc_error(req_id, -32004, "Task not found")
            return _rpc_result(req_id, self._public_task(rec))

        if method == "tasks/cancel":
            task_id = str(params.get("id") or "").strip()
            if not task_id:
                return _rpc_error(req_id, -32602, "Invalid params: 'id' is required")
            with self._lock:
                rec = self._tasks.get(task_id)
                if rec is None or rec.get("owner_user_id") != auth_ctx.actor["id"]:
                    return _rpc_error(req_id, -32004, "Task not found")
                cur_state = rec["status"]["state"]
                if cur_state in ("completed", "failed"):
                    return _rpc_error(req_id, -32005, f"Task cannot be canceled from state '{cur_state}'")
                rec["status"] = {
                    "state": "canceled",
                    "timestamp": _iso_utc(self.clock()),
                    "message": {
                        "role": "agent",
                        "parts": [{"type": "text", "text": "Task canceled by caller."}],
                    },
                }
                pub = self._public_task(rec)
            return _rpc_result(req_id, pub)

        if method == "tasks/send":
            task_id = str(params.get("id") or "").strip() or uuid4().hex
            session_id = str(params.get("sessionId") or "").strip() or None
            message = params.get("message")
            metadata = params.get("metadata") if isinstance(params.get("metadata"), dict) else {}

            existing = None
            with self._lock:
                if task_id in self._tasks:
                    cand = self._tasks[task_id]
                    if cand.get("owner_user_id") != auth_ctx.actor["id"]:
                        return _rpc_error(req_id, -32004, "Task not found")
                    existing = cand

            if existing is not None and existing["status"]["state"] == "canceled":
                return _rpc_error(req_id, -32005, "Task already canceled")

            text, data = _extract_message_inputs(message)
            merged_meta = dict(existing.get("metadata") or {}) if existing else {}
            merged_meta.update(metadata)
            if existing is not None and existing["status"]["state"] == "input-required":
                # Resume a paused conflict-confirmation task using the original brief request parameters.
                orig_data = dict(existing.get("_request_data") or {})
                orig_data.update(data)
                if "conflict_policy" not in orig_data and text:
                    orig_data["conflict_policy"] = text
                data = orig_data
                if not text:
                    text = str(existing.get("_request_text") or "")

            if cancel_token is not None and cancel_token.is_cancelled():
                return _rpc_error(req_id, -32000, "Request canceled")

            try:
                skill = self._resolve_skill(data, merged_meta, text)
                artifact_name, result_payload, summary = self._execute_skill(
                    skill,
                    auth_ctx,
                    text=text,
                    data=data,
                    metadata=merged_meta,
                    team_id=team_id,
                )
            except KnowledgerAuthError as exc:
                if exc.code == "missing_scope":
                    self.auth.record_audit(
                        auth_ctx,
                        channel="a2a",
                        tool_name=str(merged_meta.get("skill") or data.get("skill") or "a2a"),
                        scope_required=(exc.missing_scopes or [""])[0],
                        team_id=team_id or auth_ctx.team_id,
                        ok=False,
                        error_code="missing_scope",
                        summary={"missing_scopes": exc.missing_scopes or []},
                    )
                    return _rpc_error(req_id, -32002, exc.message, data=exc.to_error_dict())
                return _rpc_error(req_id, -32001, exc.message, data=exc.to_error_dict())
            except StoreError as exc:
                return _rpc_error(req_id, -32001, exc.code, data={"code": exc.code, "status": exc.status})
            except TurnCancelledError as exc:
                return _rpc_error(req_id, -32000, f"Request canceled: {exc.reason}")
            except Exception as exc:
                logger.warning("a2a tasks/send error method=%s err=%s", method, type(exc).__name__)
                return _rpc_error(req_id, -32603, "Internal server error")

            now_iso = _iso_utc(self.clock())
            history = list(existing.get("history") or []) if existing else []
            if isinstance(message, dict):
                history.append(message)

            require_confirm = bool(
                merged_meta.get("require_conflict_confirmation")
                or data.get("require_conflict_confirmation")
            )
            has_policy = bool(data.get("conflict_policy") or merged_meta.get("conflict_policy"))
            open_conflicts = (
                result_payload.get("open_conflicts")
                if isinstance(result_payload, dict) and skill == "verified-brief"
                else None
            )

            if require_confirm and open_conflicts and not has_policy:
                conflict_lines = "; ".join(
                    str(c.get("topic") or c.get("summary") or "未决冲突") for c in open_conflicts[:3]
                )
                prompt_text = (
                    f"检测到 {len(open_conflicts)} 项待拍板冲突（{conflict_lines}）。"
                    "请确认口径策略（conservative / include_pending）后沿同一 taskId 续跑。"
                )
                agent_msg = {"role": "agent", "parts": [{"type": "text", "text": prompt_text}]}
                history.append(agent_msg)
                state = "input-required"
            else:
                if has_policy and isinstance(result_payload, dict):
                    result_payload = dict(result_payload)
                    result_payload["conflict_policy"] = str(
                        data.get("conflict_policy") or merged_meta.get("conflict_policy")
                    )
                agent_msg = {"role": "agent", "parts": [{"type": "text", "text": summary}]}
                history.append(agent_msg)
                state = "completed"

            rec = {
                "id": task_id,
                "owner_user_id": auth_ctx.actor["id"],
                "sessionId": session_id or (existing.get("sessionId") if existing else None),
                "status": {
                    "state": state,
                    "timestamp": now_iso,
                    "message": agent_msg,
                },
                "artifacts": [
                    {
                        "name": artifact_name,
                        "parts": [
                            {"type": "data", "data": result_payload},
                            {"type": "text", "text": summary},
                        ],
                    }
                ],
                "history": history,
                "metadata": {**merged_meta, "skill": skill, "protocol": "a2a"},
                "_request_data": data,
                "_request_text": text,
            }
            self._store_task(rec)
            return _rpc_result(req_id, self._public_task(rec))

        return _rpc_error(req_id, -32601, f"Method not found: {method}")
