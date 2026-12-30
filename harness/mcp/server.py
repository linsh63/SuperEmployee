"""MCP JSON-RPC 2.0 Server wrapping SuperEmployee's ACL-governed ToolRegistry & ToolExecutor."""

from __future__ import annotations

import json
import logging
import os
import sys
from time import time
from typing import Any, TextIO

from harness.agent.cancellation import CancellationToken, TurnCancelledError
from harness.agent.executor import ToolExecutor
from harness.agent.tools import ToolContext, ToolRegistry, ToolSpec, build_default_tool_registry
from harness.backend.store import StoreError
from harness.backend.teams import team_role
from harness.qa.providers import ToolCallItem


logger = logging.getLogger(__name__)

SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = SUPPORTED_PROTOCOL_VERSIONS[0]
SERVER_INFO = {
    "name": "super-employee-knowledge-mcp",
    "version": "1.0.0",
}


def mcp_write_tools_enabled() -> bool:
    """External MCP is strictly read-only; all writes stay inside the internal Workbench."""
    return False


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str, *, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def _tool_spec_to_mcp(spec: ToolSpec) -> dict[str, Any]:
    return {
        "name": spec.name,
        "description": spec.description,
        "inputSchema": spec.parameters_schema(),
        "annotations": {
            "readOnlyHint": spec.read_only,
            "destructiveHint": False,
            "idempotentHint": spec.read_only,
            "openWorldHint": False,
        },
    }


def _team_project_ids(connection, team_id: str) -> frozenset[str]:
    return frozenset(row[0] for row in connection.execute(
        """
        SELECT shared_project_id FROM teams WHERE id = ?
        UNION ALL SELECT project_id FROM team_projects WHERE team_id = ? AND archived_at IS NULL
        """,
        (team_id, team_id),
    ))


class SuperEmployeeMCPServer:
    """Stateless per-request MCP JSON-RPC 2.0 dispatcher enforcing live SQL ACL on every call."""

    def __init__(
        self,
        store,
        retriever,
        *,
        qa=None,
        registry: ToolRegistry | None = None,
        knowledger_auth=None,
        knowledger_service=None,
    ) -> None:
        self.store = store
        self.retriever = retriever
        self.qa = qa
        self.registry = registry or build_default_tool_registry()
        self.executor = ToolExecutor(self.registry, max_workers=4)
        self.knowledger_auth = knowledger_auth
        self.knowledger_service = knowledger_service

    def _build_context(
        self,
        actor: dict,
        *,
        team_id: str | None = None,
        allow_write_tools: bool = False,
        cancel_token: CancellationToken | None = None,
        auth_ctx=None,
    ) -> ToolContext:
        with self.store.database.connect() as conn:
            if auth_ctx is not None and self.knowledger_auth is not None:
                fresh_actor, roles = self.knowledger_auth.effective_roles(
                    conn, auth_ctx, team_id=team_id,
                )
                effective_team = team_id or auth_ctx.team_id
                allowed_projects = frozenset(roles.keys()) if (
                    auth_ctx.allowed_projects is not None or effective_team is not None
                ) else None
            else:
                fresh_actor = self.store.actor_by_id(conn, actor["id"])
                effective_team = team_id
                allowed_projects = None
                if team_id:
                    if team_role(conn, team_id, fresh_actor["id"]) is None:
                        raise StoreError(404, "not_found")
                    allowed_projects = _team_project_ids(conn, team_id)
                roles = self.store._effective_project_roles(conn, fresh_actor)
                if allowed_projects is not None:
                    roles = {pid: role for pid, role in roles.items() if pid in allowed_projects}
            revision = self.store.database.revision(conn)

        return ToolContext(
            store=self.store,
            retriever=self.retriever,
            actor=fresh_actor,
            snapshot=(revision, time()),
            qa=self.qa,
            team_id=effective_team,
            allowed_projects=allowed_projects,
            role_ceiling=roles,
            cancel_token=cancel_token,
            allow_write_tools=False,
            auth_ctx=auth_ctx,
            knowledger=self.knowledger_service,
        )

    def handle_message(
        self,
        payload: Any,
        actor: dict,
        *,
        team_id: str | None = None,
        allow_write_tools: bool = False,
        cancel_token: CancellationToken | None = None,
        auth_ctx=None,
    ) -> dict[str, Any] | None:
        """Process one JSON-RPC 2.0 message. Returns None for notifications (no id)."""
        if not isinstance(payload, dict) or payload.get("jsonrpc") != "2.0" or not isinstance(payload.get("method"), str):
            req_id = payload.get("id") if isinstance(payload, dict) else None
            return _jsonrpc_error(req_id, -32600, "Invalid Request")

        method = payload["method"]
        has_id = "id" in payload
        req_id = payload.get("id")
        params = payload.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return _jsonrpc_error(req_id, -32602, "Invalid params: expected JSON object") if has_id else None

        # Notifications do not produce a JSON-RPC response frame.
        if not has_id or method.startswith("notifications/"):
            return None

        if method == "initialize":
            requested_version = params.get("protocolVersion")
            negotiated = (
                requested_version
                if requested_version in SUPPORTED_PROTOCOL_VERSIONS
                else DEFAULT_PROTOCOL_VERSION
            )
            return _jsonrpc_result(req_id, {
                "protocolVersion": negotiated,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": SERVER_INFO,
            })

        if method == "ping":
            return _jsonrpc_result(req_id, {})

        if method == "tools/list":
            try:
                ctx = self._build_context(
                    actor,
                    team_id=team_id,
                    allow_write_tools=allow_write_tools,
                    cancel_token=cancel_token,
                    auth_ctx=auth_ctx,
                )
            except StoreError as error:
                return _jsonrpc_error(req_id, -32001, f"Authorization failed: {error.code}")
            tools = [
                _tool_spec_to_mcp(spec)
                for spec in self.registry.list_specs(ctx, include_mcp_only=True)
                if spec.mcp_exposed and spec.read_only
            ]
            return _jsonrpc_result(req_id, {"tools": tools})

        if method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments")
            if not isinstance(tool_name, str) or not tool_name.strip():
                return _jsonrpc_error(req_id, -32602, "Invalid params: 'name' must be a non-empty string")
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                return _jsonrpc_error(req_id, -32602, "Invalid params: 'arguments' must be a JSON object")

            try:
                ctx = self._build_context(
                    actor,
                    team_id=team_id,
                    allow_write_tools=allow_write_tools,
                    cancel_token=cancel_token,
                    auth_ctx=auth_ctx,
                )
            except StoreError as error:
                err_payload = {"ok": False, "error_code": error.code, "error": "无权访问指定团队或身份失效", "retryable": False}
                return _jsonrpc_result(req_id, {
                    "content": [{"type": "text", "text": json.dumps(err_payload, ensure_ascii=False)}],
                    "structuredContent": err_payload,
                    "isError": True,
                })

            clean_name = tool_name.strip()
            spec = self.registry.get(clean_name)
            if (
                spec is not None
                and spec.mcp_exposed
                and auth_ctx is not None
                and spec.required_scope
                and spec.required_scope not in auth_ctx.scopes
            ):
                missing = [spec.required_scope]
                hint = f"knowledger auth login --scope {spec.required_scope} --no-wait --json"
                if self.knowledger_auth is not None:
                    self.knowledger_auth.record_audit(
                        auth_ctx,
                        channel="mcp",
                        tool_name=clean_name,
                        scope_required=spec.required_scope,
                        team_id=team_id or auth_ctx.team_id,
                        ok=False,
                        error_code="missing_scope",
                        summary={"missing_scopes": missing},
                    )
                err_payload = {
                    "ok": False,
                    "error_code": "missing_scope",
                    "error": f"Token is missing required scope '{spec.required_scope}'.",
                    "missing_scopes": missing,
                    "hint": hint,
                    "retryable": False,
                }
                return _jsonrpc_result(req_id, {
                    "content": [{"type": "text", "text": json.dumps(err_payload, ensure_ascii=False)}],
                    "structuredContent": err_payload,
                    "isError": True,
                })

            call_item = ToolCallItem(
                id=str(req_id),
                name=clean_name,
                arguments=json.dumps(arguments, ensure_ascii=False),
            )
            mcp_allowed = {spec.name for spec in self.registry.all_specs() if spec.mcp_exposed and spec.read_only}
            try:
                record = self.executor.execute_batch([call_item], ctx, allowed_names=mcp_allowed)[0]
            except TurnCancelledError as error:
                return _jsonrpc_error(req_id, -32000, f"Request cancelled: {error.reason}")
            except Exception as error:
                logger.warning("mcp tools/call unexpected error tool=%s err=%s", tool_name, type(error).__name__)
                return _jsonrpc_error(req_id, -32603, "Internal server error")

            try:
                structured = json.loads(record.observation_text)
            except ValueError:
                structured = {"ok": record.ok, "text": record.observation_text}

            return _jsonrpc_result(req_id, {
                "content": [{"type": "text", "text": record.observation_text}],
                "structuredContent": structured,
                "isError": not record.ok,
            })

        return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")

    def serve_stdio(
        self,
        actor: dict,
        *,
        team_id: str | None = None,
        allow_write_tools: bool = False,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
    ) -> None:
        """Serve newline-delimited MCP JSON-RPC 2.0 over stdio (compatible with Claude Code / Cursor)."""
        in_stream = stdin if stdin is not None else sys.stdin
        out_stream = stdout if stdout is not None else sys.stdout
        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except ValueError:
                response = _jsonrpc_error(None, -32700, "Parse error")
            else:
                response = self.handle_message(
                    payload,
                    actor,
                    team_id=team_id,
                    allow_write_tools=allow_write_tools,
                )
            if response is not None:
                out_stream.write(json.dumps(response, ensure_ascii=False) + "\n")
                out_stream.flush()
