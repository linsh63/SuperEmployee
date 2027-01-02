"""MCP Client (stdio & Streamable HTTP) and dynamic ToolRegistry adapter for external MCP servers."""

from __future__ import annotations

from contextlib import nullcontext
import json
import logging
import subprocess
from threading import Lock
from typing import Any, Sequence

import httpx
from pydantic import BaseModel, ConfigDict

from harness.agent.cancellation import CancellationToken, TurnCancelledError
from harness.agent.tools import ToolContext, ToolRegistry, ToolResult, ToolSpec
from .server import DEFAULT_PROTOCOL_VERSION


logger = logging.getLogger(__name__)


class MCPError(RuntimeError):
    def __init__(self, code: int, message: str):
        super().__init__(f"MCP error {code}: {message}")
        self.code = code
        self.message = message


class _DynamicMCPArgs(BaseModel):
    """Permissive pass-through model; remote MCP servers validate exact arguments against inputSchema."""

    model_config = ConfigDict(extra="allow")


class StdioMCPTransport:
    """Line-delimited JSON-RPC 2.0 client transport over a child process's stdin/stdout."""

    def __init__(self, command: Sequence[str], *, env: dict[str, str] | None = None, cwd: str | None = None) -> None:
        self.command = list(command)
        self.env = env
        self.cwd = cwd
        self._proc: subprocess.Popen[str] | None = None
        self._lock = Lock()

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
                env=self.env,
                cwd=self.cwd,
            )
        return self._proc

    def send(self, payload: dict[str, Any], *, expect_response: bool = True, cancel_token: CancellationToken | None = None) -> dict[str, Any] | None:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        with self._lock:
            proc = self._ensure_started()
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            if not expect_response:
                return None
            guard = cancel_token.register(self.close) if cancel_token is not None else nullcontext()
            with guard:
                line = proc.stdout.readline()
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            if not line:
                raise MCPError(-32000, "MCP stdio server closed unexpectedly")
            return json.loads(line)

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if pipe:
                    pipe.close()
            except Exception:
                pass
        try:
            proc.terminate()
            proc.wait(timeout=2.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


class HttpMCPTransport:
    """Streamable HTTP JSON-RPC 2.0 client transport supporting Bearer auth and cancellation."""

    def __init__(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        timeout: float = 15.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.url = url
        self.headers = {"Content-Type": "application/json", **(headers or {})}
        self.timeout = timeout
        self._owns_client = client is None
        self._client = client if client is not None else httpx.Client(timeout=timeout)

    def send(
        self,
        payload: dict[str, Any],
        *,
        expect_response: bool = True,
        cancel_token: CancellationToken | None = None,
    ) -> dict[str, Any] | None:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        try:
            kwargs: dict[str, Any] = {"headers": self.headers, "json": payload}
            if self._owns_client:
                kwargs["timeout"] = self.timeout
            response = self._client.post(self.url, **kwargs)
            response.raise_for_status()
        except (httpx.HTTPError, RuntimeError, OSError) as error:
            if cancel_token is not None and cancel_token.is_cancelled():
                raise TurnCancelledError(cancel_token.reason or "cancelled") from error
            raise MCPError(-32000, f"HTTP transport error: {type(error).__name__}") from error

        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        if not expect_response or response.status_code == 202 or not response.content:
            return None
        return response.json()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()


class MCPClient:
    """Minimal MCP client handling handshake, dynamic tool discovery, and tool execution."""

    def __init__(self, transport: StdioMCPTransport | HttpMCPTransport) -> None:
        self.transport = transport
        self._next_id = 1
        self._lock = Lock()
        self.server_info: dict[str, Any] = {}
        self.protocol_version: str = DEFAULT_PROTOCOL_VERSION

    def _call(self, method: str, params: dict[str, Any] | None = None, *, cancel_token: CancellationToken | None = None) -> dict[str, Any]:
        with self._lock:
            req_id = self._next_id
            self._next_id += 1
        body: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            body["params"] = params
        resp = self.transport.send(body, expect_response=True, cancel_token=cancel_token)
        if not isinstance(resp, dict):
            raise MCPError(-32603, "Empty MCP response")
        if "error" in resp:
            err = resp["error"]
            raise MCPError(int(err.get("code", -32603)), str(err.get("message", "Unknown MCP error")))
        return resp.get("result") or {}

    def initialize(self, *, client_name: str = "super-employee-agent", client_version: str = "1.0.0") -> dict[str, Any]:
        result = self._call("initialize", {
            "protocolVersion": DEFAULT_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": client_name, "version": client_version},
        })
        self.protocol_version = str(result.get("protocolVersion") or DEFAULT_PROTOCOL_VERSION)
        self.server_info = dict(result.get("serverInfo") or {})
        self.transport.send({"jsonrpc": "2.0", "method": "notifications/initialized"}, expect_response=False)
        return result

    def list_tools(self, *, cancel_token: CancellationToken | None = None) -> list[dict[str, Any]]:
        result = self._call("tools/list", {}, cancel_token=cancel_token)
        tools = result.get("tools")
        return list(tools) if isinstance(tools, list) else []

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        cancel_token: CancellationToken | None = None,
    ) -> dict[str, Any]:
        return self._call(
            "tools/call",
            {"name": name, "arguments": dict(arguments or {})},
            cancel_token=cancel_token,
        )

    def close(self) -> None:
        self.transport.close()


def register_mcp_tools(
    registry: ToolRegistry,
    client: MCPClient,
    *,
    namespace: str,
    read_only_only: bool = True,
    timeout_s: float = 15.0,
) -> list[str]:
    """Discover remote MCP tools and register them into ToolRegistry with namespace isolation."""
    clean_ns = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in namespace.strip()).strip("_")
    if not clean_ns:
        raise ValueError("namespace must contain alphanumeric characters")

    registered: list[str] = []
    for remote in client.list_tools():
        remote_name = str(remote.get("name") or "").strip()
        if not remote_name:
            continue
        annotations = remote.get("annotations")
        if not isinstance(annotations, dict):
            annotations = {}
        # R10: Fail-closed — external MCP tools must explicitly declare readOnlyHint === True
        # (and not destructiveHint) to be classified read-only.
        is_read_only = (annotations.get("readOnlyHint") is True) and not bool(annotations.get("destructiveHint", False))
        if read_only_only and not is_read_only:
            continue

        local_name = f"mcp_{clean_ns}__{remote_name}"
        description = str(remote.get("description") or f"External MCP tool {remote_name}")
        input_schema = remote.get("inputSchema")
        if not isinstance(input_schema, dict):
            input_schema = {"type": "object", "properties": {}}

        def _make_handler(target_name: str):
            def _handler(ctx: ToolContext, args: _DynamicMCPArgs) -> ToolResult:
                ctx.raise_if_cancelled()
                raw_args = args.model_dump(exclude_none=True)
                try:
                    mcp_res = client.call_tool(target_name, raw_args, cancel_token=ctx.cancel_token)
                except TurnCancelledError:
                    raise
                except MCPError as error:
                    return ToolResult(
                        ok=False,
                        error_code="mcp_remote_error",
                        error_message=error.message,
                        retryable=True,
                    )
                is_error = bool(mcp_res.get("isError", False))
                structured = mcp_res.get("structuredContent")
                if isinstance(structured, dict):
                    if is_error:
                        return ToolResult(
                            ok=False,
                            error_code=str(structured.get("error_code") or "mcp_tool_error"),
                            error_message=str(structured.get("error") or "远端 MCP 工具返回错误"),
                            retryable=bool(structured.get("retryable", False)),
                        )
                    return ToolResult(ok=True, data=structured)
                texts = [
                    block.get("text", "")
                    for block in (mcp_res.get("content") or ())
                    if isinstance(block, dict) and block.get("type") == "text"
                ]
                joined = "\n".join(t for t in texts if t)
                if is_error:
                    return ToolResult(ok=False, error_code="mcp_tool_error", error_message=joined or "远端工具失败", retryable=False)
                return ToolResult(ok=True, data={"output": joined})

            return _handler

        registry.register(ToolSpec(
            name=local_name,
            description=f"[MCP:{clean_ns}] {description}",
            args_model=_DynamicMCPArgs,
            handler=_make_handler(remote_name),
            concurrency_safe=is_read_only,
            read_only=is_read_only,
            requires_owner=not is_read_only,
            timeout_s=timeout_s,
            max_output_chars=3500,
            raw_parameters_schema=input_schema,
        ))
        registered.append(local_name)
    return registered
