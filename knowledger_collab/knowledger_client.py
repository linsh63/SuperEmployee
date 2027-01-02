"""Protocol-only remote client for Knowledger supporting BOTH MCP and A2A transports.

Never imports `harness.*`: authenticates strictly with user Bearer token (`knw_...`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Literal, Optional
import urllib.error
import urllib.request
from uuid import uuid4


DEFAULT_CREDENTIALS_PATH = Path.home() / ".config" / "knowledger" / "credentials.json"


class KnowledgerClientError(RuntimeError):
    def __init__(self, message: str, *, code: str = "knowledger_error", detail: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.detail = detail


def load_saved_credentials(path: str | Path | None = None) -> dict[str, Any]:
    """Load credentials saved by `knowledger auth login` (read-only, never writes secrets to logs)."""
    cred_path = Path(
        path or os.environ.get("KNOWLEDGER_CREDENTIALS_FILE") or DEFAULT_CREDENTIALS_PATH
    ).expanduser()
    if not cred_path.is_file():
        return {}
    try:
        data = json.loads(cred_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


HttpCall = Callable[[str, str, dict[str, str], Optional[dict[str, Any]], float], tuple[int, dict[str, Any]]]


def _default_urllib_call(
    method: str,
    url: str,
    headers: dict[str, str],
    body: dict[str, Any] | None,
    timeout: float,
) -> tuple[int, dict[str, Any]]:
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    req_headers = dict(headers)
    if raw is not None:
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=raw, headers=req_headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(text) if text.strip() else {}
    except urllib.error.HTTPError as exc:
        text = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(text) if text.strip() else {}
        except ValueError:
            parsed = {"raw": text[:400]}
        return exc.code, parsed
    except urllib.error.URLError as exc:
        raise KnowledgerClientError(f"Failed to reach Knowledger at {url}: {exc.reason}", code="network_error") from exc


class KnowledgerMemberClient:
    """Remote Knowledger team member communicating over MCP (/api/v1/knowledger/mcp) or A2A (/api/v1/a2a)."""

    def __init__(
        self,
        server_url: str,
        token: str,
        *,
        transport: Literal["mcp", "a2a"] = "mcp",
        team_id: str | None = None,
        timeout: float = 60.0,
        http_call: HttpCall | None = None,
    ) -> None:
        if transport not in ("mcp", "a2a"):
            raise ValueError(f"Unsupported transport: {transport}")
        self.server_url = server_url.rstrip("/")
        self.token = token.strip()
        self.transport: Literal["mcp", "a2a"] = transport
        self.team_id = team_id
        self.timeout = float(timeout)
        self._http_call = http_call or _default_urllib_call
        self._rpc_seq = 0
        self._discovered: dict[str, Any] | None = None
        self._a2a_endpoint = f"{self.server_url}/api/v1/a2a"

    def _headers(self) -> dict[str, str]:
        h = {"Authorization": f"Bearer {self.token}", "Accept": "application/json"}
        if self.team_id:
            h["X-Team-Id"] = self.team_id
        return h

    def _next_id(self) -> str:
        self._rpc_seq += 1
        return f"collab-{self._rpc_seq}"

    def _call_mcp(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.server_url}/api/v1/knowledger/mcp"
        status, data = self._http_call(
            "POST",
            url,
            self._headers(),
            {"jsonrpc": "2.0", "id": self._next_id(), "method": method, "params": params},
            self.timeout,
        )
        if status >= 400:
            raise KnowledgerClientError(
                f"MCP HTTP {status}: {data}", code="mcp_http_error", detail=data
            )
        if "error" in data:
            err = data["error"]
            raise KnowledgerClientError(
                err.get("message") or "MCP JSON-RPC error",
                code=str(err.get("code") or "mcp_rpc_error"),
                detail=err,
            )
        return data.get("result") or {}

    def _call_mcp_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        res = self._call_mcp("tools/call", {"name": name, "arguments": arguments})
        structured = res.get("structuredContent")
        if res.get("isError"):
            err = structured if isinstance(structured, dict) else {"error": res}
            raise KnowledgerClientError(
                str(err.get("error") or err.get("message") or f"MCP tool {name} failed"),
                code=str(err.get("error_code") or "mcp_tool_error"),
                detail=err,
            )
        if isinstance(structured, dict):
            return structured
        content = res.get("content") or []
        if content and isinstance(content[0], dict) and content[0].get("text"):
            return json.loads(content[0]["text"])
        return {}

    def _call_a2a(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        status, data = self._http_call(
            "POST",
            self._a2a_endpoint,
            self._headers(),
            {"jsonrpc": "2.0", "id": self._next_id(), "method": method, "params": params},
            self.timeout,
        )
        if status >= 400:
            raise KnowledgerClientError(
                f"A2A HTTP {status}: {data}", code="a2a_http_error", detail=data
            )
        if "error" in data:
            err = data["error"]
            raise KnowledgerClientError(
                err.get("message") or "A2A JSON-RPC error",
                code=str((err.get("data") or {}).get("code") or err.get("code") or "a2a_rpc_error"),
                detail=err,
            )
        return data.get("result") or {}

    def _a2a_send_skill(self, skill: str, data_payload: dict[str, Any], *, text: str = "") -> dict[str, Any]:
        parts: list[dict[str, Any]] = []
        if text:
            parts.append({"type": "text", "text": text})
        if data_payload:
            parts.append({"type": "data", "data": data_payload})
        task = self._call_a2a(
            "tasks/send",
            {
                "id": f"ppt-{skill}-{uuid4().hex[:10]}",
                "metadata": {"skill": skill},
                "message": {"role": "user", "parts": parts},
            },
        )
        artifacts = task.get("artifacts") or []
        for art in artifacts:
            for part in art.get("parts") or []:
                if isinstance(part, dict) and part.get("type") == "data" and isinstance(part.get("data"), dict):
                    return part["data"]
        raise KnowledgerClientError(f"A2A skill '{skill}' returned no structured data artifact.", code="a2a_empty_artifact", detail=task)

    def discover(self) -> dict[str, Any]:
        if self._discovered is not None:
            return self._discovered
        if self.transport == "a2a":
            status, card = self._http_call(
                "GET", f"{self.server_url}/.well-known/agent.json", {"Accept": "application/json"}, None, self.timeout
            )
            if status >= 400 or not isinstance(card, dict):
                raise KnowledgerClientError(f"Failed to fetch A2A Agent Card (HTTP {status})", code="a2a_discovery_error")
            card_url = str(card.get("url") or "").strip()
            if card_url.startswith("http://") or card_url.startswith("https://"):
                self._a2a_endpoint = card_url
            self._discovered = {
                "transport": "a2a",
                "name": card.get("name", "Knowledger"),
                "version": card.get("version", ""),
                "endpoint": self._a2a_endpoint,
                "skills": [s.get("id") for s in (card.get("skills") or []) if isinstance(s, dict)],
            }
            return self._discovered

        init_res = self._call_mcp("initialize", {"protocolVersion": "2025-03-26", "clientInfo": {"name": "knowledger-collab", "version": "1.0.0"}})
        tools_res = self._call_mcp("tools/list", {})
        self._discovered = {
            "transport": "mcp",
            "name": (init_res.get("serverInfo") or {}).get("name", "knowledger-mcp"),
            "version": (init_res.get("serverInfo") or {}).get("version", ""),
            "endpoint": f"{self.server_url}/api/v1/knowledger/mcp",
            "skills": [t.get("name") for t in (tools_res.get("tools") or []) if isinstance(t, dict)],
        }
        return self._discovered

    def get_brief(
        self,
        topic: str,
        *,
        project_ids: list[str] | None = None,
        limit: int = 12,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {"topic": topic, "limit": limit}
        if project_ids:
            args["project_ids"] = list(project_ids)
        if self.transport == "a2a":
            return self._a2a_send_skill("verified-brief", args, text=topic)
        return self._call_mcp_tool("get_verified_brief", args)

    def list_space_files(
        self,
        *,
        project_ids: list[str] | None = None,
        query: str | None = None,
        limit: int = 12,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {"limit": limit}
        if project_ids:
            args["project_ids"] = list(project_ids)
        if query:
            args["query"] = query
        if self.transport == "a2a":
            return self._a2a_send_skill("space-files", args)
        return self._call_mcp_tool("list_space_files", args)

    def read_space_file(self, item_id: str, *, max_chars: int = 4000) -> dict[str, Any]:
        args = {"item_id": item_id, "max_chars": max_chars}
        if self.transport == "a2a":
            return self._a2a_send_skill("space-files", args)
        return self._call_mcp_tool("read_space_file", args)

    def ask(self, question: str, *, project_ids: list[str] | None = None) -> dict[str, Any]:
        args: dict[str, Any] = {"question": question}
        if project_ids:
            args["project_ids"] = list(project_ids)
        if self.transport == "a2a":
            return self._a2a_send_skill("verified-qa", args, text=question)
        return self._call_mcp_tool("ask_verified_knowledge", args)
