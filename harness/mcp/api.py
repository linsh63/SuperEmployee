"""Streamable HTTP MCP endpoints (/api/v1/mcp and /api/v1/knowledger/mcp) with Bearer & Scoped Token auth."""

import asyncio
import json
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, Header, Query, Request, Response
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from harness.agent.cancellation import CancellationToken
from harness.backend.store import StoreError
from .server import DEFAULT_PROTOCOL_VERSION, SuperEmployeeMCPServer, mcp_write_tools_enabled


_mcp_bearer = HTTPBearer(auto_error=False)


def mcp_routes(server: SuperEmployeeMCPServer, current_user, *, knowledger_auth=None):
    router = APIRouter()

    def _authenticate(credentials: Optional[HTTPAuthorizationCredentials] = Depends(_mcp_bearer)):
        if knowledger_auth is not None:
            if credentials is None:
                raise StoreError(401, "authentication_required")
            auth_ctx = knowledger_auth.authenticate_bearer(credentials.credentials)
            return auth_ctx.actor, auth_ctx
        actor = current_user(credentials)
        return actor, None

    AuthPair = Annotated[tuple[dict, object], Depends(_authenticate)]

    async def _handle_mcp(
        request: Request,
        auth_pair: AuthPair,
        team_id: str | None = Query(default=None),
        x_team_id: str | None = Header(default=None, alias="X-Team-Id"),
        x_allow_write: str | None = Header(default=None, alias="X-MCP-Allow-Write"),
    ):
        actor, auth_ctx = auth_pair
        try:
            raw_body = await request.body()
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return JSONResponse(
                status_code=400,
                content={"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}},
            )

        scoped_team = team_id or x_team_id
        # Write tools require BOTH server-side opt-in env flag AND caller opt-in (plus live Owner ACL & scope).
        allow_write = (
            mcp_write_tools_enabled()
            and (x_allow_write or "").strip().lower() in {"1", "true", "yes"}
        )
        cancel_token = CancellationToken()

        def _dispatch():
            if isinstance(payload, list):
                if not payload:
                    return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
                responses = []
                for item in payload:
                    res = server.handle_message(
                        item,
                        actor,
                        team_id=scoped_team,
                        allow_write_tools=allow_write,
                        cancel_token=cancel_token,
                        auth_ctx=auth_ctx,
                    )
                    if res is not None:
                        responses.append(res)
                return responses if responses else None
            return server.handle_message(
                payload,
                actor,
                team_id=scoped_team,
                allow_write_tools=allow_write,
                cancel_token=cancel_token,
                auth_ctx=auth_ctx,
            )

        task = asyncio.create_task(asyncio.to_thread(_dispatch))
        is_disconnected = getattr(request, "is_disconnected", None)
        try:
            while not task.done():
                if callable(is_disconnected) and await is_disconnected():
                    cancel_token.cancel("client_disconnected")
                    break
                try:
                    await asyncio.wait_for(asyncio.shield(task), timeout=0.15)
                except TimeoutError:
                    continue
            result = await task
        except asyncio.CancelledError:
            cancel_token.cancel("client_disconnected")
            raise

        if result is None:
            return Response(status_code=202, headers={"MCP-Protocol-Version": DEFAULT_PROTOCOL_VERSION})
        return JSONResponse(
            content=result,
            headers={"MCP-Protocol-Version": DEFAULT_PROTOCOL_VERSION},
        )

    router.add_api_route("/mcp", _handle_mcp, methods=["POST"])
    router.add_api_route("/knowledger/mcp", _handle_mcp, methods=["POST"])

    return router
