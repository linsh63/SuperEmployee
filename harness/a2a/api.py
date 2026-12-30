"""FastAPI routes for Knowledger A2A Agent Card (/.well-known/agent.json) and JSON-RPC (/api/v1/a2a)."""

import asyncio
import json
from typing import Optional

from fastapi import APIRouter, Depends, Header, Query, Request
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from harness.agent.cancellation import CancellationToken
from harness.backend.store import StoreError
from harness.knowledger.auth import KnowledgerAuthError, KnowledgerAuthService
from .server import KnowledgerA2AServer


_a2a_bearer = HTTPBearer(auto_error=False)


def a2a_card_routes(a2a_server: KnowledgerA2AServer) -> APIRouter:
    """Root-mounted public A2A discovery route (no secrets, no tenant data)."""
    router = APIRouter()

    @router.get("/.well-known/agent.json")
    def well_known_agent_card(request: Request):
        return JSONResponse(
            content=a2a_server.agent_card(str(request.base_url).rstrip("/")),
            headers={"Cache-Control": "no-store"},
        )

    return router


def a2a_routes(a2a_server: KnowledgerA2AServer, knowledger_auth: KnowledgerAuthService) -> APIRouter:
    """API-prefixed A2A JSON-RPC routes enforcing live Knowledger Bearer auth."""
    router = APIRouter()

    @router.get("/knowledger/agent.json")
    def knowledger_agent_card(request: Request):
        return JSONResponse(
            content=a2a_server.agent_card(str(request.base_url).rstrip("/")),
            headers={"Cache-Control": "no-store"},
        )

    async def _handle_a2a(
        request: Request,
        credentials: Optional[HTTPAuthorizationCredentials] = Depends(_a2a_bearer),
        team_id: str | None = Query(default=None),
        x_team_id: str | None = Header(default=None, alias="X-Team-Id"),
    ):
        if credentials is None:
            return JSONResponse(
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
                content={
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {
                        "code": -32001,
                        "message": "Bearer token required.",
                        "data": {
                            "code": "authentication_required",
                            "hint": "knowledger auth login --domain all --no-wait --json",
                        },
                    },
                },
            )
        try:
            auth_ctx = knowledger_auth.authenticate_bearer(credentials.credentials)
        except (KnowledgerAuthError, StoreError) as exc:
            status = getattr(exc, "status", 401)
            err_data = exc.to_error_dict() if isinstance(exc, KnowledgerAuthError) else {"code": exc.code}
            return JSONResponse(
                status_code=status,
                headers={"WWW-Authenticate": "Bearer"} if status == 401 else None,
                content={
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {
                        "code": -32001,
                        "message": err_data.get("message") or err_data.get("code") or "authentication_failed",
                        "data": err_data,
                    },
                },
            )

        try:
            raw_body = await request.body()
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return JSONResponse(
                status_code=400,
                content={"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}},
            )

        scoped_team = team_id or x_team_id
        cancel_token = CancellationToken()
        task = asyncio.create_task(
            asyncio.to_thread(
                a2a_server.handle_rpc,
                payload,
                auth_ctx,
                team_id=scoped_team,
                cancel_token=cancel_token,
            )
        )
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
        return JSONResponse(content=result)

    router.add_api_route("/a2a", _handle_a2a, methods=["POST"])
    router.add_api_route("/knowledger/a2a", _handle_a2a, methods=["POST"])
    return router
