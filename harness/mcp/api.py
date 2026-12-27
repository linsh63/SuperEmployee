"""Streamable HTTP MCP endpoint (/api/v1/mcp) with Bearer auth and disconnect cancellation."""

import asyncio
import json
from typing import Annotated

from fastapi import APIRouter, Depends, Header, Query, Request, Response
from fastapi.responses import JSONResponse

from harness.agent.cancellation import CancellationToken
from .server import DEFAULT_PROTOCOL_VERSION, SuperEmployeeMCPServer, mcp_write_tools_enabled


def mcp_routes(server: SuperEmployeeMCPServer, current_user):
    router = APIRouter()
    Actor = Annotated[dict, Depends(current_user)]

    @router.post("/mcp")
    async def mcp_endpoint(
        request: Request,
        actor: Actor,
        team_id: str | None = Query(default=None),
        x_team_id: str | None = Header(default=None, alias="X-Team-Id"),
        x_allow_write: str | None = Header(default=None, alias="X-MCP-Allow-Write"),
    ):
        try:
            raw_body = await request.body()
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return JSONResponse(
                status_code=400,
                content={"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}},
            )

        scoped_team = team_id or x_team_id
        # Write tools require BOTH server-side opt-in env flag AND caller opt-in (plus live Owner ACL).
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

    return router
