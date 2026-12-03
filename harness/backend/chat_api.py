"""HTTP endpoints for browser Chat sessions."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, ConfigDict, Field


SessionId = Annotated[str, Field(min_length=1, max_length=96, pattern=r"^[A-Za-z0-9_-]+$")]


class Ask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    team_id: str
    session_id: SessionId
    content: Annotated[str, Field(min_length=1, max_length=4000)]


class Rename(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: Annotated[str, Field(min_length=1, max_length=120)]


def chat_routes(chat, current_user):
    router = APIRouter(prefix="/chat")
    Actor = Annotated[dict, Depends(current_user)]

    @router.get("/sessions")
    def sessions(team_id: str, actor: Actor):
        return chat.list(actor, team_id)

    @router.post("/ask")
    def ask(body: Ask, request: Request, actor: Actor):
        return chat.ask(actor, body.team_id, body.session_id, body.content, request.state.request_id)

    @router.patch("/sessions/{session_id}", status_code=204)
    def rename(session_id: SessionId, team_id: str, body: Rename, actor: Actor):
        chat.change(actor, team_id, session_id, body.title)
        return Response(status_code=204)

    @router.delete("/sessions/{session_id}", status_code=204)
    def delete(session_id: SessionId, team_id: str, actor: Actor):
        chat.change(actor, team_id, session_id)
        return Response(status_code=204)

    return router
