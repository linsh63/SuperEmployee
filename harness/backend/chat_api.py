"""HTTP endpoints for browser Chat sessions."""

from typing import Annotated
import asyncio
import json
import logging

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from harness.agent.cancellation import CancellationToken, TurnCancelledError
from .store import StoreError

logger = logging.getLogger(__name__)

SessionId = Annotated[str, Field(min_length=1, max_length=96, pattern=r"^[A-Za-z0-9_-]+$")]


class Ask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    team_id: str
    session_id: SessionId
    content: Annotated[str, Field(min_length=1, max_length=4000)]
    include_timeline: bool = False
    request_id: str | None = Field(default=None, min_length=1, max_length=128)


class Rename(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: Annotated[str, Field(min_length=1, max_length=120)]


class CancelInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str | None = Field(default=None, max_length=128)


def chat_routes(chat, current_user):
    router = APIRouter(prefix="/chat")
    Actor = Annotated[dict, Depends(current_user)]

    @router.get("/sessions")
    def sessions(team_id: str, actor: Actor):
        return chat.list(actor, team_id)

    @router.post("/ask")
    def ask(body: Ask, request: Request, actor: Actor):
        request_id = body.request_id or request.state.request_id
        return chat.ask(actor, body.team_id, body.session_id, body.content, request_id,
                        include_timeline=body.include_timeline)

    @router.post("/ask/stream")
    async def ask_stream(body: Ask, request: Request, actor: Actor):
        request_id = body.request_id or request.state.request_id
        cancel_token = CancellationToken()

        async def events():
            loop = asyncio.get_running_loop()
            pending = asyncio.Queue()
            closed = False

            def emit(kind, data):
                def enqueue():
                    if not closed:
                        pending.put_nowait({"type": kind, **data})
                try:
                    loop.call_soon_threadsafe(enqueue)
                except RuntimeError:
                    pass

            def run():
                try:
                    answer = chat.ask(actor, body.team_id, body.session_id, body.content, request_id,
                                      on_event=emit, on_title_task=watch_title,
                                      include_timeline=body.include_timeline, cancel_token=cancel_token)
                except TurnCancelledError as error:
                    emit("cancelled", {"reason": error.reason})
                except StoreError as error:
                    emit("error", {"code": error.code, "status": error.status})
                except Exception:
                    logger.exception("Chat stream failed request_id=%s", request_id)
                    emit("error", {"code": "chat_stream_failed", "status": 500})
                else:
                    emit("done", {"answer": answer})

            def watch_title(task):
                emit("title_pending", {})

                def publish(future):
                    try:
                        title = future.result()
                    except Exception:
                        logger.warning("Chat title task failed request_id=%s", request_id)
                        title = None
                    emit("title", {"title": title})

                task.add_done_callback(publish)

            task = asyncio.create_task(asyncio.to_thread(run))
            title_pending = False
            answered = False
            idle_ticks = 0
            is_disconnected = getattr(request, "is_disconnected", None)
            try:
                while True:
                    if not answered and callable(is_disconnected) and await is_disconnected():
                        cancel_token.cancel("client_disconnected")
                        await task
                        return
                    try:
                        frame = await asyncio.wait_for(pending.get(), timeout=9 if answered else 0.25)
                    except TimeoutError:
                        if answered:
                            return
                        if callable(is_disconnected) and await is_disconnected():
                            cancel_token.cancel("client_disconnected")
                            await task
                            return
                        idle_ticks += 1
                        if idle_ticks >= 48:
                            idle_ticks = 0
                            yield ": keepalive\n\n"
                        continue
                    idle_ticks = 0
                    if frame["type"] == "title_pending":
                        title_pending = True
                        continue
                    if frame["type"] == "title":
                        title_pending = False
                        if frame["title"] is not None:
                            yield f"data: {json.dumps(frame, ensure_ascii=False)}\n\n"
                        if answered:
                            return
                        continue
                    yield f"data: {json.dumps(frame, ensure_ascii=False)}\n\n"
                    if frame["type"] == "done":
                        answered = True
                    if frame["type"] in ("error", "cancelled") or (answered and not title_pending):
                        await task
                        return
            except (asyncio.CancelledError, GeneratorExit):
                if not answered:
                    cancel_token.cancel("client_disconnected")
                raise
            finally:
                closed = True
                if not answered:
                    cancel_token.cancel("client_disconnected")

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"})

    @router.post("/sessions/{session_id}/cancel")
    def cancel_session(session_id: SessionId, team_id: str, actor: Actor, body: CancelInput | None = None):
        cancelled = chat.cancel(
            actor,
            team_id,
            session_id,
            request_id=body.request_id if body is not None else None,
            reason="user_stopped",
        )
        return {"cancelled": cancelled}

    @router.patch("/sessions/{session_id}", status_code=204)
    def rename(session_id: SessionId, team_id: str, body: Rename, actor: Actor):
        chat.change(actor, team_id, session_id, body.title)
        return Response(status_code=204)

    @router.delete("/sessions/{session_id}", status_code=204)
    def delete(session_id: SessionId, team_id: str, actor: Actor):
        chat.change(actor, team_id, session_id)
        return Response(status_code=204)

    return router
