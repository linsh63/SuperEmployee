"""FastAPI routes for accounts, project membership and manual ingestion."""

import logging
from pathlib import Path, PurePosixPath
import sqlite3
from time import perf_counter
from typing import Annotated, Literal, Optional
from uuid import uuid4

from fastapi import APIRouter, Depends, FastAPI, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, EmailStr, Field, SecretStr

from .runtime import measure, timings
from .store import BackendStore, StoreError


logger = logging.getLogger(__name__)
bearer = HTTPBearer(auto_error=False)


class Credentials(BaseModel):
    email: EmailStr
    password: Annotated[SecretStr, Field(min_length=8, max_length=128)]


class ProjectInput(BaseModel):
    name: Annotated[str, Field(min_length=1, max_length=120)]


class MembershipInput(BaseModel):
    role: Literal["member", "owner"]


class AttachmentInput(BaseModel):
    name: Annotated[str, Field(min_length=1, max_length=255)]
    content_base64: str


class SourceInput(BaseModel):
    filename: Annotated[str, Field(min_length=1, max_length=255)]
    content: str
    visibility: Literal["project", "owners"] = "project"
    attachments: list[AttachmentInput] = Field(default_factory=list)
    applies_to: list[str] = Field(default_factory=list)


class ProjectScope(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["projects"]
    project_ids: list[str] = Field(min_length=1)


class SharedScope(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["team_shared"]


class QuestionInput(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    scope: Annotated[ProjectScope | SharedScope | None, Field(discriminator="kind")] = None
    conversation_id: str | None = None


def create_app(data_dir: Path, *, rate_limit=60, qa_model=None, embedder=None):
    from harness.qa.providers import LocalBGE, configured_model
    from harness.qa.service import AnswerService

    store = BackendStore(Path(data_dir))
    qa = AnswerService(store, qa_model if qa_model is not None else configured_model(),
                       embedder if embedder is not None else LocalBGE(Path(data_dir) / "models"))
    app = FastAPI(title="Team Knowledge Harness")
    app.state.store = store
    app.state.qa = qa
    api = APIRouter(prefix="/api/v1")

    @app.middleware("http")
    async def record_request(request, call_next):
        started = perf_counter()
        request.state.request_id = uuid4().hex
        collected = {}
        token = timings.set(collected)
        try:
            response = await call_next(request)
        finally:
            timings.reset(token)
        collected["total"] = (perf_counter() - started) * 1_000
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers["Server-Timing"] = ", ".join(f"{name};dur={value:.3f}" for name, value in collected.items())
        if request.url.path.startswith("/api/v1/"):
            response.headers.setdefault("Cache-Control", "private, no-store")
        logger.info("request_id=%s method=%s status=%d timings_ms=%s",
                    request.state.request_id, request.method, response.status_code, collected)
        return response

    @app.exception_handler(StoreError)
    async def store_error(request, error):
        headers = {"WWW-Authenticate": "Bearer"} if error.status == 401 else None
        return JSONResponse(status_code=error.status, headers=headers,
                            content={"code": error.code, "request_id": request.state.request_id})

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, error):
        fields = [{"field": item["loc"], "type": item["type"]} for item in error.errors()]
        return JSONResponse(status_code=422, content={"code": "invalid_request", "fields": fields,
                                                      "request_id": request.state.request_id})

    @app.exception_handler(sqlite3.OperationalError)
    async def storage_error(request, error):
        logger.error("request_id=%s sqlite_code=%s",
                     request.state.request_id, getattr(error, "sqlite_errorname", "unknown"))
        return JSONResponse(status_code=503, content={"code": "storage_unavailable",
                                                      "request_id": request.state.request_id})

    def login_limit(request):
        host = request.client.host if request.client else "unknown"
        if not store.cache.allow(("auth", host), rate_limit):
            raise StoreError(429, "rate_limited")

    def current_user(credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer)):
        if credentials is None:
            raise StoreError(401, "authentication_required")
        with measure("auth"):
            actor = store.authenticate(credentials.credentials)
        if not store.cache.allow(("account", actor["id"]), rate_limit * 10):
            raise StoreError(429, "rate_limited")
        return actor

    Actor = Annotated[dict, Depends(current_user)]

    @api.post("/auth/register", status_code=201)
    def register(body: Credentials, request: Request):
        login_limit(request)
        with measure("auth"):
            return store.create_user(body.email, body.password.get_secret_value())

    @api.post("/auth/login")
    def login(body: Credentials, request: Request):
        login_limit(request)
        with measure("auth"):
            token = store.login(body.email, body.password.get_secret_value())
        return {"access_token": token, "token_type": "bearer"}

    @api.get("/auth/me")
    def me(actor: Actor):
        return actor

    @api.post("/auth/logout", status_code=204, dependencies=[Depends(current_user)])
    def logout(credentials: Annotated[HTTPAuthorizationCredentials, Depends(bearer)]):
        store.logout(credentials.credentials)
        return Response(status_code=204)

    @api.get("/projects")
    def projects(actor: Actor):
        return store.list_projects(actor)

    @api.post("/projects", status_code=201)
    def create_project(body: ProjectInput, actor: Actor):
        return store.create_project(actor, body.name)

    @api.put("/projects/{project_id}/members/{user_id}")
    def grant(project_id: str, user_id: str, body: MembershipInput, actor: Actor):
        store.set_membership(actor, project_id, user_id, body.role)
        return {"user_id": user_id, "project_id": project_id, "role": body.role}

    @api.delete("/projects/{project_id}/members/{user_id}", status_code=204)
    def revoke(project_id: str, user_id: str, actor: Actor):
        store.set_membership(actor, project_id, user_id, None)
        return Response(status_code=204)

    @api.post("/projects/{project_id}/sources", status_code=202)
    def import_source(project_id: str, body: SourceInput, request: Request, actor: Actor):
        return store.queue_import(actor, project_id, body.filename, body.content,
                                  body.attachments, body.visibility, request.state.request_id,
                                  applies_to=body.applies_to)

    @api.get("/projects/{project_id}/sources")
    def sources(project_id: str, actor: Actor):
        return store.list_sources(actor, project_id)

    @api.get("/sources/{source_id}")
    def source(source_id: str, actor: Actor):
        return store.source_info(actor, source_id)

    @api.get("/sources/{source_id}/raw")
    def raw_source(source_id: str, actor: Actor):
        _, path = store.source_file(actor, source_id)
        return FileResponse(path, media_type="text/plain",
                            headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private, no-store"})

    @api.get("/sources/{source_id}/attachments/{attachment_id}")
    def attachment(source_id: str, attachment_id: str, actor: Actor):
        name, path = store.source_file(actor, source_id, attachment_id)
        return FileResponse(path, filename=PurePosixPath(name).name, media_type="application/octet-stream",
                            headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private, no-store"})

    @api.get("/projects/{project_id}/search")
    def search(project_id: str, actor: Actor, q: Annotated[str, Query(min_length=1, max_length=500)],
               limit: Annotated[int, Query(ge=1, le=100)] = 20):
        return store.search(actor, project_id, q, limit)

    @api.get("/jobs/{job_id}")
    def job(job_id: str, actor: Actor):
        return store.job_info(actor, job_id)

    @api.post("/answers")
    def answer(body: QuestionInput, request: Request, actor: Actor):
        if body.scope is None:
            raise StoreError(422, "scope_required")
        return qa.answer(actor, body.question, body.scope.model_dump(),
                         conversation_id=body.conversation_id, request_id=request.state.request_id)

    @api.get("/runs/{run_id}")
    def run(run_id: str, actor: Actor):
        return qa.run(actor, run_id)

    @app.get("/healthz")
    def health():
        return store.health()

    app.include_router(api)
    return app
