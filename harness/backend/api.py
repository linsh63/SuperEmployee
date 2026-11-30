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
from pydantic import AwareDatetime, BaseModel, ConfigDict, EmailStr, Field, SecretStr, StrictBool

from .inbox import InboxService
from .knowledge import ChangeService
from .regression import RegressionService
from .runtime import measure, request_started_at, timings
from .store import BackendStore, StoreError
from .tasks import TaskService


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
    governed: bool = False


ContainerId = Annotated[str, Field(min_length=1, max_length=256)]
ProjectAliases = Annotated[list[Annotated[str, Field(min_length=1, max_length=100)]], Field(max_length=20)]


class ContainerInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: Annotated[str, Field(min_length=1, max_length=255)]
    kind: Literal["document", "meeting", "chat"]
    content: Annotated[str, Field(min_length=1, max_length=500_000)]
    project_ids: list[ContainerId] = Field(default_factory=list, max_length=100)
    reader_ids: list[ContainerId] = Field(default_factory=list, max_length=100)
    aliases: dict[ContainerId, ProjectAliases] = Field(default_factory=dict, max_length=100)


class ConfirmAssignmentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: ContainerId
    confirmed: StrictBool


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
    knowledge_at: AwareDatetime | None = None


class FeedbackInput(BaseModel):
    run_id: str
    project_id: str
    message: str = Field(min_length=1, max_length=4000)


class ChangeInput(BaseModel):
    project_id: str
    rule_key: str = Field(min_length=1, max_length=120, pattern=r"^[a-z0-9][a-z0-9._-]*$")
    source_id: str
    base_version_id: str | None = None
    feedback_id: str | None = None
    summary: str = Field(default="", max_length=4000)
    allow_project_override: StrictBool | None = None


class PublishInput(BaseModel):
    confirmed: StrictBool
    effective_at: AwareDatetime | None = None


class TaskGroupInput(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    assignee_ids: list[str] = Field(min_length=1, max_length=100)


class DispatchInput(BaseModel):
    title: str = Field(min_length=1, max_length=240)
    operation_id: str = Field(min_length=1, max_length=120)
    parent_task_id: str | None = None
    groups: list[TaskGroupInput] = Field(min_length=1, max_length=20)


class ConfirmTaskInput(BaseModel):
    confirmed: StrictBool


class DeliveryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation_id: str = Field(min_length=1, max_length=120)
    kind: Literal["answer", "change_review"]
    resource_id: str = Field(min_length=1, max_length=256)
    recipient_id: str = Field(min_length=1, max_length=256)


def create_app(data_dir: Path, *, rate_limit=60, qa_model=None, embedder=None, knowledge_clock=None):
    from harness.ingestion.service import MixedIngestion
    from harness.qa.providers import LocalBGE, ModelRequestError, configured_model
    from harness.qa.service import AnswerService

    store = BackendStore(Path(data_dir))
    qa = AnswerService(store, qa_model if qa_model is not None else configured_model(),
                       embedder if embedder is not None else LocalBGE(Path(data_dir) / "models"),
                       knowledge_clock=knowledge_clock)
    changes = ChangeService(store, qa, knowledge_clock=knowledge_clock)
    regressions = RegressionService(changes)
    tasks = TaskService(changes)
    inbox = InboxService(changes)
    mixed = MixedIngestion(store, qa.model)
    app = FastAPI(title="Team Knowledge Harness")
    app.state.store = store
    app.state.qa = qa
    app.state.inbox = inbox
    api = APIRouter(prefix="/api/v1")

    @app.middleware("http")
    async def record_request(request, call_next):
        started = perf_counter()
        request.state.request_id = uuid4().hex
        collected = {}
        started_token = request_started_at.set(started)
        token = timings.set(collected)
        try:
            response = await call_next(request)
        finally:
            timings.reset(token)
            request_started_at.reset(started_token)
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
        content = {"code": error.code, "request_id": request.state.request_id}
        if isinstance(error, ModelRequestError) and error.run_id:
            content.update(run_id=error.run_id, evidence=error.evidence)
        return JSONResponse(status_code=error.status, headers=headers, content=content)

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
                                  applies_to=body.applies_to, governed=body.governed)

    @api.get("/projects/{project_id}/sources")
    def sources(project_id: str, actor: Actor):
        return store.list_sources(actor, project_id)

    @api.post("/containers", status_code=202)
    def ingest_container(body: ContainerInput, request: Request, actor: Actor):
        return mixed.submit(actor, filename_value=body.filename, kind=body.kind, content=body.content,
                            project_ids=body.project_ids, reader_ids=body.reader_ids, aliases=body.aliases,
                            request_id=request.state.request_id)

    @api.get("/containers/{container_id}")
    def container_status(container_id: str, actor: Actor):
        return mixed.status(actor, container_id)

    @api.get("/containers/{container_id}/raw")
    def container_raw(container_id: str, actor: Actor):
        return FileResponse(mixed.raw(actor, container_id), media_type="text/plain",
                            headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private, no-store"})

    @api.post("/containers/{container_id}/segments/{segment_id}/assignment", status_code=202)
    def confirm_assignment(container_id: str, segment_id: str, body: ConfirmAssignmentInput,
                           request: Request, actor: Actor):
        if not body.confirmed:
            raise StoreError(422, "explicit_confirmation_required")
        return mixed.confirm_assignment(actor, container_id, segment_id, body.project_id, request.state.request_id)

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
                         conversation_id=body.conversation_id, request_id=request.state.request_id,
                         knowledge_at=body.knowledge_at)

    @api.get("/runs/{run_id}")
    def run(run_id: str, actor: Actor):
        return qa.run(actor, run_id)

    @api.post("/feedback", status_code=201)
    def feedback(body: FeedbackInput, actor: Actor):
        return changes.create_feedback(actor, **body.model_dump())

    @api.get("/projects/{project_id}/feedback")
    def project_feedback(project_id: str, actor: Actor):
        return changes.list_feedback(actor, project_id)

    @api.post("/changes", status_code=201)
    def propose(body: ChangeInput, actor: Actor):
        return changes.propose(actor, **body.model_dump())

    @api.get("/projects/{project_id}/changes")
    def project_changes(project_id: str, actor: Actor):
        return changes.list_changes(actor, project_id)

    @api.get("/changes/{change_id}")
    def change(change_id: str, actor: Actor):
        return changes.detail(actor, change_id)

    @api.post("/changes/{change_id}/analysis")
    def analyze_change(change_id: str, actor: Actor):
        return changes.analyze(actor, change_id)

    @api.post("/changes/{change_id}/publish")
    def publish(change_id: str, body: PublishInput, request: Request, actor: Actor):
        return changes.publish(actor, change_id, confirmed=body.confirmed, request_id=request.state.request_id,
                               effective_at=body.effective_at.timestamp() if body.effective_at else None)

    @api.post("/changes/{change_id}/regressions", status_code=202)
    def enqueue_regression(change_id: str, request: Request, actor: Actor):
        return regressions.enqueue(actor, change_id, request.state.request_id)

    @api.get("/changes/{change_id}/regressions")
    def regression(change_id: str, actor: Actor):
        return regressions.status(actor, change_id)

    @api.post("/changes/{change_id}/dispatches/preview")
    def preview_dispatch(change_id: str, body: DispatchInput, request: Request, actor: Actor):
        return tasks.submit(actor, change_id, body.model_dump(), request.state.request_id, preview=True)

    @api.post("/changes/{change_id}/dispatches", status_code=202)
    def dispatch(change_id: str, body: DispatchInput, request: Request, actor: Actor):
        return tasks.submit(actor, change_id, body.model_dump(), request.state.request_id)

    @api.get("/dispatches/{dispatch_id}")
    def dispatch_status(dispatch_id: str, actor: Actor):
        return tasks.dispatch(actor, dispatch_id)

    @api.get("/tasks")
    def assigned_tasks(actor: Actor):
        return tasks.list_tasks(actor)

    @api.post("/tasks/{task_id}/confirm")
    def confirm_task(task_id: str, body: ConfirmTaskInput, actor: Actor):
        return tasks.confirm(actor, task_id, body.confirmed)

    @api.get("/notifications")
    def notifications(actor: Actor):
        return [{"task_id": row["id"], "title": row["title"], "created_at": row["created_at"],
                 "unread": row["status"] == "pending"} for row in tasks.list_tasks(actor)]

    @api.post("/inbox/deliveries", status_code=202)
    def enqueue_delivery(body: DeliveryInput, actor: Actor):
        with store.database.connect(write=True) as connection:
            return inbox.enqueue(connection, actor, **body.model_dump())

    @api.get("/inbox/deliveries/{delivery_id}")
    def delivery_status(delivery_id: str, actor: Actor):
        return inbox.delivery(actor, delivery_id)

    @api.get("/inbox")
    def inbox_messages(actor: Actor, limit: Annotated[int, Query(ge=1, le=100)] = 20):
        return inbox.list_messages(actor, limit)

    @api.get("/inbox/{message_id}")
    def inbox_message(message_id: str, actor: Actor):
        return inbox.message(actor, message_id)

    @api.post("/inbox/{message_id}/read")
    def read_inbox_message(message_id: str, actor: Actor):
        return inbox.message(actor, message_id, mark_read=True)

    @app.get("/healthz")
    def health(response: Response):
        embedding = qa.retriever.embedder
        readiness = getattr(embedding, "is_available", None)
        embeddings_ready = readiness() if callable(readiness) else callable(getattr(embedding, "embed", None))
        result = store.health(embeddings_ready=embeddings_ready)
        if result["status"] == "unavailable":
            response.status_code = 503
        return result

    app.include_router(api)
    return app
