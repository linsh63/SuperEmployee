"""FastAPI routes for accounts, project membership and manual ingestion."""

from contextlib import asynccontextmanager
import asyncio
import logging
from pathlib import Path, PurePosixPath
import os
import sqlite3
from time import perf_counter
from typing import Annotated, Literal, Optional
from uuid import uuid4

from fastapi import APIRouter, Depends, FastAPI, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import AwareDatetime, BaseModel, ConfigDict, EmailStr, Field, SecretStr, StrictBool

from .chat import Chat
from .chat_api import chat_routes
from .feishu_setup import configured_feishu_setup
from .group_answers import GroupAnswers
from .inbox import InboxService
from .knowledge import ChangeService
from .matters import MatterService
from .regression import RegressionService
from .runtime import measure, request_started_at, timings
from .space import Space
from .space_api import space_routes
from .store import BackendStore, StoreError
from .tasks import TaskService
from .team_api import team_routes
from .teams import TeamService, directory_profile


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


class RecordProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    author_id: ContainerId
    occurred_at: AwareDatetime


class ContainerInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: Annotated[str, Field(min_length=1, max_length=255)]
    kind: Literal["document", "meeting", "chat"]
    content: Annotated[str, Field(min_length=1, max_length=500_000)]
    project_ids: list[ContainerId] = Field(default_factory=list, max_length=100)
    reader_ids: list[ContainerId] = Field(default_factory=list, max_length=100)
    aliases: dict[ContainerId, ProjectAliases] = Field(default_factory=dict, max_length=100)
    record_provenance: dict[Annotated[str, Field(min_length=1, max_length=256)], RecordProvenance] = Field(
        default_factory=dict, max_length=1200,
    )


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


class AskInput(QuestionInput):
    model_config = ConfigDict(extra="forbid")

    scope_project_ids: Annotated[list[ContainerId], Field(min_length=1, max_length=100)] | None = None
    container_id: ContainerId | None = None
    evidence_mode: Literal["governed", "records"] = "governed"
    include_steps: StrictBool = False
    include_timeline: StrictBool = False


class AudienceInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    member_ids: list[ContainerId] = Field(max_length=1000)
    complete: StrictBool = False


class GroupMessageInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(min_length=1, max_length=120, pattern=r"^[a-zA-Z0-9._:-]+$")
    text: str = Field(min_length=1, max_length=4000)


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


class TaskGroupInput(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    assignee_ids: list[str] = Field(min_length=1, max_length=100)


class PublishFollowupInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    matter_id: ContainerId
    regression_question: str = Field(min_length=1, max_length=4000)
    groups: list[TaskGroupInput] = Field(min_length=1, max_length=20)


class PublishInput(BaseModel):
    confirmed: StrictBool
    effective_at: AwareDatetime | None = None
    followup: PublishFollowupInput | None = None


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


def create_app(data_dir: Path, *, rate_limit=60, qa_model=None, embedder=None, knowledge_clock=None, feishu_setup=None,
               project_memory=None, feishu_oauth=None):
    from harness.ingestion.service import MixedIngestion
    from harness.qa.providers import AnswerOutputError, ChatModel, RunFailure, configured_model, configured_embedder
    from harness.qa.service import AnswerService
    from .feishu_minutes import FeishuMeetingImport

    store = BackendStore(Path(data_dir))
    from harness.memory.config import configured_memory
    memory = project_memory if project_memory is not None else configured_memory(store)
    memory_reads=os.environ.get('HARNESS_PROJECT_MEMORY_READ_ENABLED','0')=='1'
    if memory_reads and memory is None:
        raise ValueError('Project-memory reads require an enabled project-memory service')
    qa = AnswerService(store, qa_model if qa_model is not None else configured_model(),
                       embedder if embedder is not None else configured_embedder(Path(data_dir) / "models"),
                       knowledge_clock=knowledge_clock)
    if memory_reads:
        qa.project_memory = memory
    changes = ChangeService(store, qa, knowledge_clock=knowledge_clock)
    regressions = RegressionService(changes)
    tasks = TaskService(changes)
    inbox = InboxService(changes)
    mixed = MixedIngestion(store, qa.model, knowledge_clock=knowledge_clock)
    group_answers = GroupAnswers(mixed, qa, inbox)
    matters = MatterService(store, qa.model, inbox=inbox)
    from harness.schedule.reviews import ReviewService
    from harness.schedule.writing import WritingService
    from harness.operating_memory.extractor import OperatingMemoryExtractor
    from harness.operating_memory.provider import OperatingMemoryProvider
    from harness.operating_memory.service import OperatingMemoryService
    reviews = ReviewService(store)
    from harness.autonomy.settings import BotSettingsService
    bot_settings = BotSettingsService(store)
    from harness.autonomy.replay import PolicyService
    autonomy_policies = PolicyService(store, reviews)
    writing = WritingService(store,qa.model)
    operating_memory = OperatingMemoryService(store)
    from harness.autonomy.gate import AutonomyGateService
    autonomy_gate = AutonomyGateService(store, reviews, operating_memory, autonomy_policies)
    autonomy_gate.attach()
    operating_memory_extractor = OperatingMemoryExtractor(
        store, qa.model, operating_memory, embedder=qa.retriever.embedder
    )
    qa.memory_provider = OperatingMemoryProvider(store, operating_memory)
    from harness.schedule.personal import PersonalSchedules
    personal_schedules = PersonalSchedules(store,qa)
    setup = feishu_setup or configured_feishu_setup()
    meetings = FeishuMeetingImport(store, mixed, setup)
    teams = TeamService(store, setup, meetings)

    async def run_feishu_task(task, interval):
        while True:
            try:
                work = await asyncio.to_thread(task)
            except StoreError as error:
                logger.warning("feishu_setup_task_failed code=%s", error.code)
            except Exception:
                logger.exception("feishu_setup_task_failed")
            else:
                if work:
                    continue
            await asyncio.sleep(interval)

    async def run_retriever_warmup():
        try:
            await asyncio.to_thread(qa.retriever.warmup)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("retriever_warmup_failed")

    @asynccontextmanager
    async def lifespan(app):
        feishu_tasks = [
            asyncio.create_task(run_feishu_task(setup.refresh_groups, 15)),
            asyncio.create_task(run_feishu_task(teams.reconcile_feishu_memberships, 30)),
            asyncio.create_task(run_feishu_task(teams.process_project_request, 0.5)),
            asyncio.create_task(run_feishu_task(meetings.process_next, 1)),
            asyncio.create_task(run_feishu_task(meetings.reconcile_next, 1)),
            asyncio.create_task(run_feishu_task(teams.meeting_calendar.reconcile, 5)),
            asyncio.create_task(run_feishu_task(teams.meeting_artifacts.reconcile, 5)),
        ] if setup else []
        warmup_enabled = os.environ.get("HARNESS_RETRIEVER_WARMUP", "1").strip().lower() not in {"0", "false", "no", "off"}
        has_warmup_models = callable(getattr(qa.retriever.embedder, "warmup", None)) or callable(
            getattr(qa.retriever.reranker, "warmup", None)
        )
        warmup_task = (
            asyncio.create_task(run_retriever_warmup())
            if warmup_enabled and has_warmup_models
            else None
        )
        try:
            yield
        finally:
            if warmup_task is not None and not warmup_task.done():
                warmup_task.cancel()
                await asyncio.gather(warmup_task, return_exceptions=True)
            for task in feishu_tasks:
                task.cancel()
            if feishu_tasks:
                await asyncio.gather(*feishu_tasks, return_exceptions=True)
            if memory is not None and project_memory is None:
                memory.close()
            if qa_model is None and isinstance(qa.model, ChatModel):
                qa.model.close()
            for component in (qa.retriever.reranker, qa.retriever.embedder if embedder is None else None):
                close = getattr(component, "close", None)
                if callable(close):
                    close()

    app = FastAPI(title="Team Knowledge Harness", lifespan=lifespan)
    app.state.store = store
    app.state.qa = qa
    app.state.project_memory = memory
    app.state.inbox = inbox
    app.state.mixed = mixed
    app.state.matters = matters
    app.state.reviews = reviews
    app.state.writing = writing
    app.state.operating_memory = operating_memory
    app.state.bot_settings = bot_settings
    app.state.autonomy_policies = autonomy_policies
    app.state.autonomy_gate = autonomy_gate
    app.state.operating_memory_extractor = operating_memory_extractor
    app.state.personal_schedules = personal_schedules
    app.state.group_answers = group_answers
    app.state.feishu_minutes = meetings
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
        if isinstance(error, RunFailure) and error.run_id:
            content.update(run_id=error.run_id, evidence=error.evidence)
            if isinstance(error, AnswerOutputError):
                content["message"] = (
                    "已找到相关资料，但暂时无法可靠整理成答案。可从附带的出处核对。"
                    if error.evidence else "暂时无法可靠整理答案，请重试。"
                )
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

    from harness.knowledger.feishu_oauth import configured_feishu_oauth
    resolved_feishu_oauth = feishu_oauth if feishu_oauth is not None else configured_feishu_oauth()
    auth_mode_env = os.environ.get("HARNESS_AUTH_MODE", "").strip().lower()
    feishu_auth_enabled = resolved_feishu_oauth is not None
    if feishu_auth_enabled or auth_mode_env == "feishu":
        auth_mode = "feishu"
        password_login_enabled = os.environ.get("HARNESS_ALLOW_PASSWORD_LOGIN", "0").strip().lower() in {"1", "true", "yes"}
    else:
        auth_mode = "password"
        password_login_enabled = True

    @api.get("/auth/config")
    def auth_config():
        return {
            "auth_mode": auth_mode,
            "feishu_enabled": feishu_auth_enabled,
            "password_login_enabled": password_login_enabled,
            "feishu_app_id": resolved_feishu_oauth.app_id if resolved_feishu_oauth else None,
        }

    @api.post("/auth/register", status_code=201)
    def register(body: Credentials, request: Request):
        if not password_login_enabled:
            raise StoreError(403, "password_auth_disabled")
        login_limit(request)
        with measure("auth"):
            return store.create_user(body.email, body.password.get_secret_value())

    @api.post("/auth/login")
    def login(body: Credentials, request: Request):
        if not password_login_enabled:
            raise StoreError(403, "password_auth_disabled")
        login_limit(request)
        with measure("auth"):
            token = store.login(body.email, body.password.get_secret_value())
        return {"access_token": token, "token_type": "bearer"}

    @api.get("/auth/me")
    def me(actor: Actor):
        with store.database.connect() as conn:
            profile = directory_profile(conn, actor["id"])
        return {**actor, "displayName": profile["display_name"]} if profile else actor

    @api.get("/auth/access-revision")
    def access_revision(actor: Actor):
        with store.database.connect() as conn:
            row=conn.execute("SELECT access_revision,team_revision,content_revision,revision FROM runtime WHERE singleton=1").fetchone()
            return {"revision":row[0],"team_revision":row[1],"content_revision":row[2],"schedule_revision":row[3]}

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

    @api.get("/projects/{project_id}/members")
    def project_members(project_id: str, actor: Actor):
        return store.project_members(actor, project_id)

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
                            request_id=request.state.request_id,
                            record_provenance={key: entry.model_dump() for key, entry in body.record_provenance.items()})

    @api.get("/containers/{container_id}")
    def container_status(container_id: str, actor: Actor):
        return mixed.status(actor, container_id)

    @api.get("/containers/{container_id}/raw")
    def container_raw(container_id: str, actor: Actor):
        return FileResponse(mixed.raw(actor, container_id), media_type="text/plain",
                            headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private, no-store"})

    @api.get("/rooms")
    def rooms(actor: Actor):
        return group_answers.rooms(actor)

    @api.get("/containers/{container_id}/messages")
    def group_messages(container_id: str, actor: Actor,
                       limit: Annotated[int, Query(ge=1, le=100)] = 30,
                       before: Annotated[int | None, Query(ge=1, le=9223372036854775807)] = None):
        return group_answers.messages(actor, container_id, before=before, limit=limit)

    @api.put("/containers/{container_id}/audience")
    def set_group_audience(container_id: str, body: AudienceInput, actor: Actor):
        return group_answers.set_audience(actor, container_id, body.member_ids, body.complete)

    @api.post("/containers/{container_id}/messages", status_code=202)
    def post_group_message(container_id: str, body: GroupMessageInput, request: Request, actor: Actor):
        return group_answers.post_message(actor, container_id, body.event_id, body.text, request.state.request_id)

    @api.get("/projects/{project_id}/matters")
    def project_matters(project_id: str, actor: Actor):
        return matters.list(actor, project_id)

    @api.get("/matters/{matter_id}")
    def matter_detail(matter_id: str, actor: Actor):
        return matters.detail(actor, matter_id)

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

    @api.post("/qa/ask")
    def ask(body: AskInput, request: Request, actor: Actor):
        if body.scope is not None and body.scope_project_ids is not None:
            raise StoreError(422, "invalid_scope")
        projects = body.scope_project_ids
        if body.scope is not None:
            projects = ["shared"] if isinstance(body.scope, SharedScope) else body.scope.project_ids
        if body.container_id:
            scope = group_answers.scope(actor, body.container_id, projects)
        else:
            scope = {"kind": "projects", "project_ids": projects} if projects is not None else None
        try:
            result = qa.answer(actor, body.question, scope, conversation_id=body.conversation_id,
                               request_id=request.state.request_id, knowledge_at=body.knowledge_at, search_first=True,
                               evidence_mode=body.evidence_mode, include_steps=body.include_steps,
                               include_timeline=body.include_timeline)
        except RunFailure as error:
            if body.container_id:
                raise StoreError(error.status, error.code) from None
            raise
        return group_answers.reply(actor, body.container_id, result) if body.container_id else result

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
        request_id = request.state.request_id

        def on_publish(connection, change, *, new):
            matters.on_publish(connection, actor, change, body.followup.model_dump(), request_id, new=new,
                               regressions=regressions, tasks=tasks)

        return changes.publish(actor, change_id, confirmed=body.confirmed, request_id=request_id,
                               effective_at=body.effective_at.timestamp() if body.effective_at else None,
                               on_publish=on_publish if body.followup is not None else None)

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

    api.include_router(team_routes(teams, current_user))
    from harness.governance.live_docs import SpaceLiveDocService
    from harness.governance.api import governance_routes
    live_docs = SpaceLiveDocService(store,qa)
    app.state.live_docs = live_docs
    api.include_router(governance_routes(live_docs,current_user))
    api.include_router(space_routes(Space(store), current_user))
    api.include_router(chat_routes(Chat(store, qa), current_user))
    from harness.schedule.api import schedule_routes
    api.include_router(schedule_routes(reviews,writing,current_user,personal_schedules))
    from harness.autonomy.api import bot_settings_routes, policy_routes, dispute_routes
    api.include_router(bot_settings_routes(bot_settings,current_user))
    api.include_router(policy_routes(autonomy_policies,current_user))
    api.include_router(dispute_routes(autonomy_gate,current_user))
    from harness.operating_memory.api import operating_memory_routes
    api.include_router(operating_memory_routes(operating_memory, operating_memory_extractor, current_user))
    from harness.knowledger.auth import KnowledgerAuthError, KnowledgerAuthService
    from harness.knowledger.service import KnowledgerService
    from harness.knowledger.api import DeviceTokenInput, knowledger_routes
    knowledger_auth = KnowledgerAuthService(store, feishu_oauth=resolved_feishu_oauth)
    knowledger_service = KnowledgerService(store, qa.retriever, qa, knowledger_auth)
    app.state.knowledger_auth = knowledger_auth
    app.state.knowledger = knowledger_service
    app.state.feishu_oauth = resolved_feishu_oauth

    @api.post("/auth/feishu/device/start")
    def web_feishu_device_start(request: Request, body: dict | None = None):
        label = str((body or {}).get("label") or "web-workbench")[:120]
        try:
            data = knowledger_auth.start_device_flow(
                label=label, base_url=str(request.base_url).rstrip("/"), purpose="web_session",
            )
            return JSONResponse(status_code=200, content={"ok": True, "data": data})
        except KnowledgerAuthError as exc:
            return JSONResponse(status_code=exc.status, content={"ok": False, "error": exc.to_error_dict()})

    @api.post("/auth/feishu/device/token")
    def web_feishu_device_token(body: DeviceTokenInput):
        try:
            status_code, data = knowledger_auth.exchange_device_code(body.device_code, expected_purpose="web_session")
            return JSONResponse(status_code=status_code, content={"ok": True, "data": data})
        except KnowledgerAuthError as exc:
            return JSONResponse(status_code=exc.status, content={"ok": False, "error": exc.to_error_dict()})

    api.include_router(knowledger_routes(knowledger_auth, knowledger_service, current_user))
    from harness.mcp.server import SuperEmployeeMCPServer
    from harness.mcp.api import mcp_routes
    mcp_server = SuperEmployeeMCPServer(
        store,
        qa.retriever,
        qa=qa,
        knowledger_auth=knowledger_auth,
        knowledger_service=knowledger_service,
    )
    app.state.mcp_server = mcp_server
    api.include_router(mcp_routes(mcp_server, current_user, knowledger_auth=knowledger_auth))
    from harness.a2a import KnowledgerA2AServer, a2a_card_routes, a2a_routes
    a2a_server = KnowledgerA2AServer(knowledger_auth, knowledger_service)
    app.state.a2a_server = a2a_server
    api.include_router(a2a_routes(a2a_server, knowledger_auth))
    if memory is not None:
        from harness.memory.api import memory_routes
        api.include_router(memory_routes(memory, current_user))
    app.include_router(a2a_card_routes(a2a_server))
    app.include_router(api)
    app.mount("/workbench", StaticFiles(directory=Path(__file__).resolve().parent / "workbench", html=True),
              name="workbench")
    return app
