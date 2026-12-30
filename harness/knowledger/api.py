"""FastAPI REST endpoints for Knowledger auth (device split-flow + scoped PAT), 4 core tools, and audit logs."""

from typing import Annotated, Any, Literal, Optional

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field

from harness.backend.store import StoreError
from .auth import AuthContext, KnowledgerAuthError, KnowledgerAuthService
from .service import KnowledgerService
from .verify_page import render_verify_page


_bearer = HTTPBearer(auto_error=False)


def _ok(data: Any, *, status_code: int = 200) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"ok": True, "data": data})


def _err(error: StoreError | KnowledgerAuthError) -> JSONResponse:
    headers = {"WWW-Authenticate": "Bearer"} if error.status == 401 else None
    if isinstance(error, KnowledgerAuthError):
        body = {"ok": False, "error": error.to_error_dict()}
    else:
        body = {"ok": False, "error": {"code": error.code, "message": error.code}}
    return JSONResponse(status_code=error.status, headers=headers, content=body)


class DeviceStartInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scopes: list[str] | None = None
    domain: str | None = None
    domains: list[str] | None = None
    label: str = Field(default="knowledger-cli", max_length=120)


class DeviceApproveInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user_code: str = Field(min_length=1, max_length=32)
    team_id: str | None = None
    project_ids: list[str] | None = None
    approve: bool = True


class DeviceTokenInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    device_code: str = Field(min_length=1, max_length=128)


class IssueTokenInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scopes: list[str] | None = None
    domain: str | None = None
    domains: list[str] | None = None
    label: str = Field(default="", max_length=120)
    team_id: str | None = None
    project_ids: list[str] | None = None
    ttl_seconds: int = Field(default=30 * 86400, ge=300, le=180 * 86400)


class KnowledgerAskInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=4000)
    project_ids: list[str] | None = None
    team_id: str | None = None
    as_of: str | None = None
    evidence_mode: Literal["governed", "records"] = "governed"


class KnowledgerBriefInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    topic: str = Field(min_length=1, max_length=1000)
    project_ids: list[str] | None = None
    team_id: str | None = None
    as_of: str | None = None
    limit: int = Field(default=8, ge=1, le=16)


class KnowledgerProposeInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    item_id: str = Field(min_length=1, max_length=128)
    reason: str = Field(default="", max_length=500)


def knowledger_routes(
    auth: KnowledgerAuthService,
    service: KnowledgerService,
    current_session_user,
) -> APIRouter:
    router = APIRouter(prefix="/knowledger")
    SessionActor = Annotated[dict, Depends(current_session_user)]

    def current_auth(credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer)) -> AuthContext:
        if credentials is None:
            raise KnowledgerAuthError(
                401,
                "authentication_required",
                message="Bearer token required.",
                hint="knowledger auth login --domain all --no-wait --json",
            )
        return auth.authenticate_bearer(credentials.credentials)

    def _call(fn):
        try:
            return fn()
        except (KnowledgerAuthError, StoreError) as exc:
            return _err(exc)

    # --- Auth: Split-Flow Device Login, Browser Verify UI & Scoped PAT ---

    @router.get("/auth/verify", response_class=HTMLResponse)
    def device_verify_page():
        return HTMLResponse(content=render_verify_page(), headers={"Cache-Control": "no-store"})

    @router.get("/auth/device/info")
    def device_info(user_code: str = Query(min_length=1, max_length=32)):
        return _call(lambda: _ok(auth.get_device_info(user_code)))

    @router.post("/auth/device/start")
    def device_start(body: DeviceStartInput, request: Request):
        def _run():
            doms = list(body.domains or [])
            if body.domain:
                doms.append(body.domain)
            base_url = str(request.base_url).rstrip("/")
            data = auth.start_device_flow(
                scopes=body.scopes, domains=doms, label=body.label, base_url=base_url,
            )
            return _ok(data)
        return _call(_run)

    @router.post("/auth/device/approve")
    def device_approve(body: DeviceApproveInput, actor: dict = Depends(current_session_user)):
        return _call(lambda: _ok(auth.approve_device_flow(
            actor, body.user_code, team_id=body.team_id, project_ids=body.project_ids, approve=body.approve,
        )))

    @router.post("/auth/device/token")
    def device_token(body: DeviceTokenInput):
        def _run():
            status_code, data = auth.exchange_device_code(body.device_code)
            return _ok(data, status_code=status_code)
        return _call(_run)

    @router.post("/auth/tokens", status_code=201)
    def issue_token(body: IssueTokenInput, actor: dict = Depends(current_session_user)):
        def _run():
            doms = list(body.domains or [])
            if body.domain:
                doms.append(body.domain)
            data = auth.issue_token(
                actor,
                scopes=body.scopes,
                domains=doms,
                label=body.label,
                team_id=body.team_id,
                project_ids=body.project_ids,
                ttl_seconds=body.ttl_seconds,
            )
            return _ok(data, status_code=201)
        return _call(_run)

    @router.get("/auth/tokens")
    def list_tokens(actor: dict = Depends(current_session_user)):
        return _call(lambda: _ok({"tokens": auth.list_tokens(actor)}))

    @router.delete("/auth/tokens/{token_id}")
    def revoke_token(token_id: str, actor: dict = Depends(current_session_user)):
        return _call(lambda: _ok({"revoked": auth.revoke_token(actor, token_id=token_id), "token_id": token_id}))

    @router.get("/auth/whoami")
    def whoami(credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer)):
        def _run():
            ctx = current_auth(credentials)
            return _ok(auth.status(ctx))
        return _call(_run)

    @router.get("/auth/status")
    def auth_status(credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer)):
        def _run():
            ctx = current_auth(credentials)
            return _ok(auth.status(ctx))
        return _call(_run)

    @router.post("/auth/logout")
    def auth_logout(credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer)):
        def _run():
            ctx = current_auth(credentials)
            raw = credentials.credentials if credentials else ""
            revoked = auth.revoke_token(ctx.actor, token_id=ctx.token_id, raw_token=raw)
            return _ok({"loggedOut": bool(revoked)})
        return _call(_run)

    # --- Core 4 Knowledger Capabilities + Stale Docs + Audit ---

    @router.post("/ask")
    def ask(body: KnowledgerAskInput, credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer)):
        def _run():
            ctx = current_auth(credentials)
            return _ok(service.ask_verified_knowledge(
                ctx,
                body.question,
                project_ids=body.project_ids,
                team_id=body.team_id,
                as_of=body.as_of,
                evidence_mode=body.evidence_mode,
                channel="cli",
            ))
        return _call(_run)

    @router.post("/brief")
    def brief(body: KnowledgerBriefInput, credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer)):
        def _run():
            ctx = current_auth(credentials)
            return _ok(service.get_verified_brief(
                ctx,
                body.topic,
                project_ids=body.project_ids,
                team_id=body.team_id,
                as_of=body.as_of,
                limit=body.limit,
                channel="cli",
            ))
        return _call(_run)

    @router.get("/space/files")
    def list_space_files(
        team_id: str | None = Query(default=None),
        project_id: list[str] | None = Query(default=None),
        query: str | None = Query(default=None),
        kind: str | None = Query(default=None),
        limit: int = Query(default=30, ge=1, le=100),
        credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
    ):
        def _run():
            ctx = current_auth(credentials)
            return _ok(service.list_space_files(
                ctx,
                team_id=team_id,
                project_ids=project_id,
                query=query,
                kind=kind,
                limit=limit,
                channel="cli",
            ))
        return _call(_run)

    @router.get("/space/files/{item_id}")
    def read_space_file(
        item_id: str,
        offset: int = Query(default=0, ge=0),
        max_chars: int = Query(default=12000, ge=200, le=40000),
        credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
    ):
        def _run():
            ctx = current_auth(credentials)
            return _ok(service.read_space_file(
                ctx,
                item_id,
                offset=offset,
                max_chars=max_chars,
                channel="cli",
            ))
        return _call(_run)

    @router.get("/governance/stale")
    def list_stale(
        team_id: str | None = Query(default=None),
        project_id: list[str] | None = Query(default=None),
        credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
    ):
        def _run():
            ctx = current_auth(credentials)
            return _ok(service.list_stale_docs(
                ctx,
                team_id=team_id,
                project_ids=project_id,
                channel="cli",
            ))
        return _call(_run)

    @router.post("/governance/propose")
    def propose_revision(
        body: KnowledgerProposeInput,
        credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
    ):
        def _run():
            ctx = current_auth(credentials)
            return _ok(service.propose_doc_revision(
                ctx,
                body.item_id,
                reason=body.reason,
                channel="cli",
            ))
        return _call(_run)

    @router.get("/audit")
    def audit_logs(
        limit: int = Query(default=50, ge=1, le=200),
        credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
    ):
        def _run():
            ctx = current_auth(credentials)
            return _ok({"logs": auth.list_audit_logs(ctx.actor, limit=limit)})
        return _call(_run)

    return router
