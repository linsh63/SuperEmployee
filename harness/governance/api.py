"""Authenticated K3 REST surface, reusing the existing Space route prefix."""
from typing import Annotated, Literal
from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, ConfigDict, Field, StrictInt


class Payload(BaseModel):
    model_config=ConfigDict(extra='forbid')


class Apply(Payload):
    expected_base_version: StrictInt = Field(ge=1)


class Rollback(Payload):
    target_version: StrictInt = Field(ge=1)
    expected_revision: StrictInt = Field(ge=1)


class GapState(Payload):
    team_id: str
    project_id: str
    status: Literal['dismissed','resolved','open']


def governance_routes(service,current_user):
    router=APIRouter(prefix='/space')
    Actor=Annotated[dict,Depends(current_user)]

    def request_id(request):
        value=request.headers.get('Idempotency-Key',request.state.request_id)
        if not value or len(value)>200:
            from harness.backend.store import StoreError
            raise StoreError(422,'invalid_request_id')
        return value

    @router.get('/governance/queue')
    def queue(actor:Actor,team_id:str,project_id:str|None=None,kind:Literal['all','docs','gaps']='all'):
        return service.queue(actor,team_id,project_id=project_id,kind=kind)

    @router.get('/items/{key}/governance')
    def detail(key:str,actor:Actor):return service.detail(actor,key)

    @router.post('/items/{key}/revision-drafts',status_code=201)
    def compile_draft(key:str,actor:Actor):return service.compile_revision_draft(actor,key)

    @router.post('/revision-drafts/{draft_id}/apply')
    def apply(draft_id:str,body:Apply,request:Request,actor:Actor):
        return service.apply_draft(actor,draft_id,expected_base_version=body.expected_base_version,request_id=request_id(request))

    @router.get('/revision-drafts/{draft_id}')
    def view_draft(draft_id:str,actor:Actor):return service.get_draft(actor,draft_id)

    @router.post('/revision-drafts/{draft_id}/dismiss')
    def dismiss(draft_id:str,actor:Actor):return service.dismiss_draft(actor,draft_id)

    @router.post('/items/{key}/rollback')
    def rollback(key:str,body:Rollback,request:Request,actor:Actor):
        return service.rollback_item(actor,key,target_version=body.target_version,expected_revision=body.expected_revision,request_id=request_id(request))

    @router.post('/governance/gaps/{gap_key}/state')
    def gap(gap_key:str,body:GapState,actor:Actor):
        return service.set_gap_state(actor,gap_key,body.team_id,body.project_id,body.status)

    return router
