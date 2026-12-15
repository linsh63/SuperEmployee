"""Backend-only project-memory trials, authenticated through the normal login session."""

from typing import Annotated, Literal
from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field


class RecallInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    query: str = Field(min_length=1, max_length=4000)
    channel: Literal['knowledge','all','decisions','pending_changes','discussion'] = 'knowledge'


def memory_routes(service, current_user):
    router = APIRouter()
    Actor = Annotated[dict, Depends(current_user)]

    @router.post('/sources/{source_id}/memory', status_code=202)
    def enqueue(source_id: str, actor: Actor):
        return service.enqueue(actor, source_id)

    @router.get('/sources/{source_id}/memory')
    def status(source_id: str, actor: Actor):
        return service.status(actor, source_id)

    @router.delete('/sources/{source_id}/memory')
    def withdraw(source_id: str, actor: Actor):
        return service.withdraw(actor, source_id)

    @router.post('/sources/{source_id}/memory/retry', status_code=202)
    def retry(source_id: str, actor: Actor):
        return service.retry(actor, source_id)

    @router.post('/projects/{project_id}/memory/recall')
    def recall(project_id: str, body: RecallInput, actor: Actor):
        return service.recall(actor, project_id, body.query, channel=body.channel)

    return router
