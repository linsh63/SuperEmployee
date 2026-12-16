"""Personal schedule lifecycle API, scoped to the authenticated creator."""

from typing import Annotated,Literal

from fastapi import APIRouter,Depends
from pydantic import AwareDatetime,BaseModel,ConfigDict,Field


class ScheduleInput(BaseModel):
    model_config=ConfigDict(extra='forbid')
    title: str=Field(min_length=1,max_length=120)
    kind: Literal['reminder','report']
    instruction: str=Field(min_length=1,max_length=4000)
    project_ids: list[str]=Field(default_factory=list,max_length=20)
    recurrence: Literal['once','weekly']='once'
    timezone: str=Field(default='Asia/Shanghai',min_length=1,max_length=100)
    run_at: AwareDatetime | None=None
    local_time: str=Field(default='09:00',pattern=r'^\d{2}:\d{2}$')
    weekday: int | None=Field(default=None,ge=0,le=6)


class UpdateInput(ScheduleInput):
    revision: int=Field(ge=1)


class CreateInput(ScheduleInput):
    request_id: str=Field(min_length=1,max_length=160)


class ActionInput(BaseModel):
    model_config=ConfigDict(extra='forbid')
    action: Literal['pause','resume','cancel']
    revision: int=Field(ge=1)


def personal_routes(service,current_user):
    router=APIRouter()
    Actor=Annotated[dict,Depends(current_user)]

    @router.get('/teams/{team_id}/schedule/tasks')
    def tasks(team_id: str,actor: Actor):
        return service.list(actor,team_id)

    @router.post('/teams/{team_id}/schedule/tasks',status_code=201)
    def create(team_id: str,body: CreateInput,actor: Actor):
        return service.create(actor,team_id,body.model_dump())

    @router.put('/schedule/tasks/{task_id}')
    def update(task_id: str,body: UpdateInput,actor: Actor):
        return service.update(actor,task_id,body.model_dump(exclude={'revision'}),body.revision)

    @router.post('/schedule/tasks/{task_id}/actions')
    def action(task_id: str,body: ActionInput,actor: Actor):
        return service.action(actor,task_id,body.action,body.revision)

    @router.get('/schedule/tasks/{task_id}/runs')
    def runs(task_id: str,actor: Actor):
        return service.runs(actor,task_id)

    return router
