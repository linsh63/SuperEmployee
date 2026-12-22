"""FastAPI routes for inspectable, correctable, ACL-enforced M1 operating memory."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, ConfigDict, Field, StrictBool


class ResolveConflictInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["acknowledged", "resolved", "dismissed"]
    note: str = Field(default="", max_length=400)


class CorrectRoleMemoryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    facet: Literal["role", "tasks", "workflow", "knowhow"]
    domain: str = Field(min_length=1, max_length=120)
    summary: str = Field(default="", max_length=240)
    visibility: Literal["project", "owners"] = "project"
    retract: StrictBool = False


class EntityLifecycleInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    lifecycle_status: Literal['active','verified','deprecated']
    description: str | None = Field(default=None,max_length=300)


def operating_memory_routes(service, extractor, current_user):
    router = APIRouter()
    Actor = Annotated[dict, Depends(current_user)]

    @router.get("/projects/{project_id}/operating-memory/index")
    def memory_index(
        project_id: str,
        actor: Actor,
        q: str = Query(default="", max_length=400),
        include_history: bool = False,
        visibility: Literal["project", "owners"] | None = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
    ):
        return service.search_index(
            actor,
            project_id,
            query=q,
            include_history=include_history,
            visibility=visibility,
            limit=limit,
        )

    @router.get("/projects/{project_id}/operating-memory/edges/{edge_id}")
    def memory_edge_detail(project_id: str, edge_id: str, actor: Actor):
        return service.edge_detail(actor, project_id, edge_id)

    @router.delete("/projects/{project_id}/operating-memory/edges/{edge_id}")
    def retract_memory_edge(project_id: str, edge_id: str, actor: Actor):
        return service.retract_edge(actor, project_id, edge_id)

    @router.get("/projects/{project_id}/operating-memory/conflicts")
    def memory_conflicts(
        project_id: str,
        actor: Actor,
        status: Literal["open", "acknowledged", "resolved", "dismissed", "all"] = "open",
        visibility: Literal["project", "owners"] | None = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 50,
    ):
        return {"items": service.list_conflicts(actor, project_id, status=status, visibility=visibility, limit=limit)}

    @router.post("/projects/{project_id}/operating-memory/conflicts/{conflict_id}/resolve")
    def resolve_memory_conflict(
        project_id: str,
        conflict_id: str,
        body: ResolveConflictInput,
        actor: Actor,
    ):
        return service.resolve_conflict(actor, project_id, conflict_id, status=body.status, note=body.note)

    @router.get("/projects/{project_id}/operating-memory/roles")
    def memory_roles(
        project_id: str,
        actor: Actor,
        user_id: str | None = None,
        visibility: Literal["project", "owners"] | None = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 50,
    ):
        return {
            "items": service.list_roles(
                actor, project_id, user_id=user_id, visibility=visibility, limit=limit
            )
        }

    @router.put("/projects/{project_id}/operating-memory/roles/{user_id}")
    def correct_memory_role(
        project_id: str,
        user_id: str,
        body: CorrectRoleMemoryInput,
        actor: Actor,
    ):
        return service.correct_role_memory(
            actor,
            project_id,
            user_id,
            facet=body.facet,
            domain=body.domain,
            summary=body.summary,
            visibility=body.visibility,
            retract=body.retract,
        )

    @router.post("/projects/{project_id}/operating-memory/extract/{source_id}", status_code=202)
    def enqueue_memory_extract(project_id: str, source_id: str, actor: Actor):
        return extractor.enqueue_manual(actor, project_id, source_id)

    @router.patch('/projects/{project_id}/operating-memory/entities/{entity_id}/lifecycle')
    def entity_lifecycle(project_id: str,entity_id: str,body: EntityLifecycleInput,actor: Actor):
        return service.set_entity_lifecycle(actor,project_id,entity_id,
            lifecycle_status=body.lifecycle_status,description=body.description)

    return router
