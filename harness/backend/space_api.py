"""HTTP adapter for the existing Space frontend."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, ConfigDict, Field


Text = Annotated[str, Field(max_length=500_000)]
Label = Annotated[str, Field(min_length=1, max_length=120)]
Labels = Annotated[list[Label], Field(max_length=100)]
Scope = Literal["personal", "team"]


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Rename(Payload):
    title: Label
    expected_revision: int | None = Field(default=None,ge=1)


class DocumentUpdate(Rename):
    content: Text


class Tags(Payload):
    tags: Labels | None = None
    personal_tags: Labels | None = None
    expected_revision: int | None = Field(default=None,ge=1)


class NewItem(Payload):
    team_id: str
    content: Text
    tags: Labels = Field(default_factory=list)
    personal_tags: Labels = Field(default_factory=list)


class NewDocument(NewItem):
    title: Label


class Upload(NewItem):
    file_name: Label
    size_bytes: int = Field(ge=0, le=2_000_000)


class LabelChange(Payload):
    tag: Label
    scope: Scope


def space_routes(space, current_user):
    router = APIRouter(prefix="/space")
    Actor = Annotated[dict, Depends(current_user)]

    @router.get("/items")
    def list_items(team_id: str, actor: Actor):
        return space.list(actor, team_id)

    @router.get("/revision")
    def revision(team_id: str, actor: Actor):
        return {"revision": space.revision(actor, team_id)}

    @router.get("/items/{key}/team")
    def find_item(key: str, actor: Actor):
        return {"team_id": space.find_team(actor, key)}

    @router.get("/items/{key}")
    def view_item(key: str, actor: Actor, group_view: bool = False):
        return space.detail(actor, key, group_view=group_view)

    @router.get("/tags")
    def list_tags(team_id: str, actor: Actor):
        return space.tag_groups(actor, team_id)

    @router.post("/tags", status_code=201)
    def create_tag(team_id: str, actor: Actor, body: LabelChange):
        return {"tag": space.change_tag(actor, team_id, body.scope, "create", name=body.tag)}

    @router.patch("/tags/{old}", status_code=204)
    def rename_tag(old: str, team_id: str, actor: Actor, body: LabelChange):
        space.change_tag(actor, team_id, body.scope, "rename", old, body.tag)
        return Response(status_code=204)

    @router.delete("/tags/{old}", status_code=204)
    def delete_tag(old: str, team_id: str, scope: Scope, actor: Actor):
        space.change_tag(actor, team_id, scope, "delete", old)
        return Response(status_code=204)

    @router.post("/documents", status_code=201)
    def create_document(body: NewDocument, request: Request, actor: Actor):
        item, _ = space.create(actor, body, request.state.request_id)
        return item

    @router.post("/upload", status_code=202)
    def upload_file(body: Upload, request: Request, actor: Actor):
        item, task = space.create(actor, body, request.state.request_id, upload=True)
        return {"item": item, "task_id": task}

    @router.get("/tasks/{task_id}")
    def get_task(task_id: str, response: Response, actor: Actor):
        item, ready = space.task(actor, task_id)
        if not ready:
            response.status_code = 202
            response.headers["Retry-After"] = "1"
        return item

    @router.put("/items/{key}")
    def update_document(key: str, body: DocumentUpdate, request: Request, actor: Actor):
        return space.change(actor, key, "content", body, request.state.request_id)

    @router.patch("/items/{key}/rename", status_code=204)
    def rename_item(key: str, body: Rename, request: Request, actor: Actor):
        space.change(actor, key, "rename", body, request.state.request_id)
        return Response(status_code=204)

    @router.patch("/items/{key}/tags", status_code=204)
    def update_item_tags(key: str, body: Tags, request: Request, actor: Actor):
        space.change(actor, key, "tags", body, request.state.request_id)
        return Response(status_code=204)

    @router.delete("/items/{key}", status_code=204)
    def delete_item(key: str, request: Request, actor: Actor):
        space.change(actor, key, "delete", None, request.state.request_id)
        return Response(status_code=204)

    return router
