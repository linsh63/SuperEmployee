"""Team HTTP contracts kept outside the Harness QA and ingestion routes."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Response
from pydantic import BaseModel, ConfigDict, Field


Name = Annotated[str, Field(min_length=1, max_length=120)]
Key = Annotated[str, Field(min_length=1, max_length=160, pattern=r"^[A-Za-z0-9_.:-]+$")]
Description = Annotated[str, Field(max_length=2000)]


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NameInput(Payload):
    name: Name


class ProjectMetadataInput(NameInput):
    description: Description | None = None


class TeamInput(NameInput):
    description: Description = ""


class JoinInput(Payload):
    invite_code: Annotated[str, Field(min_length=1, max_length=160)]


class TeamRoleInput(Payload):
    role: Literal["admin", "member"]


class GroupInput(Payload):
    id: Key
    platform: Literal["feishu", "wechat", "qq", "internal"]
    platformLabel: Name
    groupName: Name
    isMultiProject: bool


class SourceInput(Payload):
    id: Key
    kind: Literal["group_chat", "document", "meeting"]
    provider: Key
    providerLabel: Name
    name: Name
    externalRefId: Annotated[str, Field(min_length=1, max_length=500)] | None = None


class NewGroups(Payload):
    new_external_groups: list[GroupInput] = Field(default_factory=list, max_length=100)


class BindingInput(NewGroups):
    bound_group_ids: list[Key] = Field(min_length=1, max_length=1)


class BindingUpdate(BindingInput):
    expected_bound_group_id: Key | None = None


class ProjectInput(BindingInput, ProjectMetadataInput):
    data_sources: list[SourceInput] = Field(default_factory=list, max_length=100)


class SourcesInput(NewGroups):
    data_sources: list[SourceInput] = Field(max_length=100)
    expected_data_sources: list[SourceInput] | None = Field(default=None,max_length=100)


def team_routes(teams, current_user):
    router = APIRouter(prefix="/teams")
    Actor = Annotated[dict, Depends(current_user)]

    @router.get("")
    def list_teams(actor: Actor):
        return teams.list(actor)

    @router.get("/{team_id}/feishu/groups")
    def feishu_groups(team_id: str, actor: Actor):
        return teams.feishu_groups(actor, team_id)

    @router.get("/{team_id}/feishu/calendar-meetings")
    def feishu_calendar_meetings(team_id: str, actor: Actor):
        return teams.feishu_calendar_meetings(actor, team_id)

    @router.get("/{team_id}/feishu/meetings")
    def feishu_meetings(team_id: str, actor: Actor):
        return teams.live_meetings(actor, team_id)

    @router.post("", status_code=201)
    def create_team(body: TeamInput, actor: Actor):
        return teams.create(actor, body.name, body.description)

    @router.post("/join")
    def join_team(body: JoinInput, actor: Actor):
        return teams.join(actor, body.invite_code)

    @router.patch("/{team_id}", status_code=204)
    def rename_team(team_id: str, body: NameInput, actor: Actor):
        teams.rename(actor, team_id, body.name)
        return Response(status_code=204)

    @router.patch("/{team_id}/members/{user_id}", status_code=204)
    def update_role(team_id: str, user_id: str, body: TeamRoleInput, actor: Actor):
        teams.change_member(actor, team_id, user_id, body.role)
        return Response(status_code=204)

    @router.delete("/{team_id}/members/{user_id}", status_code=204)
    def remove_member(team_id: str, user_id: str, actor: Actor):
        teams.change_member(actor, team_id, user_id, None)
        return Response(status_code=204)

    @router.post("/{team_id}/projects", status_code=201)
    def create_project(team_id: str, body: ProjectInput, actor: Actor):
        return teams.create_project(actor, team_id, body)

    @router.post("/{team_id}/project-requests", status_code=202)
    def queue_project(team_id: str, body: ProjectInput, actor: Actor):
        return teams.queue_project(actor, team_id, body)

    @router.get("/{team_id}/project-requests/{request_id}")
    def project_request(team_id: str, request_id: Key, actor: Actor):
        return teams.project_request(actor, team_id, request_id)

    @router.post("/{team_id}/projects/{project_id}/source-requests", status_code=202)
    def queue_sources(team_id: str, project_id: str, body: SourcesInput, actor: Actor):
        return teams.queue_project(actor, team_id, body, target_project_id=project_id)

    @router.patch("/{team_id}/projects/{project_id}", status_code=204)
    def update_project(team_id: str, project_id: str, body: ProjectMetadataInput, actor: Actor):
        teams.update_project(actor, team_id, project_id, "metadata", body)
        return Response(status_code=204)

    @router.put("/{team_id}/projects/{project_id}/groups", status_code=204)
    def update_binding(team_id: str, project_id: str, body: BindingUpdate, actor: Actor):
        teams.update_project(actor, team_id, project_id, "group", body)
        return Response(status_code=204)

    @router.put("/{team_id}/projects/{project_id}/data-sources", status_code=204)
    def update_sources(team_id: str, project_id: str, body: SourcesInput, actor: Actor):
        teams.update_project(actor, team_id, project_id, "sources", body)
        return Response(status_code=204)

    @router.get("/{team_id}/projects/{project_id}/feishu-minutes/{source_id}")
    def meeting_import(team_id: str, project_id: str, source_id: Key, actor: Actor):
        return teams.meeting_import(actor, team_id, project_id, source_id)

    @router.get("/{team_id}/projects/{project_id}/meeting-sources")
    def meeting_source_states(team_id: str, project_id: str, actor: Actor):
        return teams.meeting_source_states(actor, team_id, project_id)

    @router.post("/{team_id}/projects/{project_id}/meeting-sources/{source_id}/retry")
    def retry_meeting_source(team_id: str, project_id: str, source_id: Key, actor: Actor):
        return teams.retry_meeting_source(actor, team_id, project_id, source_id)

    @router.delete("/{team_id}/projects/{project_id}", status_code=204)
    def archive_project(team_id: str, project_id: str, actor: Actor):
        teams.update_project(actor, team_id, project_id, "archive")
        return Response(status_code=204)

    return router
