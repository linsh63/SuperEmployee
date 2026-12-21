"""Authenticated Bot configuration, policy voting, and dispute routes."""

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt

from .settings import AutonomyLevel, BotCapabilities


class BotSettingsInput(BaseModel):
    model_config = ConfigDict(extra='forbid')

    autonomy_level: AutonomyLevel | None = None
    capabilities: BotCapabilities | None = None
    expected_revision: Annotated[StrictInt, Field(ge=0)] | None = None


class ManualPolicyInput(BaseModel):
    model_config = ConfigDict(extra='forbid')

    authorized_user_id: str
    visibility: Literal['project', 'owners']
    scope_kind: Literal['rule_key', 'domain']
    scope_key: str
    scope_label: str
    summary: str
    constraints: dict[str, Any] = Field(default_factory=dict)


class PolicyReplayInput(BaseModel):
    model_config = ConfigDict(extra='forbid')

    visibility: Literal['project', 'owners'] | None = None
    min_rule_approvals: Annotated[StrictInt, Field(ge=2)] = 2
    min_domain_approvals: Annotated[StrictInt, Field(ge=2)] = 3
    auto_promote_min_approvals: Annotated[StrictInt, Field(ge=2)] = 4
    include_domains: StrictBool = False


class PolicyDecisionInput(BaseModel):
    model_config = ConfigDict(extra='forbid')

    action: Literal['approve', 'reject', 'pause', 'resume', 'revoke', 'clear_cooldown']
    reason: str | None = None


class PolicyVoteInput(BaseModel):
    model_config = ConfigDict(extra='forbid')

    vote: Literal['agree', 'oppose']
    request_id: str = Field(min_length=1, max_length=160)


class ReviewDisputeInput(BaseModel):
    model_config = ConfigDict(extra='forbid')

    reason: str = Field(min_length=1, max_length=1200)


def bot_settings_routes(service, current_user):
    router = APIRouter()
    Actor = Annotated[dict, Depends(current_user)]

    @router.get('/teams/{team_id}/bot-settings')
    def get_settings(team_id: str, actor: Actor):
        return service.get(actor, team_id)

    @router.put('/teams/{team_id}/bot-settings')
    def update_settings(team_id: str, body: BotSettingsInput, actor: Actor):
        return service.update(actor, team_id, autonomy_level=body.autonomy_level,
            capabilities=body.capabilities.model_dump(exclude_unset=True) if body.capabilities is not None else None,
            expected_revision=body.expected_revision)

    return router


def dispute_routes(service, current_user):
    router = APIRouter()
    Actor = Annotated[dict, Depends(current_user)]

    @router.post('/schedule/reviews/{review_id}/dispute')
    def dispute(review_id: str, body: ReviewDisputeInput, actor: Actor):
        return service.dispute_auto_review(actor, review_id, reason=body.reason)

    return router


def policy_routes(service, current_user):
    router = APIRouter()
    Actor = Annotated[dict, Depends(current_user)]

    def require_owner(project_id: str, actor: Actor):
        return service.require_owner(actor, project_id)

    Owner = Annotated[dict, Depends(require_owner)]

    @router.get('/projects/{project_id}/autonomy/policies')
    def list_policies(project_id: str, actor: Actor, status: str | None = None):
        return service.list_policies(actor, project_id, status=status)

    @router.post('/projects/{project_id}/autonomy/policies', status_code=201)
    def create_manual_policy(project_id: str, actor: Owner, body: ManualPolicyInput):
        return service.create_manual_policy(actor, project_id, **body.model_dump())

    @router.post('/projects/{project_id}/autonomy/replay')
    def replay_project(project_id: str, actor: Owner, body: PolicyReplayInput):
        return service.replay_project(actor, project_id, **body.model_dump())

    @router.post('/projects/{project_id}/autonomy/policies/{policy_id}/decision')
    def decide_policy(project_id: str, policy_id: str, actor: Owner, body: PolicyDecisionInput):
        return service.decide_policy(actor, project_id, policy_id, **body.model_dump())

    @router.post('/projects/{project_id}/autonomy/policies/{policy_id}/votes')
    def vote_policy(project_id: str, policy_id: str, actor: Actor, body: PolicyVoteInput):
        return service.vote_policy(actor, project_id, policy_id, vote=body.vote, request_id=body.request_id)

    @router.delete('/projects/{project_id}/autonomy/policies/{policy_id}/votes')
    def withdraw_policy_vote(project_id: str, policy_id: str, actor: Actor):
        return service.withdraw_policy_vote(actor, project_id, policy_id)

    return router
