"""Authenticated M2-A Bot configuration routes."""

from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from .settings import AutonomyLevel, BotCapabilities


class BotSettingsInput(BaseModel):
    model_config = ConfigDict(extra='forbid')

    autonomy_level: AutonomyLevel | None = None
    capabilities: BotCapabilities | None = None
    expected_revision: Annotated[StrictInt, Field(ge=0)] | None = None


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
