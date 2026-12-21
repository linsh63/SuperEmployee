"""Transactional team settings storage; M2-A does not execute capabilities."""

import json
from time import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, StrictBool, ValidationError

from harness.backend.storage import Database
from harness.backend.store import StoreError
from harness.backend.teams import team_role


AutonomyLevel = Literal['manual', 'auto', 'full_access']


class BotCapabilities(BaseModel):
    model_config = ConfigDict(extra='forbid')

    groupQaZeroLeak: StrictBool = True
    silentChangeMonitor: StrictBool = True
    autoArchiveMeetings: StrictBool = True
    permissionedFileSend: StrictBool = True
    teamMemory: StrictBool = False
    scheduledDigest: StrictBool = False


def _read_settings(connection, team_id):
    row = connection.execute('SELECT * FROM team_bot_settings WHERE team_id=?', (team_id,)).fetchone()
    if row is None:
        return {
            'team_id': team_id, 'autonomy_level': 'manual', 'capabilities': BotCapabilities().model_dump(),
            'revision': 0, 'updated_by': None, 'updated_at': None,
        }
    try:
        capabilities = json.loads(row['capabilities_json'])
        if not isinstance(capabilities, dict) or set(capabilities) != set(BotCapabilities.model_fields):
            raise ValueError('incomplete_capabilities')
        capabilities = BotCapabilities.model_validate(capabilities).model_dump()
    except (ValueError, TypeError, ValidationError):
        raise StoreError(503, 'bot_settings_unavailable') from None
    return {
        'team_id': row['team_id'], 'autonomy_level': row['autonomy_level'], 'capabilities': capabilities,
        'revision': row['revision'], 'updated_by': row['updated_by'], 'updated_at': row['updated_at'],
    }


def team_memory_enabled(connection, team_id) -> bool:
    """Read stored preference only; does not enable M1 or bypass its environment flag."""
    return _read_settings(connection, team_id)['capabilities']['teamMemory']


def team_autonomy_level(connection, team_id) -> str:
    """Read configuration only; M2-A contains no automatic approval behavior."""
    return _read_settings(connection, team_id)['autonomy_level']


class BotSettingsService:
    def __init__(self, store, clock=time):
        self.store, self.clock = store, clock

    def _role(self, connection, actor, team_id):
        current = self.store.actor_by_id(connection, actor['id'])
        role = team_role(connection, team_id, current['id'])
        if role is None:
            raise StoreError(404, 'not_found')
        return role

    def get(self, actor, team_id):
        with self.store.database.connect() as connection:
            self._role(connection, actor, team_id)
            return _read_settings(connection, team_id)

    def update(self, actor, team_id, *, autonomy_level=None, capabilities=None, expected_revision=None):
        with self.store.database.connect(write=True) as connection:
            if self._role(connection, actor, team_id) not in ('owner', 'admin'):
                raise StoreError(403, 'team_admin_required')
            if autonomy_level is not None and autonomy_level not in ('manual', 'auto', 'full_access'):
                raise StoreError(422, 'invalid_bot_settings')
            if expected_revision is not None and (type(expected_revision) is not int or expected_revision < 0):
                raise StoreError(422, 'invalid_bot_settings')
            current = _read_settings(connection, team_id)
            if expected_revision is not None and current['revision'] != expected_revision:
                raise StoreError(409, 'bot_settings_conflict')
            patch = {}
            if capabilities is not None:
                try:
                    patch = BotCapabilities.model_validate(capabilities).model_dump(exclude_unset=True)
                except ValidationError:
                    raise StoreError(422, 'invalid_bot_settings') from None
            updated = {
                'team_id': team_id,
                'autonomy_level': autonomy_level if autonomy_level is not None else current['autonomy_level'],
                'capabilities': {**current['capabilities'], **patch},
                'revision': current['revision'] + 1,
                'updated_by': actor['id'], 'updated_at': self.clock(),
            }
            connection.execute('''INSERT INTO team_bot_settings
                (team_id,autonomy_level,capabilities_json,revision,updated_by,updated_at)
                VALUES (?,?,?,?,?,?) ON CONFLICT(team_id) DO UPDATE SET
                    autonomy_level=excluded.autonomy_level, capabilities_json=excluded.capabilities_json,
                    revision=team_bot_settings.revision+1,updated_by=excluded.updated_by,updated_at=excluded.updated_at''',
                (team_id, updated['autonomy_level'], json.dumps(updated['capabilities'], sort_keys=True),
                 updated['revision'], updated['updated_by'], updated['updated_at']))
            Database.bump_team_revision(connection)
            from .gate import bot_automation_enabled, gate_for
            if bot_automation_enabled():
                if (updated['autonomy_level'] != current['autonomy_level']
                        or updated['capabilities']['teamMemory'] != current['capabilities']['teamMemory']):
                    connection.execute('DELETE FROM autonomy_replay_watermarks WHERE team_id=?', (team_id,))
                if current['autonomy_level'] != 'manual' and updated['autonomy_level'] == 'manual':
                    from harness.schedule.reviews import ReviewService
                    gate_for(self.store, ReviewService(self.store)).fallback_team_in_transaction(
                        connection, team_id, 'team_manual')
        self.store.cache.invalidate()
        return updated
