"""Deterministic, partitioned counterfactual replay; no online approval side effects."""

import json
import math
import sqlite3
from time import time
from unicodedata import normalize

from harness.backend.store import StoreError, identifier
from harness.backend.teams import team_role
from harness.schedule.intake import project_team
from .settings import team_autonomy_level, team_memory_enabled


def _key(value):
    return ' '.join(normalize('NFKC', value).casefold().split()) if isinstance(value, str) else ''


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _scalar(value):
    return isinstance(value, (str, bool)) or _number(value)


def _constraints(value):
    value = json.loads(value) if isinstance(value, str) else value
    if not isinstance(value, dict) or set(value) - {'min_approvals', 'positive', 'negative', 'thresholds'}:
        raise ValueError('invalid_policy_constraints')
    minimum = value.get('min_approvals', 2)
    if type(minimum) is not int or minimum < 2:
        raise ValueError('invalid_policy_constraints')
    for kind in ('positive', 'negative'):
        boundaries = value.get(kind, {})
        if not isinstance(boundaries, dict):
            raise ValueError('invalid_policy_constraints')
        for field, values in boundaries.items():
            values = values if isinstance(values, list) else [values]
            if not isinstance(field, str) or not field or not values or not all(_scalar(v) for v in values):
                raise ValueError('invalid_policy_constraints')
    thresholds = value.get('thresholds', {})
    if not isinstance(thresholds, dict):
        raise ValueError('invalid_policy_constraints')
    for field, bounds in thresholds.items():
        if (not isinstance(field, str) or not field or not isinstance(bounds, dict) or not bounds
                or set(bounds) - {'min', 'max'} or not all(_number(v) for v in bounds.values())
                or ('min' in bounds and 'max' in bounds and bounds['min'] > bounds['max'])):
            raise ValueError('invalid_policy_constraints')
    return value


def evaluate_policy_match(policy: dict, event: dict) -> tuple[bool, str]:
    """Shared scope/constraint gate. Lifecycle and live-source checks remain mandatory separately.

    Event identity comes from authenticated ingestion, never from an LLM-supplied author.
    Missing attributes, unknown constraint operators and malformed JSON fail closed.
    """
    if not isinstance(policy, dict) or not isinstance(event, dict):
        return False, 'invalid_policy_event'
    for field in ('team_id', 'project_id', 'visibility'):
        if not isinstance(policy.get(field), str) or not policy[field] or policy[field] != event.get(field):
            return False, field + '_mismatch'
    if policy['visibility'] not in ('project', 'owners'):
        return False, 'visibility_mismatch'
    user = policy.get('authorized_user_id')
    if not isinstance(user, str) or not user or event.get('initiator_user_id') != user:
        return False, 'initiator_mismatch'
    kind = policy.get('scope_kind')
    field = {'rule_key': 'rule_key', 'domain': 'domain_key'}.get(kind) if isinstance(kind, str) else None
    if field is None or not _key(policy.get('scope_key')) or _key(policy['scope_key']) != _key(event.get(field)):
        return False, 'scope_mismatch'
    try:
        constraints = _constraints(policy.get('constraints_json', {}))
    except (ValueError, TypeError, OverflowError):
        return False, 'invalid_policy_constraints'
    for kind in ('positive', 'negative'):
        for name, values in constraints.get(kind, {}).items():
            actual = event.get(name)
            if not _scalar(actual):
                return False, 'missing_constraint_attribute'
            values = values if isinstance(values, list) else [values]
            matches = any(type(actual) is type(v) and actual == v for v in values)
            if (kind == 'positive' and not matches) or (kind == 'negative' and matches):
                return False, kind + '_boundary'
    for name, bounds in constraints.get('thresholds', {}).items():
        actual = event.get(name)
        if (not _number(actual) or ('min' in bounds and actual < bounds['min'])
                or ('max' in bounds and actual > bounds['max'])):
            return False, 'threshold_boundary'
    return True, 'matched'


class PolicyService:
    def __init__(self, store, reviews, *, clock=time):
        self.store, self.reviews, self.clock = store, reviews, clock

    def _access(self, connection, actor, project_id, *, owner=False):
        current = self.store.actor_by_id(connection, actor['id'])
        team_id = project_team(connection, project_id)
        role = self.store._project_roles(connection, current).get(project_id)
        if team_id is None or team_role(connection, team_id, current['id']) is None or role is None or (owner and role != 'owner'):
            raise StoreError(404, 'not_found')
        return team_id, role

    def require_owner(self, actor, project_id):
        """HTTP dependency; service mutations also recheck inside their write transaction."""
        with self.store.database.connect() as connection:
            self._access(connection, actor, project_id, owner=True)
        return actor

    def _authorized(self, connection, policy):
        try:
            actor = self.store.actor_by_id(connection, policy['authorized_user_id'])
            team_id, role = self._access(connection, actor, policy['project_id'])
        except StoreError:
            return None
        if team_id != policy['team_id'] or (policy['visibility'] == 'owners' and role != 'owner'):
            return None
        return actor

    def _readers(self, connection, team_id, project_id, preferred):
        if preferred is not None:
            yield preferred
        for member in connection.execute("SELECT user_id FROM memberships WHERE project_id=? AND role='owner' ORDER BY user_id", (project_id,)):
            if preferred is not None and member['user_id'] == preferred['id']:
                continue
            try:
                owner = self.store.actor_by_id(connection, member['user_id'])
                owner_team, _ = self._access(connection, owner, project_id, owner=True)
                if owner_team == team_id:
                    yield owner
            except StoreError:
                continue

    def _read_review(self, connection, row, visibility, preferred):
        """Verify every evidence row, in addition to ReviewService's primary/dependency closure."""
        for reader in self._readers(connection, row['team_id'], row['project_id'], preferred):
            try:
                verified, source = self.reviews._read(connection, reader, row['id'])
                if source['visibility'] != visibility or source['project_id'] != row['project_id']:
                    continue
                evidence = connection.execute('SELECT source_id,source_digest FROM schedule_review_evidence WHERE review_id=?', (row['id'],)).fetchall()
                dependencies = connection.execute('SELECT source_id,source_digest FROM schedule_review_dependencies WHERE review_id=?', (row['id'],)).fetchall()
                if not evidence:
                    continue
                for ref in [*evidence, *dependencies]:
                    item = self.store._source(connection, reader, ref['source_id'])
                    if (item['status'] != 'ready' or item['digest'] != ref['source_digest']
                            or item['project_id'] != row['project_id'] or item['visibility'] != visibility):
                        raise StoreError(404, 'not_found')
                return verified
            except StoreError:
                continue
        return None

    @staticmethod
    def _reconsidered(connection, review_id):
        return connection.execute('SELECT 1 FROM schedule_review_relations WHERE review_id=? OR reconsiders_id=?',
                                  (review_id, review_id)).fetchone() is not None

    @staticmethod
    def _verdict(connection, row):
        # Frozen human audit is the training label; never train on the policy's own approvals.
        if row['approval_mode'] != 'manual_vote':
            opposed = connection.execute('SELECT 1 FROM schedule_votes WHERE review_id=? AND vote=-1', (row['id'],)).fetchone()
            return False, bool(opposed or row['status'] == 'rejected' or PolicyService._reconsidered(connection, row['id'])), 0
        audit = connection.execute('SELECT detail FROM schedule_audit WHERE review_id=? AND operation=? ORDER BY id DESC LIMIT 1',
                                   (row['id'], row['status'])).fetchone()
        try:
            counts = json.loads(audit['detail']) if audit else {}
            agree, oppose = counts.get('agree'), counts.get('oppose')
            valid = type(agree) is int and type(oppose) is int and agree >= 0 and oppose >= 0
        except (ValueError, TypeError, AttributeError):
            return False, True, 0
        opposed = connection.execute('SELECT 1 FROM schedule_votes WHERE review_id=? AND vote=-1', (row['id'],)).fetchone() is not None
        for event in connection.execute("SELECT detail FROM schedule_audit WHERE review_id=? AND operation='vote'", (row['id'],)):
            try:
                opposed |= json.loads(event['detail']).get('vote') == 'oppose'
            except (ValueError, TypeError, AttributeError):
                opposed = True
        bad = (not valid or row['status'] != 'approved' or oppose != 0 or opposed
               or PolicyService._reconsidered(connection, row['id']))
        good = not bad and agree >= 2
        return good, bad or not good, agree if good else 0

    def _events(self, connection, team_id, project_id, visibility):
        events = []
        for row in connection.execute('''SELECT * FROM schedule_reviews WHERE team_id=? AND project_id=?
                AND initiator_user_id IS NOT NULL AND status IN ('approved','rejected')
                ORDER BY reviewed_at,queued_at,id''', (team_id, project_id)):
            policy = dict(team_id=team_id, project_id=project_id, visibility=visibility,
                          authorized_user_id=row['initiator_user_id'])
            preferred = self._authorized(connection, policy)
            if preferred is None or self._read_review(connection, row, visibility, preferred) is None:
                continue
            good, bad, votes = self._verdict(connection, row)
            if not _number(row['reviewed_at']):
                good, bad, votes = False, True, 0
            events.append({**dict(row), 'visibility': visibility, '_good': good, '_bad': bad, '_votes': votes})
        return events

    @staticmethod
    def _measure(policy, events, minimum):
        metrics = dict(replay_total=len(events), replay_matched=0, replay_true_positive=0,
                       replay_false_allow=0, walk_forward_false_allow=0, replay_saved_votes=0,
                       walk_forward_evaluated=0)
        positive = []
        seen = set()
        # Same-time decisions cannot train one another in walk-forward validation.
        earlier = {}
        for event in events:
            if not evaluate_policy_match(policy, event)[0]:
                continue
            metrics['replay_matched'] += 1
            stamp = event['reviewed_at']
            prior = {digest for digest, at in earlier.items() if _number(stamp) and at < stamp}
            metrics['walk_forward_evaluated'] += int(len(prior) >= minimum)
            if event['_bad']:
                metrics['replay_false_allow'] += 1
                metrics['walk_forward_false_allow'] += int(len(prior) >= minimum)
            if event['_good'] and event['source_digest'] not in seen:
                positive.append(event)
                seen.add(event['source_digest'])
                earlier[event['source_digest']] = stamp
                metrics['replay_saved_votes'] += event['_votes']
        metrics['replay_true_positive'] = len(positive)
        return metrics, positive

    def _cooldown(self, connection, policy):
        return connection.execute('''SELECT 1 FROM project_policies WHERE team_id=? AND project_id=?
            AND visibility=? AND authorized_user_id=? AND scope_kind=? AND scope_key=?
            AND status='tripped' AND cooldown_cleared_at IS NULL''', self._scope(policy)).fetchone() is not None

    @staticmethod
    def _scope(policy):
        return tuple(policy[k] for k in ('team_id', 'project_id', 'visibility', 'authorized_user_id', 'scope_kind', 'scope_key'))

    def is_policy_live_in_transaction(self, connection, policy_row) -> tuple[bool, str]:
        # Re-read the stored row: callers cannot replace evidence requirements with a stale dict.
        row = connection.execute('SELECT * FROM project_policies WHERE id=?', (policy_row['id'],)).fetchone()
        if row is None:
            return False, 'not_found'
        policy = dict(row)
        actor = self._authorized(connection, policy)
        if actor is None:
            return False, 'authorization_lost'
        if self._cooldown(connection, policy):
            return False, 'cooldown_locked'
        try:
            constraints = _constraints(policy['constraints_json'])
        except (ValueError, TypeError):
            return False, 'invalid_policy_constraints'
        if policy['origin'] == 'owner_manual':
            return True, 'live'
        evidence = connection.execute('SELECT * FROM project_policy_evidence WHERE policy_id=?', (policy['id'],)).fetchall()
        digests = set()
        for ref in evidence:
            review = connection.execute('SELECT * FROM schedule_reviews WHERE id=?', (ref['review_id'],)).fetchone()
            if (review is None or review['status'] != 'approved' or review['source_id'] != ref['source_id']
                    or review['source_digest'] != ref['source_digest'] or review['team_id'] != policy['team_id']
                    or review['project_id'] != policy['project_id']
                    or self._read_review(connection, review, policy['visibility'], actor) is None
                    or not self._verdict(connection, review)[0]
                    or not evaluate_policy_match(policy, {**dict(review), 'visibility': policy['visibility']})[0]):
                return False, 'evidence_invalid'
            digests.add(ref['source_digest'])
        if len(digests) < constraints.get('min_approvals', 2):
            return False, 'insufficient_live_evidence'
        if policy['origin'] == 'dream_rsi_auto':
            domains = {_key(r['domain_key']) for ref in evidence
                for r in connection.execute('SELECT domain_key FROM schedule_reviews WHERE id=?', (ref['review_id'],))
                if _key(r['domain_key'])}
            if not self._role_corroborated(connection, {**policy, 'domain_key': next(iter(domains)) if len(domains) == 1 else None}):
                return False, 'role_corroboration_lost'
        # Later dissent/reconsideration cannot leave an otherwise well-supported policy live.
        events = self._events(connection, policy['team_id'], policy['project_id'], policy['visibility'])
        if any(e['_bad'] and evaluate_policy_match(policy, e)[0] for e in events):
            return False, 'history_veto'
        return True, 'live'

    def _audit(self, connection, policy, actor_id, operation, detail):
        connection.execute('''INSERT INTO policy_audit(policy_id,project_id,actor_id,operation,detail_json,occurred_at)
            VALUES (?,?,?,?,?,?)''', (policy['id'], policy['project_id'], actor_id, operation,
                                    json.dumps(detail, ensure_ascii=False, allow_nan=False), self.clock()))

    def _detail(self, connection, row):
        result = dict(row)
        result['constraints'] = json.loads(result.pop('constraints_json'))
        result['replay_metrics'] = json.loads(result.pop('replay_metrics_json'))
        result['live'], result['live_reason'] = self.is_policy_live_in_transaction(connection, row)
        return result

    def list_policies(self, actor, project_id, *, status=None):
        with self.store.database.connect() as connection:
            team_id, role = self._access(connection, actor, project_id)
            if status is not None and status not in {'proposed', 'active', 'paused', 'tripped', 'rejected', 'revoked'}:
                raise StoreError(422, 'invalid_policy_status')
            rows = connection.execute('''SELECT * FROM project_policies WHERE project_id=? AND team_id=?
                AND (visibility='project' OR ?='owner') AND (? IS NULL OR status=?) ORDER BY created_at,id''',
                (project_id, team_id, role, status, status)).fetchall()
            return {'items': [self._detail(connection, row) for row in rows]}

    def create_manual_policy(self, actor, project_id, *, authorized_user_id, visibility, scope_kind,
                             scope_key, scope_label, summary, constraints=None):
        with self.store.database.connect(write=True) as connection:
            team_id, _ = self._access(connection, actor, project_id, owner=True)
            try:
                constraints = _constraints({} if constraints is None else constraints)
            except (ValueError, TypeError):
                raise StoreError(422, 'invalid_policy_constraints') from None
            if (visibility not in ('project', 'owners') or scope_kind not in ('rule_key', 'domain')
                    or not _key(scope_key) or len(scope_key) > 240 or not isinstance(scope_label, str)
                    or not scope_label.strip() or len(scope_label) > 240 or not isinstance(summary, str)
                    or not summary.strip() or len(summary) > 1200):
                raise StoreError(422, 'invalid_policy')
            stamp = self.clock()
            policy = dict(id=identifier(), team_id=team_id, project_id=project_id, visibility=visibility,
                authorized_user_id=authorized_user_id, scope_kind=scope_kind, scope_key=_key(scope_key),
                scope_label=scope_label.strip(), summary=summary.strip(), constraints_json=json.dumps(constraints),
                origin='owner_manual', status='active', approved_by=actor['id'], approved_at=stamp,
                created_at=stamp, updated_at=stamp)
            if self._authorized(connection, policy) is None:
                raise StoreError(422, 'invalid_policy_authorization')
            if self._cooldown(connection, policy):
                raise StoreError(409, 'policy_cooldown_locked')
            policy['created_revision'] = self.store.database.bump_revision(connection)
            self._insert(connection, policy)
            self._audit(connection, policy, actor['id'], 'created', {'origin': 'owner_manual'})
            result = self._detail(connection, connection.execute('SELECT * FROM project_policies WHERE id=?', (policy['id'],)).fetchone())
        self.store.cache.invalidate()
        return result

    @staticmethod
    def _insert(connection, policy):
        columns = list(policy)
        try:
            connection.execute(f"INSERT INTO project_policies ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})",
                               tuple(policy[k] for k in columns))
        except sqlite3.IntegrityError:
            raise StoreError(409, 'policy_conflict') from None

    def decide_policy(self, actor, project_id, policy_id, *, action, reason=None):
        transitions = {'approve': ({'proposed'}, 'active'), 'reject': ({'proposed'}, 'rejected'),
                       'pause': ({'active'}, 'paused'), 'resume': ({'paused'}, 'active'),
                       'revoke': ({'proposed', 'active', 'paused', 'tripped'}, 'revoked'),
                       'clear_cooldown': ({'tripped'}, 'tripped')}
        with self.store.database.connect(write=True) as connection:
            team_id, _ = self._access(connection, actor, project_id, owner=True)
            row = connection.execute('SELECT * FROM project_policies WHERE id=? AND project_id=? AND team_id=?',
                                     (policy_id, project_id, team_id)).fetchone()
            if row is None:
                raise StoreError(404, 'not_found')
            if (action not in transitions or row['status'] not in transitions[action][0]
                    or (action == 'clear_cooldown' and row['cooldown_cleared_at'] is not None)
                    or (action == 'revoke' and row['status'] == 'tripped' and row['cooldown_cleared_at'] is None)):
                raise StoreError(409, 'invalid_policy_transition')
            if reason is not None and (not isinstance(reason, str) or len(reason) > 1200):
                raise StoreError(422, 'invalid_policy_reason')
            if action in ('approve', 'resume') and not self.is_policy_live_in_transaction(connection, row)[0]:
                raise StoreError(409, 'policy_not_live')
            stamp = self.clock()
            revision = self.store.database.bump_revision(connection)
            connection.execute('''UPDATE project_policies SET status=?,updated_at=?,
                approved_by=CASE WHEN ?='approve' THEN ? ELSE approved_by END,
                approved_at=CASE WHEN ?='approve' THEN ? ELSE approved_at END,
                cooldown_cleared_at=CASE WHEN ?='clear_cooldown' THEN ? ELSE cooldown_cleared_at END
                WHERE id=?''', (transitions[action][1], stamp, action, actor['id'], action, stamp, action, stamp, policy_id))
            self._audit(connection, row, actor['id'], action, {'from': row['status'], 'to': transitions[action][1], 'reason': reason,
                                                           'revision': revision})
            result = self._detail(connection, connection.execute('SELECT * FROM project_policies WHERE id=?', (policy_id,)).fetchone())
        self.store.cache.invalidate()
        return result

    def _role_corroborated(self, connection, policy):
        actor = self._authorized(connection, policy)
        if actor is None:
            return False
        if self.store._project_roles(connection, actor).get(policy['project_id']) == 'owner':
            return True
        # Import only on replay; do not add an eager dependency to package/schema imports.
        from harness.operating_memory.service import OperatingMemoryService
        memory = OperatingMemoryService(self.store)
        rows = connection.execute('''SELECT * FROM project_role_memories WHERE team_id=? AND project_id=?
            AND visibility=? AND user_id=? AND status='active' AND expired_at IS NULL''',
            (policy['team_id'], policy['project_id'], policy['visibility'], actor['id'])).fetchall()
        for row in rows:
            if _key(row['domain_key']) != _key(policy.get('domain_key')):
                continue
            for reader in self._readers(connection, policy['team_id'], policy['project_id'], actor):
                if memory._role_sources_visible(connection, reader['id'], row) is not None:
                    return True
        return False

    @staticmethod
    def _thresholds(rule, domain, auto):
        if any(type(v) is not int or v < 2 for v in (rule, domain, auto)) or auto < max(rule, domain):
            raise StoreError(422, 'invalid_replay_thresholds')

    def replay_project(self, actor, project_id, *, visibility=None, min_rule_approvals=2,
                       min_domain_approvals=3, auto_promote_min_approvals=4):
        with self.store.database.connect(write=True) as connection:
            team_id, _ = self._access(connection, actor, project_id, owner=True)
            if visibility is not None and visibility not in ('project', 'owners'):
                raise StoreError(422, 'invalid_policy_visibility')
            results = [self.replay_partition_in_transaction(connection, team_id, project_id, part,
                min_rule_approvals=min_rule_approvals, min_domain_approvals=min_domain_approvals,
                auto_promote_min_approvals=auto_promote_min_approvals, actor_id=actor['id'])
                for part in ((visibility,) if visibility else ('project', 'owners'))]
            result = {'project_id': project_id, 'items': [p for r in results for p in r['items']],
                      'evaluations': [e for r in results for e in r['evaluations']]}
        self.store.cache.invalidate()
        return result

    def replay_partition_in_transaction(self, connection, team_id, project_id, visibility, *,
            min_rule_approvals=2, min_domain_approvals=3, auto_promote_min_approvals=4, actor_id=None):
        """Trusted internal write-transaction API; never exposed as an unauthenticated route."""
        self._thresholds(min_rule_approvals, min_domain_approvals, auto_promote_min_approvals)
        if visibility not in ('project', 'owners') or project_team(connection, project_id) != team_id:
            raise StoreError(404, 'not_found')
        events = self._events(connection, team_id, project_id, visibility)
        candidates = {}
        for event in events:
            for kind, field, minimum in (('rule_key', 'rule_key', min_rule_approvals), ('domain', 'domain_key', min_domain_approvals)):
                key = _key(event[field])
                if key:
                    candidates[(event['initiator_user_id'], kind, key)] = (event, minimum)
        items, evaluations = [], []
        for (user_id, kind, key), (sample, minimum) in sorted(candidates.items()):
            policy = dict(team_id=team_id, project_id=project_id, visibility=visibility,
                authorized_user_id=user_id, scope_kind=kind, scope_key=key,
                constraints_json=json.dumps({'min_approvals': minimum}))
            metrics, positive = self._measure(policy, events, minimum)
            # Owner denial/revocation is not an event that learning may undo.
            # Require a fresh minimum of human approvals after that decision.
            barrier, legacy_time = connection.execute('''SELECT MAX(json_extract(a.detail_json,'$.revision')),
                MAX(CASE WHEN json_extract(a.detail_json,'$.revision') IS NULL THEN a.occurred_at END)
                FROM project_policies p JOIN policy_audit a ON a.policy_id=p.id
                WHERE p.team_id=? AND p.project_id=? AND p.visibility=? AND p.authorized_user_id=?
                AND p.scope_kind=? AND p.scope_key=? AND a.operation IN ('reject','revoke')''', self._scope(policy)).fetchone()
            if barrier is not None or legacy_time is not None:
                after_decision = [{**e, '_good': e['_good']
                    and (barrier is None or (e['reviewed_revision'] or 0) > barrier)
                    and (legacy_time is None or e['reviewed_at'] > legacy_time)} for e in events]
                metrics, positive = self._measure(policy, after_decision, minimum)
            reason = ('history_veto' if metrics['replay_false_allow'] or metrics['walk_forward_false_allow'] else
                      'insufficient_approvals' if metrics['replay_true_positive'] < minimum else
                      'cooldown_locked' if self._cooldown(connection, policy) else 'eligible')
            evaluations.append({**policy, 'replay_metrics': metrics, 'reason': reason})
            if reason != 'eligible' or self._authorized(connection, policy) is None:
                continue
            domains = {_key(e['domain_key']) for e in positive if _key(e['domain_key'])}
            policy['domain_key'] = next(iter(domains)) if len(domains) == 1 else None
            auto = (team_autonomy_level(connection, team_id) == 'full_access' and team_memory_enabled(connection, team_id)
                    and len(positive) >= auto_promote_min_approvals and self._role_corroborated(connection, policy))
            policy.pop('domain_key')
            if auto:
                policy['constraints_json'] = json.dumps({'min_approvals': max(minimum, auto_promote_min_approvals)})
            current = connection.execute('''SELECT * FROM project_policies WHERE team_id=? AND project_id=?
                AND visibility=? AND authorized_user_id=? AND scope_kind=? AND scope_key=?
                AND status IN ('proposed','active','paused')''', self._scope(policy)).fetchone()
            if current is not None and (current['status'] != 'proposed' or current['origin'] == 'owner_manual'):
                items.append(self._detail(connection, current))
                continue
            stamp = self.clock()
            origin, status = ('dream_rsi_auto', 'active') if auto else ('dream_rsi', 'proposed')
            serialized_metrics = json.dumps(metrics, sort_keys=True)
            if current is not None and (current['replay_metrics_json'], current['constraints_json'], current['origin'], current['status']) == (
                    serialized_metrics, policy['constraints_json'], origin, status):
                items.append(self._detail(connection, current))
                continue
            revision = self.store.database.bump_revision(connection)
            if current is None:
                policy.update(id=identifier(), scope_label=sample['subject'] if kind == 'rule_key' else key,
                    summary=f'{len(positive)}份独立来源经全票审核通过，历史回放未发现误放行。', origin=origin, status=status,
                    replay_metrics_json=serialized_metrics, created_at=stamp, updated_at=stamp, created_revision=revision,
                    approved_by=None, approved_at=stamp if auto else None)
                self._insert(connection, policy)
            else:
                policy['id'] = current['id']
                connection.execute('''UPDATE project_policies SET origin=?,status=?,replay_metrics_json=?,
                    constraints_json=?,updated_at=?,approved_at=?,summary=? WHERE id=?''',
                    (origin, status, serialized_metrics, policy['constraints_json'], stamp, stamp if auto else None,
                     f'{len(positive)}份独立来源经全票审核通过，历史回放未发现误放行。', policy['id']))
                connection.execute('DELETE FROM project_policy_evidence WHERE policy_id=?', (policy['id'],))
            for evidence in positive:
                connection.execute('INSERT INTO project_policy_evidence VALUES (?,?,?,?,?)',
                    (policy['id'], evidence['id'], evidence['source_id'], evidence['source_digest'], stamp))
            self._audit(connection, policy, actor_id, 'auto_promoted' if auto else 'proposed', metrics)
            items.append(self._detail(connection, connection.execute('SELECT * FROM project_policies WHERE id=?', (policy['id'],)).fetchone()))
        return {'items': items, 'evaluations': evaluations}
