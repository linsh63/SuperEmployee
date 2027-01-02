"""Opt-in, two-phase server approval with transactional fail-closed revocation."""

import json
import logging
import os
from time import time

from harness.backend.knowledge import active_version
from harness.backend.store import StoreError, identifier
from harness.operating_memory.service import DEPENDENCY_RELATIONS, OperatingMemoryService, normalize_key
from harness.schedule.intake import project_team
from .replay import PolicyService, evaluate_policy_match
from .settings import team_autonomy_level, team_memory_enabled


def bot_automation_enabled() -> bool:
    return os.environ.get('HARNESS_BOT_AUTOMATION_ENABLED', '0').strip().casefold() in ('1', 'true', 'yes', 'on')


def gate_for(store, reviews):
    # CLI writing services and HTTP requests share exactly the same implementation.
    gate = getattr(store, 'autonomy_gate', None)
    if gate is None:
        memory = OperatingMemoryService(store, clock=reviews.clock)
        gate = AutonomyGateService(store, reviews, memory, PolicyService(store, reviews, clock=reviews.clock), clock=reviews.clock)
        gate.attach()
    return gate


class AutonomyGateService:
    def __init__(self, store, reviews, operating_memory, policy_service, *, clock=time):
        self.store, self.reviews = store, reviews
        self.memory, self.policies, self.clock = operating_memory, policy_service, clock

    def attach(self):
        self.store.autonomy_gate = self
        # Negative authorization is reconciled inside the mutator's existing transaction
        # only when SQLite dirty triggers record a security-relevant table change.
        self.store.database.autonomy_before_commit = self.reconcile_in_transaction

    def find_blast_radius_in_transaction(self, connection, actor, project_id, visibility, subject, statement):
        team, role = self.policies._access(connection, actor, project_id)
        if visibility not in ('project', 'owners') or (visibility == 'owners' and role != 'owner'):
            return []
        entities = connection.execute('''SELECT * FROM memory_entities
            WHERE team_id=? AND project_id=? AND visibility=?''', (team, project_id, visibility)).fetchall()
        text, subject_key = normalize_key(statement), normalize_key(subject)
        matched = set()
        for entity in entities:
            try:
                names = [entity['name'], *json.loads(entity['aliases_json'])]
            except (ValueError, TypeError):
                continue
            if any(name and (name == subject_key or name in text) for name in map(normalize_key, names)):
                matched.add(entity['id'])
        if not matched:
            return []
        # Only live, approved, exact-partition edges may participate in the traversal.
        now = self.clock()
        by_object = {}
        for edge in connection.execute('''SELECT * FROM memory_edges WHERE team_id=? AND project_id=?
            AND visibility=? AND authority_status='approved' AND expired_at IS NULL
            AND valid_at<=? AND (invalid_at IS NULL OR invalid_at>?)
            AND (valid_until IS NULL OR valid_until>?)''', (team, project_id, visibility, now, now, now)):
            if edge['predicate_kind'] != 'depends_on' and edge['relation'] not in DEPENDENCY_RELATIONS:
                continue
            sources = self.memory._edge_sources_visible(connection, actor['id'], edge)
            if sources:
                by_object.setdefault(edge['object_entity_id'], []).append((edge, sources))
        visited, frontier, impacts, seen_edges = set(matched), set(matched), {}, set()
        for distance in (1, 2):
            following = set()
            for entity_id in sorted(frontier):
                for edge, sources in by_object.get(entity_id, []):
                    if edge['id'] in seen_edges or edge['subject_entity_id'] == edge['object_entity_id']:
                        continue
                    seen_edges.add(edge['id'])
                    if edge['subject_entity_id'] not in visited:
                        following.add(edge['subject_entity_id'])
                    for source in sources:
                        row = self.store._source(connection, actor, source['source_id'])
                        impacts.setdefault(row['id'], dict(source_id=row['id'], name=row['name'],
                            digest=row['digest'], summary=edge['fact_text'] or edge['value_text'], hop_distance=distance))
            visited.update(following)
            frontier = following
        return [impacts[sid] for sid in sorted(impacts)]

    def impact_warnings_in_transaction(self, connection, actor, row, source):
        return self.find_blast_radius_in_transaction(connection, actor, row['project_id'], source['visibility'],
                                                     row['subject'], row['statement'])

    @staticmethod
    def _event(row, source):
        return {**dict(row), 'visibility': source['visibility']}

    def _cooldown(self, connection, event):
        for policy in connection.execute('''SELECT * FROM project_policies WHERE team_id=? AND project_id=?
            AND visibility=? AND authorized_user_id=? AND status='tripped' AND cooldown_cleared_at IS NULL''',
            (event['team_id'], event['project_id'], event['visibility'], event['initiator_user_id'])):
            field = 'rule_key' if policy['scope_kind'] == 'rule_key' else 'domain_key'
            if normalize_key(policy['scope_key']) == normalize_key(event.get(field)):
                return True
        return False

    def _trip(self, connection, policy, reason, actor_id=None):
        changed = connection.execute('''UPDATE project_policies SET status='tripped',trip_reason=?,tripped_at=?,
            cooldown_cleared_at=NULL,updated_at=? WHERE id=? AND status IN ('active','proposed','paused')''',
            (reason, self.clock(), self.clock(), policy['id'])).rowcount
        if changed:
            self.store.database.bump_revision(connection)
            self.policies._audit(connection, policy, actor_id, 'tripped', {'reason': reason})
        return bool(changed)

    def _lock_owner_scope(self, connection, event, reason, actor_id=None):
        key = normalize_key(event['rule_key'])
        existing = connection.execute('''SELECT * FROM project_policies WHERE team_id=? AND project_id=?
            AND visibility=? AND authorized_user_id=? AND scope_kind='rule_key' AND scope_key=?
            AND status IN ('proposed','active','paused')''',
            (event['team_id'], event['project_id'], event['visibility'], event['initiator_user_id'], key)).fetchone()
        if existing:
            self._trip(connection, existing, reason, actor_id)
            return existing['id']
        for prior in connection.execute('''SELECT * FROM project_policies WHERE team_id=? AND project_id=?
            AND visibility=? AND authorized_user_id=? AND scope_kind='rule_key' AND scope_key=?
            AND status='tripped' AND cooldown_cleared_at IS NULL''',
            (event['team_id'], event['project_id'], event['visibility'], event['initiator_user_id'], key)):
            return prior['id']
        policy = dict(id=identifier(), team_id=event['team_id'], project_id=event['project_id'],
            visibility=event['visibility'], authorized_user_id=event['initiator_user_id'], scope_kind='rule_key',
            scope_key=key, scope_label=event['subject'], summary='Owner 直通的安全冷却记录', origin='owner_manual',
            status='tripped', trip_reason=reason, tripped_at=self.clock(), created_at=self.clock(), updated_at=self.clock(),
            created_revision=self.store.database.bump_revision(connection))
        self.policies._insert(connection, policy)
        self.policies._audit(connection, policy, actor_id, 'tripped', {'reason': reason})
        return policy['id']

    def trip_related_in_transaction(self, connection, row, reason, actor_id=None):
        source = connection.execute('SELECT * FROM sources WHERE id=?', (row['source_id'],)).fetchone()
        if not source:
            return False
        changed = False
        for policy in connection.execute("SELECT * FROM project_policies WHERE team_id=? AND project_id=? AND visibility=? AND status='active'",
            (row['team_id'], row['project_id'], source['visibility'])).fetchall():
            supporting = connection.execute('SELECT 1 FROM project_policy_evidence WHERE policy_id=? AND review_id=?',
                                             (policy['id'], row['id'])).fetchone()
            same_rule = (policy['authorized_user_id'] == row['initiator_user_id'] and
                         ((policy['scope_kind'] == 'rule_key' and normalize_key(policy['scope_key']) == normalize_key(row['rule_key']))
                          or (policy['scope_kind'] == 'domain' and normalize_key(policy['scope_key']) == normalize_key(row['domain_key']))))
            if supporting or policy['id'] == row['policy_id'] or same_rule:
                changed |= self._trip(connection, policy, reason, actor_id)
        return changed

    def _fallback(self, connection, row, reason, *, trip=False):
        if trip:
            self.trip_related_in_transaction(connection, row, reason)
            if row['policy_id'] is None and row['initiator_user_id'] is not None:
                source = connection.execute('SELECT * FROM sources WHERE id=?', (row['source_id'],)).fetchone()
                if source is not None:
                    self._lock_owner_scope(connection, self._event(row, source), reason)
        changed = connection.execute("UPDATE schedule_reviews SET auto_approval_state='fallback_manual' WHERE id=? AND auto_approval_state='eligible'",
                                     (row['id'],)).rowcount
        if changed:
            self.reviews._audit(connection, row['id'], None, 'auto_approval_fallback', {'reason': reason})
            self.store.database.bump_revision(connection)
        return bool(changed)

    def _identity(self, connection, row, source):
        if row['initiator_user_id'] is None:
            raise StoreError(409, 'unknown_initiator')
        try:
            actor = self.store.actor_by_id(connection, row['initiator_user_id'])
            team, role = self.policies._access(connection, actor, row['project_id'])
        except StoreError:
            raise StoreError(409, 'authorization_lost') from None
        if team != row['team_id'] or (source['visibility'] == 'owners' and role != 'owner'):
            raise StoreError(409, 'authorization_lost')
        if self.reviews._source_initiator(connection, source) != actor['id']:
            raise StoreError(409, 'initiator_provenance_mismatch')
        return actor, role

    def _permission(self, connection, row, source, actor, role, *, pinned=False):
        level = team_autonomy_level(connection, row['team_id'])
        if level == 'manual':
            raise StoreError(409, 'team_manual')
        event = self._event(row, source)
        if self._cooldown(connection, event):
            raise StoreError(409, 'cooldown_locked')
        if pinned and row['policy_id']:
            candidates = connection.execute('SELECT * FROM project_policies WHERE id=?', (row['policy_id'],)).fetchall()
        elif pinned:
            candidates = []
        else:
            candidates = connection.execute("SELECT * FROM project_policies WHERE team_id=? AND project_id=? AND visibility=? AND status='active' ORDER BY id",
                (row['team_id'], row['project_id'], source['visibility'])).fetchall()
        for policy in candidates:
            if not evaluate_policy_match(dict(policy), event)[0]:
                continue
            live, reason = self.policies.is_policy_live_in_transaction(connection, policy)
            if policy['status'] == 'active' and live:
                if self._cooldown(connection, event):
                    raise StoreError(409, 'cooldown_locked')
                return policy['id']
            if not live:
                self._trip(connection, policy, reason)
            if pinned:
                raise StoreError(409, 'policy_not_live')
        if pinned and row['policy_id']:
            raise StoreError(409, 'policy_not_live')
        if level == 'full_access' and role == 'owner' and not self._cooldown(connection, event):
            return None
        raise StoreError(409, 'no_active_policy')

    def _checks(self, connection, row, source, *, pinned):
        if not bot_automation_enabled():
            raise StoreError(409, 'automation_disabled')
        if row['status'] != 'pending':
            raise StoreError(409, 'review_not_pending')
        actor, role = self._identity(connection, row, source)
        # Publication executes as the initiator. Every evidence source must be readable
        # by this actor AND share the same authenticated initiator (closing multi-speaker bypasses).
        self.reviews._read(connection, actor, row['id'])
        for ref in connection.execute('SELECT source_id FROM schedule_review_evidence WHERE review_id=?', (row['id'],)):
            ev_source = self.store._source(connection, actor, ref['source_id'])
            if self.reviews._source_initiator(connection, ev_source) != actor['id']:
                raise StoreError(409, 'multi_speaker_evidence')
        if self.policies._read_review(connection, row, source['visibility'], actor) is None:
            raise StoreError(409, 'evidence_invalid')
        if connection.execute('SELECT 1 FROM schedule_votes WHERE review_id=? AND vote=-1', (row['id'],)).fetchone():
            raise StoreError(409, 'member_opposed')
        if self.policies._reconsidered(connection, row['id']):
            raise StoreError(409, 'review_reconsidered')
        latest = self.reviews._latest_publication(connection, row['project_id'], row['rule_key'])
        if row['base_version_id'] != (latest['version_id'] if latest else None):
            raise StoreError(409, 'stale_review_base')
        impacts = self.impact_warnings_in_transaction(connection, actor, row, source)
        if impacts:
            raise StoreError(409, 'blast_radius_blocked')
        policy_id = self._permission(connection, row, source, actor, role, pinned=pinned)
        return actor, policy_id

    def evaluate_review_admission_in_transaction(self, connection, review_id, *, evidence_source_ids=None):
        if not bot_automation_enabled():
            return
        row = connection.execute('SELECT * FROM schedule_reviews WHERE id=?', (review_id,)).fetchone()
        if row is None or row['status'] != 'pending':
            return
        source = connection.execute('SELECT * FROM sources WHERE id=?', (row['source_id'],)).fetchone()
        if source is None:
            return
        if row['auto_approval_state'] == 'fallback_manual':
            # A downgraded review requires human action; retries/duplicate evidence
            # must not silently reverse a previous safety decision.
            return
        try:
            actor, policy_id = self._checks(connection, row, source, pinned=False)
            for sid in evidence_source_ids or []:
                # Check IDs against the review's stored closure, never model-authored identity fields.
                if sid != row['source_id'] and not connection.execute('''SELECT 1 FROM schedule_review_evidence
                    WHERE review_id=? AND source_id=? UNION SELECT 1 FROM schedule_review_dependencies
                    WHERE review_id=? AND source_id=?''', (review_id, sid, review_id, sid)).fetchone():
                    raise StoreError(409, 'evidence_not_attested')
        except StoreError as error:
            if error.code == 'blast_radius_blocked':
                actor = self.store.actor_by_id(connection, row['initiator_user_id'])
                impacts = self.impact_warnings_in_transaction(connection, actor, row, source)
                connection.execute("UPDATE schedule_reviews SET auto_approval_state='fallback_manual' WHERE id=?", (review_id,))
                self.reviews._audit(connection, review_id, None, 'blast_radius_blocked', {'impact_warnings': impacts})
            else:
                self._fallback(connection, row, error.code)
            return
        if row['auto_approval_state'] != 'eligible' or row['policy_id'] != policy_id:
            connection.execute("UPDATE schedule_reviews SET auto_approval_state='eligible',policy_id=? WHERE id=?", (policy_id, review_id))
            self.reviews._audit(connection, review_id, actor['id'], 'auto_approval_eligible', {'policy_id': policy_id})
            self.store.database.bump_revision(connection)

    def _notify(self, connection, row):
        for member in connection.execute('SELECT user_id FROM memberships WHERE project_id=?', (row['project_id'],)).fetchall():
            try:
                actor = self.store.actor_by_id(connection, member['user_id'])
                self.reviews._read(connection, actor, row['id'])
            except StoreError:
                continue
            connection.execute('INSERT OR IGNORE INTO schedule_notices VALUES (?,?,?)', (row['id'], actor['id'], self.clock()))

    def reconcile_in_transaction(self, connection, *, force=False):
        if not bot_automation_enabled():
            if connection.execute('SELECT 1 FROM autonomy_reconcile_queue LIMIT 1').fetchone():
                connection.execute('DELETE FROM autonomy_reconcile_queue')
            return
        if force:
            scopes = {'all'}
        else:
            rows = connection.execute('SELECT DISTINCT scope_key FROM autonomy_reconcile_queue').fetchall()
            if not rows:
                return
            scopes = {r['scope_key'] for r in rows}
        connection.execute('DELETE FROM autonomy_reconcile_queue')
        if 'all' in scopes:
            active_policies = connection.execute("SELECT * FROM project_policies WHERE status='active'").fetchall()
            eligible_reviews = connection.execute(
                "SELECT * FROM schedule_reviews WHERE status='pending' AND auto_approval_state='eligible'"
            ).fetchall()
            opposed_pending = connection.execute(
                """SELECT r.*, MAX(v.updated_at) AS opposed_at
                FROM schedule_reviews r JOIN schedule_votes v ON v.review_id=r.id
                WHERE r.status='pending' AND v.vote=-1 GROUP BY r.id"""
            ).fetchall()
        else:
            placeholders = ','.join('?' for _ in scopes)
            scope_args = tuple(sorted(scopes))
            active_policies = connection.execute(
                f"SELECT * FROM project_policies WHERE status='active' AND project_id IN ({placeholders})",
                scope_args,
            ).fetchall()
            eligible_reviews = connection.execute(
                f"SELECT * FROM schedule_reviews WHERE status='pending' AND auto_approval_state='eligible' AND project_id IN ({placeholders})",
                scope_args,
            ).fetchall()
            opposed_pending = connection.execute(
                f"""SELECT r.*, MAX(v.updated_at) AS opposed_at
                FROM schedule_reviews r JOIN schedule_votes v ON v.review_id=r.id
                WHERE r.status='pending' AND v.vote=-1 AND r.project_id IN ({placeholders}) GROUP BY r.id""",
                scope_args,
            ).fetchall()
        if not active_policies and not eligible_reviews:
            return
        changed = False
        for policy in active_policies:
            live, reason = self.policies.is_policy_live_in_transaction(connection, policy)
            if not live:
                changed |= self._trip(connection, policy, reason)
        if active_policies and opposed_pending:
            for opposed in opposed_pending:
                source = connection.execute('SELECT * FROM sources WHERE id=?', (opposed['source_id'],)).fetchone()
                if source is None:
                    continue
                for policy in connection.execute(
                    "SELECT * FROM project_policies WHERE team_id=? AND project_id=? AND visibility=? AND status='active'",
                    (opposed['team_id'], opposed['project_id'], source['visibility']),
                ).fetchall():
                    if opposed['opposed_at'] < (policy['approved_at'] or policy['created_at']):
                        continue
                    same_rule = (
                        policy['authorized_user_id'] == opposed['initiator_user_id']
                        and (
                            (policy['scope_kind'] == 'rule_key' and normalize_key(policy['scope_key']) == normalize_key(opposed['rule_key']))
                            or (policy['scope_kind'] == 'domain' and normalize_key(policy['scope_key']) == normalize_key(opposed['domain_key']))
                        )
                    )
                    if policy['id'] == opposed['policy_id'] or same_rule:
                        changed |= self._trip(connection, policy, 'member_opposed')
        for row in eligible_reviews:
            source = connection.execute('SELECT * FROM sources WHERE id=?', (row['source_id'],)).fetchone()
            try:
                if source is None:
                    raise StoreError(409, 'evidence_invalid')
                self._checks(connection, row, source, pinned=True)
            except StoreError as error:
                changed |= self._fallback(
                    connection, row, error.code,
                    trip=error.code not in ('stale_review_base', 'blast_radius_blocked', 'team_manual'),
                )
        if changed:
            self.store.cache.invalidate()

    def fallback_team_in_transaction(self, connection, team_id, reason):
        """Downgrade pending eligible reviews when switching a team to manual without destroying active policies."""
        if not bot_automation_enabled():
            return
        for row in connection.execute(
            "SELECT * FROM schedule_reviews WHERE team_id=? AND status='pending' AND auto_approval_state='eligible'",
            (team_id,),
        ).fetchall():
            self._fallback(connection, row, reason, trip=False)

    def trip_team_in_transaction(self, connection, team_id, reason, actor_id=None):
        if not bot_automation_enabled():
            return
        for policy in connection.execute("SELECT * FROM project_policies WHERE team_id=? AND status='active'", (team_id,)).fetchall():
            self._trip(connection, policy, reason, actor_id)

    def execute_auto_approvals_next(self) -> bool:
        if not bot_automation_enabled():
            return False
        with self.store.database.connect() as connection:
            has_work = (
                connection.execute('SELECT 1 FROM autonomy_reconcile_queue LIMIT 1').fetchone() is not None
                or connection.execute(
                    "SELECT 1 FROM schedule_reviews WHERE status='pending' AND auto_approval_state='eligible' LIMIT 1"
                ).fetchone() is not None
            )
            if not has_work:
                active_policies = connection.execute(
                    "SELECT * FROM project_policies WHERE status='active'"
                ).fetchall()
                if active_policies:
                    has_work = any(
                        not self.policies.is_policy_live_in_transaction(connection, policy)[0]
                        for policy in active_policies
                    )
        if not has_work:
            return False
        with self.store.database.connect(write=True) as connection:
            self.reconcile_in_transaction(connection, force=True)
            row = connection.execute('''SELECT r.* FROM schedule_reviews r JOIN schedule_review_publications p ON p.review_id=r.id
                JOIN sources s ON s.id=p.source_id WHERE r.status='pending' AND r.auto_approval_state='eligible'
                AND s.status='ready' AND EXISTS (SELECT 1 FROM qa_index WHERE source_id=s.id)
                AND EXISTS (SELECT 1 FROM qa_chunks WHERE source_id=s.id) ORDER BY r.queued_at,r.id LIMIT 1''').fetchone()
            if row is None:
                return False
            connection.execute('SAVEPOINT auto_publish')
            try:
                source = connection.execute('SELECT * FROM sources WHERE id=?', (row['source_id'],)).fetchone()
                actor, policy_id = self._checks(connection, row, source, pinned=True)
                self.reviews._publish(connection, actor, row, source)
                connection.execute("UPDATE schedule_reviews SET approval_mode='auto_policy',auto_approval_state='approved' WHERE id=?", (row['id'],))
                self.reviews._audit(connection, row['id'], actor['id'], 'auto_approved', {'policy_id': policy_id})
                if policy_id:
                    connection.execute('UPDATE project_policies SET auto_approved_count=auto_approved_count+1,updated_at=? WHERE id=?',
                                       (self.clock(), policy_id))
                self._notify(connection, row)
            except Exception as error:
                connection.execute('ROLLBACK TO auto_publish')
                non_tripping = isinstance(error, StoreError) and error.code in ('stale_review_base', 'blast_radius_blocked', 'team_manual')
                self._fallback(connection, row, error.code if isinstance(error, StoreError) else 'auto_publish_failed', trip=not non_tripping)
                if not isinstance(error, StoreError):
                    logging.getLogger(__name__).exception('Automatic approval failed; retained manual review %s', row['id'])
            finally:
                connection.execute('RELEASE auto_publish')
        self.store.cache.invalidate()
        return True

    def post_approval_conflicts_in_transaction(self, connection, actor, row, source):
        if not bot_automation_enabled() or not team_memory_enabled(connection, row['team_id']):
            return []
        result = []
        for conflict in connection.execute('''SELECT c.* FROM memory_conflicts c JOIN memory_edges e ON e.id=c.trigger_edge_id
            WHERE e.review_id=? AND c.team_id=? AND c.project_id=? AND c.visibility=? AND c.status='open'
            AND c.conflict_kind IN ('dependency_impact','direct_override') ORDER BY c.id''',
            (row['id'], row['team_id'], row['project_id'], source['visibility'])):
            if self.memory._conflict_visible(connection, actor['id'], conflict) is not None:
                result.append(dict(id=conflict['id'], source_id=conflict['affected_source_id'],
                    summary=conflict['summary'], conflict_kind=conflict['conflict_kind'], hop_distance=conflict['hop_distance']))
        return result

    def notify_post_approval_conflicts_in_transaction(self, connection, actor, review_id):
        if not bot_automation_enabled():
            return
        row, source = self.reviews._read(connection, actor, review_id)
        if self.post_approval_conflicts_in_transaction(connection, actor, row, source):
            self._notify(connection, row)

    def dispute_auto_review(self, actor, review_id, *, reason):
        with self.store.database.connect(write=True) as connection:
            row, source = self.reviews._read(connection, actor, review_id)
            if row['status'] != 'approved' or row['approval_mode'] != 'auto_policy':
                raise StoreError(409, 'review_not_auto_approved')
            if connection.execute('SELECT 1 FROM schedule_review_disputes WHERE review_id=?', (review_id,)).fetchone():
                raise StoreError(409, 'already_disputed')
            reason = reason.strip() if isinstance(reason, str) else ''
            if not reason or len(reason) > 1200:
                raise StoreError(422, 'invalid_dispute_reason')
            connection.execute('''INSERT INTO schedule_review_disputes
                (review_id,version_id,project_id,policy_id,disputed_by,reason,disputed_at) VALUES (?,?,?,?,?,?,?)''',
                (review_id, row['version_id'], row['project_id'], row['policy_id'], actor['id'], reason, self.clock()))
            event = self._event(row, source)
            if row['policy_id']:
                policy = connection.execute('SELECT * FROM project_policies WHERE id=?', (row['policy_id'],)).fetchone()
                # Explicit dispute re-locks even a previously paused/revoked strategy.
                connection.execute("UPDATE project_policies SET status='tripped',trip_reason='member_disputed',tripped_at=?,cooldown_cleared_at=NULL,updated_at=? WHERE id=?",
                                   (self.clock(), self.clock(), row['policy_id']))
                self.policies._audit(connection, policy, actor['id'], 'tripped', {'reason': 'member_disputed'})
            else:
                self._lock_owner_scope(connection, event, 'member_disputed', actor['id'])
            connection.execute('UPDATE schedule_reviews SET disputed_at=?,disputed_by=?,dispute_reason=? WHERE id=?',
                               (self.clock(), actor['id'], reason, review_id))
            dependencies = {r['source_id']: r['source_digest'] for r in connection.execute(
                'SELECT * FROM schedule_review_dependencies WHERE review_id=?', (review_id,))}
            replacement = connection.execute('''SELECT r.id FROM schedule_reviews r WHERE r.source_id=? AND r.source_digest=?
                AND r.statement=? AND r.quote=? AND r.subject=? AND r.rule_key=? AND r.status='pending'
                AND NOT EXISTS (SELECT 1 FROM schedule_review_relations linked
                    WHERE linked.review_id=r.id AND linked.reconsiders_id!=?) ORDER BY r.queued_at,r.id LIMIT 1''',
                (*tuple(row[k] for k in ('source_id', 'source_digest', 'statement', 'quote', 'subject', 'rule_key')), review_id)).fetchone()
            if replacement is None:
                new = self.reviews.create_in_transaction(connection, actor, row['team_id'], row['source_id'],
                    {k: row[k] for k in ('statement', 'quote', 'subject', 'rule_key')},
                    dependencies=dependencies, reconsideration_of=review_id)
                for evidence in connection.execute('SELECT * FROM schedule_review_evidence WHERE review_id=?', (review_id,)).fetchall():
                    if evidence['source_id'] != row['source_id']:
                        self.reviews.append_evidence(connection, actor, new, evidence['source_id'], evidence['quote'])
            else:
                new = replacement['id']
                # Reuse must preserve the entire old provenance closure too.
                for sid, digest in dependencies.items():
                    evidence = self.store._source(connection, actor, sid)
                    if evidence['digest'] != digest or evidence['status'] != 'ready':
                        raise StoreError(409, 'write_context_changed')
                    connection.execute('INSERT OR IGNORE INTO schedule_review_dependencies VALUES (?,?,?)', (new, sid, digest))
                for evidence in connection.execute('SELECT * FROM schedule_review_evidence WHERE review_id=?', (review_id,)).fetchall():
                    if evidence['source_id'] != row['source_id']:
                        self.reviews.append_evidence(connection, actor, new, evidence['source_id'], evidence['quote'])
            connection.execute('INSERT OR IGNORE INTO schedule_review_relations VALUES (?,?)', (new, review_id))
            latest = self.reviews._latest_publication(connection, row['project_id'], row['rule_key'])
            connection.execute("UPDATE schedule_reviews SET auto_approval_state='fallback_manual',policy_id=NULL,domain_key=?,base_version_id=? WHERE id=?",
                               (row['domain_key'], latest['version_id'] if latest else None, new))
            connection.execute('INSERT INTO schedule_votes VALUES (?,?,-1,?) ON CONFLICT(review_id,user_id) DO UPDATE SET vote=-1,updated_at=excluded.updated_at',
                               (new, actor['id'], self.clock()))
            self.reviews._audit(connection, new, actor['id'], 'vote', {'vote': 'oppose', 'origin': 'dispute'})
            connection.execute('UPDATE schedule_review_disputes SET replacement_review_id=? WHERE review_id=?', (new, review_id))
            self.reviews._audit(connection, review_id, actor['id'], 'disputed', {'reason': reason, 'replacement_review_id': new})
            self._notify(connection, connection.execute('SELECT * FROM schedule_reviews WHERE id=?', (new,)).fetchone())
            self.store.database.bump_revision(connection)
        self.store.cache.invalidate()
        return {'review_id': review_id, 'replacement_review_id': new}
