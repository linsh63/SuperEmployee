"""Transactional write admission with bounded chat topic state machine and single-source fallback."""
from collections import defaultdict
import json
import os
from time import time

from pydantic import ValidationError

from harness.backend.knowledge import active_version, iso_time
from harness.backend.store import StoreError, identifier
from harness.qa.chunking import chunk_document
from .admission import Assessment, Claim, PROMPT_VERSION, WRITE_PROMPT, aggregate, fingerprint, identity, validate_assessment
from .context import collect_context, expand_source_dependencies
from .intake import enqueue_source
from .reviews import ReviewService
from .reply_context import load_replies
from .windows import ChatWindows, RESERVED_RETRY
from . import baseline
from . import chat_topics
from . import layered


VALID_MODES = {'baseline', 'three_way', 'layered', 'topic_state_machine'}


class WritingService:
    def __init__(
        self,
        store,
        model,
        *,
        clock=time,
        admission_mode=None,
        chat_debounce_seconds=None,
        chat_max_wait_seconds=None,
        chat_max_window_messages=None,
        chat_topic_ttl_seconds=None,
    ):
        self.store, self.model, self.clock = store, model, clock
        self.admission_mode = (
            admission_mode
            if admission_mode is not None
            else os.environ.get('HARNESS_WRITE_ADMISSION_MODE', 'baseline')
        )
        if self.admission_mode not in VALID_MODES:
            raise ValueError('Unknown write admission mode')
        self.chat_debounce_seconds = (
            float(chat_debounce_seconds)
            if chat_debounce_seconds is not None
            else float(os.environ.get('HARNESS_CHAT_DEBOUNCE_SECONDS', '90'))
        )
        self.chat_max_wait_seconds = (
            float(chat_max_wait_seconds)
            if chat_max_wait_seconds is not None
            else float(os.environ.get('HARNESS_CHAT_MAX_WAIT_SECONDS', '300'))
        )
        self.chat_max_window_messages = (
            int(chat_max_window_messages)
            if chat_max_window_messages is not None
            else int(os.environ.get('HARNESS_CHAT_MAX_WINDOW_MESSAGES', '12'))
        )
        self.chat_topic_ttl_seconds = (
            float(chat_topic_ttl_seconds)
            if chat_topic_ttl_seconds is not None
            else float(os.environ.get('HARNESS_CHAT_TOPIC_TTL_SECONDS', str(int(chat_topics.DEFAULT_TOPIC_TTL_SECONDS))))
        )
        self.reviews = ReviewService(store, clock=clock)
        self.windows = ChatWindows(store,self.reviews,lambda:self.clock())

    def _admit_automation(self, connection, review_id, *, evidence_source_ids=None):
        from harness.autonomy.gate import bot_automation_enabled, gate_for
        if bot_automation_enabled():
            gate_for(self.store, self.reviews).evaluate_review_admission_in_transaction(
                connection, review_id, evidence_source_ids=evidence_source_ids,
            )

    def submit(self, actor, source_id):
        with self.store.database.connect(write=True) as connection:
            self.store._source(connection, actor, source_id)
            enqueue_source(connection, source_id)
            if connection.execute('SELECT 1 FROM write_intakes WHERE source_id=?', (source_id,)).fetchone() is None:
                raise StoreError(422, 'team_source_required')
        return self.status(actor, source_id)

    def _dependencies(self, connection, actor, source_id):
        for dep in connection.execute('SELECT * FROM write_context_dependencies WHERE source_id=?', (source_id,)):
            source = self.store._source(connection, actor, dep['dependency_id'])
            if source['status'] != 'ready' or source['digest'] != dep['dependency_digest']:
                raise StoreError(404, 'not_found')

    def status(self, actor, source_id):
        with self.store.database.connect() as connection:
            self.store._source(connection, actor, source_id)
            row = connection.execute('SELECT * FROM write_intakes WHERE source_id=?', (source_id,)).fetchone()
            if row is None:
                raise StoreError(404, 'not_found')
            self._dependencies(connection, actor, source_id)
            result = json.loads(row['result'] or '{}') if row['status'] == 'completed' else {}
            saved=json.loads(row['result'] or '{}')
            attempt=connection.execute('''SELECT a.id FROM chat_topic_attempts a JOIN json_each(a.sources_json) entry
                WHERE json_extract(entry.value,'$.source_id')=? AND json_extract(entry.value,'$.attempts')=?
                ORDER BY a.started_at DESC,a.id DESC LIMIT 1''',(source_id,row['attempts'])).fetchone()
            return {
                **{key: row[key] for key in ('source_id', 'project_id', 'status', 'attempts', 'error', 'queued_at', 'completed_at')},
                'admission': result.get('admission'),
                'missing_context': result.get('missing_context', []),
                'units': result.get('units', []),
                'review_ids': result.get('review_ids', []),
                'candidate_count': result.get('candidate_count', 0),
                'state_requests': result.get('state_requests', []),
                'context_state': 'waiting' if result.get('missing_context') else None,
                'prompt_version': result.get('prompt_version'),
                'admission_mode': 'topic_state_machine' if attempt else saved.get('admission_mode'),
                'window_id': attempt['id'] if attempt else saved.get('window_id'),
            }

    def retry(self, actor, source_id):
        return self._requeue(actor, source_id, context_only=False)

    def recheck(self, actor, source_id):
        return self._requeue(actor, source_id, context_only=True)

    def _requeue(self, actor, source_id, *, context_only):
        with self.store.database.connect(write=True) as connection:
            source = self.store._source(connection, actor, source_id)
            self._expire_leases(connection)
            row = connection.execute('SELECT * FROM write_intakes WHERE source_id=?', (source_id,)).fetchone()
            failed_window=self.windows.failed_for_source(connection,source_id,row['attempts']) if row and not context_only else None
            if failed_window:
                response=self.windows.retry_in_transaction(connection,actor,failed_window['id'])
                return {'source_id':source_id,'status':response['status'],'window_id':failed_window['id']}
            waiting = row and row['status'] == 'completed' and json.loads(row['result'] or '{}').get('missing_context')
            if row is None or (not waiting if context_only else row['status'] != 'failed'):
                raise StoreError(409, 'write_not_waiting_context' if context_only else 'write_not_failed')
            if source['digest'] != row['source_digest']:
                raise StoreError(409, 'write_source_changed')
            connection.execute(
                "UPDATE write_intakes SET status='queued',actor_id=?,error=NULL WHERE source_id=?",
                (actor['id'], source_id),
            )
        return {'source_id': source_id, 'status': 'queued'}

    def _expire_leases(self, connection):
        recovered=self.windows.expire(connection)
        legacy=connection.execute(
            """UPDATE write_intakes SET status='failed',error='write_lease_expired',
                lease_token=NULL,lease_until=NULL WHERE status='running' AND lease_until<=?""",
            (self.clock(),),
        ).rowcount
        connection.execute('DELETE FROM chat_topic_leases WHERE lease_until<=?',(self.clock(),))
        return recovered+legacy

    def _claim(self, *, exclude_chat_rooms=False):
        with self.store.database.connect(write=True) as connection:
            self._expire_leases(connection)
            chat_filter = (
                """AND NOT EXISTS (
                    SELECT 1 FROM source_projections sp
                    JOIN segments seg ON seg.id = sp.segment_id
                    JOIN room_messages rm ON rm.container_id = seg.container_id
                    WHERE sp.source_id = w.source_id AND sp.retired = 0
                )"""
                if exclude_chat_rooms
                else ""
            )
            row = connection.execute(
                f"""UPDATE write_intakes SET status='running',attempts=attempts+1,
                lease_token=?,lease_until=? WHERE source_id=(SELECT w.source_id FROM write_intakes w
                JOIN sources s ON s.id=w.source_id WHERE w.status='queued' AND s.status='ready'
                AND NOT {RESERVED_RETRY}
                {chat_filter}
                ORDER BY w.queued_at,w.source_id LIMIT 1) RETURNING *""",
                (identifier(), self.clock() + 300),
            ).fetchone()
            return dict(row) if row else None

    def _claim_chat_window(self):
        with self.store.database.connect(write=True) as connection:
            self._expire_leases(connection)
            now = self.clock()
            rows = connection.execute(
                """SELECT w.source_id, w.team_id, w.project_id, w.source_digest, w.actor_id,
                          w.queued_at, w.attempts, w.result, s.visibility,
                          rm.room_id, rm.actor_id AS speaker_id, rm.event_id, rm.rowid AS room_seq,
                          COALESCE(p.occurred_at, w.queued_at) AS occurred_at,
                          u.email AS speaker_email
                   FROM write_intakes w
                   JOIN sources s ON s.id = w.source_id
                   JOIN source_projections sp ON sp.source_id = w.source_id AND sp.retired = 0
                   JOIN segments seg ON seg.id = sp.segment_id
                   JOIN room_messages rm ON rm.container_id = seg.container_id
                   JOIN users u ON u.id = rm.actor_id
                   LEFT JOIN container_record_provenance p
                       ON p.container_id = seg.container_id AND p.record_id = rm.event_id
                   WHERE w.status = 'queued' AND s.status = 'ready'
                   ORDER BY occurred_at ASC, rm.rowid ASC, w.queued_at ASC, w.source_id ASC"""
            ).fetchall()
            if not rows:
                return None

            grouped = defaultdict(list)
            for r in rows:
                key = (r['team_id'], r['project_id'], r['room_id'], r['visibility'])
                grouped[key].append(dict(r))

            chosen = None
            chosen_oldest = None
            chosen_retry=None
            for key, grp in grouped.items():
                scope=chat_topics.scope_key(*key)
                if connection.execute('SELECT 1 FROM chat_topic_leases WHERE scope_key=? AND lease_until>?',(scope,now)).fetchone():
                    continue
                # Also fence in-flight tasks created before scope leases were introduced.
                if connection.execute('''SELECT 1 FROM write_intakes w JOIN sources s ON s.id=w.source_id
                    JOIN source_projections sp ON sp.source_id=s.id JOIN segments g ON g.id=sp.segment_id
                    JOIN room_messages rm ON rm.container_id=g.container_id
                    WHERE w.status='running' AND w.lease_until>? AND w.team_id=? AND w.project_id=?
                    AND rm.room_id=? AND s.visibility=? LIMIT 1''',(now,*key)).fetchone():
                    continue
                oldest = min(item['queued_at'] for item in grp)
                reservation=self.windows.reservation(connection,scope)
                if reservation:
                    entries=json.loads(reservation['sources_json'])
                    by_id={item['source_id']:item for item in grp}
                    if any(entry['source_id'] not in by_id for entry in entries):continue
                    grp=[by_id[entry['source_id']] for entry in entries]
                    oldest=reservation['requested_at']
                newest = max(item['queued_at'] for item in grp)
                tail=connection.execute('''SELECT MAX(c.created_at) FROM room_messages rm
                    JOIN containers c ON c.id=rm.container_id JOIN container_projects cp ON cp.container_id=c.id
                    WHERE rm.room_id=? AND cp.project_id=?''',(key[2],key[1])).fetchone()[0]
                pending_tail=connection.execute('''SELECT MAX(w.queued_at) FROM write_intakes w JOIN sources s ON s.id=w.source_id
                    JOIN source_projections sp ON sp.source_id=s.id JOIN segments g ON g.id=sp.segment_id
                    JOIN room_messages rm ON rm.container_id=g.container_id
                    WHERE rm.room_id=? AND w.project_id=? AND s.visibility=? AND w.status IN ('queued','running')''',
                    (key[2],key[1],key[3])).fetchone()[0]
                newest=max(newest,tail or newest,pending_tail or newest)
                ready = reservation is not None or (
                    (now - newest) >= self.chat_debounce_seconds
                    or (now - oldest) >= self.chat_max_wait_seconds
                    or len(grp) >= self.chat_max_window_messages
                )
                if not ready:
                    continue
                if chosen is None or (oldest, key) < (chosen_oldest, chosen[0]):
                    chosen = (key, grp if reservation else grp[: self.chat_max_window_messages])
                    chosen_oldest = oldest
                    chosen_retry=reservation['id'] if reservation else None

            if chosen is None:
                return None

            (team_id, project_id, room_id, visibility), batch = chosen
            lease_token = identifier()
            lease_until = now + 300
            connection.execute('INSERT INTO chat_topic_leases VALUES (?,?,?)',
                (chat_topics.scope_key(team_id,project_id,room_id,visibility),lease_token,lease_until))
            claimed_jobs = []
            for item in batch:
                updated = connection.execute(
                    """UPDATE write_intakes SET status='running',attempts=attempts+1,
                       lease_token=?,lease_until=? WHERE source_id=? AND status='queued' RETURNING *""",
                    (lease_token, lease_until, item['source_id']),
                ).fetchone()
                if updated is None:
                    continue
                merged = dict(updated)
                merged.update(
                    visibility=item['visibility'],
                    room_id=item['room_id'],
                    speaker_id=item['speaker_id'],
                    event_id=item['event_id'],
                    occurred_at=item['occurred_at'],
                    speaker_email=item['speaker_email'],
                )
                claimed_jobs.append(merged)
            if not claimed_jobs:
                return None
            window = {
                'scope_key': chat_topics.scope_key(team_id, project_id, room_id, visibility),
                'team_id': team_id,
                'project_id': project_id,
                'room_id': room_id,
                'visibility': visibility,
                'lease_token': lease_token,
                'jobs': claimed_jobs,
            }
            window['window_id']=self.windows.record(connection,window,chosen_retry)
            return window

    def _renew_chat_window(self, window):
        with self.store.database.connect(write=True) as connection:
            now=self.clock()
            held=connection.execute('''SELECT 1 FROM chat_topic_leases WHERE scope_key=? AND lease_token=? AND lease_until>?''',
                (window['scope_key'],window['lease_token'],now)).fetchone()
            if not held:raise StoreError(409,'write_lease_expired')
            for job in window['jobs']:
                changed=connection.execute('''UPDATE write_intakes SET lease_until=? WHERE source_id=?
                    AND status='running' AND lease_token=? AND lease_until>?''',
                    (now+300,job['source_id'],window['lease_token'],now)).rowcount
                if not changed:raise StoreError(409,'write_lease_expired')
            connection.execute('UPDATE chat_topic_leases SET lease_until=? WHERE scope_key=? AND lease_token=?',
                (now+300,window['scope_key'],window['lease_token']))

    def _read(self, connection, job):
        actor = self.store.actor_by_id(connection, job['actor_id'])
        source = self.reviews._source(connection, actor, job['team_id'], job['source_id'])
        if source['digest'] != job['source_digest']:
            raise StoreError(409, 'write_source_changed')
        return actor, source, self.store.blobs.path(source['digest']).read_text(encoding='utf-8')

    def _existing(self, connection, actor, project_id, statement, source_visibility):
        for row in connection.execute(
            "SELECT id,statement FROM schedule_reviews WHERE project_id=? AND status='pending' ORDER BY queued_at,id",
            (project_id,),
        ):
            if identity(row['statement']) != identity(statement):
                continue
            try:
                review, original = self.reviews._read(connection, actor, row['id'])
                if original['visibility'] == source_visibility:
                    return review['id']
            except StoreError:
                continue
        return None

    def _collect_rule_catalog(
        self,
        connection,
        actor,
        project_id: str,
        visibility: str,
        query_text: str,
        *,
        now: float,
        limit: int = 12,
        query_limit: int = 12,
        supplement_recent: int = 0,
        exclude_source_id: str | None = None,
        existing_deps: dict[str, str] | None = None,
        max_deps: int = 24,
    ) -> tuple[list[dict], dict[str, str]]:
        """Retrieve relevant active published rules with full provenance closure in exact (project_id, visibility)."""
        from harness.operating_memory.catalog import CanonicalCatalog

        catalog = CanonicalCatalog(self.store, clock=self.clock)
        snap = (self.store.database.revision(connection), now)
        candidates: list[dict] = []
        seen_keys: set[str] = set()
        if (query_text or "").strip():
            for row in catalog.search_rules(
                connection, actor, project_id, visibility, query_text, limit=query_limit, snapshot=snap
            ):
                if row['rule_key'] not in seen_keys:
                    seen_keys.add(row['rule_key'])
                    candidates.append(row)
        if supplement_recent > 0 and len(candidates) < limit:
            recent = catalog.search_rules(
                connection, actor, project_id, visibility, '', limit=max(limit, supplement_recent), snapshot=snap
            )
            added_recent = 0
            for row in recent:
                if row['rule_key'] in seen_keys:
                    continue
                seen_keys.add(row['rule_key'])
                candidates.append(row)
                added_recent += 1
                if len(candidates) >= limit or added_recent >= supplement_recent:
                    break

        supplied: list[dict] = []
        used_deps: dict[str, str] = {}
        base_deps = dict(existing_deps or {})
        for row in candidates:
            if exclude_source_id and row['source_id'] == exclude_source_id:
                continue
            try:
                entry = self.store._source(connection, actor, row['source_id'])
            except StoreError:
                continue
            if (
                entry['status'] != 'ready'
                or entry['project_id'] != project_id
                or entry['visibility'] != visibility
            ):
                continue
            try:
                expanded = expand_source_dependencies(
                    self.store,
                    connection,
                    actor,
                    project_id,
                    visibility,
                    {entry['id']: entry['digest']},
                    limit=max_deps,
                )
            except StoreError as error:
                if error.status == 404 or error.code == 'write_context_scope_too_large':
                    continue
                raise
            if exclude_source_id:
                expanded.pop(exclude_source_id, None)
            combined = {**base_deps, **used_deps}
            if any(sid in combined and combined[sid] != digest for sid, digest in expanded.items()):
                raise StoreError(409, 'write_context_changed')
            if len(combined | expanded) > max_deps:
                continue
            statement = (row.get('statement') or '').strip()
            if not statement:
                continue
            supplied.append({
                'id': row['version_id'],
                'rule_key': row['rule_key'],
                'subject': row['subject'],
                'statement': statement[:300],
            })
            used_deps.update(expanded)
            if len(supplied) >= limit:
                break
        return supplied, used_deps

    def _load_chat_window_context(self, connection, window):
        now = self.clock()
        project_id = window['project_id']
        visibility = window['visibility']
        jobs = window['jobs']

        new_messages = []
        window_deps = {}
        actor = self.store.actor_by_id(connection,jobs[-1]['actor_id'])
        for job in jobs:
            job_actor, source, body = self._read(connection, {**job,'actor_id':actor['id']})
            speaker = (job.get('speaker_email') or job_actor['email']).split('@')[0]
            new_messages.append(
                {
                    'id': source['id'],
                    'at': iso_time(job['occurred_at']),
                    'speaker': speaker,
                    'text': body,
                    'digest': source['digest'],
                    'container_id': connection.execute('''SELECT g.container_id FROM source_projections sp
                        JOIN segments g ON g.id=sp.segment_id WHERE sp.source_id=?''',(source['id'],)).fetchone()[0],
                    'event_id':job['event_id'],
                }
            )
            window_deps[source['id']] = source['digest']

        reply_messages,reply_deps,reply_requests=load_replies(self.store,connection,actor,window['room_id'],
            project_id,visibility,new_messages)

        proj = connection.execute('SELECT name FROM projects WHERE id=?', (project_id,)).fetchone()
        project_name = proj['name'] if proj else project_id

        def readable(sid, expected_digest=None):
            row = self.store._source(connection, actor, sid)
            if (
                row['status'] != 'ready'
                or row['project_id'] != project_id
                or (visibility == 'project' and row['visibility'] == 'owners')
                or (expected_digest is not None and row['digest'] != expected_digest)
            ):
                raise StoreError(404, 'not_found')
            return row

        board_row = connection.execute(
            'SELECT topics_json FROM chat_topic_boards WHERE scope_key=?', (window['scope_key'],)
        ).fetchone()
        raw_topics = json.loads(board_row['topics_json']) if board_row else []
        board_fingerprint=fingerprint(raw_topics)
        ttl_topics = chat_topics.prune_board(raw_topics, now=now, ttl_seconds=self.chat_topic_ttl_seconds)

        # Fail-closed live ACL pruning: drop any TopicCard whose prior evidence or review became unavailable.
        active_topics = []
        prior_deps = {}
        seen_by_id = {}
        for card in ttl_topics:
            # Pre-fix cards lack rule-context lineage; retain their audit history, not unverified memory.
            if 'context_sources' not in card:continue
            ev_sources = {**(card.get('evidence_sources') or {}),**(card.get('context_sources') or {})}
            valid_card = True
            verified_sources = {}
            for sid, saved_digest in ev_sources.items():
                try:
                    src = readable(sid, saved_digest)
                    verified_sources[sid] = src['digest']
                except StoreError:
                    valid_card = False
                    break
            if not valid_card:
                continue
            if card.get('raised_review_id'):
                try:
                    self.reviews._read(connection, actor, card['raised_review_id'])
                except StoreError:
                    continue
            card_copy = dict(card)
            card_copy['evidence_sources'] = {k:verified_sources[k] for k in (card.get('evidence_sources') or {})}
            active_topics.append(card_copy)
            prior_deps.update(verified_sources)
            for sn in card_copy.get('evidence_snippets') or []:
                sid = sn.get('id')
                if sid and sid in verified_sources:
                    seen_by_id[sid] = {**sn, 'digest': verified_sources[sid]}

        rule_query = '\n'.join(
            [
                *(m['text'] for m in new_messages if m['reply_context_state'] != 'unavailable'),
                *(card.get('subject') or '' for card in active_topics),
            ]
        )[:4000]
        supplied_rules, rule_deps = self._collect_rule_catalog(
            connection,
            actor,
            project_id,
            visibility,
            rule_query,
            now=now,
            limit=16,
            query_limit=12,
            supplement_recent=16,
            max_deps=24,
        )
        existing_rules = [r['statement'] for r in supplied_rules]
        rule_catalog = [
            {'rule_key': r['rule_key'], 'subject': r['subject'], 'statement': r['statement']}
            for r in supplied_rules
        ]
        rule_snapshots = [{'id': r['id'], 'rule_key': r['rule_key']} for r in supplied_rules]

        return {
            'actor': actor,
            'project_name': project_name,
            'existing_rules': existing_rules,
            'rule_catalog': rule_catalog,
            'rule_deps': rule_deps,
            'rule_snapshots': rule_snapshots,
            'active_topics': active_topics,
            'prior_deps': prior_deps,
            'seen_messages': list(seen_by_id.values())+reply_messages,
            'reply_messages':reply_messages,
            'reply_deps':reply_deps,
            'reply_requests':reply_requests,
            'new_messages': new_messages,
            'window_deps': window_deps,
            'board_fingerprint':board_fingerprint,
        }

    def _process_chat_window(self, window):
        jobs = window['jobs']
        lease_token = window['lease_token']
        calls = []
        failure = None
        outcome = None
        next_board = None
        ctx = None
        window_id = window['window_id']

        try:
            self._renew_chat_window(window)
            with self.store.database.connect() as connection:
                ctx = self._load_chat_window_context(connection, window)

            payload = {
                'project_name': ctx['project_name'],
                'existing_rules': ctx['existing_rules'],
                'rule_catalog': ctx['rule_catalog'],
                'active_topics': chat_topics.board_for_prompt(ctx['active_topics']),
                'new_messages': [
                    {k: m[k] for k in ('id', 'at', 'speaker', 'text','thread_id','reply_to_ids')}
                    for m in ctx['new_messages'] if m['reply_context_state']!='unavailable'
                ],
                'reply_context_messages':[{k:m[k] for k in ('id','at','speaker','text','thread_id','reply_to_ids')}
                    for m in ctx['reply_messages']],
            }
            last_err = None
            for attempt in (1, 2):
                self._renew_chat_window(window)
                if not payload['new_messages']:
                    outcome={'action':'needs_context','claims':[],'state_requests':[]}
                    next_board=ctx['active_topics']
                    break
                req_payload = (
                    {**payload, 'previous_validation_error': last_err} if last_err else payload
                )
                raw, usage = self.model.complete_json(
                    'assess_chat_window', chat_topics.STATE_MACHINE_PROMPT, req_payload, max_tokens=2800
                )
                calls.append(usage)
                try:
                    outcome, next_board = chat_topics.apply_topic_step(
                        raw,
                        [m for m in ctx['new_messages'] if m['reply_context_state']!='unavailable'],
                        ctx['active_topics'],
                        ctx['seen_messages'],
                        now=self.clock(),
                        ttl_seconds=self.chat_topic_ttl_seconds,
                    )
                    last_err = None
                    break
                except (ValueError, ValidationError) as err:
                    last_err = str(err)[:240]
                    if attempt == 2:
                        raise err

            if ctx['reply_requests']:
                outcome['state_requests'].extend(ctx['reply_requests'])
                if not outcome['claims']:outcome['action']='needs_context'
            self._renew_chat_window(window)
        except Exception as error:
            if isinstance(error, StoreError):
                failure = error.code
            elif isinstance(error, ValueError) and 'quote' in str(error):
                failure = 'write_quote_invalid'
            else:
                failure = 'write_analysis_failed'

        with self.store.database.connect(write=True) as connection:
            scope_lease=connection.execute('SELECT lease_token,lease_until FROM chat_topic_leases WHERE scope_key=?',(window['scope_key'],)).fetchone()
            if scope_lease is None or scope_lease['lease_token']!=lease_token:
                return True
            if scope_lease['lease_until']<=self.clock():failure='write_lease_expired'
            for job in jobs:
                lease = connection.execute(
                    'SELECT status,lease_token FROM write_intakes WHERE source_id=?', (job['source_id'],)
                ).fetchone()
                if lease is None or lease['status'] != 'running' or lease['lease_token'] != lease_token:
                    connection.execute('DELETE FROM chat_topic_leases WHERE scope_key=? AND lease_token=?',(window['scope_key'],lease_token))
                    return True

            created_review_ids = []
            now = self.clock()
            all_deps = {}
            if failure is None and ctx is not None and outcome is not None and next_board is not None:
                try:
                    connection.execute('SAVEPOINT write_chat_finalize')
                    actor = self.store.actor_by_id(connection, jobs[-1]['actor_id'])
                    current_board=connection.execute('SELECT topics_json FROM chat_topic_boards WHERE scope_key=?',(window['scope_key'],)).fetchone()
                    if fingerprint(json.loads(current_board['topics_json']) if current_board else [])!=ctx['board_fingerprint']:
                        raise StoreError(409,'write_board_changed')
                    all_deps = {**ctx['window_deps'], **ctx['prior_deps'], **ctx['rule_deps'],**ctx['reply_deps']}
                    for sid, expected_digest in all_deps.items():
                        try:
                            current = self.store._source(connection, actor, sid)
                        except StoreError as error:
                            if error.status==404:raise StoreError(409,'write_context_changed') from error
                            raise
                        if current['digest'] != expected_digest or current['status'] != 'ready':
                            raise StoreError(409, 'write_context_changed')
                    active_sql, active_args = active_version('p', (self.store.database.revision(connection), now))
                    for snap in ctx['rule_snapshots']:
                        current = connection.execute(
                            f"""SELECT p.version_id FROM knowledge_publications p
                                WHERE p.project_id=? AND p.rule_key=? AND {active_sql}""",
                            (window['project_id'], snap['rule_key'], *active_args),
                        ).fetchone()
                        if current is None or current['version_id'] != snap['id']:
                            raise StoreError(409, 'write_context_changed')

                    board_by_tid = {card['topic_id']: card for card in next_board}
                    previous_context={c['topic_id']:c.get('context_sources',{}) for c in ctx['active_topics']}
                    for card in next_board:
                        card['context_sources']={**previous_context.get(card['topic_id'],{}),**card.get('context_sources',{}),**ctx['rule_deps']}
                        if len(set(card['context_sources'])|set(card.get('evidence_sources',{})))>chat_topics.MAX_EVIDENCE_SOURCES:
                            raise StoreError(409,'write_context_scope_too_large')
                    for claim in outcome['claims']:
                        primary_sid = claim['quote_msg_id']
                        card = board_by_tid.get(claim['topic_id'])
                        causal_ids = set(claim.get('evidence_msg_ids') or []) | {primary_sid}
                        if card:
                            causal_ids |= set((card.get('evidence_sources') or {}).keys())
                            causal_ids |= set((card.get('context_sources') or {}).keys())
                        else:
                            causal_ids |= set(ctx['prior_deps'])
                        review_deps = {
                            sid: all_deps[sid]
                            for sid in sorted(causal_ids | set(ctx['rule_deps'].keys()))
                            if sid != primary_sid and sid in all_deps
                        }

                        existing = self._existing(
                            connection, actor, window['project_id'], claim['statement'], window['visibility']
                        )
                        if existing:
                            self.reviews.append_evidence(connection, actor, existing, primary_sid, claim['quote'])
                            support_ids = [primary_sid]
                            for sq in claim.get('supporting_quotes') or []:
                                self.reviews.append_evidence(connection, actor, existing, sq['msg_id'], sq['quote'])
                                support_ids.append(sq['msg_id'])
                            self._admit_automation(connection, existing, evidence_source_ids=support_ids)
                            created_review_ids.append(existing)
                            if card is not None:
                                prev_row = connection.execute(
                                    'SELECT rule_key FROM schedule_reviews WHERE id=?', (existing,)
                                ).fetchone()
                                card['raised_review_id'] = existing
                                if prev_row:
                                    card['rule_key'] = prev_row['rule_key']
                            continue

                        supplied_rule_keys = {snap['rule_key'] for snap in ctx['rule_snapshots']}
                        claim_rule_key = (
                            claim.get('rule_key')
                            if claim.get('rule_key') in supplied_rule_keys
                            else None
                        )
                        claim_subject = claim['subject']
                        reconsiders_id = None
                        if claim.get('is_revision') and claim.get('supersedes_review_id'):
                            try:
                                prev_rev, _ = self.reviews._read(connection, actor, claim['supersedes_review_id'])
                                reconsiders_id = prev_rev['id']
                                claim_subject = prev_rev['subject']
                                if prev_rev['status'] == 'approved':
                                    claim_rule_key = prev_rev['rule_key']
                            except StoreError:
                                pass

                        new_id = self.reviews.create_in_transaction(
                            connection,
                            actor,
                            window['team_id'],
                            primary_sid,
                            {
                                'statement': claim['statement'],
                                'subject': claim_subject,
                                'rule_key': claim_rule_key,
                                'quote': claim['quote'],
                            },
                            dependencies=review_deps,
                        )
                        if reconsiders_id and new_id != reconsiders_id:
                            connection.execute(
                                'INSERT OR IGNORE INTO schedule_review_relations VALUES (?,?)',
                                (new_id, reconsiders_id),
                            )
                        support_ids = [primary_sid]
                        for sq in claim.get('supporting_quotes') or []:
                            self.reviews.append_evidence(connection, actor, new_id, sq['msg_id'], sq['quote'])
                            support_ids.append(sq['msg_id'])
                        self._admit_automation(connection, new_id, evidence_source_ids=support_ids)
                        created_review_ids.append(new_id)
                        if card is not None:
                            created_row = connection.execute(
                                'SELECT rule_key FROM schedule_reviews WHERE id=?', (new_id,)
                            ).fetchone()
                            card['raised_review_id'] = new_id
                            if created_row:
                                card['rule_key'] = created_row['rule_key']

                    connection.execute(
                        """INSERT INTO chat_topic_boards
                               (scope_key, team_id, project_id, room_id, visibility, topics_json,
                                last_source_id, last_message_at, updated_at)
                           VALUES (?,?,?,?,?,?,?,?,?)
                           ON CONFLICT(scope_key) DO UPDATE SET
                               topics_json=excluded.topics_json,
                               last_source_id=excluded.last_source_id,
                               last_message_at=excluded.last_message_at,
                               updated_at=excluded.updated_at""",
                        (
                            window['scope_key'],
                            window['team_id'],
                            window['project_id'],
                            window['room_id'],
                            window['visibility'],
                            json.dumps(next_board, ensure_ascii=False),
                            jobs[-1]['source_id'],
                            jobs[-1]['occurred_at'],
                            now,
                        ),
                    )
                    connection.execute(
                        """INSERT INTO chat_topic_windows
                               (id, scope_key, team_id, project_id, room_id, source_ids,
                                window_opened_at, window_closed_at, topics_before, topics_after,
                                result, review_ids, usage, completed_at)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (
                            window_id,
                            window['scope_key'],
                            window['team_id'],
                            window['project_id'],
                            window['room_id'],
                            json.dumps([j['source_id'] for j in jobs], ensure_ascii=False),
                            min(j['queued_at'] for j in jobs),
                            max(j['queued_at'] for j in jobs),
                            json.dumps(ctx['active_topics'], ensure_ascii=False),
                            json.dumps(next_board, ensure_ascii=False),
                            json.dumps(outcome, ensure_ascii=False),
                            json.dumps(sorted(set(created_review_ids)), ensure_ascii=False),
                            json.dumps(calls, ensure_ascii=False),
                            now,
                        ),
                    )
                    for job in jobs:
                        per_deps = {k: v for k, v in all_deps.items() if k != job['source_id']}
                        connection.execute('DELETE FROM write_context_dependencies WHERE source_id=?', (job['source_id'],))
                        connection.executemany(
                            'INSERT INTO write_context_dependencies VALUES (?,?,?)',
                            [(job['source_id'], k, v) for k, v in per_deps.items()],
                        )
                    connection.execute('RELEASE write_chat_finalize')
                except StoreError as error:
                    connection.execute('ROLLBACK TO write_chat_finalize')
                    connection.execute('RELEASE write_chat_finalize')
                    failure = error.code

            missing = (
                list(
                    dict.fromkeys(
                        req['kind'] for req in (outcome or {}).get('state_requests', [])
                    )
                )
                if not failure
                else []
            )
            review_ids_unique = sorted(set(created_review_ids)) if not failure else []
            for job in jobs:
                result = {
                    'policy': 'low_autonomy',
                    'prompt_version': chat_topics.PROMPT_VERSION,
                    'admission_mode': 'topic_state_machine',
                    'window_id': window_id,
                    'source_digest': job['source_digest'],
                    'candidate_count': len((outcome or {}).get('claims', [])) if not failure else 0,
                    'state_requests': (outcome or {}).get('state_requests', []) if not failure else [],
                    'admission': (outcome or {}).get('action') if not failure else None,
                    'missing_context': missing,
                    'review_ids': review_ids_unique,
                    'usage': calls,
                    'units': [],
                    'project_binding_used': True,
                }
                encoded = json.dumps(result, ensure_ascii=False)
                connection.execute(
                    """UPDATE write_intakes SET status=?,completed_at=?,error=?,result=?,
                       lease_token=NULL,lease_until=NULL WHERE source_id=?""",
                    ('failed' if failure else 'completed', now, failure, encoded, job['source_id']),
                )
                connection.execute(
                    'INSERT INTO write_admission_runs VALUES (?,?,?,?,?)',
                    (job['source_id'], job['attempts'], job['source_digest'], encoded, now),
                )
            connection.execute('DELETE FROM chat_topic_leases WHERE scope_key=? AND lease_token=?',(window['scope_key'],lease_token))
            self.windows.finish(connection,window_id,failure)
        self.store.cache.invalidate()
        return True

    def process_next(self):
        with self.store.database.connect(write=True) as connection:
            recovered=bool(self._expire_leases(connection))
        if self.reviews.reconcile_next():
            return True
        if self.model is None:
            return recovered
        if self.admission_mode == 'topic_state_machine':
            window = self._claim_chat_window()
            if window is not None:
                return self._process_chat_window(window)
            job = self._claim(exclude_chat_rooms=True)
        else:
            job = self._claim()
        if job is None:
            return recovered
        previous = json.loads(job.get('result') or '{}')
        mode = 'layered' if self.admission_mode == 'topic_state_machine' else self.admission_mode
        if job['attempts'] > 1:
            if previous.get('admission_mode') in {'baseline', 'three_way', 'layered'}:
                mode = previous['admission_mode']
            elif previous.get('prompt_version') == PROMPT_VERSION:
                mode = 'three_way'
        policy = layered if mode == 'layered' else baseline if mode == 'baseline' else None
        prompt = policy.WRITE_PROMPT if policy else WRITE_PROMPT
        prompt_version = policy.PROMPT_VERSION if policy else PROMPT_VERSION
        units, calls, dependencies, payloads = [], [], {}, []
        failure = None
        try:
            with self.store.database.connect() as connection:
                actor, source, body = self._read(connection, job)
                segment = connection.execute(
                    """SELECT g.kind,g.method FROM source_projections p
                    JOIN segments g ON g.id=p.segment_id WHERE p.source_id=? AND p.retired=0""",
                    (job['source_id'],),
                ).fetchone()
            known_fact = segment and segment['kind'] == 'fact' and segment['method'] != 'source_binding'
            if len(body) > 100000:
                raise StoreError(422, 'write_source_too_large')
            for part in chunk_document(body, filename=source['name']):
                target = body[part.char_start:part.char_end]
                with self.store.database.connect() as connection:
                    actor, source, _ = self._read(connection, job)
                    if known_fact:
                        payload, used = {'text': target}, {}
                    elif mode == 'layered':
                        supplied_rules, used = self._collect_rule_catalog(
                            connection,
                            actor,
                            source['project_id'],
                            source['visibility'],
                            target,
                            now=self.clock(),
                            limit=12,
                            query_limit=12,
                            supplement_recent=0,
                            exclude_source_id=source['id'],
                            existing_deps=dependencies,
                            max_deps=24,
                        )
                        payload = layered.payload(target, supplied_rules=supplied_rules)
                    elif policy:
                        payload, used = policy.payload(target), {}
                    else:
                        payload, used = collect_context(
                            self.store, self.reviews, connection, actor, source, target,
                            now=self.clock(), previous=body[:part.char_start],
                        )
                dependencies.update(used)
                if known_fact:
                    outcomes = [
                        {
                            'admission': 'no_review',
                            'kind': 'fact',
                            'quote': target,
                            'reason': '复用已确定的普通事实分类',
                            'claim': None,
                            'missing_context': [],
                            'existing_review_id': None,
                        }
                    ]
                else:
                    raw, usage = self.model.complete_json(
                        'assess_write',
                        prompt,
                        payload,
                        max_tokens=1800 if mode == 'baseline' else 2400 if mode == 'layered' else 2800,
                    )
                    calls.append(usage)
                    outcomes = policy.validate_assessment(raw, payload) if policy else validate_assessment(raw, payload)
                payloads.append(
                    {
                        'input_sha256': fingerprint(payload),
                        'context_source_ids': sorted(used),
                        'target_start': part.char_start,
                        'target_end': part.char_end,
                        'review_snapshots': payload.get('supplied_reviews', []),
                        'rule_snapshots': payload.get('supplied_rules', []),
                    }
                )
                for outcome in outcomes:
                    outcome['target_start'], outcome['target_end'] = part.char_start, part.char_end
                    if not any(old['quote'] == outcome['quote'] and old['claim'] == outcome['claim'] for old in units):
                        units.append(outcome)
                with self.store.database.connect(write=True) as connection:
                    changed = connection.execute(
                        """UPDATE write_intakes SET lease_until=? WHERE source_id=?
                        AND status='running' AND lease_token=?""",
                        (self.clock() + 300, job['source_id'], job['lease_token']),
                    ).rowcount
                    if not changed:
                        raise StoreError(409, 'write_lease_expired')
        except Exception as error:
            failure = (
                error.code
                if isinstance(error, StoreError)
                else str(error)
                if isinstance(error, ValueError) and str(error) in {'write_quote_invalid', 'write_target_incomplete'}
                else 'write_analysis_failed'
            )
        with self.store.database.connect(write=True) as connection:
            lease = connection.execute(
                'SELECT status,lease_token FROM write_intakes WHERE source_id=?', (job['source_id'],)
            ).fetchone()
            if lease['status'] != 'running' or lease['lease_token'] != job['lease_token']:
                return True
            ids = []
            if failure is None:
                try:
                    connection.execute('SAVEPOINT write_finalize')
                    actor, source, _ = self._read(connection, job)
                    if mode == 'layered':
                        dependencies.update(
                            layered.resolve_state_requests(self.store, self.reviews, connection, actor, source, units,
                                existing_deps=dependencies)
                        )
                    for key, digest in dependencies.items():
                        try:
                            current = self.store._source(connection, actor, key)
                        except StoreError as error:
                            if error.status==404:raise StoreError(409,'write_context_changed') from error
                            raise
                        if current['digest'] != digest or current['status'] != 'ready':
                            raise StoreError(409, 'write_context_changed')
                    for payload in payloads:
                        for old in payload['rule_snapshots']:
                            active, args = active_version('p', (self.store.database.revision(connection), self.clock()))
                            current = connection.execute(
                                f"""SELECT p.version_id FROM knowledge_publications p
                                WHERE p.project_id=? AND p.rule_key=? AND {active}""",
                                (source['project_id'], old['rule_key'], *args),
                            ).fetchone()
                            if current is None or current['version_id'] != old['id']:
                                raise StoreError(409, 'write_context_changed')
                        for old in payload['review_snapshots']:
                            current, _ = self.reviews._read(connection, actor, old['id'])
                            if current['status'] != old['status'] or current['content_digest'] != old['content_digest']:
                                raise StoreError(409, 'write_context_changed')
                    for outcome in units:
                        if outcome['admission'] == 'needs_context':
                            continue
                        if outcome['admission'] == 'review' or outcome['kind'] == 'duplicate':
                            claim = outcome['claim']
                            existing = self._existing(
                                connection, actor, source['project_id'], claim['statement'], source['visibility']
                            )
                            if existing:
                                self.reviews.append_evidence(connection, actor, existing, source['id'], outcome['quote'])
                                ids.append(existing)
                                outcome['action'], outcome['existing_review_id'] = 'append_evidence', existing
                                outcome['admission'], outcome['kind'] = 'no_review', 'duplicate'
                            elif outcome['kind'] == 'duplicate':
                                outcome['admission'], outcome['missing_context'] = 'needs_context', ['review_identity']
                            else:
                                new = self.reviews.create_in_transaction(
                                    connection,
                                    actor,
                                    job['team_id'],
                                    job['source_id'],
                                    {**{k: claim[k] for k in ('statement', 'subject', 'rule_key')}, 'quote': outcome['quote']},
                                    dependencies=dependencies,
                                )
                                ids.append(new)
                                outcome['action'] = 'create_review'
                    for review_id in set(ids):
                        self._admit_automation(connection, review_id)
                    connection.execute('DELETE FROM write_context_dependencies WHERE source_id=?', (job['source_id'],))
                    connection.executemany(
                        'INSERT INTO write_context_dependencies VALUES (?,?,?)',
                        [(job['source_id'], key, digest) for key, digest in dependencies.items()],
                    )
                    connection.execute('RELEASE write_finalize')
                except StoreError as error:
                    connection.execute('ROLLBACK TO write_finalize')
                    connection.execute('RELEASE write_finalize')
                    failure = error.code
            missing = list(dict.fromkeys(value for outcome in units for value in outcome['missing_context']))
            result = {
                'policy': 'low_autonomy',
                'prompt_version': prompt_version,
                'admission_mode': mode,
                'source_digest': job['source_digest'],
                'candidate_count': sum(u['claim'] is not None for u in units),
                'state_requests': [u['state_request'] for u in units if u.get('state_request')],
                'admission': aggregate(units) if units and not failure else None,
                'missing_context': missing,
                'review_ids': sorted(set(ids)) if not failure else [],
                'usage': calls,
                'units': units,
                'inputs': payloads,
                'project_binding_used': True,
            }
            encoded = json.dumps(result, ensure_ascii=False)
            connection.execute(
                """UPDATE write_intakes SET status=?,completed_at=?,error=?,result=?,
                lease_token=NULL,lease_until=NULL WHERE source_id=?""",
                ('failed' if failure else 'completed', self.clock(), failure, encoded, job['source_id']),
            )
            connection.execute(
                'INSERT INTO write_admission_runs VALUES (?,?,?,?,?)',
                (job['source_id'], job['attempts'], job['source_digest'], encoded, self.clock()),
            )
        self.store.cache.invalidate()
        return True
