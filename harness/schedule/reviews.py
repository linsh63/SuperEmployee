"""Member voting with immutable evidence, current ACLs and transactional publication."""

import base64
from hashlib import sha256
import json
from time import time
from unicodedata import normalize

from harness.backend.knowledge import iso_time
from harness.backend.store import StoreError, identifier
from harness.backend.teams import directory_profile, team_role
from .intake import project_team


def content_digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


class ReviewService:
    def __init__(self, store, *, clock=time):
        self.store = store
        self.clock = clock

    def _team(self, connection, actor, team_id):
        current = self.store.actor_by_id(connection, actor['id'])
        if team_role(connection, team_id, current['id']) is None:
            raise StoreError(404, 'not_found')
        return current

    def _source(self, connection, actor, team_id, source_id):
        self._team(connection, actor, team_id)
        source = self.store._source(connection, actor, source_id)
        if source['status'] != 'ready' or project_team(connection, source['project_id']) != team_id:
            raise StoreError(404, 'not_found')
        return source

    def _read(self, connection, actor, review_id):
        row = connection.execute('SELECT * FROM schedule_reviews WHERE id=?', (review_id,)).fetchone()
        if row is None:
            raise StoreError(404, 'not_found')
        source = self._source(connection, actor, row['team_id'], row['source_id'])
        if source['digest'] != row['source_digest']:
            raise StoreError(404, 'not_found')
        for dependency in connection.execute('SELECT * FROM schedule_review_dependencies WHERE review_id=?',(review_id,)):
            evidence = self.store._source(connection,actor,dependency['source_id'])
            if evidence['status']!='ready' or evidence['digest']!=dependency['source_digest']:
                raise StoreError(404,'not_found')
        linked = connection.execute('SELECT matter_id FROM schedule_review_matters WHERE review_id=?',(review_id,)).fetchone()
        if linked:
            from harness.backend.matters import MatterService
            MatterService(self.store,None)._read(connection,actor,linked['matter_id'])
        return row, source

    def _audit(self, connection, review_id, actor_id, operation, detail):
        connection.execute("""INSERT INTO schedule_audit(review_id,actor_id,operation,detail,occurred_at)
            VALUES (?,?,?,?,?)""", (review_id, actor_id, operation, json.dumps(detail, ensure_ascii=False), self.clock()))

    def _latest_publication(self, connection, project_id, rule_key):
        # Preserve latest-revision CAS, including scheduled publications. Disputes
        # remain a negative authorization fact even after automation is switched off.
        return connection.execute('''SELECT p.* FROM knowledge_publications p WHERE p.project_id=? AND p.rule_key=?
            AND NOT EXISTS (SELECT 1 FROM schedule_review_disputes d WHERE d.version_id=p.version_id)
            ORDER BY p.revision DESC LIMIT 1''', (project_id, rule_key)).fetchone()

    def create_in_transaction(self, connection, actor, team_id, source_id, claim, *, dependencies=None, reconsideration_of=None):
        source = self._source(connection, actor, team_id, source_id)
        if connection.execute('SELECT 1 FROM schedule_review_publications WHERE source_id=?',(source_id,)).fetchone():
            raise StoreError(422,'original_review_evidence_required')
        text = self.store.blobs.path(source['digest']).read_text(encoding='utf-8')
        statement = claim.get('statement', '').strip()
        quote = claim.get('quote', '').strip()
        subject = claim.get('subject', '').strip()
        if (not 1 <= len(statement) <= 600 or statement.endswith(('?','？')) or not 1 <= len(subject) <= 160
                or not quote or len(quote) > 4000 or quote not in text):
            raise StoreError(422, 'invalid_review_evidence')
        rule_key = claim.get('rule_key')
        if rule_key:
            publication = self._latest_publication(connection, source['project_id'], rule_key)
            if publication is None and reconsideration_of is None:
                raise StoreError(422, 'unknown_review_rule')
            if publication is not None:
                previous_source = self.store._source(connection, actor, publication['source_id'])
        else:
            normalized = ' '.join(normalize('NFKC', subject).casefold().split())
            rule_key = 'schedule-' + sha256(normalized.encode()).hexdigest()[:32]
            publication = self._latest_publication(connection, source['project_id'], rule_key)
            if publication is not None:
                previous_source = self.store._source(connection, actor, publication['source_id'])
        if publication is not None and previous_source['visibility'] != source['visibility']:
            raise StoreError(422,'review_scope_changed')
        fingerprint = content_digest([statement, quote, subject, rule_key])
        if reconsideration_of is not None:
            previous, _ = self._read(connection, actor, reconsideration_of)
            if previous['project_id'] != source['project_id'] or previous['rule_key'] != rule_key:
                raise StoreError(409, 'invalid_reconsideration')
            fingerprint = content_digest([fingerprint, 'reconsideration', reconsideration_of])
        prior = connection.execute("""SELECT id FROM schedule_reviews
            WHERE source_id=? AND source_digest=? AND content_digest=?""",
            (source_id, source['digest'], fingerprint)).fetchone()
        if prior:
            return prior['id']
        key = identifier()
        revision = self.store.database.bump_revision(connection)
        initiator = self._source_initiator(connection, source)
        connection.execute("""INSERT INTO schedule_reviews
            (id,team_id,project_id,source_id,source_digest,statement,quote,subject,rule_key,
             base_version_id,content_digest,status,queued_at,created_revision,initiator_user_id)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,'pending',?,?,?)""",
            (key, team_id, source['project_id'], source_id, source['digest'], statement, quote, subject,
             rule_key, publication['version_id'] if publication else None, fingerprint, self.clock(),revision,initiator))
        self._audit(connection, key, actor['id'], 'created', {'source_digest': source['digest']})
        for dependency_id,digest in (dependencies or {}).items():
            dependency = self._source(connection,actor,team_id,dependency_id)
            if (dependency['digest']!=digest or dependency['project_id']!=source['project_id']
                    or (source['visibility']=='project' and dependency['visibility']=='owners')):
                raise StoreError(409,'write_context_changed')
            connection.execute('INSERT INTO schedule_review_dependencies VALUES (?,?,?)',(key,dependency_id,digest))
        connection.execute('INSERT INTO schedule_review_evidence VALUES (?,?,?,?,?)',
                           (key,source_id,source['digest'],quote,self.clock()))
        linked = connection.execute("SELECT matter_id FROM matter_events WHERE source_id=? AND status='linked'",
                                    (source_id,)).fetchone()
        if linked and linked['matter_id']:
            from harness.backend.matters import MatterService
            MatterService(self.store,None)._read(connection,actor,linked['matter_id'])
            connection.execute('INSERT INTO schedule_review_matters VALUES (?,?)',(key,linked['matter_id']))
        candidate = identifier()
        digest = self.store.blobs.put(statement.encode())
        connection.execute("INSERT INTO sources VALUES (?,?,?,?,?,?,?,'queued')",
            (candidate,source['project_id'],'团队审核候选.md',digest,'review:'+key,source['visibility'],actor['id']))
        connection.execute('INSERT INTO governed_sources VALUES (?)', (candidate,))
        connection.execute('INSERT INTO schedule_review_publications VALUES (?,?,?,?)',
            (candidate,key,source_id,source['digest']))
        self.store.jobs.enqueue(connection,candidate,actor['id'],'review:'+key)
        self.store.database.bump_revision(connection)
        return key

    @staticmethod
    def _source_initiator(connection, source):
        """Only immutable ingestion provenance can establish an initiator identity."""
        origins = connection.execute('''SELECT c.kind,c.id,m.actor_id,
            EXISTS (SELECT 1 FROM feishu_meeting_archives meeting WHERE meeting.container_id=c.id) AS meeting
            FROM source_projections p JOIN segments g ON g.id=p.segment_id
            JOIN containers c ON c.id=g.container_id
            LEFT JOIN room_messages m ON m.container_id=c.id
            WHERE p.source_id=?''', (source['id'],)).fetchall()
        if any(row['kind'] == 'meeting' or row['meeting'] for row in origins):
            return None
        speakers = {row['actor_id'] for row in origins if row['actor_id'] is not None}
        if speakers:
            return next(iter(speakers)) if len(speakers) == 1 else None
        # A chat import without authenticated per-message provenance is not a
        # single-author document; do not treat its uploader as the speaker.
        if any(row['kind'] == 'chat' for row in origins):
            return None
        user = connection.execute('SELECT id FROM users WHERE id=?', (source['imported_by'],)).fetchone()
        return user['id'] if user else None

    def create(self, actor, team_id, source_id, claim):
        with self.store.database.connect(write=True) as connection:
            key = self.create_in_transaction(connection, actor, team_id, source_id, claim)
            return self._detail(connection, actor, key)

    def append_evidence(self, connection, actor, key, source_id, quote):
        row,origin = self._read(connection,actor,key)
        source = self._source(connection,actor,row['team_id'],source_id)
        text = self.store.blobs.path(source['digest']).read_text()
        if (row['status']!='pending' or source['project_id']!=row['project_id']
                or source['visibility']!=origin['visibility'] or not quote.strip() or quote not in text):
            raise StoreError(409,'review_evidence_mismatch')
        changed = connection.execute('INSERT OR IGNORE INTO schedule_review_evidence VALUES (?,?,?,?,?)',
            (key,source_id,source['digest'],quote,self.clock())).rowcount
        if changed:
            self.store.database.bump_revision(connection)
            self._audit(connection,key,actor['id'],'evidence_appended',{'source_id':source_id,'source_digest':source['digest']})

    def _votes(self, connection, row):
        votes = []
        for entry in connection.execute(
            'SELECT * FROM schedule_votes WHERE review_id=? ORDER BY updated_at ASC, user_id ASC',
            (row['id'],),
        ):
            try:
                voter = self.store.actor_by_id(connection, entry['user_id'])
                self._read(connection, voter, row['id'])
            except StoreError:
                continue
            votes.append(entry)
        return votes

    def _serialize_votes(self, connection, team_id, entries):
        serialized = []
        for entry in entries:
            profile = directory_profile(connection, entry['user_id'], team_id)
            if profile and profile['display_name']:
                name = profile['display_name']
            else:
                user_row = connection.execute('SELECT email FROM users WHERE id=?', (entry['user_id'],)).fetchone()
                name = user_row['email'].split('@', 1)[0] if user_row else entry['user_id'][:8]
            color = (profile['avatar_color'] if profile and profile['avatar_color'] else None) or 'primary'
            serialized.append({
                'user_id': entry['user_id'],
                'user_name': name,
                'avatar_text': name[:1] or '?',
                'avatar_color': color,
                'vote': 'agree' if entry['vote'] == 1 else 'oppose',
                'voted_at': iso_time(entry['updated_at']),
            })
        return serialized

    def _source_meta(self, connection, actor, row, source):
        team_row = connection.execute('SELECT shared_project_id FROM teams WHERE id=?', (row['team_id'],)).fetchone()
        if team_row and team_row['shared_project_id'] == row['project_id']:
            project_name = '通用'
        else:
            proj = connection.execute('SELECT name FROM projects WHERE id=?', (row['project_id'],)).fetchone()
            project_name = proj['name'] if proj else row['project_id']
        meta = connection.execute("""
            SELECT c.id AS container_id, c.name AS container_name, c.kind AS container_kind,
                   meeting.provider AS meeting_provider,
                   archive.id AS group_archive_id, archive_group.name AS archive_name,
                   si.id AS space_item_id, si.title AS space_item_title
            FROM sources s
            LEFT JOIN space_sources ss ON ss.source_id = s.id
            LEFT JOIN space_items si ON si.id = ss.item_id AND si.deleted_at IS NULL
            LEFT JOIN source_projections sp ON sp.source_id = s.id AND sp.retired = 0
            LEFT JOIN segments seg ON seg.id = sp.segment_id
            LEFT JOIN containers c ON c.id = seg.container_id
            LEFT JOIN feishu_meeting_archives meeting ON meeting.container_id = c.id AND meeting.active = 1
            LEFT JOIN room_messages rm ON rm.container_id = c.id
            LEFT JOIN feishu_room_origins ro ON ro.room_id = rm.room_id
            LEFT JOIN feishu_group_archives archive ON archive.team_id = ro.team_id
                AND archive.app_id = ro.app_id AND archive.tenant_id = ro.tenant_id
                AND archive.chat_id = ro.chat_id
            LEFT JOIN team_groups archive_group ON archive_group.id = archive.chat_id AND archive_group.team_id = archive.team_id
            WHERE s.id = ?
            LIMIT 1
        """, (source['id'],)).fetchone()
        source_kind = 'document'
        source_title = source['name']
        source_space_item_id = source['id']
        if meta:
            if meta['space_item_id']:
                source_kind = 'document'
                source_title = meta['space_item_title'] or source['name']
                source_space_item_id = meta['space_item_id']
            elif meta['meeting_provider']:
                source_kind = 'meeting'
                source_title = (meta['container_name'] or source['name']).removesuffix('.json')
                source_space_item_id = meta['container_id']
            elif meta['group_archive_id']:
                source_kind = 'group_chat'
                source_title = (
                    f"{meta['archive_name']} · 群聊归档"
                    if meta['archive_name']
                    else (meta['container_name'] or source['name'])
                )
                source_space_item_id = meta['group_archive_id']
            elif meta['container_kind'] in ('meeting', 'chat'):
                source_kind = 'meeting' if meta['container_kind'] == 'meeting' else 'group_chat'
                roles = self.store._project_roles(connection, actor)
                container_projects = connection.execute(
                    'SELECT project_id FROM container_projects WHERE container_id = ?',
                    (meta['container_id'],),
                ).fetchall()
                if meta['container_name'] and all(p[0] in roles for p in container_projects):
                    source_title = meta['container_name']
                source_space_item_id = source['id']
        return {
            'project_name': project_name,
            'source_kind': source_kind,
            'source_title': source_title,
            'source_space_item_id': source_space_item_id,
        }

    def _detail(self, connection, actor, key, *, include_impacts=True):
        row, source = self._read(connection, actor, key)
        # Effective vote totals and voter records freeze once decided (approved/rejected).
        # Later membership changes still gate reads, but cannot reverse a completed decision.
        if row['status'] in ('approved', 'rejected'):
            event = connection.execute("""SELECT detail FROM schedule_audit
                WHERE review_id=? AND operation=? ORDER BY id DESC LIMIT 1""", (key, row['status'])).fetchone()
            counts = json.loads(event['detail']) if event else {'agree': 0, 'oppose': 0}
            if isinstance(counts.get('votes'), list):
                vote_records = counts['votes']
            else:
                raw_votes = connection.execute(
                    'SELECT * FROM schedule_votes WHERE review_id=? ORDER BY updated_at ASC, user_id ASC',
                    (key,),
                ).fetchall()
                vote_records = self._serialize_votes(connection, row['team_id'], raw_votes)
        else:
            votes = self._votes(connection, row)
            counts = {'agree': sum(v['vote'] == 1 for v in votes), 'oppose': sum(v['vote'] == -1 for v in votes)}
            vote_records = self._serialize_votes(connection, row['team_id'], votes)
        mine = connection.execute('SELECT vote FROM schedule_votes WHERE review_id=? AND user_id=?',
                                  (key, actor['id'])).fetchone()
        publication = connection.execute('SELECT source_id FROM schedule_review_publications WHERE review_id=?', (key,)).fetchone()
        preparation = connection.execute("""SELECT s.status,j.error,EXISTS (SELECT 1 FROM qa_index i
            WHERE i.source_id=s.id) AS indexed FROM schedule_review_publications p JOIN sources s ON s.id=p.source_id
            LEFT JOIN jobs j ON j.source_id=s.id WHERE p.review_id=?""",(key,)).fetchone()
        acknowledged = connection.execute("""SELECT acknowledged_at FROM schedule_review_acknowledgements
            WHERE review_id=? AND user_id=?""", (key, actor['id'])).fetchone()
        matter = connection.execute('SELECT matter_id FROM schedule_review_matters WHERE review_id=?',(key,)).fetchone()
        evidence_count = 0
        for evidence in connection.execute('SELECT source_id,source_digest FROM schedule_review_evidence WHERE review_id=?',(key,)):
            try:
                evidence_source = self.store._source(connection,actor,evidence['source_id'])
                evidence_count += int(evidence_source['status']=='ready' and evidence_source['digest']==evidence['source_digest'])
            except StoreError:
                continue
        source_meta = self._source_meta(connection, actor, row, source)
        impacts, conflicts = [], []
        if include_impacts:
            from harness.autonomy.gate import bot_automation_enabled, gate_for
            if bot_automation_enabled():
                gate = gate_for(self.store, self)
                impacts = gate.impact_warnings_in_transaction(connection, actor, row, source)
                conflicts = gate.post_approval_conflicts_in_transaction(connection, actor, row, source)
        return {**{name: row[name] for name in ('id','team_id','project_id','source_id','statement','quote','subject',
                                               'content_digest','status','error','version_id')},
                **source_meta,
                'initiator_user_id': row['initiator_user_id'], 'approval_mode': row['approval_mode'],
                'policy_id': row['policy_id'], 'auto_approval_state': row['auto_approval_state'],
                'disputed_at': iso_time(row['disputed_at']) if row['disputed_at'] is not None else None,
                'disputed_by': row['disputed_by'], 'dispute_reason': row['dispute_reason'],
                'impact_warnings': impacts, 'post_approval_conflicts': conflicts,
                'queued_at': iso_time(row['queued_at']),
                'reviewed_at': iso_time(row['reviewed_at']) if row['reviewed_at'] is not None else None,
                'agree_count': counts['agree'], 'oppose_count': counts['oppose'],
                'net_votes': counts['agree'] - counts['oppose'], 'required_net_votes': 2,
                'evidence_count': evidence_count,
                'votes': vote_records,
                'my_vote': ('agree' if mine['vote'] == 1 else 'oppose') if mine else None,
                'matter_id': matter['matter_id'] if matter else None,
                'candidate_source_id': publication['source_id'] if publication else None,
                'candidate_status': preparation['status'] if preparation else None,
                'candidate_indexed': bool(preparation['indexed']) if preparation else False,
                'candidate_error': preparation['error'] if preparation else None,
                'published_source_id': publication['source_id'] if publication and row['status'] == 'approved' else None,
                'acknowledged_at': iso_time(acknowledged['acknowledged_at']) if acknowledged else None}

    def detail(self, actor, key):
        with self.store.database.connect() as connection:
            return self._detail(connection, actor, key)

    def list(self, actor, team_id, *, status='pending', project_id=None, limit=50, cursor=None):
        if status not in {'pending','reviewed'} or not 1 <= limit <= 100:
            raise StoreError(422, 'invalid_review_filter')
        after = None
        if cursor:
            try:
                after = json.loads(base64.urlsafe_b64decode(cursor + '=' * (-len(cursor) % 4)))
                if (len(after) != 5 or after[:3] != [team_id,status,project_id]
                        or type(after[3]) not in (int,float) or not isinstance(after[4],str)):
                    raise ValueError
            except (ValueError, TypeError, UnicodeError):
                raise StoreError(422, 'invalid_review_cursor') from None
        column, direction = ('queued_at','ASC') if status == 'pending' else ('reviewed_at','DESC')
        with self.store.database.connect() as connection:
            self._team(connection, actor, team_id)
            if project_id is not None and (project_team(connection, project_id) != team_id
                    or project_id not in self.store._project_roles(connection, actor)):
                raise StoreError(404, 'not_found')
            condition = "status='pending'" if status == 'pending' else "status!='pending'"
            rows = connection.execute(f"""SELECT id,{column} AS ordered_at FROM schedule_reviews
                WHERE team_id=? AND {condition} AND (? IS NULL OR project_id=?)
                ORDER BY {column} {direction},id {direction}""", (team_id,project_id,project_id))
            visible = []
            for row in rows:
                order = (row['ordered_at'],row['id'])
                if after and ((status == 'pending' and order <= tuple(after[3:]))
                              or (status == 'reviewed' and order >= tuple(after[3:]))):
                    continue
                try:
                    item = self._detail(connection, actor, row['id'], include_impacts=False)
                except StoreError as error:
                    if error.status == 404:
                        continue
                    raise
                visible.append((item,order))
                if len(visible) > limit:
                    break
            more = len(visible) > limit
            visible = visible[:limit]
            next_cursor = None
            if more:
                token = json.dumps([team_id,status,project_id,*visible[-1][1]])
                next_cursor = base64.urlsafe_b64encode(token.encode()).decode().rstrip('=')
            return {'items':[item for item,_ in visible], 'next_cursor':next_cursor}

    def _publish(self, connection, actor, row, source):
        latest = self._latest_publication(connection, row['project_id'], row['rule_key'])
        if row['base_version_id'] != (latest['version_id'] if latest else None):
            raise StoreError(409, 'stale_review_base')
        if latest is not None:
            base = connection.execute('SELECT source_id FROM knowledge_publications WHERE version_id=?',
                                      (latest['version_id'],)).fetchone()
            base_source = self.store._source(connection,actor,base['source_id'])
            if base_source['visibility'] != source['visibility']:
                raise StoreError(409,'review_scope_changed')
        candidate = connection.execute('SELECT source_id FROM schedule_review_publications WHERE review_id=?',
                                       (row['id'],)).fetchone()
        key, version = candidate['source_id'], identifier()
        if not connection.execute("""SELECT 1 FROM sources s JOIN qa_index i ON i.source_id=s.id
            WHERE s.id=? AND s.status='ready' AND EXISTS (SELECT 1 FROM qa_chunks WHERE source_id=s.id)""", (key,)).fetchone():
            raise StoreError(409,'review_index_not_ready')
        stamp = self.clock()
        connection.execute('INSERT INTO knowledge_changes VALUES (?,?,?,?,?,NULL,?,?,0,?)',
            (version,row['project_id'],row['rule_key'],key,row['base_version_id'],actor['id'],row['statement'],stamp))
        revision = self.store.database.bump_revision(connection)
        # owner_id is the legacy column name. It records the actual final voter,
        # whose member-vote authority is attested by the linked review and audit.
        connection.execute('INSERT INTO knowledge_publications VALUES (?,?,?,?,?,?,?,?,?)',
            (version,row['project_id'],row['rule_key'],key,actor['id'],'review:'+row['id'],revision,stamp,stamp))
        connection.execute("UPDATE sources SET name='团队审核结论.md' WHERE id=?",(key,))
        connection.execute("UPDATE schedule_reviews SET status='approved',reviewed_at=?,reviewed_revision=?,version_id=? WHERE id=?",
                           (stamp,revision,version,row['id']))
        matter = connection.execute('SELECT matter_id FROM schedule_review_matters WHERE review_id=?',(row['id'],)).fetchone()
        if matter:
            connection.execute("INSERT INTO matter_publications VALUES (?,?,'','[]')",(version,matter['matter_id']))
            if not connection.execute("""SELECT 1 FROM schedule_review_matters link JOIN schedule_reviews pending
                ON pending.id=link.review_id WHERE link.matter_id=? AND pending.status='pending'""",(matter['matter_id'],)).fetchone():
                connection.execute("UPDATE matters SET state='decided',updated_at=MAX(updated_at,?) WHERE id=?",(stamp,matter['matter_id']))
        from harness.operating_memory.extractor import OperatingMemoryExtractor, auto_extract_enabled
        from harness.autonomy.gate import bot_automation_enabled
        from harness.autonomy.settings import team_memory_enabled
        if auto_extract_enabled() or (bot_automation_enabled() and team_memory_enabled(connection, row['team_id'])):
            OperatingMemoryExtractor(self.store, None, clock=self.clock).enqueue_in_transaction(
                connection, actor['id'], key, trigger_kind='review_approved', review_id=row['id'], version_id=version,
            )

    def vote(self, actor, key, *, vote, content_hash, request_id):
        if vote not in {'agree','oppose'} or not request_id or len(request_id) > 160:
            raise StoreError(422,'invalid_review_vote')
        value = 1 if vote == 'agree' else -1
        with self.store.database.connect(write=True) as connection:
            row, source = self._read(connection,actor,key)
            if content_hash != row['content_digest']:
                raise StoreError(409,'review_content_changed')
            previous = connection.execute('SELECT * FROM schedule_vote_requests WHERE user_id=? AND request_id=?',
                                          (actor['id'],request_id)).fetchone()
            if previous:
                if (previous['review_id'],previous['content_digest'],previous['vote']) != (key,content_hash,value):
                    raise StoreError(409,'request_id_reused')
                return json.loads(previous['response'])
            if row['status'] != 'pending':
                raise StoreError(409,'review_locked')
            connection.execute("""INSERT INTO schedule_votes VALUES (?,?,?,?)
                ON CONFLICT(review_id,user_id) DO UPDATE SET vote=excluded.vote,updated_at=excluded.updated_at""",
                (key,actor['id'],value,self.clock()))
            self._audit(connection,key,actor['id'],'vote',{'vote':vote,'content_digest':content_hash})
            votes = self._votes(connection,row)
            counts = {'agree':sum(v['vote'] == 1 for v in votes),'oppose':sum(v['vote'] == -1 for v in votes)}
            if counts['agree'] - counts['oppose'] >= 2:
                self._publish(connection,actor,row,source)
                frozen = {**counts, 'votes': self._serialize_votes(connection, row['team_id'], votes)}
                self._audit(connection,key,actor['id'],'approved',frozen)
                for member in connection.execute('SELECT user_id FROM team_members WHERE team_id=?',(row['team_id'],)):
                    try:
                        recipient = self.store.actor_by_id(connection,member['user_id'])
                        self._read(connection,recipient,key)
                    except StoreError:
                        continue
                    connection.execute('INSERT OR IGNORE INTO schedule_notices VALUES (?,?,?)',
                                       (key,recipient['id'],self.clock()))
            elif counts['oppose'] - counts['agree'] >= 2:
                stamp = self.clock()
                revision = self.store.database.bump_revision(connection)
                connection.execute(
                    "UPDATE schedule_reviews SET status='rejected',reviewed_at=?,reviewed_revision=? WHERE id=?",
                    (stamp, revision, key),
                )
                frozen = {**counts, 'votes': self._serialize_votes(connection, row['team_id'], votes)}
                self._audit(connection, key, actor['id'], 'rejected', frozen)
            self.store.database.bump_revision(connection)
            from harness.autonomy.gate import bot_automation_enabled, gate_for
            if bot_automation_enabled():
                gate = gate_for(self.store, self)
                if value == -1:
                    gate.trip_related_in_transaction(connection, row, 'member_opposed', actor['id'])
                gate.reconcile_in_transaction(connection)
            response = self._detail(connection,actor,key)
            connection.execute('INSERT INTO schedule_vote_requests VALUES (?,?,?,?,?,?)',
                (actor['id'],request_id,key,content_hash,value,json.dumps(response,ensure_ascii=False)))
        self.store.cache.invalidate()
        return response

    def withdraw_vote(self, actor, key, *, content_hash=None):
        with self.store.database.connect(write=True) as connection:
            row, _ = self._read(connection, actor, key)
            if content_hash is not None and content_hash != row['content_digest']:
                raise StoreError(409, 'review_content_changed')
            if row['status'] != 'pending':
                raise StoreError(409, 'review_locked')
            deleted = connection.execute(
                'DELETE FROM schedule_votes WHERE review_id=? AND user_id=?',
                (key, actor['id']),
            ).rowcount
            if deleted:
                self._audit(connection, key, actor['id'], 'vote_withdrawn', {'content_digest': row['content_digest']})
                self.store.database.bump_revision(connection)
            response = self._detail(connection, actor, key)
        if deleted:
            self.store.cache.invalidate()
        return response

    def acknowledge(self, actor, key):
        with self.store.database.connect(write=True) as connection:
            row, _ = self._read(connection,actor,key)
            if row['status'] != 'approved':
                raise StoreError(409,'review_not_approved')
            inserted = connection.execute('INSERT OR IGNORE INTO schedule_review_acknowledgements VALUES (?,?,?)',
                (key,actor['id'],self.clock())).rowcount
            if inserted:
                self._audit(connection,key,actor['id'],'acknowledged',{})
            return self._detail(connection,actor,key)

    def retry_preparation(self, actor, key):
        with self.store.database.connect(write=True) as connection:
            row,_ = self._read(connection,actor,key)
            if row['status'] != 'pending':
                raise StoreError(409,'review_locked')
            job = connection.execute("""SELECT j.id,j.source_id,j.status FROM jobs j
                JOIN schedule_review_publications p ON p.source_id=j.source_id WHERE p.review_id=?""",(key,)).fetchone()
            if job is None or job['status'] != 'failed':
                raise StoreError(409,'review_preparation_not_failed')
            self.store._source(connection,actor,job['source_id'])
            self.store.jobs.retry(connection,job['id'],actor['id'],'review-retry:'+identifier())
            connection.execute("UPDATE sources SET status='queued' WHERE id=?",(job['source_id'],))
            self._audit(connection,key,actor['id'],'preparation_retry',{})
            return self._detail(connection,actor,key)

    def reconsider(self, actor, key, source_id, claim):
        with self.store.database.connect(write=True) as connection:
            previous,_ = self._read(connection,actor,key)
            if previous['status'] != 'approved':
                raise StoreError(409,'review_not_approved')
            source = self._source(connection,actor,previous['team_id'],source_id)
            if source['project_id'] != previous['project_id']:
                raise StoreError(422,'review_project_mismatch')
            claim = {**claim,'rule_key':previous['rule_key']}
            new = self.create_in_transaction(
                connection, actor, previous['team_id'], source_id, claim, reconsideration_of=key,
            )
            if new == key:
                raise StoreError(409,'reconsideration_requires_new_content')
            connection.execute('INSERT OR IGNORE INTO schedule_review_relations VALUES (?,?)',(new,key))
            from harness.autonomy.gate import bot_automation_enabled, gate_for
            if bot_automation_enabled():
                gate_for(self.store, self).trip_related_in_transaction(connection, previous, 'review_reconsidered', actor['id'])
            return self._detail(connection,actor,new)

    def notices(self, actor, team_id):
        with self.store.database.connect() as connection:
            self._team(connection,actor,team_id)
            result=[]
            for row in connection.execute("""SELECT n.review_id FROM schedule_notices n
                JOIN schedule_reviews r ON r.id=n.review_id WHERE n.user_id=? AND r.team_id=?
                ORDER BY n.created_at DESC,n.review_id DESC""",(actor['id'],team_id)):
                try:
                    result.append(self._detail(connection,actor,row['review_id']))
                except StoreError as error:
                    if error.status != 404:
                        raise
            return result

    def reconcile_next(self):
        with self.store.database.connect(write=True) as connection:
            for row in connection.execute("SELECT * FROM schedule_reviews WHERE status='pending' ORDER BY queued_at,id"):
                valid = False
                for user in connection.execute('SELECT user_id FROM memberships WHERE project_id=?',(row['project_id'],)):
                    try:
                        actor = self.store.actor_by_id(connection,user['user_id'])
                        self._read(connection,actor,row['id'])
                        valid = True
                        break
                    except StoreError:
                        continue
                if not valid:
                    revision = self.store.database.bump_revision(connection)
                    connection.execute("""UPDATE schedule_reviews SET status='superseded',reviewed_at=?,
                        reviewed_revision=?,error='review_source_unavailable' WHERE id=?""",(self.clock(),revision,row['id']))
                    self._audit(connection,row['id'],None,'superseded',{'reason':'source_unavailable'})
                    return True
        return False
