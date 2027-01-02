"""Durable chat-window execution history and explicit, atomic group retries."""
import base64
import json
import math

from harness.backend.store import StoreError,identifier
from .intake import project_team


# Used by every single-source claimant, including workers configured as baseline.
RESERVED_RETRY = '''EXISTS (SELECT 1 FROM chat_window_retries retry
    JOIN chat_topic_attempts attempt ON attempt.id=retry.window_id
    JOIN json_each(attempt.sources_json) entry
    WHERE retry.status='queued' AND json_extract(entry.value,'$.source_id')=w.source_id)'''


class ChatWindows:
    def __init__(self,store,reviews,clock):
        self.store,self.reviews,self.clock=store,reviews,clock

    def record(self,connection,window,retry_of=None):
        key=identifier()
        sources=[{k:j[k] for k in ('source_id','source_digest','attempts')} for j in window['jobs']]
        connection.execute('''INSERT INTO chat_topic_attempts
            (id,scope_key,team_id,project_id,room_id,visibility,sources_json,status,lease_token,started_at,retry_of)
            VALUES (?,?,?,?,?,?,?,'running',?,?,?)''',
            (key,window['scope_key'],window['team_id'],window['project_id'],window['room_id'],window['visibility'],
             json.dumps(sources),window['lease_token'],self.clock(),retry_of))
        if retry_of:
            changed=connection.execute("""UPDATE chat_window_retries SET status='claimed',next_attempt_id=?
                WHERE window_id=? AND status='queued'""",(key,retry_of)).rowcount
            if not changed:raise StoreError(409,'write_retry_already_claimed')
            connection.execute('INSERT INTO chat_window_retry_audit(window_id,status,recorded_at) VALUES (?,?,?)',
                (retry_of,'claimed',self.clock()))
        return key

    def finish(self,connection,key,error=None):
        connection.execute("""UPDATE chat_topic_attempts SET status=?,error=?,completed_at=?
            WHERE id=? AND status='running'""",('failed' if error else 'completed',error,self.clock(),key))

    def expire(self,connection):
        now=self.clock()
        expired=connection.execute('''SELECT a.* FROM chat_topic_attempts a WHERE a.status='running'
            AND (NOT EXISTS (SELECT 1 FROM chat_topic_leases l WHERE l.scope_key=a.scope_key
                AND l.lease_token=a.lease_token AND l.lease_until>?)
              OR EXISTS (SELECT 1 FROM write_intakes w WHERE w.lease_token=a.lease_token
                AND w.status='running' AND w.lease_until<=?))''',(now,now)).fetchall()
        for row in expired:
            self.finish(connection,row['id'],'write_lease_expired')
            for entry in json.loads(row['sources_json']):
                result=json.dumps({'admission_mode':'topic_state_machine','window_id':row['id'],
                    'source_digest':entry['source_digest'],'error':'write_lease_expired'})
                changed=connection.execute('''UPDATE write_intakes SET status='failed',error='write_lease_expired',
                    lease_token=NULL,lease_until=NULL,completed_at=?,result=?
                    WHERE source_id=? AND lease_token=? AND status='running' AND attempts=?''',
                    (now,result,entry['source_id'],row['lease_token'],entry['attempts'])).rowcount
                if changed:
                    connection.execute('INSERT OR IGNORE INTO write_admission_runs VALUES (?,?,?,?,?)',
                        (entry['source_id'],entry['attempts'],entry['source_digest'],result,now))
            connection.execute('DELETE FROM chat_topic_leases WHERE scope_key=? AND lease_token=?',
                (row['scope_key'],row['lease_token']))
        # A recall or failed import can invalidate queued input before its retry is claimed.
        cancelled=0
        for retry in connection.execute("""SELECT a.* FROM chat_window_retries r
            JOIN chat_topic_attempts a ON a.id=r.window_id WHERE r.status='queued'""").fetchall():
            entries=json.loads(retry['sources_json'])
            valid=True
            for entry in entries:
                actual=connection.execute('''SELECT w.status,w.attempts,s.status source_status,s.digest,
                    EXISTS(SELECT 1 FROM source_projections sp WHERE sp.source_id=w.source_id AND sp.retired=1) AS retired,
                    EXISTS(SELECT 1 FROM feishu_recalled_sources r WHERE r.source_id=w.source_id) AS recalled
                    FROM write_intakes w JOIN sources s ON s.id=w.source_id WHERE w.source_id=?''',
                    (entry['source_id'],)).fetchone()
                if (actual is None or actual['status']!='queued' or actual['attempts']!=entry['attempts']
                        or actual['source_status']!='ready' or actual['digest']!=entry['source_digest']
                        or actual['retired'] or actual['recalled']):valid=False
            if not valid:
                cancelled+=1
                connection.execute("UPDATE chat_window_retries SET status='failed',error='write_retry_input_changed' WHERE window_id=?",
                    (retry['id'],))
                connection.execute('''INSERT INTO chat_window_retry_audit(window_id,status,error,recorded_at)
                    VALUES (?,'failed','write_retry_input_changed',?)''',(retry['id'],now))
                for entry in entries:
                    connection.execute("""UPDATE write_intakes SET status='failed',error='write_retry_input_changed'
                        WHERE source_id=? AND status='queued' AND attempts=?""",(entry['source_id'],entry['attempts']))
        return len(expired)+cancelled

    def _read(self,connection,actor,key):
        row=connection.execute('SELECT * FROM chat_topic_attempts WHERE id=?',(key,)).fetchone()
        if row is None:raise StoreError(404,'not_found')
        self.reviews._team(connection,actor,row['team_id'])
        entries=json.loads(row['sources_json'])
        for entry in entries:
            source=self.store._source(connection,actor,entry['source_id'])
            if (source['project_id']!=row['project_id'] or source['digest']!=entry['source_digest']
                    or source['visibility']!=row['visibility'] or project_team(connection,source['project_id'])!=row['team_id']):
                raise StoreError(404,'not_found')
        return row,entries

    def _payload(self,connection,row,entries):
        retry=connection.execute('SELECT * FROM chat_window_retries WHERE window_id=?',(row['id'],)).fetchone()
        child=connection.execute('SELECT status FROM chat_topic_attempts WHERE id=?',
            (retry['next_attempt_id'],)).fetchone() if retry and retry['next_attempt_id'] else None
        return {**{k:row[k] for k in ('id','project_id','room_id','status','started_at','completed_at','error','retry_of')},
            'source_ids':[e['source_id'] for e in entries],
            'attempt':max(e['attempts'] for e in entries),'admission_mode':'topic_state_machine',
            'retry_window_id':retry['next_attempt_id'] if retry else None,
            'retry_status':child['status'] if child else retry['status'] if retry else None}

    def detail(self,actor,key):
        with self.store.database.connect(write=True) as connection:
            self._read(connection,actor,key)
            self.expire(connection)
            row,entries=self._read(connection,actor,key)
            return self._payload(connection,row,entries)

    def list(self,actor,team_id,*,status='failed',project_id=None,limit=50,cursor=None):
        after=None
        if status not in {'failed','running','completed'} or not 1<=limit<=100:raise StoreError(422,'invalid_window_query')
        if cursor:
            try:
                value=json.loads(base64.urlsafe_b64decode(cursor+'='*(-len(cursor)%4)))
                if value[:3]!=[team_id,status,project_id] or len(value)!=5:raise ValueError()
                after=(float(value[3]),str(value[4]))
                if not math.isfinite(after[0]):raise ValueError()
            except (ValueError,TypeError,IndexError):raise StoreError(422,'invalid_window_cursor') from None
        with self.store.database.connect(write=True) as connection:
            self.reviews._team(connection,actor,team_id)
            if project_id and not connection.execute('''SELECT 1 FROM team_projects p JOIN memberships m
                ON m.project_id=p.project_id WHERE p.team_id=? AND p.project_id=? AND p.archived_at IS NULL
                AND m.user_id=?''',(team_id,project_id,actor['id'])).fetchone():raise StoreError(404,'not_found')
            self.expire(connection)
            visible=[]
            for row in connection.execute('''SELECT id,started_at FROM chat_topic_attempts WHERE team_id=?
                AND status=? AND (? IS NULL OR project_id=?)
                AND (? IS NULL OR (started_at,id)<(?,?)) ORDER BY started_at DESC,id DESC''',
                (team_id,status,project_id,project_id,after[0] if after else None,*(after if after else (None,None)))):
                try:
                    detail,entries=self._read(connection,actor,row['id'])
                except StoreError as error:
                    if error.status==404:continue
                    raise
                visible.append((self._payload(connection,detail,entries),detail['started_at']))
                if len(visible)>limit:break
            next_cursor=None
            if len(visible)>limit:
                item,stamp=visible[limit-1]
                next_cursor=base64.urlsafe_b64encode(json.dumps([team_id,status,project_id,stamp,item['id']]).encode()).decode().rstrip('=')
            return {'items':[item for item,_ in visible[:limit]],'next_cursor':next_cursor}

    def retry(self,actor,key):
        with self.store.database.connect(write=True) as connection:
            return self.retry_in_transaction(connection,actor,key)

    def retry_in_transaction(self,connection,actor,key):
        row,entries=self._read(connection,actor,key)
        self.expire(connection)
        row,entries=self._read(connection,actor,key)
        if row['status']!='failed':raise StoreError(409,'write_window_not_failed')
        old=connection.execute('SELECT * FROM chat_window_retries WHERE window_id=?',(key,)).fetchone()
        if old and (old['status']!='failed' or old['next_attempt_id'] is not None):
            child=connection.execute('SELECT status FROM chat_topic_attempts WHERE id=?',
                (old['next_attempt_id'],)).fetchone() if old['next_attempt_id'] else None
            return {'window_id':key,'status':child['status'] if child else old['status'],'source_ids':[e['source_id'] for e in entries],
                    'retry_window_id':old['next_attempt_id']}
        for entry in entries:
            job=connection.execute('SELECT status,attempts,source_digest FROM write_intakes WHERE source_id=?',(entry['source_id'],)).fetchone()
            if job is None or job['status']!='failed' or job['attempts']!=entry['attempts'] or job['source_digest']!=entry['source_digest']:
                raise StoreError(409,'write_window_changed')
            if connection.execute('SELECT status FROM sources WHERE id=?',(entry['source_id'],)).fetchone()[0]!='ready':
                raise StoreError(409,'write_retry_source_not_ready')
        connection.execute("""INSERT INTO chat_window_retries VALUES (?,?,?,'queued',NULL,NULL)
            ON CONFLICT(window_id) DO UPDATE SET status='queued',requested_by=excluded.requested_by,
            requested_at=excluded.requested_at,error=NULL""",(key,actor['id'],self.clock()))
        connection.execute("""INSERT INTO chat_window_retry_audit(window_id,actor_id,status,recorded_at)
            VALUES (?,?,'queued',?)""",(key,actor['id'],self.clock()))
        for entry in entries:
            connection.execute("""UPDATE write_intakes SET status='queued',actor_id=?,error=NULL,completed_at=NULL
                WHERE source_id=?""",(actor['id'],entry['source_id']))
        return {'window_id':key,'status':'queued','source_ids':[e['source_id'] for e in entries],'retry_window_id':None}

    @staticmethod
    def failed_for_source(connection,source_id,attempt):
        return connection.execute('''SELECT a.id FROM chat_topic_attempts a JOIN json_each(a.sources_json) entry
            WHERE a.status='failed' AND json_extract(entry.value,'$.source_id')=?
                AND json_extract(entry.value,'$.attempts')=? ORDER BY a.started_at DESC,a.id DESC LIMIT 1''',
            (source_id,attempt)).fetchone()

    @staticmethod
    def reservation(connection,scope):
        return connection.execute('''SELECT a.id,a.sources_json,r.requested_at FROM chat_window_retries r
            JOIN chat_topic_attempts a ON a.id=r.window_id WHERE r.status='queued' AND a.scope_key=?
            ORDER BY r.requested_at,a.id LIMIT 1''',(scope,)).fetchone()
