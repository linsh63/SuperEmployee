"""Durable personal reminders and reports with current authorization at execution."""

from datetime import datetime, timedelta, timezone
import json
from time import time
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from harness.backend.store import StoreError, identifier
from harness.backend.teams import team_role
from .intake import project_team
from .reviews import content_digest


def next_weekly(now, timezone_name, local_time, weekday):
    try:
        zone = ZoneInfo(timezone_name)
        hour,minute = (int(part) for part in local_time.split(':'))
        if len(local_time) != 5 or not 0 <= hour <= 23 or not 0 <= minute <= 59 or not 0 <= weekday <= 6:
            raise ValueError
    except (ValueError,TypeError,ZoneInfoNotFoundError):
        raise StoreError(422,'invalid_schedule_time') from None
    local = datetime.fromtimestamp(now,zone)
    for days in range(15):
        date = local.date()+timedelta(days=days)
        if date.weekday() != weekday:
            continue
        candidate = datetime(date.year,date.month,date.day,hour,minute,tzinfo=zone,fold=0)
        normalized = datetime.fromtimestamp(candidate.timestamp(),zone)
        # Skip nonexistent spring-forward local times; use the first occurrence
        # of a repeated fall-back hour. Every occurrence has a stable UTC key.
        if (normalized.hour,normalized.minute) != (hour,minute):
            continue
        if candidate.timestamp() > now:
            return candidate.timestamp()
    raise StoreError(422,'invalid_schedule_time')


class PersonalSchedules:
    def __init__(self, store, qa, *, clock=time):
        self.store, self.qa, self.clock = store, qa, clock

    def _scope(self, connection, actor, team_id, projects):
        current = self.store.actor_by_id(connection,actor['id'])
        if team_role(connection,team_id,current['id']) is None:
            raise StoreError(404,'not_found')
        roles = self.store._project_roles(connection,current)
        if any(project not in roles or project_team(connection,project) != team_id for project in projects):
            raise StoreError(404,'not_found')
        return current

    def _read(self, connection, actor, key):
        row = connection.execute('SELECT * FROM personal_schedules WHERE id=? AND user_id=?',(key,actor['id'])).fetchone()
        if row is None:
            raise StoreError(404,'not_found')
        self._scope(connection,actor,row['team_id'],json.loads(row['project_ids']))
        return row

    @staticmethod
    def _payload(row):
        result = dict(row)
        result['project_ids'] = json.loads(row['project_ids'])
        return result

    def _configuration(self, body):
        kind,recurrence = body['kind'],body['recurrence']
        title,instruction = body['title'].strip(),body['instruction'].strip()
        projects = sorted(set(body.get('project_ids',[])))
        if (kind not in {'reminder','report'} or recurrence not in {'once','weekly'} or not title
                or len(title)>120 or not instruction or len(instruction)>4000
                or len(projects)>20 or (kind=='report' and not projects)):
            raise StoreError(422,'invalid_schedule')
        zone = body.get('timezone','Asia/Shanghai')
        try:
            ZoneInfo(zone)
        except (ValueError,ZoneInfoNotFoundError):
            raise StoreError(422,'invalid_schedule_time') from None
        local_time,weekday = body.get('local_time','00:00'),body.get('weekday')
        if recurrence == 'weekly':
            if type(weekday) is not int:
                raise StoreError(422,'invalid_schedule_time')
            due = next_weekly(self.clock(),zone,local_time,weekday)
        else:
            when = body.get('run_at')
            if not isinstance(when,datetime) or when.utcoffset() is None or when.timestamp() <= self.clock():
                raise StoreError(422,'invalid_schedule_time')
            due = when.timestamp()
            local_time = when.astimezone(ZoneInfo(zone)).strftime('%H:%M')
            weekday = None
        return {'title':title,'kind':kind,'instruction':instruction,'project_ids':projects,'recurrence':recurrence,
                'timezone':zone,'local_time':local_time,'weekday':weekday,'next_run_at':due}

    def create(self, actor, team_id, body):
        request = body.get('request_id') or identifier()
        fingerprint = content_digest({key:(value.isoformat() if isinstance(value,datetime) else value)
                                      for key,value in body.items() if key != 'request_id'})
        with self.store.database.connect(write=True) as connection:
            self._scope(connection,actor,team_id,[])
            previous = connection.execute('SELECT * FROM personal_schedule_requests WHERE user_id=? AND request_id=?',
                                          (actor['id'],request)).fetchone()
            if previous:
                row = self._read(connection,actor,previous['schedule_id'])
                if previous['payload_digest'] != fingerprint or row['team_id'] != team_id:
                    raise StoreError(409,'request_id_reused')
                return self._payload(row)
            config = self._configuration(body)
            self._scope(connection,actor,team_id,config['project_ids'])
            key,stamp = identifier(),self.clock()
            connection.execute("""INSERT INTO personal_schedules
                (id,team_id,user_id,title,kind,instruction,project_ids,recurrence,timezone,local_time,
                 weekday,next_run_at,status,created_at,updated_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,'active',?,?)""",
                (key,team_id,actor['id'],config['title'],config['kind'],config['instruction'],json.dumps(config['project_ids']),
                 config['recurrence'],config['timezone'],config['local_time'],config['weekday'],config['next_run_at'],stamp,stamp))
            connection.execute('INSERT INTO personal_schedule_requests VALUES (?,?,?,?)',
                               (actor['id'],request,fingerprint,key))
            return self._payload(self._read(connection,actor,key))

    def update(self, actor, key, body, revision):
        config = self._configuration(body)
        with self.store.database.connect(write=True) as connection:
            row = self._read(connection,actor,key)
            self._scope(connection,actor,row['team_id'],config['project_ids'])
            if row['revision'] != revision or row['status'] in {'cancelled','completed'}:
                raise StoreError(409,'schedule_changed')
            connection.execute("""UPDATE personal_schedules SET title=?,kind=?,instruction=?,project_ids=?,
                recurrence=?,timezone=?,local_time=?,weekday=?,next_run_at=?,revision=revision+1,updated_at=? WHERE id=?""",
                (config['title'],config['kind'],config['instruction'],json.dumps(config['project_ids']),config['recurrence'],
                 config['timezone'],config['local_time'],config['weekday'],config['next_run_at'],self.clock(),key))
            self._cancel_runs(connection,key)
            return self._payload(self._read(connection,actor,key))

    @staticmethod
    def _cancel_runs(connection,key):
        connection.execute("""UPDATE personal_schedule_runs SET status='cancelled',error='schedule_changed'
            WHERE schedule_id=? AND status IN ('queued','running')""",(key,))

    def action(self, actor, key, action, revision):
        if action not in {'pause','resume','cancel'}:
            raise StoreError(422,'invalid_schedule_action')
        with self.store.database.connect(write=True) as connection:
            row = self._read(connection,actor,key)
            in_flight = connection.execute("""SELECT 1 FROM personal_schedule_runs
                WHERE schedule_id=? AND status IN ('queued','running')""",(key,)).fetchone()
            terminal = row['status'] == 'cancelled' or (row['status'] == 'completed'
                and (action != 'cancel' or not in_flight))
            if row['revision'] != revision or terminal:
                raise StoreError(409,'schedule_changed')
            status = {'pause':'paused','resume':'active','cancel':'cancelled'}[action]
            due = row['next_run_at']
            if action == 'resume' and row['recurrence'] == 'weekly':
                due = next_weekly(self.clock(),row['timezone'],row['local_time'],row['weekday'])
            connection.execute('UPDATE personal_schedules SET status=?,next_run_at=?,revision=revision+1,updated_at=? WHERE id=?',
                               (status,due,self.clock(),key))
            self._cancel_runs(connection,key)
            return self._payload(self._read(connection,actor,key))

    def list(self, actor, team_id):
        with self.store.database.connect() as connection:
            self._scope(connection,actor,team_id,[])
            result=[]
            for row in connection.execute('SELECT * FROM personal_schedules WHERE team_id=? AND user_id=? ORDER BY created_at DESC,id DESC',
                                          (team_id,actor['id'])):
                try:
                    self._read(connection,actor,row['id'])
                except StoreError:
                    continue
                result.append(self._payload(row))
            return result

    def runs(self, actor, key):
        with self.store.database.connect() as connection:
            self._read(connection,actor,key)
            rows = connection.execute('SELECT * FROM personal_schedule_runs WHERE schedule_id=? ORDER BY due_at DESC,id DESC LIMIT 100',(key,))
            result=[]
            for row in rows:
                output = json.loads(row['result']) if row['result'] else None
                if output and output.get('run_id'):
                    self.qa._run(connection,actor,output['run_id'])
                result.append({'id':row['id'],'due_at':row['due_at'],'status':row['status'],
                               'result':output,'error':row['error'],'completed_at':row['completed_at']})
            return result

    def _claim(self):
        reports_enabled = self.qa is not None and self.qa.model is not None
        with self.store.database.connect(write=True) as connection:
            connection.execute("""UPDATE personal_schedule_runs SET status='failed',error='schedule_lease_expired',
                lease_token=NULL,lease_until=NULL WHERE status='running' AND lease_until<=?""",(self.clock(),))
            connection.execute("""UPDATE personal_schedules SET status='completed'
                WHERE recurrence='once' AND status='active' AND EXISTS (
                    SELECT 1 FROM personal_schedule_runs r WHERE r.schedule_id=personal_schedules.id
                    AND r.schedule_revision=personal_schedules.revision AND r.status IN ('completed','failed'))""")
            task = connection.execute("""SELECT * FROM personal_schedules WHERE status='active' AND next_run_at<=?
                AND (kind='reminder' OR ?) ORDER BY next_run_at,id LIMIT 1""",(self.clock(),int(reports_enabled))).fetchone()
            if task:
                connection.execute("""INSERT OR IGNORE INTO personal_schedule_runs
                    (id,schedule_id,schedule_revision,due_at,status,payload) VALUES (?,?,?,?,'queued',?)""",
                    (identifier(),task['id'],task['revision'],task['next_run_at'],json.dumps(self._payload(task))))
                if task['recurrence']=='weekly':
                    due = next_weekly(self.clock(),task['timezone'],task['local_time'],task['weekday'])
                    connection.execute('UPDATE personal_schedules SET next_run_at=? WHERE id=?',(due,task['id']))
            row = connection.execute("""UPDATE personal_schedule_runs SET status='running',lease_token=?,lease_until=?
                WHERE id=(SELECT id FROM personal_schedule_runs WHERE status='queued'
                    AND (json_extract(payload,'$.kind')='reminder' OR ?) ORDER BY due_at,id LIMIT 1)
                RETURNING *""",(identifier(),self.clock()+300,int(reports_enabled))).fetchone()
            return dict(row) if row else None

    def process_next(self):
        job = self._claim()
        if job is None:
            return False
        payload = json.loads(job['payload'])
        result,error,actor = None,None,None
        try:
            with self.store.database.connect() as connection:
                actor = self.store.actor_by_id(connection,payload['user_id'])
                current = self._read(connection,actor,payload['id'])
                if current['revision'] != job['schedule_revision'] or current['status'] in {'paused','cancelled'}:
                    raise StoreError(409,'schedule_changed')
            if payload['kind']=='reminder':
                result={'message':payload['instruction']}
            else:
                from harness.backend.chat import Chat
                reply = Chat(self.store,self.qa).ask(actor,payload['team_id'],'schedule_'+job['id'],
                    payload['instruction'],'schedule:'+job['id'],project_scope=payload['project_ids'])
                if reply['status'] not in {'answered','pending_confirmation','insufficient_evidence'}:
                    raise StoreError(409,'schedule_report_needs_clarification')
                result=reply
        except Exception as failure:
            error=failure.code if isinstance(failure,StoreError) else 'schedule_execution_failed'
        with self.store.database.connect(write=True) as connection:
            row=connection.execute('SELECT * FROM personal_schedule_runs WHERE id=?',(job['id'],)).fetchone()
            current=connection.execute('SELECT revision,status FROM personal_schedules WHERE id=?',(payload['id'],)).fetchone()
            if (row['status']!='running' or row['lease_token']!=job['lease_token']
                    or current['revision']!=job['schedule_revision'] or current['status'] in {'paused','cancelled'}):
                return True
            try:
                if actor is None:
                    raise StoreError(404,'not_found')
                self._read(connection,actor,payload['id'])
                if result and result.get('run_id'):
                    self.qa._run(connection,actor,result['run_id'])
            except StoreError:
                error='schedule_access_revoked'
            connection.execute("""UPDATE personal_schedule_runs SET status=?,result=?,error=?,completed_at=?,
                lease_token=NULL,lease_until=NULL WHERE id=?""",
                ('failed' if error else 'completed',json.dumps(result,ensure_ascii=False) if not error else None,error,self.clock(),job['id']))
            if payload['recurrence']=='once':
                connection.execute("""UPDATE personal_schedules SET status='completed'
                    WHERE id=? AND revision=? AND status='active'""",(payload['id'],job['schedule_revision']))
        return True
