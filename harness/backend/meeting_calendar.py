"""Verified event identity, schedule changes and admission guards for bound meetings."""

import json
import logging
from time import time
from urllib.parse import quote

from harness.channels.feishu_meetings import meeting_number
from .store import StoreError, identifier

logger = logging.getLogger(__name__)
INTERVAL = 30
MAX_AGE = 120
CALENDAR_ERRORS = {"meeting_calendar_cancelled","meeting_calendar_access_denied","meeting_rescheduled",
                   "meeting_calendar_unavailable","meeting_calendar_unverified","meeting_calendar_replaced"}


def claim_sync(store,scope,task,force=False):
    now,token = time(),identifier()
    with store.database.connect(write=True) as conn:
        conn.execute("INSERT OR IGNORE INTO feishu_meeting_sync(app_id,tenant_id,team_id,task) VALUES (?,?,?,?)",(*scope,task))
        return token if conn.execute("""UPDATE feishu_meeting_sync SET lease_token=?,lease_until=?,next_at=?
            WHERE app_id=? AND tenant_id=? AND team_id=? AND task=? AND (? OR next_at<=?)
              AND (lease_until IS NULL OR lease_until<=?)""",(token,now+90,now+INTERVAL,*scope,task,force,now,now)).rowcount else None


def finish_sync(store,scope,task,token):
    with store.database.connect(write=True) as conn:
        conn.execute("UPDATE feishu_meeting_sync SET lease_token=NULL,lease_until=NULL WHERE app_id=? AND tenant_id=? AND team_id=? AND task=? AND lease_token=?",
                     (*scope,task,token))


def schedule_for(conn,scope,number,at):
    return conn.execute("""SELECT e.* FROM feishu_calendar_events e JOIN feishu_calendar_numbers n
        ON n.app_id=e.app_id AND n.tenant_id=e.tenant_id AND n.team_id=e.team_id
        AND n.calendar_id=e.calendar_id AND n.event_id=e.event_id
        WHERE n.app_id=? AND n.tenant_id=? AND n.team_id=? AND n.meeting_no=?
        ORDER BY ABS(e.starts_at-?),e.starts_at,e.event_id LIMIT 1""",(*scope,number,at)).fetchone()


def admission_reason(conn,scope,number,at,*,auto=False,session_id=None):
    if session_id:
        admitted = conn.execute("SELECT * FROM feishu_calendar_admissions WHERE session_id=?",(session_id,)).fetchone()
        if admitted:
            row = conn.execute("""SELECT * FROM feishu_calendar_events WHERE app_id=? AND tenant_id=? AND team_id=?
                AND calendar_id=? AND event_id=?""",(*scope,admitted["calendar_id"],admitted["event_id"])).fetchone()
            if not row:
                return "meeting_calendar_unavailable"
            if row["starts_at"]!=admitted["starts_at"] or row["ends_at"]!=admitted["ends_at"]:
                return "meeting_rescheduled"
        else:
            row = schedule_for(conn,scope,number,at)
    else:
        row = schedule_for(conn,scope,number,at)
    if not row:
        return None  # Legacy/manual bindings without calendar provenance remain explicit invitations.
    if row["meeting_no"]!=number:
        return "meeting_calendar_replaced"
    if row["status"]!="active":
        return row["reason"] or "meeting_calendar_unavailable"
    if auto and time()-row["checked_at"]>MAX_AGE:
        return "meeting_calendar_unverified"
    if auto and not row["starts_at"]-300<=at<=row["ends_at"]+300:
        return "meeting_rescheduled"
    return None


def remember_admission(conn,scope,number,at,session_id):
    row = schedule_for(conn,scope,number,at)
    if row:
        conn.execute("INSERT OR IGNORE INTO feishu_calendar_admissions VALUES (?,?,?,?,?,?,?,?,?)",
                     (session_id,*scope,row["calendar_id"],row["event_id"],row["version"],row["starts_at"],row["ends_at"]))


class MeetingCalendar:
    def __init__(self,store,setup):
        self.store,self.setup = store,setup

    @property
    def scope(self):
        return self.setup.adapter.application_id,self.setup.adapter.workspace_id,self.setup.team_id

    @staticmethod
    def event_values(event,prior=None):
        if not isinstance(event,dict):
            return None
        status = ("cancelled" if event.get("status")=="cancelled" else
                  "unavailable" if event.get("visibility")=="private" else "active")
        if status!="active" and prior:
            return {**dict(prior),"status":status,"reason":"meeting_calendar_cancelled" if status=="cancelled" else "meeting_calendar_access_denied"}
        try:
            start = float(event["start_time"]["timestamp"])
            end = float(event.get("end_time",{}).get("timestamp",start+4*3600))
        except (KeyError,TypeError,ValueError,OverflowError):
            return None
        call = event.get("vchat")
        if not isinstance(call,dict) or call.get("vc_type")!="vc" or not 0<start<=end<10_000_000_000:
            return None
        reference = call.get("meeting_url")
        if isinstance(reference,str) and reference.startswith(("vc.feishu.cn/","vc.larksuite.com/","vc.larkoffice.com/")):
            reference = "https://"+reference
        number = meeting_number(reference) if isinstance(reference,str) else None
        title = event.get("summary")
        if not number or not isinstance(title,str) or not title.strip():
            return None
        return {"meeting_no":number,"title":title.strip()[:120],"starts_at":start,"ends_at":end,
                "status":status,"reason":None if status=="active" else "meeting_calendar_cancelled" if status=="cancelled" else "meeting_calendar_access_denied"}

    def _apply(self,conn,calendar,event,values,started):
        prior = conn.execute("""SELECT * FROM feishu_calendar_events WHERE app_id=? AND tenant_id=? AND team_id=?
            AND calendar_id=? AND event_id=?""",(*self.scope,calendar,event)).fetchone()
        if prior and prior["checked_at"]>started:
            return
        fields = ("meeting_no","title","starts_at","ends_at","status","reason")
        changed = prior is None or any(prior[key]!=values[key] for key in fields)
        conn.execute("""INSERT INTO feishu_calendar_events
            (app_id,tenant_id,team_id,calendar_id,event_id,meeting_no,title,starts_at,ends_at,status,reason,checked_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(app_id,tenant_id,team_id,calendar_id,event_id) DO UPDATE SET
                meeting_no=excluded.meeting_no,title=excluded.title,starts_at=excluded.starts_at,ends_at=excluded.ends_at,
                status=excluded.status,reason=excluded.reason,version=version+?,checked_at=excluded.checked_at""",
            (*self.scope,calendar,event,*(values[key] for key in fields),time(),int(changed)))
        conn.execute("INSERT OR IGNORE INTO feishu_calendar_numbers VALUES (?,?,?,?,?,?)",(*self.scope,calendar,event,values["meeting_no"]))
        if not changed:
            return
        blocked = values["status"]!="active" or (prior and any(prior[key]!=values[key] for key in ("meeting_no","starts_at","ends_at")))
        if blocked:
            reason = values["reason"] or "meeting_rescheduled"
            conn.execute("""UPDATE feishu_live_meetings SET status=CASE WHEN status IN ('queued','joining') THEN 'failed' ELSE 'ending' END,
                error=?,ended_at=?,available_at=?,lease_token=NULL,lease_until=NULL
                WHERE app_id=? AND tenant_id=? AND team_id=? AND status IN ('queued','joining','joined') AND id IN (
                    SELECT session_id FROM feishu_calendar_admissions WHERE app_id=? AND tenant_id=? AND team_id=?
                    AND calendar_id=? AND event_id=?)""",
                (reason,time(),time()+5,*self.scope,*self.scope,calendar,event))
        logger.info("feishu_calendar_observed event=%s state=%s changed=True",event,values["status"])

    def observe(self,entries,started):
        with self.store.database.connect(write=True) as conn:
            for entry in entries:
                event,calendar = entry.get("_event"),entry.get("_calendar")
                if not isinstance(event,str) or not event or len(event)>300 or not calendar:
                    continue
                values = self.event_values(entry.get("_raw"))
                if values:
                    self._apply(conn,calendar,event,values,started)

    def reconcile(self,*,force=False):
        with self.store.database.connect() as conn:
            bound = conn.execute("SELECT 1 FROM team_feishu_meeting_bindings WHERE team_id=? LIMIT 1",(self.scope[2],)).fetchone()
        if not bound:
            return False
        token = claim_sync(self.store,self.scope,"calendar",force)
        if not token:
            return False
        try:
            with self.store.database.connect() as conn:
                events = [dict(row) for row in conn.execute("""SELECT e.* FROM feishu_calendar_events e
                    WHERE e.app_id=? AND e.tenant_id=? AND e.team_id=? AND EXISTS(
                        SELECT 1 FROM team_feishu_meeting_bindings b JOIN feishu_calendar_numbers n
                          ON n.team_id=b.team_id AND n.meeting_no=b.meeting_no
                        WHERE n.app_id=e.app_id AND n.tenant_id=e.tenant_id AND n.team_id=e.team_id
                          AND n.calendar_id=e.calendar_id AND n.event_id=e.event_id)
                    ORDER BY e.checked_at,e.event_id LIMIT 100""",self.scope)]
            if not events:
                self.setup.calendar.list_meetings(observer=self.observe)
            for prior in events:
                started = time()
                try:
                    metadata = self.setup.calendar._get(f"/open-apis/calendar/v4/calendars/{quote(prior['calendar_id'],safe='')}")
                    if metadata.get("calendar_id")!=prior["calendar_id"] or not isinstance(metadata.get("role"),str):
                        continue
                    if not self.setup.calendar._readable(metadata):
                        values = {**prior,"status":"unavailable","reason":"meeting_calendar_access_denied"}
                    else:
                        data = self.setup.calendar._get(f"/open-apis/calendar/v4/calendars/{quote(prior['calendar_id'],safe='')}/events/{quote(prior['event_id'],safe='')}")
                        values = self.event_values(data.get("event"),prior)
                except StoreError as error:
                    if error.code not in {"permission_required","calendar_access_required"}:
                        continue
                    cancelled = getattr(error,"provider_code",None) in {193001,193003}
                    values = {**prior,"status":"cancelled" if cancelled else "unavailable",
                              "reason":"meeting_calendar_cancelled" if cancelled else "meeting_calendar_access_denied"}
                if values:
                    with self.store.database.connect(write=True) as conn:
                        if conn.execute("SELECT 1 FROM feishu_meeting_sync WHERE app_id=? AND tenant_id=? AND team_id=? AND task='calendar' AND lease_token=?",
                                        (*self.scope,token)).fetchone():
                            self._apply(conn,prior["calendar_id"],prior["event_id"],values,started)
            return True
        finally:
            finish_sync(self.store,self.scope,"calendar",token)
