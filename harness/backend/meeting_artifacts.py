"""Provider-confirmed meeting/Minutes relationships; original citations remain readable."""

import json
import logging
from time import time

from harness.channels.base import WireRequest
from harness.channels.feishu_minutes import MinuteLink, MinutesError
from .meeting_calendar import claim_sync,finish_sync
from .meeting_sources import container_state

logger = logging.getLogger(__name__)


def _turns(store,digest):
    try:
        raw = json.loads(store.blobs.path(digest).read_text(encoding="utf-8"))
        records = raw["minutes"]
        if not isinstance(records,list) or not records:
            return None
        return [record["text"].replace("\r\n","\n").strip() for record in records]
    except (OSError,UnicodeError,ValueError,KeyError,TypeError):
        return None


def _pairs(conn):
    return conn.execute("""
        SELECT link.project_id,f.container_id AS canonical,
               COALESCE(p.container_id,CASE WHEN m.project_id=link.project_id THEN m.container_id END) AS duplicate
        FROM feishu_meeting_links link JOIN feishu_meeting_imports f ON f.id=link.import_id
        JOIN feishu_live_meetings m ON m.id=link.session_id
        LEFT JOIN feishu_live_meeting_projects p ON p.session_id=m.id AND p.project_id=link.project_id
        WHERE link.equivalent=1 AND f.active=1 AND f.status='imported'
    """).fetchall()


def unique_archives(conn,actor,rows):
    visible = {(row["id"],row["project_id"]) for row in rows}
    hidden = {pair["duplicate"] for pair in _pairs(conn)
              if (pair["canonical"],pair["project_id"]) in visible
              and container_state(conn,pair["canonical"],pair["project_id"],actor)["status"]=="ready"}
    return [row for row in rows if row["id"] not in hidden]


def unique_evidence(conn,actor,evidence):
    visible = {(item.get("origin_container_id"),item["project_id"]) for item in evidence}
    hidden = {pair["duplicate"] for pair in _pairs(conn)
              if (pair["canonical"],pair["project_id"]) in visible
              and container_state(conn,pair["canonical"],pair["project_id"],actor)["status"]=="ready"}
    return [item for item in evidence if item.get("origin_container_id") not in hidden]


class MeetingArtifacts:
    def __init__(self,store,setup):
        self.store,self.setup = store,setup

    @property
    def scope(self):
        return self.setup.adapter.application_id,self.setup.adapter.workspace_id,self.setup.team_id

    def reconcile(self,*,force=False):
        token = claim_sync(self.store,self.scope,"artifacts",force)
        if not token:
            return False
        try:
            with self.store.database.connect() as conn:
                sessions = [dict(row) for row in conn.execute("""
                    SELECT m.* FROM feishu_live_meetings m LEFT JOIN feishu_recording_checks c ON c.session_id=m.id
                    WHERE m.app_id=? AND m.tenant_id=? AND m.team_id=? AND m.status='archived'
                      AND EXISTS (SELECT 1 FROM feishu_meeting_archives a JOIN feishu_meeting_imports f ON f.project_id=a.project_id
                          WHERE a.session_id=m.id AND a.active=1 AND f.active=1 AND f.status='imported')
                    ORDER BY COALESCE(c.checked_at,0),m.id LIMIT 30
                """,self.scope)]
            for session in sessions:
                error,link = None,None
                try:
                    response = self.setup.adapter.transport(WireRequest(provider="feishu",method="GET",
                        path=f"/open-apis/vc/v1/meetings/{session['meeting_id']}/recording"))
                    if isinstance(response,dict) and response.get("code")==0:
                        link = MinuteLink.parse(response["data"]["recording"]["url"])
                    else:
                        error = "meeting_recording_unavailable"
                except (OSError,MinutesError,KeyError,TypeError,ValueError):
                    error = "meeting_recording_unverified"
                with self.store.database.connect(write=True) as conn:
                    if not conn.execute("""SELECT 1 FROM feishu_meeting_sync WHERE app_id=? AND tenant_id=? AND team_id=?
                        AND task='artifacts' AND lease_token=?""",(*self.scope,token)).fetchone():
                        continue
                    conn.execute("""INSERT INTO feishu_recording_checks VALUES (?,?,?) ON CONFLICT(session_id)
                        DO UPDATE SET checked_at=excluded.checked_at,error=excluded.error""",(session["id"],time(),error))
                    if link is None:
                        continue
                    rows = conn.execute("""
                        SELECT f.*,a.container_id AS live_container,old.digest AS live_digest,c.digest AS minute_digest
                        FROM feishu_meeting_imports f JOIN containers c ON c.id=f.container_id
                        JOIN feishu_meeting_archives a ON a.project_id=f.project_id AND a.session_id=? AND a.active=1
                        JOIN containers old ON old.id=a.container_id
                        JOIN team_feishu_identities identity ON identity.team_id=? AND identity.user_id=f.actor_id
                            AND identity.app_id=? AND identity.tenant_id=?
                        WHERE f.active=1 AND f.status='imported' AND f.minute_token=?
                    """,(session["id"],self.scope[2],*self.scope[:2],link.token)).fetchall()
                    for row in rows:
                        first,second = _turns(self.store,row["live_digest"]),_turns(self.store,row["minute_digest"])
                        equivalent = bool(first and first==second)
                        previous = conn.execute("SELECT equivalent FROM feishu_meeting_links WHERE session_id=? AND project_id=? AND import_id=?",
                                                (session["id"],row["project_id"],row["id"])).fetchone()
                        conn.execute("""INSERT INTO feishu_meeting_links VALUES (?,?,?,?,?)
                            ON CONFLICT(session_id,project_id,import_id) DO UPDATE SET
                                equivalent=excluded.equivalent,verified_at=excluded.verified_at""",
                            (session["id"],row["project_id"],row["id"],int(equivalent),time()))
                        if (previous and bool(previous[0])!=equivalent) or (previous is None and equivalent):
                            self.store.database.bump_access_revision(conn)
                            self.store.cache.invalidate()
                        logger.info("feishu_meeting_artifact session=%s import=%s equivalent=%s",session["id"],row["id"],equivalent)
            return bool(sessions)
        finally:
            finish_sync(self.store,self.scope,"artifacts",token)
