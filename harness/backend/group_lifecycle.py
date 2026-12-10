"""Durable group availability, verified recovery, and fail-closed source access."""

from time import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

from harness.channels.base import WireRequest
from .feishu_bindings import binding_time, record_epoch, retire_room
from .feishu_memberships import identity_map, reconcile_roster
from .storage import Database
from .store import StoreError


LIFECYCLE_KINDS = {"bot_added", "bot_removed", "group_disbanded"}


def group_state(conn, app_id, tenant_id, chat_id):
    return conn.execute("SELECT * FROM feishu_group_states WHERE app_id=? AND tenant_id=? AND chat_id=?",
                        (app_id, tenant_id, chat_id)).fetchone()


def group_active(conn, app_id, tenant_id, chat_id):
    row = group_state(conn, app_id, tenant_id, chat_id)
    return row is None or row["status"] == "active"


def require_group_active(conn, app_id, tenant_id, chat_id):
    if not group_active(conn, app_id, tenant_id, chat_id):
        raise StoreError(404, "feishu_group_unavailable")


class GroupLifecycle:
    def __init__(self, store, adapter, *, team_id=None, bootstrap=(), bot_open_id=None):
        self.store, self.adapter, self.team_id = store, adapter, team_id
        self.bootstrap, self.bot_open_id = bootstrap, bot_open_id

    def _binding(self, chat_id):
        return (self.adapter.application_id, self.adapter.workspace_id, chat_id)

    def _known(self, conn, chat_id):
        app, tenant, _ = self._binding(chat_id)
        origins = conn.execute("""
            SELECT team_id FROM feishu_room_origins WHERE app_id=? AND tenant_id=? AND chat_id=?
            ORDER BY team_id IS NULL LIMIT 1
        """, (app, tenant, chat_id)).fetchone()
        if origins is not None:
            return True, origins["team_id"]
        configured = conn.execute("""
            SELECT p.team_id FROM team_projects p WHERE p.archived_at IS NULL AND p.main_group_id=?
              AND EXISTS (SELECT 1 FROM team_feishu_identities i WHERE i.team_id=p.team_id AND i.app_id=? AND i.tenant_id=?)
            UNION ALL SELECT s.team_id FROM team_feishu_sources s WHERE s.chat_id=?
              AND EXISTS (SELECT 1 FROM team_feishu_identities i WHERE i.team_id=s.team_id AND i.app_id=? AND i.tenant_id=?)
        """, (chat_id, app, tenant, chat_id, app, tenant)).fetchone()
        return (True, configured["team_id"]) if configured else (False, None)

    def _suspend(self, conn, chat_id, team_id, status, reason, event_at=None):
        scope = self._binding(chat_id)
        previous = group_state(conn, *scope)
        if previous and previous["status"] == "disbanded":
            return False
        if previous and previous["status"] == status and previous["reason"] == reason:
            if event_at is not None and (previous["event_at"] is None or event_at>previous["event_at"]):
                conn.execute("UPDATE feishu_group_states SET event_at=?,version=version+1,observed_at=? WHERE app_id=? AND tenant_id=? AND chat_id=?",
                             (event_at,time(),*scope))
            return False
        conn.execute("""
            INSERT INTO feishu_group_states(app_id,tenant_id,chat_id,team_id,status,reason,event_at,observed_at)
            VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(app_id,tenant_id,chat_id) DO UPDATE SET
                status=excluded.status, reason=excluded.reason, version=version+1,
                event_at=COALESCE(excluded.event_at,event_at), observed_at=excluded.observed_at
        """, (*scope, team_id, status, reason, event_at, time()))
        rooms = conn.execute("SELECT room_id FROM feishu_rooms WHERE app_id=? AND tenant_id=? AND chat_id=?", scope).fetchall()
        for room in rooms:
            retire_room(conn, room["room_id"])
        conn.execute("""
            UPDATE feishu_events SET status='failed',error='feishu_group_unavailable'
            WHERE status='queued' AND room_id IN (
                SELECT room_id FROM feishu_room_origins WHERE app_id=? AND tenant_id=? AND chat_id=?
            )
        """, scope)
        conn.execute("""
            UPDATE feishu_deliveries SET status='failed',error='feishu_group_unavailable'
            WHERE status='queued' AND event_id IN (
                SELECT e.id FROM feishu_events e JOIN feishu_room_origins f ON f.room_id=e.room_id
                WHERE f.app_id=? AND f.tenant_id=? AND f.chat_id=?
            )
        """, scope)
        Database.bump_access_revision(conn)
        self.store.cache.invalidate()
        return True

    def suspend(self, chat_id, status, reason):
        with self.store.database.connect(write=True) as conn:
            known, team = self._known(conn, chat_id)
            return self._suspend(conn, chat_id, team, status, reason) if known else False

    def accept(self, event):
        if (event.provider!="feishu" or (event.application_id,event.workspace_id) != (self.adapter.application_id,self.adapter.workspace_id)
                or event.kind not in LIFECYCLE_KINDS):
            return False
        with self.store.database.connect(write=True) as conn:
            known, team = self._known(conn, event.conversation_id)
            if not known:
                return False
            previous = group_state(conn, *self._binding(event.conversation_id))
            stamp = event.occurred_at.timestamp() if event.occurred_at else None
            if previous and stamp is not None:
                # Order platform notifications against platform notifications only.
                # A local/imprecise HTTP verification clock must never discard a new removal.
                cutoff = previous["event_at"] or 0
                if int(stamp*1000) < int(cutoff*1000):
                    return False
            inserted = conn.execute("""
                INSERT OR IGNORE INTO feishu_group_events(id,app_id,tenant_id,chat_id,payload,received_at,status)
                VALUES (?,?,?,?,?,?,'queued')
            """, (event.idempotency_key, *self._binding(event.conversation_id), event.model_dump_json(), time())).rowcount
            if not inserted:
                return False
            if event.kind != "bot_added":
                status = "disbanded" if event.kind == "group_disbanded" else "bot_removed"
                self._suspend(conn, event.conversation_id, team, status, "feishu_"+status, stamp)
            else:
                conn.execute("""
                    INSERT INTO feishu_group_states(app_id,tenant_id,chat_id,team_id,status,event_at,observed_at)
                    VALUES (?,?,?,?,'active',?,?) ON CONFLICT(app_id,tenant_id,chat_id) DO UPDATE SET
                        event_at=COALESCE(excluded.event_at,event_at),version=version+1,observed_at=excluded.observed_at
                """,(*self._binding(event.conversation_id),team,stamp,time()))
            return True

    def _get(self, path):
        try:
            result = self.adapter.transport(WireRequest(provider="feishu", method="GET", path=path))
        except OSError:
            return None, None
        if not isinstance(result, dict):
            return None, None
        return result.get("code"), result.get("data")

    def inspect(self, chat_id):
        sync_clock=getattr(type(self.adapter.transport),"sync_meeting_clock",None)
        if callable(sync_clock):
            self.adapter.transport.sync_meeting_clock()
        encoded=quote(chat_id,safe="")
        code, metadata = self._get(f"/open-apis/im/v1/chats/{encoded}")
        if code != 0 or not isinstance(metadata, dict):
            return self._failure(code)
        if metadata.get("chat_status") in {"dissolved", "dissolved_save"}:
            return {"status": "disbanded", "reason": "feishu_disbanded"}
        if metadata.get("external") or metadata.get("tenant_key", self.adapter.workspace_id) != self.adapter.workspace_id:
            return {"status": "unavailable", "reason": "feishu_group_scope_changed"}
        code, membership = self._get(f"/open-apis/im/v1/chats/{encoded}/members/is_in_chat")
        if code != 0:
            return self._failure(code)
        if not isinstance(membership, dict) or type(membership.get("is_in_chat")) is not bool:
            return {"status": "unknown"}
        if not membership["is_in_chat"]:
            return {"status": "bot_removed", "reason": "feishu_bot_removed"}
        roster = self.adapter.fetch_audience(chat_id)
        if not roster.complete:
            return {"status": "unknown"}
        return {"status": "active", "name": metadata.get("name"), "roster": roster,
                "verified_at": binding_time(self.adapter.transport)}

    @staticmethod
    def _failure(code):
        if code == 232011:
            return {"status": "bot_removed", "reason": "feishu_bot_removed"}
        if code in {232006,232010,232025,232034,99991672,99991679}:
            return {"status": "unavailable", "reason": "feishu_group_access_denied"}
        return {"status": "unknown"}

    def activate_verified(self, conn, chat_id, team_id, verified, *, expected_version=None):
        from .teams import grant_feishu_member
        from .group_answers import GroupAnswers

        scope = self._binding(chat_id)
        previous = group_state(conn, *scope)
        if previous and previous["status"] == "disbanded":
            return False
        if expected_version is not None and (previous["version"] if previous else 0) != expected_version:
            return False
        changed = previous is None or previous["status"] != "active"
        recovered = previous is not None and previous["status"] != "active"
        conn.execute("""
            INSERT INTO feishu_group_states(app_id,tenant_id,chat_id,team_id,status,verified_at,observed_at)
            VALUES (?,?,?,?,'active',?,?) ON CONFLICT(app_id,tenant_id,chat_id) DO UPDATE SET
                resumed_at=CASE WHEN status!='active' THEN excluded.verified_at ELSE resumed_at END,
                status='active',reason=NULL, version=version+CASE WHEN status!='active' THEN 1 ELSE 0 END,
                verified_at=excluded.verified_at,observed_at=excluded.observed_at
        """, (*scope, team_id, verified["verified_at"], time()))
        projects = conn.execute("""
            SELECT p.*,g.platform FROM team_projects p JOIN team_groups g ON g.id=p.main_group_id
            JOIN team_feishu_identities i ON i.team_id=p.team_id
            WHERE p.main_group_id=? AND p.archived_at IS NULL AND i.app_id=? AND i.tenant_id=?
            GROUP BY p.project_id
        """, (chat_id, scope[0], scope[1])).fetchall()
        binding = {"app_id": scope[0], "tenant_id": scope[1], "chat_id": chat_id}
        present = {member.id for member in verified["roster"].members
                   if member.namespace == "open_id" and member.tenant_id in (None,scope[1])}
        for project in projects:
            changed = reconcile_roster(conn, project, binding, verified["roster"], bootstrap=self.bootstrap) or changed
            for external_id,user_id in identity_map(conn, project, binding, self.bootstrap).items():
                if external_id in present:
                    changed = grant_feishu_member(conn, project, binding, user_id, external_id) or changed
            if recovered:
                record_epoch(conn, project["project_id"], *scope, verified["verified_at"])
        mapping = identity_map(conn, {"team_id":team_id}, binding, self.bootstrap) if team_id else dict(self.bootstrap)
        users = sorted({mapping[external] for external in present if external in mapping})
        complete = bool(users) and all(external in mapping or external==self.bot_open_id for external in present)
        for room in conn.execute("SELECT room_id FROM feishu_room_origins WHERE app_id=? AND tenant_id=? AND chat_id=?",scope):
            GroupAnswers._save_audience(conn, room["room_id"], users, complete)
        if recovered:
            self._resume_ingestion(conn,scope)
        if verified.get("name") and team_id:
            renamed=conn.execute("UPDATE team_groups SET name=? WHERE id=? AND team_id=? AND name!=?",
                                  (verified["name"],chat_id,team_id,verified["name"])).rowcount
            changed=bool(renamed) or changed
        if changed:
            Database.bump_access_revision(conn)
            self.store.cache.invalidate()
        return changed

    def _resume_ingestion(self,conn,scope):
        """Retry retained intake, never cancelled replies or an unauthorized actor."""
        from harness.ingestion.service import MixedIngestion

        auth=MixedIngestion(self.store,None)
        pending=conn.execute("""
            SELECT c.* FROM containers c JOIN room_messages m ON m.container_id=c.id
            JOIN feishu_room_origins origin ON origin.room_id=m.room_id
            WHERE origin.app_id=? AND origin.tenant_id=? AND origin.chat_id=?
              AND c.status='failed' AND c.error='access_revoked'
              AND NOT EXISTS (SELECT 1 FROM segments g WHERE g.container_id=c.id)
        """,scope).fetchall()
        for record in pending:
            try:
                auth._projects(conn,record)
            except StoreError:
                continue
            conn.execute("""UPDATE containers SET status='queued',attempts=0,error=NULL,lease_token=NULL,
                lease_until=NULL,model_calls=NULL,duration_ms=NULL WHERE id=?""",(record["id"],))
        jobs=conn.execute("""
            SELECT j.*,s.project_id,s.visibility FROM jobs j JOIN sources s ON s.id=j.source_id
            JOIN (
                SELECT source_id,room_id FROM room_source_grants
                UNION SELECT p.source_id,m.room_id FROM source_projections p
                    JOIN segments g ON g.id=p.segment_id JOIN room_messages m ON m.container_id=g.container_id
                UNION SELECT p.source_id,f.room_id FROM source_projections p
                    JOIN segments g ON g.id=p.segment_id JOIN feishu_files f ON f.container_id=g.container_id
            ) intake ON intake.source_id=s.id
            JOIN feishu_room_origins origin ON origin.room_id=intake.room_id
            WHERE origin.app_id=? AND origin.tenant_id=? AND origin.chat_id=?
              AND j.status='failed' AND j.error='access_revoked' AND s.status='failed'
        """,scope).fetchall()
        for job in jobs:
            try:
                actor=self.store.actor_by_id(conn,job["actor_id"])
                self.store._source(conn,actor,job["source_id"])
                self.store._require_job_import(conn,actor,job)
            except StoreError:
                continue
            conn.execute("UPDATE sources SET status='queued' WHERE id=?",(job["source_id"],))
            self.store.jobs.retry(conn,job["id"],job["actor_id"],job["request_id"])

    def reconcile(self, chat_id):
        with self.store.database.connect() as conn:
            known,team = self._known(conn,chat_id)
            previous = group_state(conn,*self._binding(chat_id))
            version = previous["version"] if previous else 0
            observed = previous["observed_at"] if previous else None
            if not known or (previous and previous["status"]=="disbanded"):
                return False
        observation = self.inspect(chat_id)
        if observation["status"] == "unknown":
            return False
        with self.store.database.connect(write=True) as conn:
            current = group_state(conn,*self._binding(chat_id))
            if (current["version"] if current else 0) != version or (current["observed_at"] if current else None)!=observed:
                return False
            if observation["status"] != "active":
                return self._suspend(conn,chat_id,team,observation["status"],observation["reason"])
            return self.activate_verified(conn,chat_id,team,observation,expected_version=version)

    def reconcile_all(self):
        with self.store.database.connect() as conn:
            groups = {row[0] for row in conn.execute("""
                SELECT chat_id FROM feishu_room_origins WHERE app_id=? AND tenant_id=? AND (? IS NULL OR team_id=?)
                UNION SELECT p.main_group_id FROM team_projects p WHERE p.archived_at IS NULL
                  AND (? IS NULL OR p.team_id=?) AND EXISTS (
                    SELECT 1 FROM team_feishu_identities i WHERE i.team_id=p.team_id AND i.app_id=? AND i.tenant_id=?)
                UNION SELECT s.chat_id FROM team_feishu_sources s WHERE (? IS NULL OR s.team_id=?) AND EXISTS (
                    SELECT 1 FROM team_feishu_identities i WHERE i.team_id=s.team_id AND i.app_id=? AND i.tenant_id=?)
            """, (self.adapter.application_id,self.adapter.workspace_id,self.team_id,self.team_id,
                  self.team_id,self.team_id,self.adapter.application_id,self.adapter.workspace_id,
                  self.team_id,self.team_id,self.adapter.application_id,self.adapter.workspace_id))}
        with ThreadPoolExecutor(max_workers=6) as pool:
            results=list(pool.map(self.reconcile,sorted(groups)))
        return any(results)
