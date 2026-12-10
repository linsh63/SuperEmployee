"""Lease-based revalidation of completed Minutes; immutable evidence is retained."""

from dataclasses import replace
import json
import logging
import re
from time import time

from harness.channels.feishu_minutes import MinuteLink, MinutesError
from .store import StoreError, identifier

logger = logging.getLogger(__name__)
CHECK_INTERVAL = 60


def record_verification(worker,conn,import_id,container_id,readers):
    """Publish a verified ACL without expanding the immutable original reader grant."""
    conn.execute("""INSERT OR IGNORE INTO feishu_minutes_grants(import_id,user_id)
        SELECT ?,user_id FROM container_readers WHERE container_id=?
          AND NOT EXISTS(SELECT 1 FROM feishu_minutes_grants WHERE import_id=?)""",(import_id,container_id,import_id))
    baseline = {row[0] for row in conn.execute("SELECT user_id FROM feishu_minutes_grants WHERE import_id=?",(import_id,))}
    current = baseline & set(readers)
    previous = conn.execute("SELECT * FROM feishu_minutes_checks WHERE import_id=?",(import_id,)).fetchone()
    if previous and (previous["app_id"],previous["tenant_id"])!=(worker.setup.adapter.application_id,worker.setup.adapter.workspace_id):
        raise StoreError(403,"feishu_connection_changed")
    old = (set() if previous and previous["state"]=="denied" else set(json.loads(previous["readers"]))
           if previous and previous["readers"] is not None else baseline)
    changed = old!=current or bool(previous and previous["state"]=="denied")
    conn.execute("""INSERT INTO feishu_minutes_checks(import_id,app_id,tenant_id,readers,checked_at,next_at)
        VALUES (?,?,?,?,?,?) ON CONFLICT(import_id) DO UPDATE SET state='active',readers=excluded.readers,
        reason=NULL,last_error=NULL,checked_at=excluded.checked_at,next_at=excluded.next_at,
        version=version+?,lease_token=NULL,lease_until=NULL""",
        (import_id,worker.setup.adapter.application_id,worker.setup.adapter.workspace_id,json.dumps(sorted(current)),time(),time()+CHECK_INTERVAL,int(changed)))
    conn.executemany("INSERT OR IGNORE INTO container_readers VALUES (?,?)",[(container_id,user) for user in baseline])
    if changed:
        worker.store.database.bump_access_revision(conn)
        worker.store.cache.invalidate()
    return current


def _claim(worker, force):
    now = time()
    setup = worker.setup
    with worker.store.database.connect(write=True) as conn:
        conn.execute("""
            INSERT OR IGNORE INTO feishu_minutes_checks(import_id,app_id,tenant_id)
            SELECT f.id,?,? FROM feishu_meeting_imports f JOIN team_projects p ON p.project_id=f.project_id
            WHERE p.team_id=? AND p.archived_at IS NULL AND f.active=1 AND f.status='imported'
        """, (setup.adapter.application_id,setup.adapter.workspace_id,setup.team_id))
        row = conn.execute("""
            SELECT f.* FROM feishu_minutes_checks c JOIN feishu_meeting_imports f ON f.id=c.import_id
            JOIN team_projects p ON p.project_id=f.project_id
            WHERE c.app_id=? AND c.tenant_id=? AND p.team_id=? AND p.archived_at IS NULL
              AND f.active=1 AND f.status='imported' AND (? OR c.next_at<=?)
              AND (c.lease_until IS NULL OR c.lease_until<=?)
            ORDER BY COALESCE(c.checked_at,0),c.import_id LIMIT 1
        """, (setup.adapter.application_id,setup.adapter.workspace_id,setup.team_id,force,now,now)).fetchone()
        if not row:
            return None
        lease = identifier()
        conn.execute("UPDATE feishu_minutes_checks SET lease_token=?,lease_until=? WHERE import_id=?",(lease,now+90,row["id"]))
        conn.execute("""INSERT OR IGNORE INTO feishu_minutes_grants(import_id,user_id)
            SELECT ?,user_id FROM container_readers WHERE container_id=?
              AND NOT EXISTS(SELECT 1 FROM feishu_minutes_grants WHERE import_id=?)""",(row["id"],row["container_id"],row["id"]))
        return dict(row),lease


def verify_next_minutes(worker, *, force=False):
    claimed = _claim(worker,force)
    if claimed is None:
        return False
    job,lease = claimed
    artifact,error,verified_access = None,None,None
    try:
        with worker.store.database.connect() as conn:
            _,open_id = worker._importer(conn,job)
        link = MinuteLink(job["minute_token"],job["url"])
        verified_access = worker.client.verify_access(link,open_id)
        artifact = worker.client.read(link,open_id,verified_access=verified_access)
    except (StoreError,MinutesError,OSError) as failure:
        error = getattr(failure,"code","feishu_minutes_unavailable")
    denied = error in {"feishu_minutes_permission_denied","feishu_minutes_acl_unverified",
                       "feishu_minutes_importer_not_verified","feishu_minutes_not_found","not_found"}
    with worker.store.database.connect(write=True) as conn:
        check = conn.execute("SELECT * FROM feishu_minutes_checks WHERE import_id=? AND lease_token=?",(job["id"],lease)).fetchone()
        current = conn.execute("SELECT * FROM feishu_meeting_imports WHERE id=?",(job["id"],)).fetchone()
        if not check:
            return True
        valid = (current and current["active"] and current["status"]=="imported"
                 and all(current[key]==job[key] for key in ("container_id","available_at","source_id")))
        if not valid:
            conn.execute("UPDATE feishu_minutes_checks SET lease_token=NULL,lease_until=NULL WHERE import_id=?",(job["id"],))
            return True
        baseline = {row[0] for row in conn.execute("SELECT user_id FROM feishu_minutes_grants WHERE import_id=?",(job["id"],))}
        old_allowed = (set() if check["state"]=="denied" else
                       set(json.loads(check["readers"])) if check["readers"] is not None else baseline)
        new_allowed = old_allowed
        if verified_access and not denied:
            # Save-time identity and project membership are checked again before publication.
            try:
                worker._importer(conn,current)
            except StoreError:
                denied,error,artifact,verified_access=True,"feishu_minutes_importer_not_verified",None,None
        if denied:
            new_allowed = set()
        elif verified_access:
            direct = verified_access[1]
            readable_open = sorted(key for key,perm in direct.items() if perm in {"view","edit","full_access"})
            current_readers = {row[0] for row in conn.execute("""SELECT user_id FROM team_feishu_identities
                WHERE team_id=? AND app_id=? AND tenant_id=? AND open_id IN (SELECT value FROM json_each(?))""",
                (worker.setup.team_id,worker.setup.adapter.application_id,worker.setup.adapter.workspace_id,
                 json.dumps(readable_open)))}
            # A partial result can revoke confirmed losses but cannot restore old denials.
            new_allowed = (baseline if artifact else old_allowed) & current_readers
        new_state = "denied" if denied else "active" if artifact else check["state"]
        changed = new_allowed!=old_allowed or new_state!=check["state"]
        conn.execute("""UPDATE feishu_minutes_checks SET state=?,readers=?,reason=?,last_error=?,version=version+?,
            checked_at=?,next_at=?,lease_token=NULL,lease_until=NULL WHERE import_id=? AND lease_token=?""",
            (new_state,
             json.dumps(sorted(new_allowed)) if verified_access or denied else check["readers"],
             error if denied else None if artifact else check["reason"],error,int(changed),time(),time()+CHECK_INTERVAL,job["id"],lease))
        if changed:
            worker.store.database.bump_access_revision(conn)
            worker.store.cache.invalidate()
        if artifact:
            title = re.sub(r"[\\/\x00-\x1f]+"," ",artifact.title).strip()[:140] or "飞书会议"
            renamed = conn.execute("UPDATE containers SET name=? WHERE id=? AND name!=?",(title+".json",job["container_id"],title+".json")).rowcount
            if renamed:
                worker.store.database.bump_revision(conn)
                worker.store.cache.invalidate()
            allowed_open = {row[0] for row in conn.execute("""SELECT open_id FROM team_feishu_identities
                WHERE team_id=? AND app_id=? AND tenant_id=? AND user_id IN (SELECT value FROM json_each(?))""",
                (worker.setup.team_id,worker.setup.adapter.application_id,worker.setup.adapter.workspace_id,json.dumps(sorted(baseline))))}
            artifact = replace(artifact,readers=frozenset(artifact.readers & allowed_open))
            intake_lease = identifier()
            conn.execute("UPDATE feishu_meeting_imports SET lease_token=? WHERE id=?",(intake_lease,job["id"]))
            job["lease_token"] = intake_lease
            job["verification_version"] = check["version"]+int(changed)
    if artifact:
        worker._save(job,artifact,open_id,retry_only_revoked=True)
        with worker.store.database.connect(write=True) as conn:
            active = conn.execute("""SELECT * FROM feishu_meeting_imports WHERE project_id=? AND minute_token=?
                AND active=1 AND actor_id=?""",(job["project_id"],job["minute_token"],job["actor_id"])).fetchone()
            if active and active["status"]=="imported":
                conn.execute("""INSERT OR IGNORE INTO feishu_minutes_checks(import_id,app_id,tenant_id,readers,checked_at,next_at)
                    VALUES (?,?,?,?,?,?)""",(active["id"],worker.setup.adapter.application_id,worker.setup.adapter.workspace_id,
                        json.dumps(sorted(new_allowed)),time(),time()+CHECK_INTERVAL))
                conn.executemany("INSERT OR IGNORE INTO feishu_minutes_grants VALUES (?,?)",[(active["id"],user) for user in baseline])
                conn.executemany("INSERT OR IGNORE INTO container_readers VALUES (?,?)",[(active["container_id"],user) for user in baseline])
    logger.info("feishu_minutes_check import=%s state=%s code=%s",job["id"],"verified" if artifact else "denied" if denied else "acl_verified_partial" if verified_access else "unknown",error)
    return True
