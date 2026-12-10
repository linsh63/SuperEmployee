"""Import bound Feishu meeting artifacts using the existing mixed-ingestion queue."""

from hashlib import sha256
import json
import logging
import re
from time import time

from harness.channels.feishu_minutes import FeishuMinutesClient, MinuteLink, MinutesError
from harness.ingestion.classifier import split_units

from .store import StoreError, identifier


logger = logging.getLogger(__name__)
MAX_ATTEMPTS = 20
SPEAKER_LINE = re.compile(r"\S.*?\s+\d{2}:\d{2}:\d{2}(?:[.,]\d{1,3})?\s*")


def _utterances(transcript):
    lines = [line.strip() for line in transcript.splitlines() if line.strip()]
    starts = [i for i, line in enumerate(lines) if SPEAKER_LINE.fullmatch(line)]
    spans = ["\n".join(lines[start + 1:end]) for start, end in zip(starts, [*starts[1:], len(lines)])
             if start + 1 < end]
    return spans or lines


def meeting_link(source):
    if source["kind"] != "meeting" or source["provider"] != "feishu_minutes":
        return None
    value = source.get("externalRefId")
    if not value and "://" in source["name"]:
        value = source["name"]
    if not value:
        return None
    try:
        return MinuteLink.parse(value)
    except MinutesError as error:
        raise StoreError(422, error.code) from None


class FeishuMeetingImport:
    def __init__(self, store, mixed, setup):
        self.store, self.mixed, self.setup = store, mixed, setup
        self.client = FeishuMinutesClient(setup.adapter.transport) if setup else None

    def sync_bindings(self, conn, team_id, project_id, actor, sources):
        selected = {}
        for source in sources:
            if link := meeting_link(source):
                if link.token in selected:
                    raise StoreError(422, "duplicate_feishu_minutes")
                selected[link.token] = (source["id"], link.url)
        if selected and (self.setup is None or team_id != self.setup.team_id):
            raise StoreError(503, "feishu_not_connected")
        conn.execute("""
            UPDATE feishu_meeting_imports SET active = 0, lease_token = NULL
            WHERE project_id = ? AND active = 1 AND minute_token NOT IN (SELECT value FROM json_each(?))
        """, (project_id, json.dumps(list(selected))))
        for token, (source_id, url) in selected.items():
            active = conn.execute("""
                SELECT id FROM feishu_meeting_imports WHERE project_id=? AND minute_token=? AND active=1
            """, (project_id,token)).fetchone()
            if active:
                conn.execute("UPDATE feishu_meeting_imports SET source_id=? WHERE id=?", (source_id,active["id"]))
                continue
            retained = conn.execute("""
                SELECT * FROM feishu_meeting_imports WHERE project_id=? AND minute_token=? AND actor_id=? AND active=0
                ORDER BY rowid DESC LIMIT 1
            """, (project_id,token,actor["id"])).fetchone()
            if retained:
                conn.execute("""
                    UPDATE feishu_meeting_imports SET active=1,source_id=?,url=?,status='queued',
                        attempts=0,error=NULL,available_at=?,lease_token=NULL WHERE id=?
                """, (source_id,url,time(),retained["id"]))
                logger.info("feishu_minutes_import id=%s project=%s event=rebound",retained["id"],project_id)
                continue
            conn.execute("""
                INSERT INTO feishu_meeting_imports(id, project_id, source_id, url, minute_token, actor_id, available_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (identifier(), project_id, source_id, url, token, actor["id"], time()))

    def _claim(self):
        with self.store.database.connect(write=True) as conn:
            now = time()
            conn.execute("""
                UPDATE feishu_meeting_imports SET status = 'failed', error = 'feishu_minutes_import_timeout', lease_token = NULL
                WHERE active = 1 AND status = 'running' AND available_at <= ? AND attempts >= ?
                  AND project_id IN (SELECT project_id FROM team_projects WHERE team_id=?)
            """, (now, MAX_ATTEMPTS,self.setup.team_id))
            return conn.execute("""
                UPDATE feishu_meeting_imports SET status = 'running', available_at = ?, lease_token = ?, attempts = attempts + 1
                WHERE id = (
                    SELECT f.id FROM feishu_meeting_imports f JOIN team_projects p ON p.project_id = f.project_id
                    WHERE f.active = 1 AND f.status IN ('queued', 'running') AND f.available_at <= ?
                      AND p.team_id = ? AND p.archived_at IS NULL
                    ORDER BY f.available_at, f.id LIMIT 1
                ) RETURNING *
            """, (now + 90, identifier(), now, self.setup.team_id)).fetchone()

    def _importer(self, conn, job):
        actor = self.store.actor_by_id(conn, job["actor_id"])
        row = conn.execute("""
            SELECT identity.open_id FROM team_projects p
            JOIN team_members member ON member.team_id = p.team_id AND member.user_id = ?
            JOIN team_feishu_identities identity ON identity.team_id = member.team_id AND identity.user_id = member.user_id
            WHERE p.project_id = ? AND p.team_id = ? AND p.archived_at IS NULL
              AND identity.tenant_id = ? AND identity.app_id = ?
        """, (actor["id"], job["project_id"], self.setup.team_id,
              self.setup.adapter.workspace_id, self.setup.adapter.application_id)).fetchone()
        if row is None or job["project_id"] not in self.store._project_roles(conn, actor):
            raise StoreError(403, "feishu_minutes_importer_not_verified")
        return actor, row["open_id"]

    def _retry_intake(self, conn, container_id, *, only_revoked=False):
        record = conn.execute("SELECT * FROM containers WHERE id=?", (container_id,)).fetchone()
        if not record:
            raise StoreError(404,"not_found")
        self.mixed._projects(conn,record)
        if record["status"] == "failed" and (not only_revoked or record["error"] == "access_revoked"):
            conn.execute("""
                UPDATE containers SET status='queued',attempts=0,error=NULL,lease_token=NULL,lease_until=NULL,
                    model_calls=NULL,duration_ms=NULL WHERE id=?
            """,(container_id,))
        for job in conn.execute("""
            SELECT j.*,s.project_id,s.visibility FROM jobs j JOIN sources s ON s.id=j.source_id
            JOIN source_projections p ON p.source_id=s.id JOIN segments g ON g.id=p.segment_id
            WHERE g.container_id=? AND p.retired=0 AND j.status='failed' AND s.status='failed'
        """,(container_id,)).fetchall():
            if only_revoked and job["error"] != "access_revoked":
                continue
            actor=self.store.actor_by_id(conn,job["actor_id"])
            self.store._require_job_import(conn,actor,job)
            conn.execute("UPDATE sources SET status='queued' WHERE id=?",(job["source_id"],))
            self.store.jobs.retry(conn,job["id"],job["actor_id"],job["request_id"])

    def retry(self, actor, team_id, project_id, source_id):
        if self.setup is None or self.setup.team_id!=team_id:
            raise StoreError(503,"feishu_not_connected")
        with self.store.database.connect() as conn:
            job=conn.execute("""SELECT * FROM feishu_meeting_imports
                WHERE project_id=? AND source_id=? AND active=1""",(project_id,source_id)).fetchone()
            if not job:
                raise StoreError(404,"not_found")
            if job["actor_id"]!=actor["id"]:
                raise StoreError(403,"feishu_minutes_importer_not_verified")
            _,open_id=self._importer(conn,job)
        try:
            _,direct=self.client.verify_access(MinuteLink(job["minute_token"],job["url"]),open_id)
        except MinutesError as error:
            if not error.retryable:
                with self.store.database.connect(write=True) as conn:
                    changed=conn.execute("""UPDATE feishu_meeting_imports SET status='failed',error=?,lease_token=NULL
                        WHERE id=? AND active=1 AND status='imported' AND available_at=?
                          AND container_id IS ? AND lease_token IS ?""",
                        (error.code,job["id"],job["available_at"],job["container_id"],job["lease_token"])).rowcount
                    if changed:
                        self.store.database.bump_access_revision(conn)
                        self.store.cache.invalidate()
            raise StoreError(503 if error.retryable else 403,error.code) from None
        with self.store.database.connect(write=True) as conn:
            current=conn.execute("SELECT * FROM feishu_meeting_imports WHERE id=? AND active=1",(job["id"],)).fetchone()
            if not current or current["source_id"]!=source_id:
                raise StoreError(409,"source_configuration_changed")
            self._importer(conn,current)
            if current["status"] == "failed":
                conn.execute("""UPDATE feishu_meeting_imports SET status='queued',attempts=0,error=NULL,
                    available_at=?,lease_token=NULL WHERE id=?""",(time(),current["id"]))
            elif current["status"] == "imported" and current["container_id"]:
                from .meeting_maintenance import record_verification
                verified = [row[0] for row in conn.execute("""SELECT user_id FROM team_feishu_identities
                    WHERE team_id=? AND app_id=? AND tenant_id=? AND open_id IN (SELECT value FROM json_each(?))""",
                    (team_id,self.setup.adapter.application_id,self.setup.adapter.workspace_id,
                     json.dumps([key for key,perm in direct.items() if perm in {"view","edit","full_access"}])))]
                record_verification(self,conn,current["id"],current["container_id"],verified)
                self._retry_intake(conn,current["container_id"])
            logger.info("feishu_minutes_import id=%s project=%s event=retry_checked",current["id"],project_id)

    def _save(self, job, artifact, verified_open_id, *, retry_only_revoked=False):
        records = [{"id": f"turn-{idx}", "text": utterance}
                   for idx, utterance in enumerate(_utterances(artifact.transcript), 1)]
        content = json.dumps({"minutes": records, "summary": artifact.summary, "transcript": artifact.transcript},
                             ensure_ascii=False)
        raw = content.encode("utf-8")
        if len(raw) > 500_000:
            raise StoreError(422, "invalid_container_content")
        split_units(content, structured=True, kind="meeting")
        digest = self.store.blobs.put(raw)
        title = re.sub(r"[\\/\x00-\x1f]+", " ", artifact.title).strip()[:140] or "飞书会议"
        with self.store.database.connect(write=True) as conn:
            current = conn.execute("""
                SELECT * FROM feishu_meeting_imports WHERE id = ? AND active = 1 AND lease_token = ?
            """, (job["id"], job["lease_token"])).fetchone()
            if current is None:
                return
            expected_version = dict(job).get("verification_version")
            if expected_version is not None:
                verified = conn.execute("SELECT version,state FROM feishu_minutes_checks WHERE import_id=?",(job["id"],)).fetchone()
                if not verified or verified["version"]!=expected_version or verified["state"]!="active":
                    return
            actor, open_id = self._importer(conn, job)
            if open_id != verified_open_id or open_id not in artifact.readers:
                raise StoreError(403, "feishu_minutes_importer_not_verified")
            readers = [row["user_id"] for row in conn.execute("""
                SELECT identity.user_id FROM team_feishu_identities identity
                JOIN memberships member ON member.user_id = identity.user_id AND member.project_id = ?
                WHERE identity.team_id = ? AND identity.tenant_id = ? AND identity.app_id = ?
                  AND identity.open_id IN (SELECT value FROM json_each(?))
            """, (job["project_id"], self.setup.team_id, self.setup.adapter.workspace_id,
                  self.setup.adapter.application_id, json.dumps(sorted(artifact.readers))))]
            if current["container_id"]:
                prior=conn.execute("SELECT digest FROM containers WHERE id=?",(current["container_id"],)).fetchone()
                if prior and prior["digest"]==digest:
                    # Rebinding the same verified snapshot preserves all original evidence IDs.
                    # A fresh platform check may narrow the original grant, never broaden it.
                    from .meeting_maintenance import record_verification
                    record_verification(self,conn,job["id"],current["container_id"],readers)
                    conn.execute("""UPDATE feishu_meeting_imports SET status='imported',lease_token=NULL,error=NULL
                        WHERE id=?""",(job["id"],))
                    self._retry_intake(conn,current["container_id"],only_revoked=retry_only_revoked)
                    logger.info("feishu_minutes_import id=%s project=%s event=snapshot_reused",job["id"],job["project_id"])
                    return
                # Keep the old row as an inactive gate for its immutable snapshot.
                conn.execute("UPDATE feishu_meeting_imports SET active=0,lease_token=NULL WHERE id=?",(job["id"],))
                prior_import=job["id"]
                job={**dict(job),"id":identifier()}
                conn.execute("""INSERT INTO feishu_meeting_imports
                    (id,project_id,source_id,url,minute_token,actor_id,available_at,status,lease_token,attempts)
                    VALUES (?,?,?,?,?,?,?,'running',?,1)""",
                    (job["id"],job["project_id"],job["source_id"],job["url"],job["minute_token"],job["actor_id"],time(),job["lease_token"]))
                conn.execute("INSERT INTO feishu_minutes_grants SELECT ?,user_id FROM feishu_minutes_grants WHERE import_id=?",(job["id"],prior_import))
                self.store.database.bump_access_revision(conn)
                self.store.cache.invalidate()
            fingerprint = sha256(f"feishu-minutes:{job['id']}:{digest}".encode()).hexdigest()
            container_id = self.mixed._enqueue(conn, actor, title + ".json", "meeting", digest, fingerprint,
                                               [job["project_id"]], readers, {}, {}, job["id"])
            conn.execute("""
                UPDATE feishu_meeting_imports SET status = 'imported', container_id = ?, recorded_at = ?,
                    lease_token = NULL, error = NULL WHERE id = ?
            """, (container_id, artifact.recorded_at, job["id"]))
            from .meeting_maintenance import record_verification
            record_verification(self,conn,job["id"],container_id,readers)
            logger.info("feishu_minutes_import id=%s project=%s event=raw_imported container=%s",job["id"],job["project_id"],container_id)

    def process_next(self):
        if self.client is None or (job := self._claim()) is None:
            return False
        try:
            with self.store.database.connect() as conn:
                _, open_id = self._importer(conn, job)
            artifact = self.client.read(MinuteLink(job["minute_token"], job["url"]), open_id)
            self._save(job, artifact, open_id)
        except (StoreError, MinutesError, OSError, UnicodeError) as error:
            code = getattr(error, "code", "feishu_minutes_import_failed")
            retry = getattr(error, "retryable", False) and job["attempts"] < MAX_ATTEMPTS
            logger.info("feishu_minutes_import id=%s code=%s retry=%s", job["id"], code, retry)
            with self.store.database.connect(write=True) as conn:
                conn.execute("""
                    UPDATE feishu_meeting_imports SET status = ?, error = ?, available_at = ?, lease_token = NULL
                    WHERE id = ? AND active = 1 AND lease_token = ?
                """, ("queued" if retry else "failed", code, time() + 15, job["id"], job["lease_token"]))
        return True

    def reconcile_next(self, *, force=False):
        if self.setup is None:
            return False
        from .meeting_maintenance import verify_next_minutes
        return verify_next_minutes(self, force=force)
