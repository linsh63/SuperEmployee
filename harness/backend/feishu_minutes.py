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
            conn.execute("""
                INSERT INTO feishu_meeting_imports(id, project_id, source_id, url, minute_token, actor_id, available_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(project_id, minute_token) WHERE active = 1 DO UPDATE SET
                    source_id = excluded.source_id,
                    actor_id = CASE WHEN status = 'failed' THEN excluded.actor_id ELSE actor_id END,
                    status = CASE WHEN status = 'failed' THEN 'queued' ELSE status END,
                    available_at = CASE WHEN status = 'failed' THEN excluded.available_at ELSE available_at END,
                    attempts = CASE WHEN status = 'failed' THEN 0 ELSE attempts END,
                    error = CASE WHEN status = 'failed' THEN NULL ELSE error END
            """, (identifier(), project_id, source_id, url, token, actor["id"], time()))

    def _claim(self):
        with self.store.database.connect(write=True) as conn:
            now = time()
            conn.execute("""
                UPDATE feishu_meeting_imports SET status = 'failed', error = 'feishu_minutes_import_timeout', lease_token = NULL
                WHERE active = 1 AND status = 'running' AND available_at <= ? AND attempts >= ?
            """, (now, MAX_ATTEMPTS))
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
            WHERE p.project_id = ? AND p.team_id = ? AND p.archived_at IS NULL AND member.role IN ('owner', 'admin')
              AND identity.tenant_id = ? AND identity.app_id = ?
        """, (actor["id"], job["project_id"], self.setup.team_id,
              self.setup.adapter.workspace_id, self.setup.adapter.application_id)).fetchone()
        if row is None or job["project_id"] not in self.store._project_roles(conn, actor):
            raise StoreError(403, "feishu_minutes_importer_not_verified")
        return actor, row["open_id"]

    def _save(self, job, artifact, verified_open_id):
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
            if not conn.execute("""
                SELECT 1 FROM feishu_meeting_imports WHERE id = ? AND active = 1 AND lease_token = ?
            """, (job["id"], job["lease_token"])).fetchone():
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
            fingerprint = sha256(f"feishu-minutes:{job['id']}:{digest}".encode()).hexdigest()
            container_id = self.mixed._enqueue(conn, actor, title + ".json", "meeting", digest, fingerprint,
                                               [job["project_id"]], readers, {}, {}, job["id"])
            conn.execute("""
                UPDATE feishu_meeting_imports SET status = 'imported', container_id = ?, recorded_at = ?,
                    lease_token = NULL, error = NULL WHERE id = ?
            """, (container_id, artifact.recorded_at, job["id"]))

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
