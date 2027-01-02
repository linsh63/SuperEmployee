"""Accounts, project authorization, and the SQLite import worker."""

import base64
import binascii
import json
from hashlib import sha256
from pathlib import PurePosixPath
from secrets import token_urlsafe
import sqlite3
from time import perf_counter, time
from uuid import uuid4

from pwdlib import PasswordHash

from harness.ingestion.schema import CHANGE_EVIDENCE, PROJECTION_ACCESS
from .jobs import JobQueue
from .runtime import CacheStore, measure
from .storage import BlobStore, Database


password_hash = PasswordHash.recommended()
_dummy_hash = password_hash.hash("unused-password-for-missing-accounts")
SHARED_PROJECT = "shared"


class StoreError(Exception):
    def __init__(self, status, code):
        super().__init__(code)
        self.status = status
        self.code = code


def identifier():
    return uuid4().hex


def token_digest(token):
    return sha256(token.encode("utf-8")).hexdigest()


def filename(value):
    if not value or "\x00" in value or "\\" in value:
        raise StoreError(422, "invalid_filename")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.name:
        raise StoreError(422, "invalid_filename")
    return str(path)


class BackendStore:
    def __init__(self, root):
        self.database = Database(root)
        self.blobs = BlobStore(root / "originals")
        self.cache = CacheStore()
        self.jobs = JobQueue(self.database)

    def create_user(self, email, password):
        return self._save_user(email, password, is_admin=False)

    def bootstrap_admin(self, email, password):
        return self._save_user(email, password, is_admin=True)

    def _save_user(self, email, password, *, is_admin):
        email = email.strip().casefold()
        secured = password_hash.hash(password)
        user_id = identifier()
        try:
            with self.database.connect(write=True) as connection:
                if is_admin and connection.execute("SELECT 1 FROM users WHERE is_admin = 1").fetchone():
                    raise StoreError(409, "admin_already_initialized")
                connection.execute(
                    "INSERT INTO users VALUES (?, ?, ?, ?)", (user_id, email, secured, int(is_admin))
                )
        except sqlite3.IntegrityError as error:
            raise StoreError(409, "email_already_registered") from error
        return {"id": user_id, "email": email, "is_admin": is_admin}

    def create_session(self, user_id, *, ttl_seconds: int = 12 * 3600):
        token = token_urlsafe(32)
        now = time()
        with self.database.connect(write=True) as connection:
            self.actor_by_id(connection, user_id)
            connection.execute("DELETE FROM sessions WHERE user_id = ? AND expires_at <= ?", (user_id, now))
            connection.execute(
                "INSERT INTO sessions VALUES (?, ?, ?)", (token_digest(token), user_id, now + ttl_seconds)
            )
        return token

    def login(self, email, password):
        with self.database.connect() as connection:
            user = connection.execute(
                "SELECT id, password_hash FROM users WHERE email = ?", (email.strip().casefold(),)
            ).fetchone()
        verified = password_hash.verify(password, user["password_hash"] if user else _dummy_hash)
        if not user or not verified:
            raise StoreError(401, "invalid_credentials")
        return self.create_session(user["id"])

    def authenticate(self, token):
        with self.database.connect() as connection:
            user = connection.execute("""
                SELECT users.id, users.email, users.is_admin FROM sessions
                JOIN users ON users.id = sessions.user_id
                WHERE token_digest = ? AND expires_at > ?
            """, (token_digest(token), time())).fetchone()
        if user is None:
            raise StoreError(401, "invalid_session")
        return {**dict(user), "is_admin": bool(user["is_admin"])}

    def logout(self, token):
        with self.database.connect(write=True) as connection:
            connection.execute("DELETE FROM sessions WHERE token_digest = ?", (token_digest(token),))

    @staticmethod
    def actor_by_id(connection, user_id):
        actor = connection.execute(
            "SELECT id, email, is_admin FROM users WHERE id = ?", (user_id,),
        ).fetchone()
        if actor is None:
            raise StoreError(404, "not_found")
        return dict(actor)

    @staticmethod
    def _project_roles(connection, actor):
        cache=getattr(connection,'role_cache',None) if connection.in_transaction else None
        key=(actor['id'],bool(actor['is_admin']),connection.total_changes)
        if cache is not None and key in cache:return dict(cache[key])
        entries = connection.execute("""
            SELECT m.project_id, m.role, tp.team_id IS NULL AND common.id IS NULL AS legacy
            FROM memberships m
            LEFT JOIN team_projects tp ON tp.project_id = m.project_id
            LEFT JOIN teams common ON common.shared_project_id = m.project_id
            LEFT JOIN team_members tm ON tm.team_id = COALESCE(tp.team_id, common.id) AND tm.user_id = m.user_id
            WHERE m.user_id = ? AND tp.archived_at IS NULL
              AND (COALESCE(tp.team_id, common.id) IS NULL OR tm.user_id IS NOT NULL)
              AND NOT EXISTS (
                SELECT 1 FROM feishu_group_states state WHERE state.status != 'active' AND (
                  (tp.team_id=state.team_id AND tp.main_group_id=state.chat_id)
                  OR (tp.team_id IS NULL AND EXISTS (
                    SELECT 1 FROM feishu_room_origins origin WHERE origin.primary_project_id=m.project_id
                      AND origin.app_id=state.app_id AND origin.tenant_id=state.tenant_id AND origin.chat_id=state.chat_id
                  ))
                )
              )
        """, (actor["id"],)).fetchall()
        roles = {row["project_id"]: row["role"] for row in entries}
        if actor["is_admin"]:
            roles[SHARED_PROJECT] = "owner"
        elif any(row["legacy"] for row in entries):
            roles[SHARED_PROJECT] = "member"
        if cache is not None:cache[key]=dict(roles)
        return roles

    def _effective_project_roles(self, connection, actor, *, role_ceiling=None):
        if role_ceiling is None:
            return self._project_roles(connection, actor)
        current = self._project_roles(connection, self.actor_by_id(connection, actor["id"]))
        return {project: "owner" if role == role_ceiling[project] == "owner" else "member"
                for project, role in current.items() if project in role_ceiling}

    @staticmethod
    def _can_read(roles, project, visibility):
        return project in roles and (visibility == "project" or roles[project] == "owner")

    def list_projects(self, actor):
        with self.database.connect() as connection:
            revision = connection.execute("SELECT revision FROM runtime").fetchone()["revision"]
            key = (actor["id"], revision)
            rows = self.cache.get(key)
            if rows is None:
                roles = self._project_roles(connection, actor)
                rows = [
                    {**dict(row), "role": roles[row["id"]]}
                    for row in connection.execute("SELECT id, name FROM projects ORDER BY name, id")
                    if row["id"] in roles
                ]
                self.cache.put(key, rows)
            return rows

    def create_project(self, actor, name):
        if not actor["is_admin"]:
            raise StoreError(403, "project_management_required")
        name = name.strip()
        if not name:
            raise StoreError(422, "invalid_project_name")
        project_id = identifier()
        with self.database.connect(write=True) as connection:
            connection.execute("INSERT INTO projects VALUES (?, ?)", (project_id, name))
            connection.execute("INSERT INTO memberships VALUES (?, ?, 'owner')", (actor["id"], project_id))
            self.database.bump_revision(connection)
        self.cache.invalidate()
        return {"id": project_id, "name": name, "role": "owner"}

    def project_members(self, actor, project):
        with self.database.connect() as connection:
            role = self._project_roles(connection, actor).get(project)
            if role is None:
                raise StoreError(404, "not_found")
            if role != "owner":
                raise StoreError(403, "project_management_required")
            return [dict(row) for row in connection.execute("""
                SELECT u.id, u.email, m.role FROM memberships AS m JOIN users AS u ON u.id = m.user_id
                WHERE m.project_id = ? ORDER BY u.email, u.id
            """, (project,))]

    def set_membership(self, actor, project, user, role):
        with self.database.connect(write=True) as connection:
            roles = self._project_roles(connection, actor)
            if project == SHARED_PROJECT or not connection.execute(
                "SELECT 1 FROM projects WHERE id = ?", (project,)
            ).fetchone():
                raise StoreError(404, "not_found")
            if connection.execute("""
                SELECT 1 FROM team_projects WHERE project_id = ?
                UNION ALL SELECT 1 FROM teams WHERE shared_project_id = ?
            """, (project, project)).fetchone():
                if project not in roles and not actor["is_admin"]:
                    raise StoreError(404, "not_found")
                raise StoreError(403, "team_membership_managed")
            if not actor["is_admin"] and project not in roles:
                raise StoreError(404, "not_found")
            if not actor["is_admin"] and roles[project] != "owner":
                raise StoreError(403, "project_management_required")
            if role is None:
                connection.execute("DELETE FROM memberships WHERE project_id = ? AND user_id = ?", (project, user))
            else:
                if not connection.execute("SELECT 1 FROM users WHERE id = ?", (user,)).fetchone():
                    raise StoreError(404, "not_found")
                connection.execute("""
                    INSERT INTO memberships VALUES (?, ?, ?)
                    ON CONFLICT(user_id, project_id) DO UPDATE SET role = excluded.role
                """, (user, project, role))
            self.database.bump_revision(connection)
        self.cache.invalidate()

    def _require_import(self, connection, actor, project, visibility):
        roles = self._project_roles(connection, actor)
        if project not in roles:
            raise StoreError(404, "not_found")
        if ((visibility == "owners" and roles[project] != "owner")
                or project not in self._writable_projects(connection, roles)):
            raise StoreError(403, "project_management_required")

    @staticmethod
    def _writable_projects(connection, roles):
        common = {SHARED_PROJECT, *(row[0] for row in connection.execute("SELECT shared_project_id FROM teams"))}
        return {project for project, role in roles.items() if project not in common or role == "owner"}

    def queue_import(self, actor, project, name, content, attachments, visibility, request_id, *,
                     applies_to=(), governed=False, room_id=None):
        with self.database.connect() as connection:
            self._require_import(connection, actor, project, visibility)

        name = filename(name)
        if PurePosixPath(name).suffix.lower() not in {".md", ".markdown", ".txt", ".json"}:
            raise StoreError(422, "unsupported_source_type")
        body = content.encode("utf-8")
        files = {}
        for attachment in attachments:
            file_name = filename(attachment.name)
            if file_name in files:
                raise StoreError(422, "duplicate_attachment")
            try:
                files[file_name] = base64.b64decode(attachment.content_base64, validate=True)
            except (ValueError, binascii.Error) as error:
                raise StoreError(422, "invalid_attachment") from error

        digest = self.blobs.put(body)
        attachment_digests = {key: self.blobs.put(data) for key, data in files.items()}
        applicability = sorted(set(applies_to))
        if applicability and project != SHARED_PROJECT:
            raise StoreError(422, "invalid_applicability")
        fingerprint_fields = [digest, attachment_digests]
        if applicability:
            fingerprint_fields.append(applicability)
        if governed:
            fingerprint_fields.append("governed")
        if room_id:
            fingerprint_fields.append({"room_id": room_id})
        fingerprint = sha256(json.dumps(fingerprint_fields, sort_keys=True).encode()).hexdigest()

        with self.database.connect(write=True) as connection:
            self._require_import(connection, actor, project, visibility)
            if room_id and not connection.execute("""
                SELECT 1 FROM feishu_rooms f JOIN group_audiences a ON a.container_id = f.room_id
                JOIN json_each(a.members) m
                WHERE f.room_id = ? AND f.primary_project_id = ? AND a.complete = 1 AND m.value = ?
            """, (room_id, project, actor["id"])).fetchone():
                raise StoreError(404, "not_found")
            previous = connection.execute("""
                SELECT sources.id, sources.status, jobs.id AS job_id, jobs.error FROM sources
                JOIN jobs ON jobs.source_id = sources.id
                WHERE project_id = ? AND name = ? AND fingerprint = ? AND visibility = ?
            """, (project, name, fingerprint, visibility)).fetchone()
            if previous:
                status = previous["status"]
                if status == "failed" and previous["error"] in {"access_revoked", "lease_expired"}:
                    connection.execute("UPDATE sources SET status = 'queued' WHERE id = ?", (previous["id"],))
                    self.jobs.retry(connection, previous["job_id"], actor["id"], request_id)
                    status = "queued"
                return {"id": previous["id"], "status": status, "job_id": previous["job_id"]}

            source_id = identifier()
            connection.execute("""
                INSERT INTO sources VALUES (?, ?, ?, ?, ?, ?, ?, 'queued')
            """, (source_id, project, name, digest, fingerprint, visibility, actor["id"]))
            if governed:
                connection.execute("INSERT INTO governed_sources VALUES (?)", (source_id,))
            if room_id:
                connection.execute("INSERT INTO room_source_grants VALUES (?, ?)", (source_id, room_id))
            connection.executemany("INSERT INTO attachments VALUES (?, ?, ?, ?)", [
                (identifier(), source_id, key, file_digest) for key, file_digest in attachment_digests.items()
            ])
            for applicable_project in applicability:
                if not connection.execute("SELECT 1 FROM projects WHERE id = ?", (applicable_project,)).fetchone():
                    raise StoreError(404, "not_found")
                connection.execute("INSERT INTO source_applicability VALUES (?, ?)", (source_id, applicable_project))
            job_id = self.jobs.enqueue(connection, source_id, actor["id"], request_id)
            from harness.schedule.intake import enqueue_source
            enqueue_source(connection,source_id)
        return {"id": source_id, "job_id": job_id, "status": "queued"}

    def list_sources(self, actor, project):
        with self.database.connect() as connection:
            roles = self._project_roles(connection, actor)
            if project not in roles:
                raise StoreError(404, "not_found")
            rows = connection.execute(f"""
                SELECT id, project_id, name, status, visibility,
                    EXISTS (SELECT 1 FROM governed_sources WHERE source_id = s.id) AS governed
                FROM sources AS s WHERE project_id = ? AND (visibility = 'project' OR ? = 'owner')
                    AND {PROJECTION_ACCESS} AND NOT {CHANGE_EVIDENCE}
                ORDER BY name, id
            """, (project, roles[project], actor["id"]))
            return [{**dict(row), "governed": bool(row["governed"])} for row in rows]

    def _source(self, connection, actor, source_id):
        source = connection.execute(f"SELECT s.* FROM sources AS s WHERE s.id = ? AND {PROJECTION_ACCESS}",
                                    (source_id, actor["id"])).fetchone()
        roles = self._project_roles(connection, actor)
        if source is None or not self._can_read(roles, source["project_id"], source["visibility"]):
            raise StoreError(404, "not_found")
        return source

    def source_info(self, actor, source_id):
        with self.database.connect() as connection:
            source = self._source(connection, actor, source_id)
            info = {field: source[field] for field in ("id", "project_id", "name", "status", "visibility")}
            info["governed"] = connection.execute(
                "SELECT 1 FROM governed_sources WHERE source_id = ?", (source_id,),
            ).fetchone() is not None
            change = connection.execute("""
                SELECT kind, occurred_at, owner_verified FROM segment_change_evidence WHERE source_id = ?
            """, (source_id,)).fetchone()
            if change:
                info["change_evidence"] = dict(change)
            info["attachments"] = [dict(row) for row in connection.execute(
                "SELECT id, name FROM attachments WHERE source_id = ? ORDER BY name", (source_id,)
            )]
            origin = connection.execute("""
                SELECT c.id AS container_id, c.name, c.kind AS container_kind, g.origin
                FROM source_projections AS p JOIN segments AS g ON g.id = p.segment_id
                JOIN containers AS c ON c.id = g.container_id WHERE p.source_id = ?
            """, (source_id,)).fetchone()
            if origin:
                roles = self._project_roles(connection, actor)
                complete = all(row["project_id"] in roles for row in connection.execute(
                    "SELECT project_id FROM container_projects WHERE container_id = ?", (origin["container_id"],),
                ))
                info["origin"] = {"container_id": origin["container_id"], "container_kind": origin["container_kind"],
                                  "container_name": origin["name"] if complete else None,
                                  **json.loads(origin["origin"])}
            return info

    def source_file(self, actor, source_id, attachment_id=None):
        with self.database.connect() as connection:
            source = self._source(connection, actor, source_id)
            if source["status"] != "ready":
                raise StoreError(409, "source_not_ready")
            record = source
            if attachment_id is not None:
                record = connection.execute(
                    "SELECT name, digest FROM attachments WHERE id = ? AND source_id = ?",
                    (attachment_id, source_id),
                ).fetchone()
                if record is None:
                    raise StoreError(404, "not_found")
            path = self.blobs.path(record["digest"])
            if not path.is_file():
                raise StoreError(503, "source_file_unavailable")
            return record["name"], path

    def search(self, actor, project, query, limit):
        from harness.qa.retrieval import scope_filter

        query = query.strip()
        if not query:
            raise StoreError(422, "empty_query")
        with self.database.connect() as connection:
            roles = self._project_roles(connection, actor)
            snapshot = (self.database.revision(connection), time())
            scope, args = scope_filter(roles, [project], snapshot, inherit_unassigned_shared=True, actor_id=actor["id"])
            with measure("fts"):
                rows = connection.execute(f"""
                    SELECT s.id, s.project_id, s.name
                    FROM source_fts JOIN sources AS s ON s.id = source_fts.source_id
                    WHERE source_fts MATCH ? AND s.status = 'ready' AND {scope}
                    ORDER BY s.name, s.id LIMIT ?
                """, ('"' + query.replace('"', '""') + '"', *args, limit)).fetchall()
            return [dict(row) for row in rows]

    def job_info(self, actor, job_id):
        with self.database.connect() as connection:
            job = self.jobs.status(connection, job_id)
            if job is None:
                raise StoreError(404, "not_found")
            self._source(connection, actor, job["source_id"])
            return dict(job)

    def process_next(self):
        job = self.jobs.claim()
        if job is None:
            return False
        started = perf_counter()
        error = None
        try:
            text = self.blobs.path(job["digest"]).read_text(encoding="utf-8")
            if PurePosixPath(job["name"]).suffix.lower() == ".json":
                text = json.dumps(json.loads(text), ensure_ascii=False)
        except (OSError, ValueError, RecursionError):
            text, error = "", "source_parse_failed"

        with self.database.connect(write=True) as connection:
            claimed = connection.execute("""
                SELECT jobs.source_id, sources.project_id, visibility, users.id AS actor,
                       users.is_admin
                FROM jobs JOIN sources ON sources.id = source_id
                JOIN users ON users.id = actor_id
                WHERE jobs.id = ? AND lease_token = ? AND jobs.status = 'running'
            """, (job["id"], job["lease_token"])).fetchone()
            if claimed is None:
                return True

            actor = {"id": claimed["actor"], "is_admin": bool(claimed["is_admin"])}
            if error is None and connection.execute(
                "SELECT 1 FROM feishu_recalled_sources WHERE source_id = ?",
                (job["source_id"],),
            ).fetchone() is not None:
                error = "feishu_message_recalled"
            if error is None:
                try:
                    self._require_job_import(connection, actor, claimed)
                except StoreError:
                    error = "access_revoked"

            if error is None:
                connection.execute("DELETE FROM source_fts WHERE source_id = ?", (job["source_id"],))
                connection.execute("INSERT INTO source_fts VALUES (?, ?)", (job["source_id"], text))
                self.database.bump_revision(connection)
            connection.execute(
                "UPDATE sources SET status = ? WHERE id = ?",
                ("ready" if error is None else "failed", job["source_id"]),
            )
            if error is None:
                from harness.operating_memory.extractor import OperatingMemoryExtractor, auto_extract_enabled
                if auto_extract_enabled():
                    is_pending_review = connection.execute(
                        "SELECT 1 FROM schedule_review_publications WHERE source_id = ?",
                        (job["source_id"],),
                    ).fetchone() is not None
                    is_chat_proj = connection.execute(
                        """
                        SELECT 1 FROM source_projections sp
                        JOIN segments g ON g.id = sp.segment_id
                        JOIN containers c ON c.id = g.container_id
                        WHERE sp.source_id = ? AND c.kind = 'chat'
                        """,
                        (job["source_id"],),
                    ).fetchone() is not None
                    is_space_source = connection.execute(
                        "SELECT 1 FROM space_sources WHERE source_id = ?",
                        (job["source_id"],),
                    ).fetchone() is not None
                    if not is_pending_review and not is_chat_proj and not is_space_source:
                        OperatingMemoryExtractor(self, None).enqueue_in_transaction(
                            connection, actor["id"], job["source_id"], trigger_kind="document_ready",
                        )
            self.jobs.finish(connection, job["id"], round((perf_counter() - started) * 1_000, 3), error)
            if error is not None:
                self.database.bump_revision(connection)
        self.cache.invalidate()
        return True

    def _require_job_import(self, conn, actor, job):
        edit = conn.execute("""
            SELECT item.team_id, item.deleted_at, item.version AS current_version, x.version,
                   e.previous_scopes
            FROM space_sources x JOIN space_items item ON item.id = x.item_id
            JOIN space_edits e ON e.item_id = item.id AND e.version = x.version AND e.action != 'delete'
            WHERE x.source_id = ? AND e.actor_id = ?
        """, (job["source_id"], actor["id"])).fetchone()
        if edit is None:
            self._require_import(conn, actor, job["project_id"], job["visibility"])
            return
        roles = self._project_roles(conn, actor)
        previous = set(json.loads(edit["previous_scopes"]))
        team_member = conn.execute("SELECT 1 FROM team_members WHERE team_id = ? AND user_id = ?",
                                   (edit["team_id"], actor["id"])).fetchone()
        if (not team_member or edit["deleted_at"] is not None or edit["version"] != edit["current_version"]
                or (previous and not previous.intersection(roles))
                or job["project_id"] not in roles.keys() | previous):
            raise StoreError(403, "space_edit_access_revoked")

    def health(self, *, embeddings_ready=False):
        embeddings = "ready" if embeddings_ready else "unavailable"
        try:
            with self.database.connect() as connection:
                connection.execute("SELECT rowid FROM source_fts LIMIT 1").fetchone()
                worker = connection.execute("SELECT worker_at FROM runtime").fetchone()
        except sqlite3.Error:
            worker = None
        if worker is None:
            return {"status": "unavailable", "sqlite": "unavailable", "worker": "unknown", "embeddings": embeddings}
        worker_at = worker["worker_at"]
        active = worker_at is not None and time() - worker_at < 90
        return {"status": "ready" if active and embeddings_ready else "degraded", "sqlite": "ready",
                "worker": "ready" if active else "idle_or_offline", "embeddings": embeddings}
