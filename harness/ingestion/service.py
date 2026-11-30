"""Durable mixed ingestion jobs and atomic, ACL-constrained source projection."""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import PurePosixPath
from time import perf_counter, time

from harness.backend.store import SHARED_PROJECT, StoreError, filename, identifier

from .classifier import (
    DECISION, PROPOSAL, classify, mentioned_projects, project_names, split_units, structured_records,
)


LEASE_SECONDS = 300
MAX_ATTEMPTS = 3


def _json(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True)


class MixedIngestion:
    def __init__(self, store, model):
        self.store = store
        self.model = model

    def _candidates(self, connection, actor, selected):
        roles = self.store._project_roles(connection, actor)
        writable = {project for project, role in roles.items() if project != SHARED_PROJECT or role == "owner"}
        if not selected:
            selected = writable
        if not selected or not set(selected) <= writable:
            raise StoreError(404, "not_found")
        return sorted(set(selected))

    def submit(self, actor, *, filename_value, kind, content, project_ids, reader_ids, aliases, request_id):
        name = filename(filename_value)
        if PurePosixPath(name).suffix.lower() not in {".md", ".markdown", ".txt", ".json"}:
            raise StoreError(422, "unsupported_source_type")
        try:
            raw = content.encode("utf-8")
        except UnicodeEncodeError:
            raise StoreError(422, "invalid_container_encoding") from None
        if not content.strip() or "\x00" in content or len(raw) > 500_000:
            raise StoreError(422, "invalid_container_content")
        if PurePosixPath(name).suffix.lower() == ".json":
            structured_records(content, kind)
        readers = sorted({actor["id"], *reader_ids})
        normalized_aliases = {project: sorted({alias.strip() for alias in labels if alias.strip()})
                              for project, labels in aliases.items()}
        with self.store.database.connect() as connection:
            projects = self._candidates(connection, actor, project_ids)
            if not normalized_aliases.keys() <= set(projects):
                raise StoreError(422, "invalid_project_aliases")
            for reader in readers:
                self.store.actor_by_id(connection, reader)
        digest = self.store.blobs.put(raw)
        fingerprint = sha256(_json([name, kind, digest, projects, readers, normalized_aliases]).encode()).hexdigest()
        with self.store.database.connect(write=True) as connection:
            self._candidates(connection, actor, projects)
            prior = connection.execute("""
                SELECT id, status, error FROM containers WHERE actor_id = ? AND fingerprint = ?
            """, (actor["id"], fingerprint)).fetchone()
            if prior:
                status = prior["status"]
                if status == "failed" and prior["error"] in {
                    "model_not_configured", "model_unavailable", "access_revoked", "lease_expired",
                }:
                    connection.execute("""
                        UPDATE containers SET status = 'queued', attempts = 0, error = NULL,
                            model_calls = NULL, duration_ms = NULL, request_id = ? WHERE id = ?
                    """, (request_id, prior["id"]))
                    status = "queued"
                return {"id": prior["id"], "status": status}
            container = identifier()
            connection.execute("""
                INSERT INTO containers(id, name, kind, digest, fingerprint, actor_id, request_id, created_at, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'queued')
            """, (container, name, kind, digest, fingerprint, actor["id"], request_id, time()))
            connection.executemany("INSERT INTO container_readers VALUES (?, ?)", [(container, r) for r in readers])
            connection.executemany("INSERT INTO container_projects VALUES (?, ?, ?)", [
                (container, project, _json(normalized_aliases.get(project, []))) for project in projects
            ])
        return {"id": container, "status": "queued"}

    def _visible_container(self, connection, actor, container_id):
        row = connection.execute("""
            SELECT c.* FROM containers AS c JOIN container_readers AS a ON a.container_id = c.id
            WHERE c.id = ? AND a.user_id = ?
        """, (container_id, actor["id"])).fetchone()
        roles = self.store._project_roles(connection, actor)
        projects = {item["project_id"] for item in connection.execute(
            "SELECT project_id FROM container_projects WHERE container_id = ?", (container_id,),
        )}
        if row is None or not projects <= roles.keys():
            raise StoreError(404, "not_found")
        return row

    def status(self, actor, container_id):
        with self.store.database.connect() as connection:
            row = self._visible_container(connection, actor, container_id)
            segments = connection.execute("""
                SELECT g.*, p.source_id, s.status AS source_status, a.revision
                FROM segments AS g
                LEFT JOIN source_projections AS p ON p.segment_id = g.id AND p.retired = 0
                LEFT JOIN sources AS s ON s.id = p.source_id
                LEFT JOIN qa_index_availability AS a ON a.source_id = p.source_id
                WHERE g.container_id = ? ORDER BY g.ordinal
            """, (container_id,)).fetchall()
            indexes = [item for item in segments if item["source_id"]]
            index_status = "waiting"
            if row["status"] == "failed" or any(item["source_status"] == "failed" for item in indexes):
                index_status = "failed"
            elif row["status"] == "classified":
                if not indexes:
                    index_status = "no_projections"
                elif all(item["source_status"] == "ready" and item["revision"] is not None for item in indexes):
                    index_status = "ready"
            return {**{key: row[key] for key in ("id", "name", "kind", "status", "model_calls", "duration_ms", "error")},
                    "index_status": index_status,
                    "segments": [{
                        **{key: item[key] for key in ("id", "kind", "method", "source_id")},
                        "project_ids": json.loads(item["project_ids"]),
                        "origin": json.loads(item["origin"]),
                        "references": json.loads(item["reference_origins"]),
                    } for item in segments]}

    def raw(self, actor, container_id):
        with self.store.database.connect() as connection:
            row = self._visible_container(connection, actor, container_id)
            path = self.store.blobs.path(row["digest"])
            if not path.is_file():
                raise StoreError(503, "source_file_unavailable")
            return path

    def _claim(self):
        with self.store.database.connect(write=True) as connection:
            now = time()
            connection.execute("""
                UPDATE containers SET status = 'failed', error = 'lease_expired',
                    lease_until = NULL, lease_token = NULL
                WHERE status = 'running' AND lease_until <= ? AND attempts >= ?
            """, (now, MAX_ATTEMPTS))
            return connection.execute("""
                UPDATE containers SET status = 'running', attempts = attempts + 1, lease_until = ?, lease_token = ?
                WHERE id = (SELECT id FROM containers
                    WHERE status = 'queued' OR (status = 'running' AND lease_until <= ?)
                    ORDER BY created_at, id LIMIT 1)
                RETURNING *
            """, (now + LEASE_SECONDS, identifier(), now)).fetchone()

    def _projects(self, connection, job):
        actor = self.store.actor_by_id(connection, job["actor_id"])
        rows = connection.execute("""
            SELECT p.id, p.name, b.aliases FROM container_projects AS b JOIN projects AS p ON p.id = b.project_id
            WHERE b.container_id = ? ORDER BY p.id
        """, (job["id"],)).fetchall()
        try:
            self._candidates(connection, actor, [row["id"] for row in rows])
        except StoreError:
            raise StoreError(404, "access_revoked") from None
        return actor, [{"id": row["id"], "name": row["name"], "aliases": json.loads(row["aliases"])}
                       for row in rows]

    def _renew(self, job):
        with self.store.database.connect(write=True) as connection:
            if not connection.execute("""
                UPDATE containers SET lease_until = ?
                WHERE id = ? AND lease_token = ? AND status = 'running' RETURNING id
            """, (time() + LEASE_SECONDS, job["id"], job["lease_token"])).fetchone():
                raise StoreError(409, "lease_expired")
            self._projects(connection, job)

    def _project(self, connection, actor, segment_id, project, digest, request_id):
        self.store._require_import(connection, actor, project, "project")
        source = identifier()
        fingerprint = sha256(_json([segment_id, source, digest]).encode()).hexdigest()
        # Use a neutral name in model context; full container names are origin metadata.
        connection.execute("""
            INSERT INTO sources VALUES (?, ?, '混源原文片段.txt', ?, ?, 'project', ?, 'queued')
        """, (source, project, digest, fingerprint, actor["id"]))
        if project == SHARED_PROJECT:
            connection.execute("INSERT INTO source_applicability VALUES (?, ?)", (source, SHARED_PROJECT))
        connection.execute("INSERT INTO source_projections(source_id, segment_id) VALUES (?, ?)", (source, segment_id))
        self.store.jobs.enqueue(connection, source, actor["id"], request_id)
        return source

    def _finish(self, job, segments, digests, calls, started, error=None):
        with self.store.database.connect(write=True) as connection:
            if not connection.execute("""
                SELECT 1 FROM containers WHERE id = ? AND lease_token = ? AND status = 'running'
            """, (job["id"], job["lease_token"])).fetchone():
                return
            if error is None:
                try:
                    actor, _ = self._projects(connection, job)
                except StoreError as failure:
                    error = failure.code
            if error is None:
                for ordinal, (segment, digest) in enumerate(zip(segments, digests, strict=True), 1):
                    segment_id = identifier()
                    connection.execute("INSERT INTO segments VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (
                        segment_id, job["id"], ordinal, segment.kind, segment.method, _json(segment.project_ids),
                        _json(asdict(segment.origin)), _json([asdict(origin) for origin in segment.references]),
                    ))
                    if digest is not None:
                        self._project(connection, actor, segment_id, segment.project_ids[0], digest, job["request_id"])
            connection.execute("""
                UPDATE containers SET status = ?, error = ?, duration_ms = ?, model_calls = ?,
                    lease_until = NULL, lease_token = NULL WHERE id = ?
            """, ("failed" if error else "classified", error, round((perf_counter() - started) * 1000, 3),
                  calls, job["id"]))

    def process_next(self):
        job = self._claim()
        if job is None:
            return False
        started = perf_counter()
        calls = 0

        def before_call():
            nonlocal calls
            self._renew(job)
            calls += 1

        try:
            with self.store.database.connect() as connection:
                _, projects = self._projects(connection, job)
            raw = self.store.blobs.path(job["digest"]).read_bytes().decode("utf-8")
            units = split_units(raw, structured=PurePosixPath(job["name"]).suffix.lower() == ".json", kind=job["kind"])
            segments, _ = classify(units, projects, self.model, before_call=before_call)
            digests = [self.store.blobs.put(item.text.encode("utf-8")) if item.kind == "fact" else None
                       for item in segments]
        except (StoreError, OSError, UnicodeError) as failure:
            self._finish(job, [], [], calls, started,
                         error=failure.code if isinstance(failure, StoreError) else "source_file_unavailable")
        else:
            self._finish(job, segments, digests, calls, started)
        return True

    def confirm_assignment(self, actor, container_id, segment_id, project_id, request_id):
        with self.store.database.connect(write=True) as connection:
            container = self._visible_container(connection, actor, container_id)
            if container["actor_id"] != actor["id"]:
                raise StoreError(404, "not_found")
            _, projects = self._projects(connection, container)
            if project_id not in {project["id"] for project in projects}:
                raise StoreError(404, "not_found")
            row = connection.execute("SELECT * FROM segments WHERE id = ? AND container_id = ?",
                                     (segment_id, container_id)).fetchone()
            if row is None:
                raise StoreError(404, "not_found")
            if row["kind"] not in {"fact", "ambiguous"}:
                raise StoreError(409, "segment_requires_review")
            origin = json.loads(row["origin"])
            try:
                raw = self.store.blobs.path(container["digest"]).read_bytes().decode("utf-8")
                fragment = raw[origin["char_start"]:origin["char_end"]]
                if origin["record_id"] is not None:
                    fragment = json.loads(fragment)["text"][origin["record_text_start"]:origin["record_text_end"]]
            except (OSError, ValueError, KeyError, TypeError):
                raise StoreError(503, "source_file_unavailable") from None
            if (PROPOSAL.search(fragment) or DECISION.search(fragment)
                    or mentioned_projects(fragment, project_names(projects)) - {project_id}):
                raise StoreError(409, "segment_requires_review")
            current = connection.execute("""
                SELECT p.source_id, s.project_id FROM source_projections AS p JOIN sources AS s ON s.id = p.source_id
                WHERE p.segment_id = ? AND p.retired = 0
            """, (segment_id,)).fetchone()
            if current and current["project_id"] == project_id:
                return {"id": segment_id, "source_id": current["source_id"], "project_ids": [project_id]}
            connection.execute("UPDATE source_projections SET retired = 1 WHERE segment_id = ?", (segment_id,))
            digest = self.store.blobs.put(fragment.encode("utf-8"))
            source = self._project(connection, actor, segment_id, project_id, digest, request_id)
            connection.execute("""
                UPDATE segments SET kind = 'fact', method = 'review', project_ids = ?, reference_origins = '[]' WHERE id = ?
            """, (_json([project_id]), segment_id))
            self.store.database.bump_revision(connection)
        self.store.cache.invalidate()
        return {"id": segment_id, "source_id": source, "project_ids": [project_id]}
