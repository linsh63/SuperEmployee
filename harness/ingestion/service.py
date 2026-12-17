"""Durable mixed ingestion jobs and atomic, ACL-constrained source projection."""

from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import PurePosixPath
from threading import Lock
from time import perf_counter, time

from harness.backend.store import SHARED_PROJECT, StoreError, filename, identifier

from .classifier import (
    CANCELLATION, CHANGE_KINDS, DECISION, PROPOSAL, SCHEDULE_CHANGE, Segment, _rule_change, classify,
    explicit_projects, project_names, split_units, structured_records,
)
from .schema import CONTAINER_READER_ACCESS


LEASE_SECONDS = 300
MAX_ATTEMPTS = 3
CHAT_WORKERS = 3


def _json(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True)


class MixedIngestion:
    def __init__(self, store, model, *, knowledge_clock=None, direct_room_binding=None):
        self.store = store
        self.model = model
        self.knowledge_clock = knowledge_clock
        self.direct_room_binding = (
            bool(direct_room_binding)
            if direct_room_binding is not None
            else os.environ.get("HARNESS_WRITE_ADMISSION_MODE") == "topic_state_machine"
        )

    def _candidates(self, connection, actor, selected):
        roles = self.store._project_roles(connection, actor)
        writable = self.store._writable_projects(connection, roles)
        if not selected:
            selected = writable
        if not selected or not set(selected) <= writable:
            raise StoreError(404, "not_found")
        return sorted(set(selected))

    def submit(self, actor, *, filename_value, kind, content, project_ids, reader_ids, aliases, request_id,
               record_provenance=None):
        name = filename(filename_value)
        if PurePosixPath(name).suffix.lower() not in {".md", ".markdown", ".txt", ".json"}:
            raise StoreError(422, "unsupported_source_type")
        try:
            raw = content.encode("utf-8")
        except UnicodeEncodeError:
            raise StoreError(422, "invalid_container_encoding") from None
        if not content.strip() or "\x00" in content or len(raw) > 500_000:
            raise StoreError(422, "invalid_container_content")
        records = (structured_records(content, kind)
                   if PurePosixPath(name).suffix.lower() == ".json" else [])
        provenance = record_provenance or {}
        if provenance and not actor["is_admin"]:
            raise StoreError(403, "record_attestation_required")
        if not provenance.keys() <= {origin.record_id for _, origin, _ in records}:
            raise StoreError(422, "invalid_record_provenance")
        provenance = {key: (value["author_id"], value["occurred_at"].timestamp())
                      for key, value in provenance.items()}
        if provenance:
            now = self.knowledge_clock().timestamp() if self.knowledge_clock else time()
            if any(occurred_at > now for _, occurred_at in provenance.values()):
                raise StoreError(422, "invalid_record_provenance")
        readers = sorted({actor["id"], *reader_ids})
        normalized_aliases = {project: sorted({alias.strip() for alias in labels if alias.strip()})
                              for project, labels in aliases.items()}
        with self.store.database.connect() as connection:
            projects = self._candidates(connection, actor, project_ids)
            if not normalized_aliases.keys() <= set(projects):
                raise StoreError(422, "invalid_project_aliases")
            for reader in readers:
                self.store.actor_by_id(connection, reader)
            for author, _ in set(provenance.values()):
                self.store.actor_by_id(connection, author)
        digest = self.store.blobs.put(raw)
        fingerprint_input = [name, kind, digest, projects, readers, normalized_aliases]
        if provenance:
            fingerprint_input.append(provenance)
        fingerprint = sha256(_json(fingerprint_input).encode()).hexdigest()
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
            container = self._enqueue(connection, actor, name, kind, digest, fingerprint, projects, readers,
                                      normalized_aliases, provenance, request_id)
        return {"id": container, "status": "queued"}

    @staticmethod
    def _enqueue(connection, actor, name, kind, digest, fingerprint, projects, readers, aliases, provenance, request_id):
        container = identifier()
        connection.execute("""
            INSERT INTO containers(id, name, kind, digest, fingerprint, actor_id, request_id, created_at, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'queued')
        """, (container, name, kind, digest, fingerprint, actor["id"], request_id, time()))
        connection.executemany("INSERT INTO container_readers VALUES (?, ?)", [(container, r) for r in readers])
        connection.executemany("INSERT INTO container_projects VALUES (?, ?, ?)", [
            (container, project, _json(aliases.get(project, []))) for project in projects
        ])
        connection.executemany("INSERT INTO container_record_provenance VALUES (?, ?, ?, ?)", [
            (container, key, author, occurred_at) for key, (author, occurred_at) in provenance.items()
        ])
        return container

    def _visible_container(self, connection, actor, container_id):
        row = connection.execute(f"""
            SELECT c.* FROM containers AS c JOIN container_readers AS a ON a.container_id = c.id
            WHERE c.id = ? AND a.user_id = ? AND {CONTAINER_READER_ACCESS}
              AND NOT EXISTS (SELECT 1 FROM inactive_feishu_message_projects f WHERE f.container_id = c.id)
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
                SELECT g.*, p.source_id, s.status AS source_status, a.revision, e.kind AS evidence_kind
                FROM segments AS g
                LEFT JOIN source_projections AS p ON p.segment_id = g.id AND p.retired = 0
                LEFT JOIN sources AS s ON s.id = p.source_id
                LEFT JOIN qa_index_availability AS a ON a.source_id = p.source_id
                LEFT JOIN segment_change_evidence AS e ON e.source_id = p.source_id
                WHERE g.container_id = ? ORDER BY g.ordinal
            """, (container_id,)).fetchall()
            facts = [item for item in segments if item["source_id"] and not item["evidence_kind"]]
            changes = [item for item in segments if item["evidence_kind"]]
            return {**{key: row[key] for key in ("id", "name", "kind", "status", "model_calls", "duration_ms", "error")},
                    "index_status": self._index_status(row, facts),
                    "change_index_status": self._index_status(row, changes),
                    "matter_events": [dict(event) for event in connection.execute("""
                        SELECT e.source_id, e.status, e.error FROM matter_events AS e
                        JOIN source_projections AS p ON p.source_id = e.source_id
                        JOIN segments AS g ON g.id = p.segment_id
                        WHERE g.container_id = ? ORDER BY g.ordinal
                    """, (container_id,))],
                    "segments": [{
                        **{key: item[key] for key in ("id", "kind", "method")},
                        "source_id": item["source_id"] if not item["evidence_kind"] else None,
                        "change_source_id": item["source_id"] if item["evidence_kind"] else None,
                        "evidence_kind": item["evidence_kind"],
                        "project_ids": json.loads(item["project_ids"]),
                        "origin": json.loads(item["origin"]),
                        "references": json.loads(item["reference_origins"]),
                    } for item in segments]}

    @staticmethod
    def _index_status(container, indexes):
        if container["status"] == "failed" or any(item["source_status"] == "failed" for item in indexes):
            return "failed"
        if container["status"] != "classified":
            return "waiting"
        if not indexes:
            return "no_projections"
        return ("ready" if all(item["source_status"] == "ready" and item["revision"] is not None for item in indexes)
                else "waiting")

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
            self._visible_container(connection, actor, job["id"])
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
        from harness.schedule.intake import enqueue_source
        enqueue_source(connection,source)
        return source

    @staticmethod
    def _change_evidence(connection, job, segment, source):
        provenance = connection.execute("""
            SELECT author_id, occurred_at FROM container_record_provenance
            WHERE container_id = ? AND record_id = ?
        """, (job["id"], segment.origin.record_id)).fetchone()
        observed_at = provenance["occurred_at"] if provenance else job["created_at"]
        role = connection.execute("""
            SELECT role FROM membership_history
            WHERE project_id = ? AND user_id = ? AND observed_at <= ?
            ORDER BY observed_at DESC, id DESC LIMIT 1
        """, (segment.project_ids[0], provenance["author_id"], observed_at)).fetchone() if provenance else None
        from harness.schedule.intake import project_team
        verified = role is not None and role["role"] == "owner" and project_team(connection,segment.project_ids[0]) is None
        kind = segment.kind
        if kind == "decision":
            kind = "owner_decision" if verified else "reported_decision"
        connection.execute("INSERT INTO segment_change_evidence VALUES (?, ?, ?, ?)",
                           (source, kind, observed_at, int(verified)))
        connection.execute("INSERT INTO matter_events(source_id, status) VALUES (?, 'queued')", (source,))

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
                        source = self._project(connection, actor, segment_id, segment.project_ids[0], digest,
                                               job["request_id"])
                        if segment.method=='source_binding' and job['kind']=='chat' and connection.execute(
                                'SELECT 1 FROM room_messages WHERE container_id=?',(job['id'],)).fetchone():
                            connection.execute('INSERT OR IGNORE INTO unclassified_chat_sources VALUES (?)',(source,))
                        if segment.kind in CHANGE_KINDS:
                            self._change_evidence(connection, job, segment, source)
            previous_error = job["error"]
            requeue = error == "model_unavailable" and job["attempts"] < 2
            next_status = "queued" if requeue else ("failed" if error else "classified")
            recorded_error = (previous_error or error) if error else None
            connection.execute("""
                UPDATE containers SET status = ?, error = ?, duration_ms = ?, model_calls = ?,
                    lease_until = NULL, lease_token = NULL WHERE id = ?
            """, (next_status, recorded_error, round((perf_counter() - started) * 1000, 3),
                  calls, job["id"]))
            if not requeue and not any(digests) and connection.execute("""
                SELECT 1 FROM room_messages m JOIN feishu_rooms f ON f.room_id = m.room_id
                WHERE m.container_id = ?
            """, (job["id"],)).fetchone():
                self.store.database.bump_revision(connection)

    def process_next(self):
        job = self._claim()
        if job is None:
            return False
        started = perf_counter()
        calls = 0
        call_lock = Lock()

        def before_call():
            nonlocal calls
            with call_lock:
                self._renew(job)
                calls += 1

        try:
            with self.store.database.connect() as connection:
                _, projects = self._projects(connection, job)
                from harness.schedule.intake import project_team
                fixed_scope = (len(projects) == 1 and project_team(connection,projects[0]['id']) is not None
                    and not connection.execute('SELECT 1 FROM teams WHERE shared_project_id=?',(projects[0]['id'],)).fetchone())
                bound_project = connection.execute("""
                    SELECT project_id FROM feishu_meeting_archives WHERE container_id = ? AND active = 1
                """, (job["id"],)).fetchone() if job["kind"] == "meeting" else None
                room_bound = (
                    self.direct_room_binding
                    and job["kind"] == "chat"
                    and fixed_scope
                    and connection.execute("SELECT 1 FROM room_messages WHERE container_id = ?", (job["id"],)).fetchone() is not None
                )
            raw = self.store.blobs.path(job["digest"]).read_bytes().decode("utf-8")
            units = split_units(raw, structured=PurePosixPath(job["name"]).suffix.lower() == ".json", kind=job["kind"])
            if (bound_project and [project["id"] for project in projects] == [bound_project["project_id"]]) or room_bound:
                # A verified Team binding fixes the source scope. Index the utterance intact as evidence.
                segments = [Segment(unit.text, unit.origin, "fact", (projects[0]['id'],), "source_binding")
                            for unit in units]
            else:
                workers = CHAT_WORKERS if job["kind"] == "chat" and job["attempts"] == 1 else 1
                segments, _ = classify(units, projects, self.model, before_call=before_call, workers=workers,
                                       review_scope=job["kind"] == "document", review_relations=job["kind"] != "chat",
                                       fixed_project_id=projects[0]['id'] if fixed_scope else None)
            digests = [self.store.blobs.put(item.text.encode("utf-8"))
                       if item.kind == "fact" or item.kind in CHANGE_KINDS else None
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
            if (PROPOSAL.search(fragment) or DECISION.search(fragment) or _rule_change(fragment)
                    or CANCELLATION.search(fragment) or SCHEDULE_CHANGE.search(fragment)
                    or explicit_projects(fragment, project_names(projects)) - {project_id}):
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
