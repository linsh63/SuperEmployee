"""Replay feedback questions against the two sides of a publication."""

from datetime import datetime
import json
from time import perf_counter, time

from .store import SHARED_PROJECT, StoreError, identifier


class RegressionService:
    def __init__(self, changes):
        self.changes = changes
        self.store = changes.store

    def enqueue(self, actor, change_id, request_id):
        with self.store.database.connect(write=True) as connection:
            change = self.changes._change(connection, actor, change_id, owner=True)
            publication = self.changes._publication(connection, change_id)
            if not publication or not change["base_version_id"] or not change["feedback_id"]:
                raise StoreError(409, "published_feedback_update_required")
            identifier_for_regression = identifier()
            connection.execute("""
                INSERT INTO change_regressions(id, version_id, actor_id, request_id, enqueued_at, status)
                VALUES (?, ?, ?, ?, ?, 'queued') ON CONFLICT(version_id) DO NOTHING
            """, (identifier_for_regression, change_id, actor["id"], request_id, time()))
            return self._status(connection, change_id)

    def status(self, actor, change_id):
        with self.store.database.connect() as connection:
            self.changes._change(connection, actor, change_id, owner=True)
            return self._status(connection, change_id)

    @staticmethod
    def _status(connection, change_id):
        job = connection.execute("""
            SELECT id, version_id, request_id, status, attempts, result, error, queue_ms, duration_ms
            FROM change_regressions WHERE version_id = ?
        """, (change_id,)).fetchone()
        if not job:
            raise StoreError(404, "not_found")
        return {**dict(job), "result": json.loads(job["result"]) if job["result"] else None}

    def process_next(self, qa):
        job = self.store.jobs.claim_regression()
        if job is None:
            return False
        started = perf_counter()
        error = None
        result = None
        try:
            result = self._replay(job, qa)
        except StoreError as failure:
            error = failure.code
        duration_ms = round((perf_counter() - started) * 1_000, 3)
        with self.store.database.connect(write=True) as connection:
            connection.execute("""
                UPDATE change_regressions SET status = ?, result = ?, error = ?,
                    lease_until = NULL, lease_token = NULL, duration_ms = ?
                WHERE id = ? AND lease_token = ? AND status = 'running'
            """, ("failed" if error else "succeeded", json.dumps(result) if result else None,
                  error, duration_ms, job["id"], job["lease_token"]))
        return True

    def _replay(self, job, qa):
        with self.store.database.connect() as connection:
            requester = self.store.actor_by_id(connection, job["actor_id"])
            change = self.changes._change(connection, requester, job["version_id"], owner=True)
            publication = self.changes._publication(connection, job["version_id"])
            base = self.changes._publication(connection, change["base_version_id"])
            feedback = connection.execute("SELECT * FROM feedback WHERE id = ?", (change["feedback_id"],)).fetchone()
            author = self.store.actor_by_id(connection, feedback["author_id"])
        original = qa.run(author, feedback["run_id"])
        project = change["project_id"]
        if original["projects"] != [project]:
            raise StoreError(409, "regression_requires_single_scope")
        scope = {"kind": "team_shared"} if project == SHARED_PROJECT else {
            "kind": "projects", "project_ids": [project],
        }
        applies_at = datetime.fromisoformat(self.changes._release(publication)["effective_at"])
        phases = {}
        for phase, revision, expected, excluded in (
            ("before", publication["revision"] - 1, base["source_id"], publication["source_id"]),
            ("after", publication["revision"], publication["source_id"], base["source_id"]),
        ):
            answer = qa.answer(author, original["question"], scope, knowledge_at=applies_at,
                               snapshot_revision=revision, request_id=job["request_id"])
            trace = qa.run(author, answer["run_id"])
            citations = {citation["source_id"] for citation in answer["citations"]}
            context = {item["source_id"] for item in trace["context_refs"]}
            phases[phase] = {
                "run_id": answer["run_id"], "revision": revision, "status": answer["status"],
                "expected_source_cited": expected in citations, "excluded_source_in_context": excluded in context,
            }
        return {
            "model": qa.model.name, "knowledge_at": applies_at.isoformat(), "phases": phases,
            "passed": all(phase["status"] == "answered" and phase["expected_source_cited"]
                          and not phase["excluded_source_in_context"] for phase in phases.values()),
        }

