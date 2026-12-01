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
            return self._enqueue(connection, actor, change_id, request_id)

    def _enqueue(self, connection, actor, change_id, request_id):
        connection.execute("""
            INSERT INTO change_regressions(id, version_id, actor_id, request_id, enqueued_at, status)
            VALUES (?, ?, ?, ?, ?, 'queued') ON CONFLICT(version_id) DO NOTHING
        """, (identifier(), change_id, actor["id"], request_id, time()))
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
        previous_error = job["error"]
        try:
            result = self._replay(job, qa)
        except StoreError as failure:
            error = failure.code
        duration_ms = round((perf_counter() - started) * 1_000, 3)
        requeue = error == "model_unavailable" and job["attempts"] < 2
        if error is None and previous_error:
            result = {**result, "recovered_from_error": previous_error}
        next_status = "queued" if requeue else ("failed" if error else "succeeded")
        recorded_error = previous_error or error if error else None
        with self.store.database.connect(write=True) as connection:
            connection.execute("""
                UPDATE change_regressions SET status = ?, result = ?, error = ?,
                    lease_until = NULL, lease_token = NULL, duration_ms = ?
                WHERE id = ? AND lease_token = ? AND status = 'running'
            """, (next_status, json.dumps(result) if result else None,
                  recorded_error, duration_ms, job["id"], job["lease_token"]))
        return True

    def _replay(self, job, qa):
        with self.store.database.connect() as connection:
            requester = self.store.actor_by_id(connection, job["actor_id"])
            change = self.changes._change(connection, requester, job["version_id"], owner=True)
            publication = self.changes._publication(connection, job["version_id"])
            base = self.changes._publication(connection, change["base_version_id"])
            linked = connection.execute("""
                SELECT regression_question FROM matter_publications WHERE version_id = ?
            """, (job["version_id"],)).fetchone()
            author = requester
            if linked is None:
                feedback = connection.execute("SELECT * FROM feedback WHERE id = ?", (change["feedback_id"],)).fetchone()
                author = self.store.actor_by_id(connection, feedback["author_id"])
        project = change["project_id"]
        if linked is None:
            original = qa.run(author, feedback["run_id"])
            if original["projects"] != [project]:
                raise StoreError(409, "regression_requires_single_scope")
            question = original["question"]
        else:
            question = linked["regression_question"]
        base_source = base["source_id"] if base else None
        scope = {"kind": "team_shared"} if project == SHARED_PROJECT else {
            "kind": "projects", "project_ids": [project],
        }
        applies_at = datetime.fromisoformat(self.changes._release(publication)["effective_at"])
        phases = {}
        for phase, revision, expected, excluded in (
            ("before", publication["revision"] - 1, base_source, publication["source_id"]),
            ("after", publication["revision"], publication["source_id"], base_source),
        ):
            answer = qa.answer(author, question, scope, knowledge_at=applies_at,
                               snapshot_revision=revision, request_id=job["request_id"])
            trace = qa.run(author, answer["run_id"])
            citations = {citation["source_id"] for citation in answer["citations"]}
            context = {item["source_id"] for item in trace["context_refs"]}
            # An initial version only has a negative pre-release assertion.
            expected_matches = (answer["status"] == "answered" and expected in citations) if expected else None
            phases[phase] = {
                "run_id": answer["run_id"], "revision": revision, "status": answer["status"],
                "expected_source_cited": expected_matches, "excluded_source_in_context": excluded in context,
            }
        return {
            "model": qa.model.name, "knowledge_at": applies_at.isoformat(), "phases": phases,
            "passed": all(phase["expected_source_cited"] is not False and not phase["excluded_source_in_context"]
                          for phase in phases.values()),
        }

