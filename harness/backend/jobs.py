"""SQLite-backed import jobs with transactional claims and recoverable leases."""

from time import time
from uuid import uuid4


class JobQueue:
    def __init__(self, database):
        self.database = database

    @staticmethod
    def enqueue(connection, source_id, actor_id, request_id):
        job_id = uuid4().hex
        connection.execute("""
            INSERT INTO jobs(id, source_id, actor_id, request_id, status, enqueued_at)
            VALUES (?, ?, ?, ?, 'queued', ?)
        """, (job_id, source_id, actor_id, request_id, time()))
        return job_id

    @staticmethod
    def retry(connection, job_id, actor_id, request_id):
        connection.execute("""
            UPDATE jobs SET actor_id = ?, request_id = ?, status = 'queued', enqueued_at = ?,
                attempts = 0, lease_until = NULL, lease_token = NULL, duration_ms = NULL, error = NULL
            WHERE id = ?
        """, (actor_id, request_id, time(), job_id))

    @staticmethod
    def status(connection, job_id):
        return connection.execute("""
            SELECT id, source_id, status, attempts, error, request_id, duration_ms
            FROM jobs WHERE id = ?
        """, (job_id,)).fetchone()

    def claim(self):
        now = time()
        with self.database.connect(write=True) as connection:
            connection.execute("UPDATE runtime SET worker_at = ?", (now,))
            connection.execute("""
                UPDATE sources SET status = 'failed' WHERE id IN (
                    SELECT source_id FROM jobs WHERE status = 'running' AND lease_until <= ? AND attempts >= 3
                )
            """, (now,))
            connection.execute("""
                UPDATE jobs SET status = 'failed', error = 'lease_expired',
                    lease_until = NULL, lease_token = NULL
                WHERE status = 'running' AND lease_until <= ? AND attempts >= 3
            """, (now,))
            job = connection.execute("""
                SELECT jobs.id, source_id, name, digest FROM jobs
                JOIN sources ON sources.id = jobs.source_id
                WHERE jobs.status = 'queued'
                   OR (jobs.status = 'running' AND lease_until <= ? AND attempts < 3)
                ORDER BY enqueued_at, jobs.id LIMIT 1
            """, (now,)).fetchone()
            if job is None:
                return None
            lease = uuid4().hex
            connection.execute("""
                UPDATE jobs SET status = 'running', attempts = attempts + 1,
                    lease_until = ?, lease_token = ? WHERE id = ?
            """, (now + 60, lease, job["id"]))
            return {**dict(job), "lease_token": lease}

    @staticmethod
    def finish(connection, job_id, duration_ms, error):
        connection.execute("""
            UPDATE jobs SET status = ?, error = ?, lease_until = NULL, lease_token = NULL,
                duration_ms = ? WHERE id = ?
        """, ("succeeded" if error is None else "failed", error, duration_ms, job_id))
        connection.execute("UPDATE runtime SET worker_at = ?", (time(),))

    def claim_regression(self):
        with self.database.connect(write=True) as connection:
            now = time()
            connection.execute("""
                UPDATE change_regressions SET status = 'failed', error = 'lease_expired',
                    lease_until = NULL, lease_token = NULL
                WHERE status = 'running' AND lease_until <= ? AND attempts >= 3
            """, (now,))
            job = connection.execute("""
                SELECT id FROM change_regressions
                WHERE status = 'queued' OR (status = 'running' AND lease_until <= ?)
                ORDER BY enqueued_at, id LIMIT 1
            """, (now,)).fetchone()
            if job is None:
                return None
            return connection.execute("""
                UPDATE change_regressions SET status = 'running', attempts = attempts + 1,
                    lease_until = ?, lease_token = ?,
                    queue_ms = COALESCE(queue_ms, ROUND(MAX(0.0, (? - enqueued_at) * 1000), 3))
                WHERE id = ? RETURNING *
            """, (now + 600, uuid4().hex, now, job["id"])).fetchone()
