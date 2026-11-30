"""Manual group dispatch and recipient-scoped follow-up tasks."""

import json
import logging
import sqlite3
from time import perf_counter, time

from .knowledge import iso_time
from .store import StoreError, identifier


logger = logging.getLogger(__name__)


class WorkbenchNotifier:
    @staticmethod
    def deliver(connection, dispatch, payload, group, recipient):
        connection.execute("""
            INSERT INTO change_tasks VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)
        """, (identifier(), dispatch["id"], dispatch["version_id"], recipient, payload["parent_task_id"],
              group, payload["title"], time()))


class TaskService:
    def __init__(self, changes, notifier=None):
        self.changes = changes
        self.store = changes.store
        self.notifier = notifier if notifier is not None else WorkbenchNotifier()

    def _validate_dispatch(self, connection, actor, version, parent_id):
        self.changes._change(connection, actor, version, owner=parent_id is None)
        if not self.changes._publication(connection, version):
            raise StoreError(409, "published_change_required")
        if parent_id and self._task(connection, actor, parent_id)["version_id"] != version:
            raise StoreError(404, "not_found")

    def submit(self, actor, version, payload, request_id, *, preview=False):
        with self.store.database.connect(write=not preview) as connection:
            return self._submit(connection, actor, version, payload, request_id, preview=preview)

    def _submit(self, connection, actor, version, payload, request_id, *, preview=False):
        title = payload["title"].strip()
        groups = [{"name": group["name"].strip(), "assignee_ids": sorted(group["assignee_ids"])}
                  for group in payload["groups"]]
        recipients = [recipient for group in groups for recipient in group["assignee_ids"]]
        if (not title or any(not group["name"] for group in groups)
                or len({group["name"] for group in groups}) != len(groups)
                or len(set(recipients)) != len(recipients) or len(recipients) > 100):
            raise StoreError(422, "invalid_dispatch_groups")
        operation = payload["operation_id"]
        parent = payload["parent_task_id"]
        serialized = json.dumps({"title": title, "groups": sorted(groups, key=lambda group: group["name"]),
                                 "parent_task_id": parent}, ensure_ascii=False)
        self._validate_dispatch(connection, actor, version, parent)
        if not preview:
            previous = connection.execute("""
                SELECT * FROM task_dispatches WHERE actor_id = ? AND operation_id = ?
            """, (actor["id"], operation)).fetchone()
            if previous:
                if previous["version_id"] != version or previous["payload"] != serialized:
                    raise StoreError(409, "operation_id_reused")
                return self._dispatch_info(previous)
        for recipient in recipients:
            self._require_recipient(connection, recipient, version)
        if preview:
            return {"version_id": version, "groups": groups, "recipient_count": len(recipients)}
        dispatch = connection.execute("""
            INSERT INTO task_dispatches(id, version_id, actor_id, operation_id,
                request_id, payload, enqueued_at, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'queued') RETURNING *
        """, (identifier(), version, actor["id"], operation, request_id, serialized, time())).fetchone()
        return self._dispatch_info(dispatch)

    def _require_recipient(self, connection, recipient, version):
        target = self.store.actor_by_id(connection, recipient)
        self.changes._change(connection, target, version)

    def dispatch(self, actor, dispatch_id):
        with self.store.database.connect() as connection:
            row = connection.execute("""
                SELECT * FROM task_dispatches WHERE id = ? AND actor_id = ?
            """, (dispatch_id, actor["id"])).fetchone()
            if row is None:
                raise StoreError(404, "not_found")
            try:
                parent_id = self._dispatch_payload(row["payload"])["parent_task_id"]
            except StoreError:
                # A corrupt payload cannot establish the parent assignment for a delegated sender.
                parent_id = None
            self._validate_dispatch(connection, actor, row["version_id"], parent_id)
            return self._dispatch_info(row)

    @staticmethod
    def _dispatch_info(row):
        fields = ("id", "version_id", "status", "request_id", "delivered_count", "skipped_count",
                  "error", "queue_ms", "duration_ms")
        return {field: row[field] for field in fields}

    @staticmethod
    def _dispatch_payload(raw):
        try:
            payload = json.loads(raw)
            title, parent, groups = payload["title"], payload["parent_task_id"], payload["groups"]
            if (not isinstance(title, str) or (parent is not None and not isinstance(parent, str))
                    or not isinstance(groups, list) or not groups):
                raise ValueError
            for group in groups:
                recipients = group["assignee_ids"]
                if (not isinstance(group["name"], str) or not isinstance(recipients, list)
                        or not recipients or any(not isinstance(recipient, str) for recipient in recipients)):
                    raise ValueError
        except (KeyError, TypeError, ValueError, RecursionError) as error:
            raise StoreError(409, "invalid_dispatch_payload") from error
        return payload

    def process_next(self):
        with self.store.database.connect(write=True) as connection:
            dispatch = connection.execute("""
                SELECT * FROM task_dispatches WHERE status = 'queued' ORDER BY enqueued_at, id LIMIT 1
            """).fetchone()
            if dispatch is None:
                return False
            queue_ms = round(max(0.0, time() - dispatch["enqueued_at"]) * 1_000, 3)
            started = perf_counter()
            failure = None
            connection.execute("SAVEPOINT dispatch_delivery")
            try:
                delivered, skipped = self._deliver_dispatch(connection, dispatch)
            except Exception as error:
                if isinstance(error, sqlite3.OperationalError) and (
                    (getattr(error, "sqlite_errorcode", 0) & 0xFF) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
                ):
                    raise
                connection.execute("ROLLBACK TO SAVEPOINT dispatch_delivery")
                failure = error.code if isinstance(error, StoreError) else "dispatch_failed"
                delivered = skipped = 0
                logger.warning("dispatch_id=%s code=%s error_type=%s", dispatch["id"], failure, type(error).__name__)
            connection.execute("RELEASE SAVEPOINT dispatch_delivery")
            duration_ms = round((perf_counter() - started) * 1_000, 3)
            connection.execute("""
                UPDATE task_dispatches SET status = ?, delivered_count = ?, skipped_count = ?,
                    error = ?, queue_ms = ?, duration_ms = ? WHERE id = ?
            """, ("failed" if failure else "succeeded", delivered, skipped, failure, queue_ms, duration_ms,
                  dispatch["id"]))
        return True

    def _deliver_dispatch(self, connection, dispatch):
        payload = self._dispatch_payload(dispatch["payload"])
        version = dispatch["version_id"]
        actor = self.store.actor_by_id(connection, dispatch["actor_id"])
        self._validate_dispatch(connection, actor, version, payload["parent_task_id"])
        delivered = skipped = 0
        for group in payload["groups"]:
            for recipient in group["assignee_ids"]:
                try:
                    self._require_recipient(connection, recipient, version)
                except StoreError:
                    skipped += 1
                    continue
                self.notifier.deliver(connection, dispatch, payload, group["name"], recipient)
                delivered += 1
        return delivered, skipped

    def _task(self, connection, actor, task_id):
        task = connection.execute("SELECT * FROM change_tasks WHERE id = ? AND assignee_id = ?",
                                  (task_id, actor["id"])).fetchone()
        if task is None:
            raise StoreError(404, "not_found")
        self.changes._change(connection, actor, task["version_id"])
        return task

    @staticmethod
    def _task_info(row):
        fields = ("id", "version_id", "parent_task_id", "group_name", "title")
        confirmed = row["confirmed_at"]
        return {**{field: row[field] for field in fields}, "status": "confirmed" if confirmed else "pending",
                "created_at": iso_time(row["created_at"]), "confirmed_at": iso_time(confirmed) if confirmed else None}

    def list_tasks(self, actor):
        with self.store.database.connect() as connection:
            rows = connection.execute("""
                SELECT * FROM change_tasks WHERE assignee_id = ? ORDER BY created_at DESC, id
            """, (actor["id"],)).fetchall()
            visible = []
            for row in rows:
                try:
                    self.changes._change(connection, actor, row["version_id"])
                except StoreError:
                    continue
                visible.append(self._task_info(row))
        return visible

    def confirm(self, actor, task_id, confirmed):
        if not confirmed:
            raise StoreError(422, "explicit_confirmation_required")
        with self.store.database.connect(write=True) as connection:
            self._task(connection, actor, task_id)
            row = connection.execute("""
                UPDATE change_tasks SET confirmed_at = COALESCE(confirmed_at, ?) WHERE id = ? RETURNING *
            """, (time(), task_id)).fetchone()
            return self._task_info(row)
