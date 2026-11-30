"""Recipient-authorized workbench delivery backed by the SQLite outbox."""

import json
from time import time

from .knowledge import iso_time
from .store import StoreError, identifier


RESOURCES = {
    "answer": ("问答结果", "runs"),
    "change_review": ("规则变更审阅", "changes"),
}


class InboxService:
    def __init__(self, changes):
        self.changes = changes
        self.store = changes.store
        self.qa = changes.qa
        if self.qa is None:
            # A delivery-only worker can recheck run provenance without loading a model.
            from harness.qa.service import AnswerService

            self.qa = AnswerService(self.store, model=None, embedder=None)

    def _require_recipient(self, connection, recipient, kind, resource_id):
        if kind == "change_review":
            try:
                self.changes._change(connection, recipient, resource_id, owner=True)
            except StoreError:
                raise StoreError(404, "not_found") from None
            return
        row = connection.execute("""
            SELECT record FROM qa_runs WHERE id = ? AND actor_id = ?
        """, (resource_id, recipient["id"])).fetchone()
        if row is None:
            raise StoreError(404, "not_found")
        try:
            record = json.loads(row["record"])
            answer = record["answer"]
            self.qa._validate_record(connection, recipient, record)
        except (KeyError, TypeError, ValueError, RecursionError):
            raise StoreError(404, "not_found") from None
        if not isinstance(answer, str) or not answer.strip():
            raise StoreError(404, "not_found")

    def _require_delivery(self, connection, actor, recipient_id, kind, resource_id):
        if kind not in RESOURCES:
            raise StoreError(422, "unsupported_delivery_kind")
        if kind == "answer" and recipient_id != actor["id"]:
            raise StoreError(404, "not_found")
        if kind == "change_review":
            change = self.changes._change(connection, actor, resource_id)
            role = self.store._project_roles(connection, actor).get(change["project_id"])
            if change["author_id"] != actor["id"] and role != "owner":
                raise StoreError(404, "not_found")
        recipient = actor if recipient_id == actor["id"] else self.store.actor_by_id(connection, recipient_id)
        self._require_recipient(connection, recipient, kind, resource_id)

    @staticmethod
    def _delivery(row):
        return {"id": row["id"], "status": row["status"], "queued_at": iso_time(row["queued_at"]),
                "delivered_at": iso_time(row["delivered_at"]) if row["delivered_at"] is not None else None,
                "cancelled_at": iso_time(row["cancelled_at"]) if row["cancelled_at"] is not None else None}

    def enqueue(self, connection, actor, *, operation_id, recipient_id, kind, resource_id):
        """Queue a protected reference within the producer's write transaction."""
        if not isinstance(operation_id, str) or not operation_id.strip() or len(operation_id) > 120:
            raise StoreError(422, "invalid_operation_id")
        self._require_delivery(connection, actor, recipient_id, kind, resource_id)
        prior = connection.execute("""
            SELECT * FROM outbox_deliveries WHERE actor_id = ? AND operation_id = ?
        """, (actor["id"], operation_id)).fetchone()
        if prior:
            if (prior["recipient_id"], prior["kind"], prior["resource_id"]) != (recipient_id, kind, resource_id):
                raise StoreError(409, "operation_id_reused")
            return self._delivery(prior)
        row = connection.execute("""
            INSERT INTO outbox_deliveries(id, actor_id, operation_id, recipient_id, kind, resource_id, status, queued_at)
            VALUES (?, ?, ?, ?, ?, ?, 'queued', ?) RETURNING *
        """, (identifier(), actor["id"], operation_id, recipient_id, kind, resource_id, time())).fetchone()
        return self._delivery(row)

    def delivery(self, actor, delivery_id):
        with self.store.database.connect() as connection:
            row = connection.execute("""
                SELECT * FROM outbox_deliveries WHERE id = ? AND actor_id = ?
            """, (delivery_id, actor["id"])).fetchone()
            if row is None:
                raise StoreError(404, "not_found")
            return self._delivery(row)

    def process_next(self):
        # Workbench delivery is a database transition, so claiming, checking
        # and delivering can share a transaction and a current permission view.
        with self.store.database.connect(write=True) as connection:
            row = connection.execute("""
                SELECT * FROM outbox_deliveries WHERE status = 'queued' ORDER BY queued_at, id LIMIT 1
            """).fetchone()
            if row is None:
                return False
            try:
                actor = self.store.actor_by_id(connection, row["actor_id"])
                self._require_delivery(connection, actor, row["recipient_id"], row["kind"], row["resource_id"])
            except StoreError:
                connection.execute("""
                    UPDATE outbox_deliveries SET status = 'cancelled', cancelled_at = ? WHERE id = ?
                """, (time(), row["id"]))
            else:
                connection.execute("""
                    UPDATE outbox_deliveries SET status = 'delivered', delivered_at = ? WHERE id = ?
                """, (time(), row["id"]))
            return True

    @staticmethod
    def _message(row):
        title, resource = RESOURCES[row["kind"]]
        return {"id": row["id"], "kind": row["kind"], "title": title,
                "resource_path": f"/api/v1/{resource}/{row['resource_id']}",
                "delivered_at": iso_time(row["delivered_at"]), "unread": row["read_at"] is None,
                "read_at": iso_time(row["read_at"]) if row["read_at"] is not None else None}

    def list_messages(self, actor, limit):
        with self.store.database.connect() as connection:
            rows = connection.execute("""
                SELECT * FROM outbox_deliveries
                WHERE recipient_id = ? AND status = 'delivered' ORDER BY delivered_at DESC, id
            """, (actor["id"],))
            visible = []
            for row in rows:
                try:
                    self._require_recipient(connection, actor, row["kind"], row["resource_id"])
                except StoreError:
                    continue
                visible.append(self._message(row))
                if len(visible) == limit:
                    break
            return visible

    def message(self, actor, message_id, *, mark_read=False):
        with self.store.database.connect(write=mark_read) as connection:
            row = connection.execute("""
                SELECT * FROM outbox_deliveries WHERE id = ? AND recipient_id = ? AND status = 'delivered'
            """, (message_id, actor["id"])).fetchone()
            if row is None:
                raise StoreError(404, "not_found")
            self._require_recipient(connection, actor, row["kind"], row["resource_id"])
            if mark_read and row["read_at"] is None:
                row = connection.execute("""
                    UPDATE outbox_deliveries SET read_at = ? WHERE id = ? RETURNING *
                """, (time(), message_id)).fetchone()
            return self._message(row)
