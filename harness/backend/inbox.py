"""Recipient-authorized workbench delivery backed by the SQLite outbox."""

import json
from time import time

from .knowledge import iso_time
from .matters import MatterService
from .store import SHARED_PROJECT, StoreError, identifier


RESOURCES = {
    "answer": ("问答结果", "runs"),
    "change_review": ("规则变更审阅", "changes"),
    "matter_review": ("Bot 提醒确认事项", "matters"),
}


class InboxService:
    def __init__(self, changes):
        self.changes = changes
        self.store = changes.store
        self.matters = MatterService(self.store, model=None)
        self.qa = changes.qa
        if self.qa is None:
            # A delivery-only worker can recheck run provenance without loading a model.
            from harness.qa.service import AnswerService

            self.qa = AnswerService(self.store, model=None, embedder=None)

    def _require_recipient(self, connection, recipient, kind, resource_id):
        if kind == "matter_review":
            return self._require_matter_owner(connection, recipient, resource_id)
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

    def _require_matter_owner(self, connection, actor, matter_id):
        matter, _ = self.matters._read(connection, actor, matter_id)
        if self.store._project_roles(connection, actor).get(matter["project_id"]) != "owner":
            raise StoreError(404, "not_found")
        return matter

    def _require_delivery(self, connection, actor, recipient_id, kind, resource_id):
        if kind not in RESOURCES:
            raise StoreError(422, "unsupported_delivery_kind")
        if kind == "answer" and recipient_id != actor["id"]:
            raise StoreError(404, "not_found")
        if kind == "matter_review":
            matter, _ = self.matters._read(connection, actor, resource_id)
            if matter["state"] != "open":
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

    def enqueue_matter_review(self, connection, actor, matter_id):
        """Queue at most one review for a still-open matter with an unambiguous eligible Owner."""
        if connection.execute("""
            SELECT 1 FROM outbox_deliveries WHERE kind = 'matter_review' AND resource_id = ?
        """, (matter_id,)).fetchone():
            return
        matter, _ = self.matters._read(connection, actor, matter_id)
        if matter["state"] != "open":
            return
        project = matter["project_id"]
        from harness.schedule.intake import project_team
        if project_team(connection,project) is not None:
            return
        owners = connection.execute("SELECT id FROM users WHERE is_admin = 1") if project == SHARED_PROJECT else (
            connection.execute("SELECT user_id FROM memberships WHERE project_id = ? AND role = 'owner'", (project,))
        )
        eligible = []
        for row in owners:
            recipient = self.store.actor_by_id(connection, row[0])
            try:
                self._require_matter_owner(connection, recipient, matter_id)
            except StoreError as error:
                if error.status != 404:
                    raise
                continue
            eligible.append(recipient["id"])
            if len(eligible) > 1:
                return
        if eligible:
            self.enqueue(connection, actor, operation_id="matter-review:" + matter_id,
                         recipient_id=eligible[0], kind="matter_review", resource_id=matter_id)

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
            # A single intake can contain a proposal and its resolution. Apply
            # already-queued decisions before treating the matter as still open.
            row = connection.execute("""
                SELECT delivery.* FROM outbox_deliveries AS delivery
                WHERE delivery.status = 'queued' AND (
                    delivery.kind != 'matter_review' OR NOT EXISTS (
                        SELECT 1 FROM matters AS matter
                        JOIN sources AS source ON source.project_id = matter.project_id
                        JOIN matter_events AS event ON event.source_id = source.id
                        JOIN segment_change_evidence AS evidence ON evidence.source_id = event.source_id
                        WHERE matter.id = delivery.resource_id AND event.status IN ('queued', 'running')
                          AND evidence.owner_verified = 1 AND evidence.kind IN ('owner_decision', 'cancellation')
                          AND evidence.occurred_at >= matter.opened_at
                    )
                )
                ORDER BY delivery.queued_at, delivery.id LIMIT 1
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
    def _message(connection, row, matter):
        title, resource = RESOURCES[row["kind"]]
        message = {"id": row["id"], "kind": row["kind"], "title": title,
                   "resource_path": f"/api/v1/{resource}/{row['resource_id']}",
                   "delivered_at": iso_time(row["delivered_at"]), "unread": row["read_at"] is None,
                   "read_at": iso_time(row["read_at"]) if row["read_at"] is not None else None}
        if matter is not None:
            project = connection.execute("SELECT name FROM projects WHERE id = ?", (matter["project_id"],)).fetchone()
            message.update(project_name=project["name"], matter_state=matter["state"])
        return message

    def list_messages(self, actor, limit):
        with self.store.database.connect() as connection:
            rows = connection.execute("""
                SELECT * FROM outbox_deliveries
                WHERE recipient_id = ? AND status = 'delivered' ORDER BY delivered_at DESC, id
            """, (actor["id"],))
            visible = []
            for row in rows:
                try:
                    matter = self._require_recipient(connection, actor, row["kind"], row["resource_id"])
                except StoreError:
                    continue
                visible.append(self._message(connection, row, matter))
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
            matter = self._require_recipient(connection, actor, row["kind"], row["resource_id"])
            if mark_read and row["read_at"] is None:
                row = connection.execute("""
                    UPDATE outbox_deliveries SET read_at = ? WHERE id = ? RETURNING *
                """, (time(), message_id)).fetchone()
            return self._message(connection, row, matter)
