"""Current audience checks and private fallback for group-context answers."""

import json
from hashlib import sha256
from time import time

from harness.ingestion.schema import CONTAINER_READER_ACCESS

from .store import SHARED_PROJECT, StoreError
from .teams import team_role
from .group_archives import register_archives
from .feishu_recalls import require_room_message_available
from .storage import Database


GROUP_PRIVATE_NOTICE = "这个问题请在站内收件箱查看。"


class GroupAnswers:
    def __init__(self, mixed, qa, inbox):
        self.mixed = mixed
        self.store = mixed.store
        self.qa = qa
        self.inbox = inbox

    def set_audience(self, actor, container_id, member_ids, complete):
        if not actor["is_admin"]:
            raise StoreError(403, "group_audience_attestation_required")
        members = sorted(set(member_ids))
        if complete and not members:
            raise StoreError(422, "invalid_group_audience")
        with self.store.database.connect(write=True) as connection:
            container = self.mixed._visible_container(connection, actor, container_id)
            if container["kind"] != "chat":
                raise StoreError(404, "not_found")
            for member in members:
                self.store.actor_by_id(connection, member)
            self._save_audience(connection, container_id, members, complete)
        return {"complete": complete, "member_count": len(members)}

    @staticmethod
    def _save_audience(connection, container_id, members, complete):
        encoded = json.dumps(members)
        previous = connection.execute("SELECT members,complete FROM group_audiences WHERE container_id=?",
                                      (container_id,)).fetchone()
        if previous and previous["members"] == encoded and previous["complete"] == int(complete):
            return False
        connection.execute("""
            INSERT INTO group_audiences VALUES (?, ?, ?)
            ON CONFLICT(container_id) DO UPDATE SET members = excluded.members, complete = excluded.complete
        """, (container_id, encoded, int(complete)))
        connection.execute("""
            UPDATE feishu_group_states SET version=version+1,observed_at=?
            WHERE (app_id,tenant_id,chat_id) IN (
                SELECT app_id,tenant_id,chat_id FROM feishu_room_origins WHERE room_id=?
            )
        """, (time(), container_id))
        Database.bump_access_revision(connection)
        return True

    def _room(self, connection, actor, container_id):
        room = connection.execute("""
            SELECT a.members, a.complete, EXISTS (
                SELECT 1 FROM container_readers WHERE container_id = c.id AND user_id = ?
            ) AS reader
            FROM containers AS c LEFT JOIN group_audiences AS a ON a.container_id = c.id
            WHERE c.id = ? AND c.kind = 'chat'
        """, (actor["id"], container_id)).fetchone()
        members = json.loads(room["members"]) if room and room["members"] else []
        if room is None or (actor["id"] not in members and (room["complete"] or not room["reader"])):
            raise StoreError(404, "not_found")
        return members, bool(room["complete"])

    def post_message(self, actor, room_id, event_id, text, request_id, *, occurred_at=None,
                     source_operator_id=None, thread_id=None, parent_message_id=None, root_message_id=None):
        coordinates=(thread_id,parent_message_id,root_message_id)
        if any(v is not None and (not isinstance(v,str) or not v.strip() or len(v)>256) for v in coordinates):
            raise StoreError(422,'invalid_message_coordinates')
        text = text.strip()
        if not text or "\x00" in text:
            raise StoreError(422, "invalid_container_content")
        try:
            raw = json.dumps({"messages": [{"id": event_id, "text": text}]}, ensure_ascii=False).encode("utf-8")
        except UnicodeEncodeError:
            raise StoreError(422, "invalid_container_encoding") from None
        with self.store.database.connect(write=True) as connection:
            if connection.execute("SELECT 1 FROM feishu_room_archives WHERE room_id = ?", (room_id,)).fetchone():
                raise StoreError(404, "feishu_binding_retired")
            members, complete = self._room(connection, actor, room_id)
            if not complete:
                raise StoreError(409, "group_audience_not_confirmed")
            require_room_message_available(connection, room_id, event_id, request_id)
            if connection.execute("SELECT 1 FROM room_messages WHERE container_id = ?", (room_id,)).fetchone():
                raise StoreError(404, "not_found")
            digest = sha256(raw).hexdigest()
            prior = connection.execute("""
                SELECT c.id, c.digest, c.status FROM room_messages AS m
                JOIN containers AS c ON c.id = m.container_id
                WHERE m.room_id = ? AND m.actor_id = ? AND m.event_id = ?
            """, (room_id, actor["id"], event_id)).fetchone()
            if prior:
                self.mixed._visible_container(connection, actor, prior["id"])
                saved=connection.execute('SELECT thread_id,parent_message_id,root_message_id FROM room_message_context WHERE container_id=?',
                    (prior['id'],)).fetchone()
                if prior["digest"] != digest or (tuple(saved) if saved else (None,None,None))!=coordinates:
                    raise StoreError(409, "operation_id_reused")
                return {"id": prior["id"], "event_id": event_id, "status": prior["status"]}
            ingestor = actor
            secondary = []
            source_only = False
            if source_operator_id:
                source = connection.execute("""
                    SELECT COALESCE(extra.team_id, main.team_id) AS team_id, f.chat_id,
                           f.primary_project_id, extra.room_id IS NOT NULL AS source_only
                    FROM feishu_rooms f LEFT JOIN feishu_source_rooms extra ON extra.room_id = f.room_id
                    LEFT JOIN team_projects main ON main.project_id = f.primary_project_id
                        AND main.main_group_id = f.chat_id AND main.archived_at IS NULL
                    WHERE f.room_id = ?
                """, (room_id,)).fetchone()
                source_only = bool(source and source["source_only"])
                operator_role = team_role(connection, source["team_id"], source_operator_id) if source and source["team_id"] else None
                verified = (source and source["team_id"] and source_operator_id in members and
                            (operator_role in {"owner", "admin"} or (source_only and operator_role == "member")))
                if source_only and not verified:
                    raise StoreError(403, "feishu_source_operator_not_verified")
                if verified:
                    operator = self.store.actor_by_id(connection, source_operator_id)
                    operator_projects = self.store._writable_projects(connection, self.store._project_roles(connection, operator))
                    if source_only or (source["primary_project_id"] in operator_projects and
                                       source["primary_project_id"] in self.store._project_roles(connection, actor)):
                        secondary = [row[0] for row in connection.execute("""
                            SELECT project_id FROM team_feishu_sources WHERE team_id = ? AND chat_id = ?
                        """, (source["team_id"], source["chat_id"])) if row[0] in operator_projects]
                        if secondary:
                            ingestor = operator
            roles = self.store._project_roles(connection, ingestor)
            writable = self.store._writable_projects(connection, roles)
            bound = {project: [] for project in secondary}
            if not source_only:
                bound.update({row["project_id"]: json.loads(row["aliases"]) for row in connection.execute(
                    "SELECT project_id, aliases FROM container_projects WHERE container_id = ?", (room_id,),
                ) if row["project_id"] in writable})
            if not bound:
                raise StoreError(404, "not_found")
            fingerprint = sha256(json.dumps([room_id, event_id, digest]).encode()).hexdigest()
            now = self.mixed.knowledge_clock().timestamp() if self.mixed.knowledge_clock else time()
            recorded_at = now if occurred_at is None else min(now, occurred_at)
            container = self.mixed._enqueue(connection, ingestor, "群消息.json", "chat", self.store.blobs.put(raw),
                                            fingerprint, sorted(bound), members, bound,
                                            {event_id: (actor["id"], recorded_at)}, request_id)
            connection.execute("INSERT INTO room_messages VALUES (?, ?, ?, ?)",
                               (room_id, actor["id"], event_id, container))
            connection.execute('INSERT INTO room_message_context VALUES (?,?,?,?)',(container,*coordinates))
            register_archives(connection, room_id)
        return {"id": container, "event_id": event_id, "status": "queued"}

    def rooms(self, actor):
        with self.store.database.connect() as connection:
            roles = self.store._project_roles(connection, actor)
            return [dict(row) for row in connection.execute("""
                SELECT c.id, c.name FROM containers AS c
                JOIN group_audiences AS r ON r.container_id = c.id
                WHERE c.kind = 'chat' AND r.complete = 1
                    AND EXISTS (SELECT 1 FROM json_each(r.members) WHERE value = ?)
                    AND EXISTS (SELECT 1 FROM container_projects AS p
                        WHERE p.container_id = c.id AND p.project_id IN (SELECT value FROM json_each(?)))
                    AND NOT EXISTS (SELECT 1 FROM room_messages AS m WHERE m.container_id = c.id)
                ORDER BY c.name, c.id LIMIT 100
            """, (actor["id"], json.dumps(list(roles))))]

    def messages(self, actor, room_id, *, before=None, limit=30):
        with self.store.database.connect() as connection:
            members, complete = self._room(connection, actor, room_id)
            roles = json.dumps(list(self.store._project_roles(connection, actor)))
            # History requires both current room membership and the original per-message grant.
            bound = connection.execute("""
                SELECT 1 FROM container_projects WHERE container_id = ?
                    AND project_id IN (SELECT value FROM json_each(?)) LIMIT 1
            """, (room_id, roles)).fetchone()
            if not complete or not bound or connection.execute(
                "SELECT 1 FROM room_messages WHERE container_id = ?", (room_id,),
            ).fetchone():
                raise StoreError(404, "not_found")
            rows = connection.execute(f"""
                SELECT m.rowid AS position, c.id, m.event_id, u.email AS author, c.digest,
                       c.status, c.created_at
                FROM room_messages AS m JOIN containers AS c ON c.id = m.container_id
                JOIN users AS u ON u.id = m.actor_id
                JOIN container_readers AS a ON a.container_id = m.container_id AND a.user_id = ?
                WHERE m.room_id = ? AND (? IS NULL OR m.rowid < ?) AND {CONTAINER_READER_ACCESS}
                  AND NOT EXISTS (SELECT 1 FROM inactive_feishu_message_projects f WHERE f.container_id = c.id)
                  AND NOT EXISTS (SELECT 1 FROM container_projects AS p WHERE p.container_id = m.container_id
                    AND p.project_id NOT IN (SELECT value FROM json_each(?)))
                ORDER BY m.rowid DESC LIMIT ?
            """, (actor["id"], room_id, before, before, roles, limit + 1)).fetchall()
            messages = []
            for row in reversed(rows[:limit]):
                with self.store.blobs.path(row["digest"]).open(encoding="utf-8") as handle:
                    text = json.load(handle)["messages"][0]["text"]
                messages.append({**{key: row[key] for key in ("id", "event_id", "author", "status", "created_at")},
                                 "text": text})
            replies = self._recent_replies(connection, actor, room_id, members, limit) if before is None else []
        return {"messages": messages, "next_before": rows[limit - 1]["position"] if len(rows) > limit else None,
                "bot_replies": replies}

    def _recent_replies(self, connection, actor, room_id, members, limit):
        rows = connection.execute("""
            SELECT q.record, q.created_at FROM room_replies AS r JOIN qa_runs AS q ON q.id = r.run_id
            WHERE r.room_id = ? AND EXISTS (SELECT 1 FROM json_each(r.recipients) WHERE value = ?)
            ORDER BY q.created_at DESC, q.id DESC LIMIT ?
        """, (room_id, actor["id"], limit))
        replies = []
        for row in reversed(rows.fetchall()):
            record = json.loads(row["record"])
            if self._public(connection, record, members):
                replies.append({**{key: record[key] for key in ("answer", "status", "citations")},
                                "created_at": row["created_at"]})
        return replies

    def scope(self, actor, container_id, requested):
        with self.store.database.connect() as connection:
            self._room(connection, actor, container_id)
            bound = {row["project_id"] for row in connection.execute(
                "SELECT project_id FROM container_projects WHERE container_id = ?", (container_id,),
            )}
            roles = self.store._project_roles(connection, actor)
        allowed = roles.keys() & (bound | {SHARED_PROJECT})
        if requested is not None and not set(requested) <= allowed:
            raise StoreError(404, "not_found")
        return {"kind": "projects", "project_ids": requested if requested is not None else sorted(allowed)}

    def _public(self, connection, record, members):
        # The generator may use context and history it never cites explicitly.
        refs = record["context_refs"]
        projects = record["projects"]
        if not refs or not projects:
            return False
        for user in members:
            try:
                member = self.store.actor_by_id(connection, user)
                self.qa._require_projects(connection, member, projects)
                if not self.qa.retriever.evidence_visible(connection, member, projects, refs):
                    return False
            except StoreError:
                return False
        return True

    def reply(self, actor, container_id, result):
        with self.store.database.connect(write=True) as connection:
            try:
                members, complete = self._room(connection, actor, container_id)
            except StoreError:
                members, complete = [], False
            record = self.qa._run(connection, actor, result["run_id"])
            if complete and self._public(connection, record, members):
                connection.execute("INSERT OR IGNORE INTO room_replies VALUES (?, ?, ?)",
                                   (container_id, result["run_id"], json.dumps(members)))
                return {key: result[key] for key in ("status", "answer", "citations")}
            self.inbox.enqueue(connection, actor, operation_id="group-answer:" + result["run_id"],
                               recipient_id=actor["id"], kind="answer", resource_id=result["run_id"])
        return {"status": "private_delivery", "answer": GROUP_PRIVATE_NOTICE, "citations": []}
