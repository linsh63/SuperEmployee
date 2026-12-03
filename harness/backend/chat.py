"""Chat session lifecycle and team boundary for the existing answer service."""

from contextlib import contextmanager
from time import time

from harness.qa.providers import RunFailure

from .store import StoreError, identifier
from .teams import team_role


def _check_team(conn, actor, team_id):
    if team_role(conn, team_id, actor["id"]) is None:
        raise StoreError(404, "not_found")


def _team_projects(conn, team_id):
    return frozenset(row[0] for row in conn.execute("""
        SELECT shared_project_id FROM teams WHERE id = ?
        UNION ALL SELECT project_id FROM team_projects WHERE team_id = ? AND archived_at IS NULL
    """, (team_id, team_id)))


def _public_answer(record):
    fields = ("status", "answer", "run_id", "citations", "timeline", "processing_steps")
    answer = {key: record[key] for key in fields if key in record}
    answer["elapsed_ms"] = record.get("timings_ms", {}).get("total")
    return answer


class Chat:
    def __init__(self, store, qa):
        self.store, self.qa = store, qa

    @staticmethod
    def _session(conn, actor, session_id, team_id):
        row = conn.execute("SELECT * FROM chat_sessions WHERE id = ? AND actor_id = ?",
                           (session_id, actor["id"])).fetchone()
        if row is None or row["team_id"] != team_id or row["deleted_at"] is not None:
            raise StoreError(404, "not_found")
        return row

    @contextmanager
    def _turn(self, actor, team_id, session_id, question):
        lease, now = identifier(), time()
        with self.store.database.connect(write=True) as conn:
            _check_team(conn, actor, team_id)
            conn.execute("""
                INSERT INTO chat_sessions(id, actor_id, team_id, conversation_id, title, updated_at)
                VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(actor_id, id) DO NOTHING
            """, (session_id, actor["id"], team_id, "chat:" + identifier(),
                  question[:36], now))
            row = self._session(conn, actor, session_id, team_id)
            if row["lease_until"] is not None and row["lease_until"] > now:
                raise StoreError(409, "chat_turn_in_progress")
            conn.execute("UPDATE chat_sessions SET lease_token = ?, lease_until = ? WHERE conversation_id = ?",
                         (lease, now + 900, row["conversation_id"]))
            projects = _team_projects(conn, team_id)
            initial = conn.execute("SELECT 1 FROM qa_runs WHERE conversation_id = ? AND actor_id = ? LIMIT 1",
                                   (row["conversation_id"], actor["id"])).fetchone() is None
        try:
            yield row["conversation_id"], projects, initial
        finally:
            with self.store.database.connect(write=True) as conn:
                conn.execute("""
                    UPDATE chat_sessions SET lease_token = NULL, lease_until = NULL, updated_at = ?
                    WHERE conversation_id = ? AND lease_token = ?
                """, (time(), row["conversation_id"], lease))

    def ask(self, actor, team_id, session_id, question, request_id):
        question = question.strip()
        if not question:
            raise StoreError(422, "invalid_question")
        with self._turn(actor, team_id, session_id, question) as (conversation, projects, initial):
            try:
                result = self.qa.answer(actor, question, None, conversation_id=conversation, request_id=request_id,
                                        search_first=True, evidence_mode="records", include_steps=True,
                                        include_timeline=True, allowed_projects=projects, initial_turn=initial)
            except RunFailure as error:
                with self.store.database.connect() as conn:
                    _check_team(conn, actor, team_id)
                    self._session(conn, actor, session_id, team_id)
                    if error.run_id:
                        self.qa._run(conn, actor, error.run_id)
                raise
            with self.store.database.connect() as conn:
                _check_team(conn, actor, team_id)
                self._session(conn, actor, session_id, team_id)
                return _public_answer(self.qa._run(conn, actor, result["run_id"]))

    def list(self, actor, team_id):
        with self.store.database.connect() as conn:
            _check_team(conn, actor, team_id)
            sessions = conn.execute("""
                SELECT id, title, conversation_id, updated_at FROM chat_sessions
                WHERE actor_id = ? AND team_id = ? AND deleted_at IS NULL
                ORDER BY updated_at DESC, id
            """, (actor["id"], team_id)).fetchall()
            response = []
            for session in sessions:
                turns = []
                for row in conn.execute("""
                    SELECT id, created_at FROM qa_runs WHERE actor_id = ? AND conversation_id = ?
                    ORDER BY created_at, id
                """, (actor["id"], session["conversation_id"])):
                    try:
                        record = self.qa._run(conn, actor, row["id"])
                    except StoreError as error:
                        if error.status != 404:
                            raise
                        continue
                    if record["status"] != "failed":
                        turns.append({"question": record["question"], "created_at": row["created_at"],
                                      "reply": _public_answer(record)})
                response.append({"id": session["id"], "title": session["title"],
                                 "updated_at": session["updated_at"], "turns": turns})
            return response

    def change(self, actor, team_id, session_id, title=None):
        with self.store.database.connect(write=True) as conn:
            _check_team(conn, actor, team_id)
            row = self._session(conn, actor, session_id, team_id)
            if title is None:
                conn.execute("UPDATE chat_sessions SET deleted_at = ? WHERE conversation_id = ?",
                             (time(), row["conversation_id"]))
            else:
                if not title.strip():
                    raise StoreError(422, "invalid_name")
                conn.execute("UPDATE chat_sessions SET title = ? WHERE conversation_id = ?",
                             (title.strip(), row["conversation_id"]))
