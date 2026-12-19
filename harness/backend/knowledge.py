"""Human proposals and audited publication of time-scoped knowledge."""

from datetime import datetime, timezone
from difflib import unified_diff
from itertools import islice
from time import time

from pydantic import BaseModel, Field, ValidationError

from .store import SHARED_PROJECT, StoreError, identifier


DIFF_INPUT_LIMIT = 48_000


def iso_time(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat()


def active_version(alias, snapshot):
    revision, applies_at = snapshot
    return f"""
        {alias}.revision <= ? AND {alias}.effective_at <= ?
        AND NOT EXISTS (SELECT 1 FROM schedule_review_disputes AS disputed
                        WHERE disputed.version_id = {alias}.version_id)
        AND NOT EXISTS (
            SELECT 1 FROM knowledge_publications AS newer
            WHERE newer.project_id = {alias}.project_id AND newer.rule_key = {alias}.rule_key
                AND newer.revision > {alias}.revision AND newer.revision <= ? AND newer.effective_at <= ?
                AND NOT EXISTS (SELECT 1 FROM schedule_review_disputes AS disputed
                                WHERE disputed.version_id = newer.version_id)
        )
    """, (revision, applies_at, revision, applies_at)


def version_filter(snapshot):
    active, args = active_version("p", snapshot)
    return f"""(
        NOT EXISTS (SELECT 1 FROM governed_sources AS g WHERE g.source_id = s.id)
        OR EXISTS (SELECT 1 FROM knowledge_publications AS p WHERE p.source_id = s.id AND {active})
    )""", args


def shared_override_filter(project, role, snapshot):
    shared_active, shared_args = active_version("p", snapshot)
    local_active, local_args = active_version("local", snapshot)
    return f"""NOT EXISTS (
        SELECT 1 FROM knowledge_publications AS p
        JOIN knowledge_changes AS proposal ON proposal.id = p.version_id
        JOIN knowledge_publications AS local ON local.rule_key = p.rule_key AND local.project_id = ?
        JOIN sources AS own ON own.id = local.source_id
        WHERE p.source_id = s.id AND proposal.allow_project_override = 1
            AND (own.visibility = 'project' OR ? = 'owner')
            AND {shared_active} AND {local_active}
    )""", (project, role, *shared_args, *local_args)


class ChangeAdvice(BaseModel):
    potential_conflicts: list[str] = Field(max_length=20)
    affected_project_ids: list[str] = Field(max_length=100)
    suggestions: list[str] = Field(max_length=20)


class ChangeService:
    def __init__(self, store, qa, *, knowledge_clock=None):
        self.store = store
        self.qa = qa
        self.knowledge_clock = knowledge_clock

    def create_feedback(self, actor, *, run_id, project_id, message):
        record = self.qa.run(actor, run_id)
        if project_id not in record["projects"]:
            raise StoreError(404, "not_found")
        message = message.strip()
        if not message:
            raise StoreError(422, "empty_feedback")
        feedback_id = identifier()
        with self.store.database.connect(write=True) as connection:
            self.qa._validate_record(connection, actor, record)
            connection.execute("INSERT INTO feedback VALUES (?, ?, ?, ?, ?, ?)",
                               (feedback_id, project_id, run_id, actor["id"], message, time()))
        return {"id": feedback_id, "project_id": project_id, "run_id": run_id, "message": message}

    def list_feedback(self, actor, project):
        with self.store.database.connect() as connection:
            role = self.store._project_roles(connection, actor).get(project)
            if role is None:
                raise StoreError(404, "not_found")
            rows = connection.execute("""
                SELECT id, project_id, author_id, message, created_at,
                    CASE WHEN author_id = ? THEN run_id END AS run_id
                FROM feedback WHERE project_id = ? AND (author_id = ? OR ? = 'owner')
                ORDER BY created_at DESC, id LIMIT 100
            """, (actor["id"], project, actor["id"], role))
            return [dict(row) for row in rows]

    def list_changes(self, actor, project):
        with self.store.database.connect() as connection:
            role = self.store._project_roles(connection, actor).get(project)
            if role is None:
                raise StoreError(404, "not_found")
            rows = connection.execute("""
                SELECT c.*, p.effective_at,
                    CASE WHEN p.version_id IS NULL THEN 'Pending'
                         WHEN EXISTS (SELECT 1 FROM knowledge_publications AS successor
                              WHERE successor.project_id = c.project_id AND successor.rule_key = c.rule_key
                                AND successor.revision > p.revision) THEN 'Deprecated'
                         ELSE 'Published' END AS status
                FROM knowledge_changes AS c JOIN sources AS s ON s.id = c.source_id
                LEFT JOIN knowledge_publications AS p ON p.version_id = c.id
                WHERE c.project_id = ? AND (s.visibility = 'project' OR ? = 'owner')
                ORDER BY c.created_at DESC, c.id LIMIT 100
            """, (project, role))
            return [{**dict(row), "effective_at": iso_time(row["effective_at"]) if row["effective_at"] else None}
                    for row in rows]

    @staticmethod
    def _latest(connection, project, rule):
        return connection.execute("""
            SELECT * FROM knowledge_publications WHERE project_id = ? AND rule_key = ?
            ORDER BY revision DESC LIMIT 1
        """, (project, rule)).fetchone()

    def _source_for_rule(self, connection, actor, source_id, project):
        source = self.store._source(connection, actor, source_id)
        if source["project_id"] != project:
            raise StoreError(404, "not_found")
        return source

    def propose(self, actor, *, project_id, rule_key, source_id, base_version_id=None, feedback_id=None,
                summary="", allow_project_override=None):
        change_id = identifier()
        with self.store.database.connect(write=True) as connection:
            candidate = self._source_for_rule(connection, actor, source_id, project_id)
            if not connection.execute("SELECT 1 FROM governed_sources WHERE source_id = ?", (source_id,)).fetchone():
                raise StoreError(409, "governed_source_required")
            if candidate["status"] != "ready":
                raise StoreError(409, "source_not_ready")
            latest = self._latest(connection, project_id, rule_key)
            if latest:
                base = self.store._source(connection, actor, latest["source_id"])
                if base["id"] == source_id:
                    raise StoreError(409, "source_already_current")
                if base["visibility"] != candidate["visibility"] or connection.execute("""
                    SELECT project_id FROM source_applicability WHERE source_id IN (?, ?)
                    GROUP BY project_id HAVING COUNT(*) = 1
                """, (base["id"], source_id)).fetchone():
                    raise StoreError(422, "rule_scope_changed")
                if allow_project_override is None:
                    allow_project_override = bool(connection.execute(
                        "SELECT allow_project_override FROM knowledge_changes WHERE id = ?",
                        (latest["version_id"],),
                    ).fetchone()[0])
            if base_version_id != (latest["version_id"] if latest else None):
                raise StoreError(409, "stale_base_version")
            if allow_project_override and project_id != SHARED_PROJECT:
                raise StoreError(422, "shared_rule_required")
            if feedback_id:
                feedback = connection.execute("SELECT * FROM feedback WHERE id = ?", (feedback_id,)).fetchone()
                roles = self.store._project_roles(connection, actor)
                if (not feedback or feedback["project_id"] != project_id
                        or actor["id"] != feedback["author_id"] and roles[project_id] != "owner"):
                    raise StoreError(404, "not_found")
            connection.execute("""
                INSERT INTO knowledge_changes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (change_id, project_id, rule_key, source_id, base_version_id, feedback_id,
                  actor["id"], summary.strip(), int(bool(allow_project_override)), time()))
            return dict(self._change(connection, actor, change_id))

    def _change(self, connection, actor, change_id, *, owner=False):
        change = connection.execute("SELECT * FROM knowledge_changes WHERE id = ?", (change_id,)).fetchone()
        if not change:
            raise StoreError(404, "not_found")
        self.store._source(connection, actor, change["source_id"])
        if change["base_version_id"]:
            base = self._publication(connection, change["base_version_id"])
            self.store._source(connection, actor, base["source_id"])
        if owner and self.store._project_roles(connection, actor)[change["project_id"]] != "owner":
            raise StoreError(403, "owner_required")
        return change

    @staticmethod
    def _publication(connection, change_id):
        return connection.execute(
            "SELECT * FROM knowledge_publications WHERE version_id = ?", (change_id,)
        ).fetchone()

    @staticmethod
    def _release(row):
        return {**dict(row), "published_at": iso_time(row["published_at"]),
                "effective_at": iso_time(row["effective_at"])}

    def detail(self, actor, change_id):
        with self.store.database.connect() as connection:
            change = self._change(connection, actor, change_id)
            published = self._publication(connection, change_id)
            base = self._publication(connection, change["base_version_id"])
            candidate = self.store._source(connection, actor, change["source_id"])
            base_source = self.store._source(connection, actor, base["source_id"]) if base else None
            latest = self._latest(connection, change["project_id"], change["rule_key"])
            applicability = [row[0] for row in connection.execute(
                "SELECT project_id FROM source_applicability WHERE source_id = ? ORDER BY project_id",
                (candidate["id"],),
            )]
            roles = self.store._project_roles(connection, actor)
            visible_scope = [project for project in applicability if project in roles]
        old_text = self._read_for_diff(base_source) if base_source else ""
        new_text = self._read_for_diff(candidate)
        diff = unified_diff(old_text[:DIFF_INPUT_LIMIT].splitlines(), new_text[:DIFF_INPUT_LIMIT].splitlines(), lineterm="",
                            fromfile="base", tofile="candidate")
        lines = list(islice(diff, 201))
        return {
            **dict(change), "applies_to": visible_scope, "diff": "\n".join(lines[:200]),
            "diff_truncated": len(lines) > 200 or max(len(old_text), len(new_text)) > DIFF_INPUT_LIMIT,
            "base": {**self._release(base), "status": "Deprecated" if latest["version_id"] != base["version_id"]
                     else "Published"} if base else None,
            "publication": self._release(published) if published else None,
            "status": ("Published" if latest["version_id"] == change_id else "Deprecated") if published else "Pending",
        }

    def _read_for_diff(self, source):
        try:
            with self.store.blobs.path(source["digest"]).open(encoding="utf-8") as file:
                return file.read(DIFF_INPUT_LIMIT + 1)
        except OSError as error:
            raise StoreError(503, "source_file_unavailable") from error

    def analyze(self, actor, change_id):
        review = self.detail(actor, change_id)
        if self.qa.model is None:
            raise StoreError(503, "model_not_configured")
        scope = {review["project_id"], *review["applies_to"]}
        projects = [project for project in self.store.list_projects(actor) if project["id"] in scope]
        raw = self.qa.model.complete("review_change", {
            "rule_key": review["rule_key"], "summary": review["summary"], "diff": review["diff"][:12000],
            "diff_truncated": review["diff_truncated"] or len(review["diff"]) > 12000,
            "visible_projects": projects,
        })
        try:
            advice = ChangeAdvice.model_validate(raw)
        except ValidationError as error:
            raise StoreError(502, "invalid_model_output") from error
        with self.store.database.connect() as connection:
            self._change(connection, actor, change_id)
            visible = self.store._project_roles(connection, actor)
            if any(project["id"] not in visible for project in projects):
                raise StoreError(404, "not_found")
        if not set(advice.affected_project_ids) <= {project["id"] for project in projects}:
            raise StoreError(502, "invalid_model_output")
        return {"change_id": change_id, "model": self.qa.model.name, **advice.model_dump()}

    def publish(self, actor, change_id, *, confirmed, effective_at, request_id, on_publish=None):
        if not confirmed:
            raise StoreError(422, "explicit_confirmation_required")
        with self.store.database.connect(write=True) as connection:
            change = self._change(connection, actor, change_id, owner=True)
            from harness.schedule.intake import project_team
            if project_team(connection,change['project_id']) is not None:
                raise StoreError(409,'member_review_required')
            previous = self._publication(connection, change_id)
            if previous:
                immediate = previous["effective_at"] == previous["published_at"]
                if (immediate and effective_at is None) or effective_at == previous["effective_at"]:
                    if on_publish is not None:
                        on_publish(connection, change, new=False)
                    return self._release(previous)
                raise StoreError(409, "already_published")
            latest = self._latest(connection, change["project_id"], change["rule_key"])
            if change["base_version_id"] != (latest["version_id"] if latest else None):
                raise StoreError(409, "stale_base_version")
            indexed = connection.execute("""
                SELECT 1 FROM qa_index JOIN sources ON sources.id = qa_index.source_id
                WHERE source_id = ? AND sources.status = 'ready'
                  AND EXISTS (SELECT 1 FROM qa_chunks WHERE qa_chunks.source_id = sources.id)
            """, (change["source_id"],)).fetchone()
            if not indexed:
                raise StoreError(409, "source_index_not_ready")
            if connection.execute("""
                SELECT 1 FROM knowledge_publications WHERE source_id = ? AND rule_key != ?
            """, (change["source_id"], change["rule_key"])).fetchone():
                raise StoreError(409, "source_already_bound_to_rule")
            now = (self.knowledge_clock() if self.knowledge_clock else datetime.now(timezone.utc)).timestamp()
            effective = now if effective_at is None else effective_at
            if effective < now or (latest and effective <= latest["effective_at"]):
                raise StoreError(422, "invalid_effective_time")
            revision = self.store.database.bump_revision(connection)
            connection.execute("""
                INSERT INTO knowledge_publications VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (change_id, change["project_id"], change["rule_key"], change["source_id"], actor["id"],
                  request_id, revision, now, effective))
            published = self._publication(connection, change_id)
            if on_publish is not None:
                on_publish(connection, change, new=True)
        self.store.cache.invalidate()
        return self._release(published)
