"""SQLite metadata and a content-addressed local file store."""

from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path
import re
import sqlite3
from tempfile import NamedTemporaryFile

from harness.ingestion.schema import SCHEMA as MIXED_INGESTION_SCHEMA
from harness.ingestion.schema import SQL_NOW
from .chat_schema import SCHEMA as CHAT_SCHEMA
from .feishu_schema import SCHEMA as FEISHU_SCHEMA
from .matter_schema import SCHEMA as MATTER_SCHEMA
from .runtime import measure
from .space_schema import SCHEMA as SPACE_SCHEMA
from .space_schema import ACTIVATION_TRIGGER
from .team_schema import INACTIVE_MESSAGE_PROJECTS_VIEW, MEETING_ARCHIVES_VIEW, SCHEMA as TEAM_SCHEMA
from .group_archives import register_archives
from .meeting_schema import SCHEMA as MEETING_SCHEMA
from harness.memory.schema import SCHEMA as MEMORY_SCHEMA
from harness.operating_memory.schema import (
    ADDITIVE_COLUMNS as OPERATING_MEMORY_ADDITIONS,
    POST_MIGRATION_INDEXES as OPERATING_MEMORY_POST_INDEXES,
    SCHEMA as OPERATING_MEMORY_SCHEMA,
)
from harness.autonomy.schema import SCHEMA as AUTONOMY_SCHEMA
from harness.schedule.schema import SCHEMA as SCHEDULE_SCHEMA
from harness.qa.vector_index import SCHEMA as VECTOR_INDEX_SCHEMA
from harness.governance.schema import SCHEMA as GOVERNANCE_SCHEMA, backfill_revisions
from harness.knowledger.schema import (
    ADDITIVE_COLUMNS as KNOWLEDGER_ADDITIONS,
    SCHEMA as KNOWLEDGER_SCHEMA,
)


OUTBOX_TABLE = """
CREATE TABLE IF NOT EXISTS outbox_deliveries (
    id TEXT PRIMARY KEY,
    actor_id TEXT NOT NULL REFERENCES users(id),
    operation_id TEXT NOT NULL,
    recipient_id TEXT NOT NULL REFERENCES users(id),
    kind TEXT NOT NULL CHECK (kind IN ('answer', 'change_review', 'matter_review')),
    resource_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued', 'delivered', 'cancelled')),
    queued_at REAL NOT NULL,
    delivered_at REAL,
    cancelled_at REAL,
    read_at REAL,
    UNIQUE (actor_id, operation_id),
    CHECK ((status = 'delivered') = (delivered_at IS NOT NULL)),
    CHECK ((status = 'cancelled') = (cancelled_at IS NOT NULL)),
    CHECK (read_at IS NULL OR delivered_at IS NOT NULL)
)
"""
OUTBOX_INDEXES = (
    "CREATE INDEX IF NOT EXISTS outbox_deliveries_queue ON outbox_deliveries(status, queued_at, id)",
    "CREATE INDEX IF NOT EXISTS outbox_deliveries_inbox ON outbox_deliveries(recipient_id, status, delivered_at DESC, id)",
    "CREATE UNIQUE INDEX IF NOT EXISTS outbox_matter_review ON outbox_deliveries(resource_id) WHERE kind = 'matter_review'",
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    is_admin INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS sessions (
    token_digest TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id),
    expires_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS memberships (
    user_id TEXT NOT NULL REFERENCES users(id),
    project_id TEXT NOT NULL REFERENCES projects(id),
    role TEXT NOT NULL CHECK (role IN ('member', 'owner')),
    PRIMARY KEY (user_id, project_id)
);
CREATE TABLE IF NOT EXISTS sources (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id),
    name TEXT NOT NULL,
    digest TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    visibility TEXT NOT NULL CHECK (visibility IN ('project', 'owners')),
    imported_by TEXT NOT NULL REFERENCES users(id),
    status TEXT NOT NULL CHECK (status IN ('queued', 'ready', 'failed')),
    UNIQUE (project_id, name, fingerprint, visibility)
);
CREATE TABLE IF NOT EXISTS attachments (
    id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES sources(id),
    name TEXT NOT NULL,
    digest TEXT NOT NULL,
    UNIQUE (source_id, name)
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL UNIQUE REFERENCES sources(id),
    actor_id TEXT NOT NULL REFERENCES users(id),
    request_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'succeeded', 'failed')),
    enqueued_at REAL NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    lease_until REAL,
    lease_token TEXT,
    duration_ms REAL,
    error TEXT
);
CREATE INDEX IF NOT EXISTS jobs_ready ON jobs(status, enqueued_at);
CREATE VIRTUAL TABLE IF NOT EXISTS source_fts USING fts5(source_id UNINDEXED, body);
CREATE TABLE IF NOT EXISTS source_applicability (
    source_id TEXT NOT NULL REFERENCES sources(id),
    project_id TEXT NOT NULL REFERENCES projects(id),
    PRIMARY KEY (source_id, project_id)
);
CREATE TABLE IF NOT EXISTS qa_index (
    source_id TEXT PRIMARY KEY REFERENCES sources(id),
    embedding_model TEXT NOT NULL,
    dense_ready INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS qa_index_availability (
    source_id TEXT PRIMARY KEY REFERENCES sources(id),
    revision INTEGER NOT NULL
);
INSERT OR IGNORE INTO qa_index_availability(source_id, revision)
    SELECT source_id, 0 FROM qa_index;
CREATE TABLE IF NOT EXISTS qa_chunks (
    id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES sources(id),
    ordinal INTEGER NOT NULL,
    body TEXT NOT NULL,
    vector BLOB,
    char_start INTEGER,
    char_end INTEGER
);
CREATE INDEX IF NOT EXISTS qa_chunks_source ON qa_chunks(source_id);
CREATE VIRTUAL TABLE IF NOT EXISTS qa_fts USING fts5(chunk_id UNINDEXED, tokens);
CREATE TABLE IF NOT EXISTS qa_runs (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    actor_id TEXT NOT NULL REFERENCES users(id),
    created_at REAL NOT NULL,
    record TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS qa_runs_history ON qa_runs(conversation_id, created_at);
CREATE TABLE IF NOT EXISTS governed_sources (
    source_id TEXT PRIMARY KEY REFERENCES sources(id)
);
CREATE TABLE IF NOT EXISTS feedback (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id),
    run_id TEXT NOT NULL REFERENCES qa_runs(id),
    author_id TEXT NOT NULL REFERENCES users(id),
    message TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS knowledge_changes (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id),
    rule_key TEXT NOT NULL,
    source_id TEXT NOT NULL REFERENCES governed_sources(source_id),
    base_version_id TEXT REFERENCES knowledge_publications(version_id),
    feedback_id TEXT REFERENCES feedback(id),
    author_id TEXT NOT NULL REFERENCES users(id),
    summary TEXT NOT NULL,
    allow_project_override INTEGER NOT NULL CHECK (allow_project_override IN (0, 1)),
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS knowledge_publications (
    version_id TEXT PRIMARY KEY REFERENCES knowledge_changes(id),
    project_id TEXT NOT NULL REFERENCES projects(id),
    rule_key TEXT NOT NULL,
    source_id TEXT NOT NULL REFERENCES governed_sources(source_id),
    owner_id TEXT NOT NULL REFERENCES users(id),
    request_id TEXT NOT NULL,
    revision INTEGER NOT NULL UNIQUE,
    published_at REAL NOT NULL,
    effective_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS publications_source ON knowledge_publications(source_id);
CREATE INDEX IF NOT EXISTS publications_timeline
    ON knowledge_publications(project_id, rule_key, effective_at, revision);
CREATE TABLE IF NOT EXISTS change_regressions (
    id TEXT PRIMARY KEY,
    version_id TEXT NOT NULL UNIQUE REFERENCES knowledge_publications(version_id),
    actor_id TEXT NOT NULL REFERENCES users(id),
    request_id TEXT NOT NULL,
    enqueued_at REAL NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'succeeded', 'failed')),
    attempts INTEGER NOT NULL DEFAULT 0,
    lease_until REAL,
    lease_token TEXT,
    result TEXT,
    error TEXT,
    queue_ms REAL,
    duration_ms REAL
);
CREATE INDEX IF NOT EXISTS change_regressions_ready ON change_regressions(status, enqueued_at);
CREATE TABLE IF NOT EXISTS task_dispatches (
    id TEXT PRIMARY KEY,
    version_id TEXT NOT NULL REFERENCES knowledge_publications(version_id),
    actor_id TEXT NOT NULL REFERENCES users(id),
    operation_id TEXT NOT NULL,
    request_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    enqueued_at REAL NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued', 'succeeded', 'failed')),
    delivered_count INTEGER NOT NULL DEFAULT 0,
    skipped_count INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    queue_ms REAL,
    duration_ms REAL,
    UNIQUE (actor_id, operation_id)
);
CREATE INDEX IF NOT EXISTS task_dispatches_ready ON task_dispatches(status, enqueued_at);
CREATE TABLE IF NOT EXISTS change_tasks (
    id TEXT PRIMARY KEY,
    dispatch_id TEXT NOT NULL REFERENCES task_dispatches(id),
    version_id TEXT NOT NULL REFERENCES knowledge_publications(version_id),
    assignee_id TEXT NOT NULL REFERENCES users(id),
    parent_task_id TEXT REFERENCES change_tasks(id),
    group_name TEXT NOT NULL,
    title TEXT NOT NULL,
    created_at REAL NOT NULL,
    confirmed_at REAL,
    UNIQUE (dispatch_id, assignee_id)
);
CREATE INDEX IF NOT EXISTS change_tasks_assignee ON change_tasks(assignee_id, created_at);
CREATE TABLE IF NOT EXISTS runtime (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    revision INTEGER NOT NULL DEFAULT 0,
    access_revision INTEGER NOT NULL DEFAULT 0,
    team_revision INTEGER NOT NULL DEFAULT 0,
    content_revision INTEGER NOT NULL DEFAULT 0,
    worker_at REAL
);
INSERT OR IGNORE INTO runtime(singleton) VALUES (1);
INSERT OR IGNORE INTO projects(id, name) VALUES ('shared', '团队共享');
"""


class Database:
    def __init__(self, root):
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / "harness.sqlite3"
        from .read_pool import ReadPool
        self._read_pool=ReadPool(self.path)
        self.read_cache_enabled=True
        with closing(sqlite3.connect(self.path, timeout=5)) as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(SCHEMA + MIXED_INGESTION_SCHEMA + MATTER_SCHEMA + FEISHU_SCHEMA + TEAM_SCHEMA
                                     + SPACE_SCHEMA + CHAT_SCHEMA + MEETING_SCHEMA + MEMORY_SCHEMA + SCHEDULE_SCHEMA
                                     + OPERATING_MEMORY_SCHEMA + AUTONOMY_SCHEMA + VECTOR_INDEX_SCHEMA + GOVERNANCE_SCHEMA
                                     + KNOWLEDGER_SCHEMA)
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                self._ensure_outbox(connection)
                self._ensure_schedule_reviews(connection)
                view = connection.execute("SELECT sql FROM sqlite_master WHERE name = 'feishu_meeting_archives'").fetchone()
                if view and ("feishu_live_meeting_projects" not in view[0] or "f.status = 'imported'" not in view[0]):
                    connection.execute("DROP VIEW feishu_meeting_archives")
                connection.execute(MEETING_ARCHIVES_VIEW)
                inactive = connection.execute("SELECT sql FROM sqlite_master WHERE name = 'inactive_feishu_message_projects'").fetchone()
                if inactive and "feishu_room_origins" not in inactive[0]:
                    connection.execute("DROP VIEW inactive_feishu_message_projects")
                    connection.execute(INACTIVE_MESSAGE_PROJECTS_VIEW)
                register_archives(connection)
                additions = {
                    "feishu_group_states": {"resumed_at":"REAL"},
                    "runtime": {"access_revision": "INTEGER NOT NULL DEFAULT 0", "team_revision":"INTEGER NOT NULL DEFAULT 0", "content_revision":"INTEGER NOT NULL DEFAULT 0"},
                    "team_project_creation_requests": {"target_project_id": "TEXT REFERENCES projects(id)"},
                    "chat_sessions": {"title_pending": "INTEGER NOT NULL DEFAULT 0", "session_state": "TEXT"},
                    "change_regressions": {"queue_ms": "REAL", "duration_ms": "REAL"},
                    "task_dispatches": {"queue_ms": "REAL", "duration_ms": "REAL"},
                    "qa_chunks": {"char_start": "INTEGER", "char_end": "INTEGER"},
                    "schedule_reviews": {
                        "created_revision":"INTEGER NOT NULL DEFAULT 0", "reviewed_revision":"INTEGER",
                        "initiator_user_id":"TEXT REFERENCES users(id)", "domain_key":"TEXT",
                        "approval_mode":"TEXT NOT NULL DEFAULT 'manual_vote'", "policy_id":"TEXT",
                        "auto_approval_state":"TEXT",
                        "disputed_at":"REAL", "disputed_by":"TEXT REFERENCES users(id)",
                        "dispute_reason":"TEXT",
                    },
                    **OPERATING_MEMORY_ADDITIONS,
                    **KNOWLEDGER_ADDITIONS,
                }
                for table, required in additions.items():
                    columns = {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
                    for column, type_ in required.items():
                        if column not in columns:
                            connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {type_}")
                for index_sql in OPERATING_MEMORY_POST_INDEXES:
                    connection.execute(index_sql)
                self._backfill_operating_memory(connection, root)
                backfill_revisions(connection)
                if connection.execute('SELECT 1 FROM schedule_reviews WHERE created_revision=0 LIMIT 1').fetchone():
                    revision = connection.execute('UPDATE runtime SET revision=revision+1 WHERE singleton=1 RETURNING revision').fetchone()[0]
                    connection.execute('UPDATE schedule_reviews SET created_revision=? WHERE created_revision=0',(revision,))
                activation=connection.execute("SELECT sql FROM sqlite_master WHERE name='space_activate_revision'").fetchone()
                if activation and ('archived_at' not in activation[0] or 'content_revision' not in activation[0]):
                    connection.execute('DROP TRIGGER space_activate_revision')
                    connection.execute(ACTIVATION_TRIGGER)
                # Existing memberships are known from migration time onward.
                connection.execute(f"""
                    INSERT INTO membership_history(user_id, project_id, role, observed_at)
                    SELECT m.user_id, m.project_id, m.role, {SQL_NOW} FROM memberships AS m
                    WHERE NOT EXISTS (
                        SELECT 1 FROM membership_history AS h
                        WHERE h.user_id = m.user_id AND h.project_id = m.project_id
                    )
                """)
                connection.execute(f"""
                    INSERT INTO membership_history(user_id, project_id, role, observed_at)
                    SELECT id, 'shared', 'owner', {SQL_NOW} FROM users AS u
                    WHERE u.is_admin = 1 AND NOT EXISTS (
                        SELECT 1 FROM membership_history AS h WHERE h.user_id = u.id AND h.project_id = 'shared'
                    )
                """)

    @staticmethod
    def _backfill_operating_memory(connection, root):
        """Idempotently backfill K1-1 alias index, entity FTS, condition_key, and predicate_kind for legacy DBs."""
        has_entities = connection.execute("SELECT 1 FROM memory_entities LIMIT 1").fetchone() is not None
        has_edges = connection.execute("SELECT 1 FROM memory_edges LIMIT 1").fetchone() is not None
        if not has_entities and not has_edges:
            return
        from harness.operating_memory.catalog import backfill_legacy_catalog
        backfill_legacy_catalog(connection, cache_dir=root)

    @staticmethod
    def _ensure_outbox(connection):
        table = connection.execute("SELECT sql FROM sqlite_master WHERE name = 'outbox_deliveries'").fetchone()
        if table and "'matter_review'" not in table[0]:
            connection.execute("ALTER TABLE outbox_deliveries RENAME TO outbox_deliveries_old")
            connection.execute(OUTBOX_TABLE)
            connection.execute("""
                INSERT INTO outbox_deliveries (
                    id, actor_id, operation_id, recipient_id, kind, resource_id, status,
                    queued_at, delivered_at, cancelled_at, read_at
                )
                SELECT id, actor_id, operation_id, recipient_id, kind, resource_id, status,
                       queued_at, delivered_at, cancelled_at, read_at FROM outbox_deliveries_old
            """)
            connection.execute("DROP TABLE outbox_deliveries_old")
        elif not table:
            connection.execute(OUTBOX_TABLE)
        for index in OUTBOX_INDEXES:
            connection.execute(index)

    @staticmethod
    def _ensure_schedule_reviews(connection):
        table = connection.execute("SELECT sql FROM sqlite_master WHERE name = 'schedule_reviews'").fetchone()
        if not table or "'rejected'" in table[0]:
            return
        columns = {row[1] for row in connection.execute("PRAGMA table_info(schedule_reviews)")}
        created_expr = "created_revision" if "created_revision" in columns else "0"
        reviewed_expr = "reviewed_revision" if "reviewed_revision" in columns else "NULL"
        connection.execute("PRAGMA legacy_alter_table = ON")
        try:
            connection.execute("ALTER TABLE schedule_reviews RENAME TO schedule_reviews_old")
            connection.execute("""
                CREATE TABLE schedule_reviews (
                    id TEXT PRIMARY KEY,
                    team_id TEXT NOT NULL REFERENCES teams(id),
                    project_id TEXT NOT NULL REFERENCES projects(id),
                    source_id TEXT NOT NULL REFERENCES sources(id),
                    source_digest TEXT NOT NULL,
                    statement TEXT NOT NULL,
                    quote TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    rule_key TEXT NOT NULL,
                    base_version_id TEXT REFERENCES knowledge_publications(version_id),
                    content_digest TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('pending','approved','rejected','superseded')),
                    queued_at REAL NOT NULL,
                    reviewed_at REAL,
                    created_revision INTEGER NOT NULL DEFAULT 0,
                    reviewed_revision INTEGER,
                    error TEXT,
                    version_id TEXT REFERENCES knowledge_publications(version_id),
                    UNIQUE(source_id, source_digest, content_digest)
                )
            """)
            connection.execute(f"""
                INSERT INTO schedule_reviews (
                    id,team_id,project_id,source_id,source_digest,statement,quote,subject,rule_key,
                    base_version_id,content_digest,status,queued_at,reviewed_at,created_revision,
                    reviewed_revision,error,version_id
                )
                SELECT id,team_id,project_id,source_id,source_digest,statement,quote,subject,rule_key,
                       base_version_id,content_digest,status,queued_at,reviewed_at,{created_expr},
                       {reviewed_expr},error,version_id
                FROM schedule_reviews_old
            """)
            connection.execute("DROP TABLE schedule_reviews_old")
            connection.execute("CREATE INDEX IF NOT EXISTS schedule_reviews_pending ON schedule_reviews(team_id,status,queued_at,id)")
            connection.execute("CREATE INDEX IF NOT EXISTS schedule_reviews_completed ON schedule_reviews(team_id,status,reviewed_at DESC,id DESC)")
        finally:
            connection.execute("PRAGMA legacy_alter_table = OFF")

    @contextmanager
    def connect(self, *, write=False):
        if not write and self.read_cache_enabled:
            from .read_pool import Lease
            with measure('db'):
                connection,identity=self._read_pool.acquire()
                lease=Lease(connection)
                try:
                    with connection:
                        connection.execute('BEGIN')
                        yield lease
                finally:
                    lease._active=False
                    self._read_pool.release(connection,identity)
            return
        with measure("db"), closing(sqlite3.connect(self.path, timeout=5)) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield connection
                if write:
                    hook = getattr(self, 'autonomy_before_commit', None)
                    if hook is not None:
                        hook(connection)

    @staticmethod
    def bump_revision(connection):
        return connection.execute(
            "UPDATE runtime SET revision = revision + 1 WHERE singleton = 1 RETURNING revision"
        ).fetchone()["revision"]

    @staticmethod
    def bump_team_revision(connection, *, access=False):
        connection.execute("""UPDATE runtime SET revision=revision+1,team_revision=team_revision+1,
            access_revision=access_revision+? WHERE singleton=1""",(int(access),))

    @staticmethod
    def bump_access_revision(connection):
        return connection.execute("""
            UPDATE runtime SET revision = revision + 1, access_revision = access_revision + 1
            WHERE singleton = 1 RETURNING access_revision
        """).fetchone()["access_revision"]

    @staticmethod
    def revision(connection):
        return connection.execute("SELECT revision FROM runtime").fetchone()["revision"]


class BlobStore:
    def __init__(self, root):
        self.root = root
        root.mkdir(exist_ok=True)

    def path(self, digest):
        if not re.fullmatch("[a-f0-9]{64}", digest):
            raise ValueError("Invalid blob identifier")
        return self.root / digest

    def put(self, content):
        digest = sha256(content).hexdigest()
        path = self.path(digest)
        if not path.exists():
            with NamedTemporaryFile(dir=self.root, delete=False) as temp:
                temp_path = Path(temp.name)
                try:
                    temp.write(content)
                    temp.close()
                    temp_path.replace(path)
                finally:
                    temp_path.unlink(missing_ok=True)
        return digest
