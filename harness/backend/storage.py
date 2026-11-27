"""SQLite metadata and a content-addressed local file store."""

from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path
import re
import sqlite3
from tempfile import NamedTemporaryFile

from .runtime import measure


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
CREATE TABLE IF NOT EXISTS qa_chunks (
    id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES sources(id),
    ordinal INTEGER NOT NULL,
    body TEXT NOT NULL,
    vector BLOB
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
CREATE TABLE IF NOT EXISTS runtime (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    revision INTEGER NOT NULL DEFAULT 0,
    worker_at REAL
);
INSERT OR IGNORE INTO runtime(singleton) VALUES (1);
INSERT OR IGNORE INTO projects(id, name) VALUES ('shared', '团队共享');
"""


class Database:
    def __init__(self, root):
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / "harness.sqlite3"
        with closing(sqlite3.connect(self.path, timeout=5)) as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(SCHEMA)

    @contextmanager
    def connect(self, *, write=False):
        with measure("db"), closing(sqlite3.connect(self.path, timeout=5)) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield connection

    @staticmethod
    def bump_revision(connection):
        connection.execute("UPDATE runtime SET revision = revision + 1 WHERE singleton = 1")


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
