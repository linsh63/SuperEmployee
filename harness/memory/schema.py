"""Durable source-version memory outbox, independent of the external memory store."""

SCHEMA = """
CREATE TABLE IF NOT EXISTS project_memory_settings (
    singleton INTEGER PRIMARY KEY CHECK (singleton=1),
    namespace TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS project_memory_source_settings (
    source_id TEXT PRIMARY KEY,
    enabled INTEGER NOT NULL CHECK (enabled IN (0,1)),
    actor_id TEXT REFERENCES users(id),
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS project_memories (
    id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    source_digest TEXT NOT NULL,
    body_digest TEXT NOT NULL,
    bank_id TEXT NOT NULL UNIQUE,
    document_id TEXT NOT NULL,
    actor_id TEXT NOT NULL REFERENCES users(id),
    state TEXT NOT NULL CHECK (state IN ('queued','running','ready','failed','withdrawn','deleted')),
    attempts INTEGER NOT NULL DEFAULT 0,
    cleanup_attempts INTEGER NOT NULL DEFAULT 0,
    lease_token TEXT,
    lease_until REAL,
    error TEXT,
    usage TEXT,
    created_at REAL NOT NULL,
    ready_at REAL,
    withdrawn_at REAL,
    deleted_at REAL
);
CREATE UNIQUE INDEX IF NOT EXISTS project_memory_current_source ON project_memories(source_id)
    WHERE state NOT IN ('withdrawn','deleted');
CREATE INDEX IF NOT EXISTS project_memory_queue ON project_memories(state,created_at);
CREATE TABLE IF NOT EXISTS project_memory_attempts (
    id INTEGER PRIMARY KEY,
    memory_id TEXT NOT NULL REFERENCES project_memories(id),
    operation TEXT NOT NULL,
    result TEXT NOT NULL,
    error TEXT,
    seconds REAL NOT NULL,
    usage TEXT,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS project_memory_events (
    id INTEGER PRIMARY KEY,
    memory_id TEXT NOT NULL REFERENCES project_memories(id),
    actor_id TEXT REFERENCES users(id),
    operation TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS project_memory_events_entry ON project_memory_events(memory_id,id);
"""
