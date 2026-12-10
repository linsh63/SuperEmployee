"""Durable receipts for the first-party Feishu group worker."""

SCHEMA = """
CREATE TABLE IF NOT EXISTS feishu_group_states (
    app_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    chat_id TEXT NOT NULL,
    team_id TEXT REFERENCES teams(id),
    status TEXT NOT NULL CHECK (status IN ('active','bot_removed','disbanded','unavailable')),
    reason TEXT,
    version INTEGER NOT NULL DEFAULT 1,
    event_at REAL,
    verified_at REAL,
    resumed_at REAL,
    observed_at REAL NOT NULL,
    PRIMARY KEY (app_id, tenant_id, chat_id)
);
CREATE TABLE IF NOT EXISTS feishu_group_events (
    id TEXT PRIMARY KEY,
    app_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    chat_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    received_at REAL NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued','running','done','failed')),
    attempts INTEGER NOT NULL DEFAULT 0,
    lease_token TEXT,
    lease_until REAL,
    error TEXT
);
CREATE TABLE IF NOT EXISTS feishu_rooms (
    app_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    chat_id TEXT NOT NULL,
    room_id TEXT NOT NULL UNIQUE REFERENCES containers(id),
    primary_project_id TEXT UNIQUE REFERENCES projects(id),
    PRIMARY KEY (app_id, tenant_id, chat_id)
);
CREATE TABLE IF NOT EXISTS feishu_room_archives (
    room_id TEXT PRIMARY KEY REFERENCES containers(id),
    app_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    chat_id TEXT NOT NULL,
    primary_project_id TEXT REFERENCES projects(id),
    team_id TEXT REFERENCES teams(id),
    retired_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS feishu_group_archives (
    id TEXT PRIMARY KEY,
    team_id TEXT NOT NULL REFERENCES teams(id),
    app_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    chat_id TEXT NOT NULL,
    UNIQUE (team_id, app_id, tenant_id, chat_id)
);
CREATE TABLE IF NOT EXISTS feishu_events (
    id TEXT PRIMARY KEY,
    room_id TEXT NOT NULL REFERENCES containers(id),
    actor_id TEXT NOT NULL REFERENCES users(id),
    payload TEXT NOT NULL,
    question TEXT,
    received_at REAL NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued','running','done','failed')),
    attempts INTEGER NOT NULL DEFAULT 0,
    lease_token TEXT,
    lease_until REAL,
    error TEXT
);
CREATE TABLE IF NOT EXISTS feishu_source_rooms (
    room_id TEXT PRIMARY KEY REFERENCES feishu_rooms(room_id),
    team_id TEXT NOT NULL REFERENCES teams(id),
    chat_id TEXT NOT NULL REFERENCES team_groups(id)
);
CREATE INDEX IF NOT EXISTS feishu_events_queue ON feishu_events(status, received_at);
CREATE TABLE IF NOT EXISTS feishu_files (
    event_id TEXT PRIMARY KEY REFERENCES feishu_events(id),
    room_id TEXT NOT NULL REFERENCES containers(id),
    name TEXT NOT NULL,
    source_id TEXT REFERENCES sources(id),
    container_id TEXT REFERENCES containers(id),
    CHECK (source_id IS NOT NULL OR container_id IS NOT NULL)
);
CREATE INDEX IF NOT EXISTS feishu_files_room ON feishu_files(room_id);
CREATE TABLE IF NOT EXISTS room_source_grants (
    source_id TEXT PRIMARY KEY REFERENCES sources(id),
    room_id TEXT NOT NULL REFERENCES containers(id)
);
CREATE TABLE IF NOT EXISTS feishu_deliveries (
    id TEXT PRIMARY KEY,
    event_id TEXT NOT NULL REFERENCES feishu_events(id),
    run_id TEXT REFERENCES qa_runs(id),
    text TEXT,
    source_id TEXT REFERENCES sources(id),
    upload_key TEXT,
    status TEXT NOT NULL CHECK (status IN ('queued','running','sent','failed')),
    attempts INTEGER NOT NULL DEFAULT 0,
    lease_token TEXT,
    lease_until REAL,
    error TEXT,
    receipt TEXT,
    CHECK ((text IS NULL) != (source_id IS NULL))
);
CREATE INDEX IF NOT EXISTS feishu_deliveries_queue ON feishu_deliveries(status, event_id);
"""
