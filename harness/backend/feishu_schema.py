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
INSERT OR IGNORE INTO room_message_context
    SELECT m.container_id,json_extract(e.payload,'$.thread_id'),
        json_extract(e.payload,'$.parent_message_id'),json_extract(e.payload,'$.root_message_id')
    FROM room_messages m JOIN feishu_events e ON e.room_id=m.room_id
        AND json_extract(e.payload,'$.message_id')=m.event_id
    WHERE json_extract(e.payload,'$.thread_id') IS NOT NULL
        OR json_extract(e.payload,'$.parent_message_id') IS NOT NULL
        OR json_extract(e.payload,'$.root_message_id') IS NOT NULL;
CREATE TABLE IF NOT EXISTS feishu_files (
    event_id TEXT PRIMARY KEY REFERENCES feishu_events(id),
    room_id TEXT NOT NULL REFERENCES containers(id),
    name TEXT NOT NULL,
    source_id TEXT REFERENCES sources(id),
    container_id TEXT REFERENCES containers(id),
    CHECK (source_id IS NOT NULL OR container_id IS NOT NULL)
);
CREATE INDEX IF NOT EXISTS feishu_files_room ON feishu_files(room_id);
CREATE TABLE IF NOT EXISTS feishu_message_recalls (
    id TEXT PRIMARY KEY,
    app_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    chat_id TEXT NOT NULL,
    message_id TEXT NOT NULL,
    source_event_id TEXT NOT NULL,
    recalled_at REAL,
    received_at REAL NOT NULL,
    UNIQUE (app_id, tenant_id, chat_id, message_id)
);
-- request_id closes the interval between file/message enqueue and provenance
-- registration. The explicit room/message join also covers legacy intake IDs
-- and archived room bindings. All paths are negative authorization only.
CREATE VIEW IF NOT EXISTS feishu_recalled_containers AS
    SELECT c.id AS container_id FROM containers c
    JOIN feishu_message_recalls r ON r.id=c.request_id
    UNION ALL
    SELECT m.container_id FROM room_messages m
    JOIN feishu_room_origins o ON o.room_id=m.room_id
    JOIN feishu_message_recalls r ON r.app_id=o.app_id AND r.tenant_id=o.tenant_id
        AND r.chat_id=o.chat_id AND r.message_id=m.event_id
    UNION ALL
    SELECT f.container_id FROM feishu_files f
    JOIN feishu_message_recalls r ON r.id=f.event_id WHERE f.container_id IS NOT NULL;
CREATE VIEW IF NOT EXISTS feishu_recalled_sources AS
    SELECT p.source_id FROM source_projections p JOIN segments g ON g.id=p.segment_id
    JOIN feishu_recalled_containers c ON c.container_id=g.container_id
    UNION ALL
    SELECT f.source_id FROM feishu_files f
    JOIN feishu_message_recalls r ON r.id=f.event_id WHERE f.source_id IS NOT NULL
    UNION ALL
    SELECT j.source_id FROM jobs j JOIN room_source_grants g ON g.source_id=j.source_id
    JOIN feishu_events e ON e.id=j.request_id AND e.room_id=g.room_id
    JOIN feishu_message_recalls r ON r.id=e.id;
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
