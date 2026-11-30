"""Mixed uploads and protected projections into the existing source table."""

SCHEMA = """
CREATE TABLE IF NOT EXISTS containers (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('document', 'meeting', 'chat')),
    digest TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    actor_id TEXT NOT NULL REFERENCES users(id),
    request_id TEXT NOT NULL,
    created_at REAL NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'classified', 'failed')),
    attempts INTEGER NOT NULL DEFAULT 0,
    lease_until REAL,
    lease_token TEXT,
    model_calls INTEGER,
    duration_ms REAL,
    error TEXT,
    UNIQUE (actor_id, fingerprint)
);
CREATE INDEX IF NOT EXISTS containers_queue ON containers(status, created_at);
CREATE TABLE IF NOT EXISTS container_projects (
    container_id TEXT NOT NULL REFERENCES containers(id),
    project_id TEXT NOT NULL REFERENCES projects(id),
    aliases TEXT NOT NULL,
    PRIMARY KEY (container_id, project_id)
);
CREATE TABLE IF NOT EXISTS container_readers (
    container_id TEXT NOT NULL REFERENCES containers(id),
    user_id TEXT NOT NULL REFERENCES users(id),
    PRIMARY KEY (container_id, user_id)
);
CREATE TABLE IF NOT EXISTS segments (
    id TEXT PRIMARY KEY,
    container_id TEXT NOT NULL REFERENCES containers(id),
    ordinal INTEGER NOT NULL,
    kind TEXT NOT NULL,
    method TEXT NOT NULL,
    project_ids TEXT NOT NULL,
    origin TEXT NOT NULL,
    reference_origins TEXT NOT NULL,
    UNIQUE (container_id, ordinal)
);
CREATE TABLE IF NOT EXISTS source_projections (
    source_id TEXT PRIMARY KEY REFERENCES sources(id),
    segment_id TEXT NOT NULL REFERENCES segments(id),
    retired INTEGER NOT NULL DEFAULT 0 CHECK (retired IN (0, 1))
);
CREATE UNIQUE INDEX IF NOT EXISTS source_projection_active ON source_projections(segment_id) WHERE retired = 0;
"""

# The caller's SQL must use s as the alias of sources. Ordinary sources keep
# their original authorization; projected ones also need a current origin grant.
PROJECTION_ACCESS = """NOT EXISTS (
    SELECT 1 FROM source_projections AS p
    JOIN segments AS g ON g.id = p.segment_id
    WHERE p.source_id = s.id AND (p.retired = 1 OR NOT EXISTS (
        SELECT 1 FROM container_readers AS a WHERE a.container_id = g.container_id AND a.user_id = ?
    ))
)"""
