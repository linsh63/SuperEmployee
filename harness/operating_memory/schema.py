"""Additive SQLite schema for bi-temporal operating memory, conflicts, and role attribution."""

SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_entities (
    id TEXT PRIMARY KEY,
    team_id TEXT NOT NULL DEFAULT '',
    project_id TEXT NOT NULL REFERENCES projects(id),
    visibility TEXT NOT NULL CHECK (visibility IN ('project', 'owners')),
    scope_kind TEXT NOT NULL CHECK (scope_kind IN ('team_shared', 'project')),
    canonical_key TEXT NOT NULL,
    name TEXT NOT NULL,
    entity_type TEXT NOT NULL CHECK (entity_type IN (
        'policy', 'resource', 'location', 'schedule', 'metric',
        'deliverable', 'person', 'organization', 'other'
    )),
    aliases_json TEXT NOT NULL DEFAULT '[]',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    UNIQUE (team_id, project_id, visibility, canonical_key)
);
CREATE INDEX IF NOT EXISTS memory_entities_scope
    ON memory_entities(team_id, project_id, visibility, canonical_key);

CREATE TABLE IF NOT EXISTS memory_edges (
    id TEXT PRIMARY KEY,
    team_id TEXT NOT NULL DEFAULT '',
    project_id TEXT NOT NULL REFERENCES projects(id),
    visibility TEXT NOT NULL CHECK (visibility IN ('project', 'owners')),
    scope_kind TEXT NOT NULL CHECK (scope_kind IN ('team_shared', 'project')),
    subject_entity_id TEXT NOT NULL REFERENCES memory_entities(id),
    object_entity_id TEXT REFERENCES memory_entities(id),
    relation TEXT NOT NULL,
    fact_text TEXT NOT NULL,
    value_text TEXT NOT NULL,
    condition_text TEXT NOT NULL DEFAULT '',
    authority_status TEXT NOT NULL CHECK (authority_status IN ('proposed', 'approved', 'superseded', 'retracted')),
    supersedes_edge_id TEXT REFERENCES memory_edges(id),
    rule_key TEXT,
    review_id TEXT REFERENCES schedule_reviews(id),
    version_id TEXT REFERENCES knowledge_publications(version_id),
    created_at REAL NOT NULL,
    valid_at REAL NOT NULL,
    invalid_at REAL,
    expired_at REAL,
    created_revision INTEGER NOT NULL DEFAULT 0,
    expired_revision INTEGER,
    confidence REAL NOT NULL DEFAULT 0.8 CHECK (confidence >= 0.0 AND confidence <= 1.0),
    content_digest TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS memory_edges_active_dedup
    ON memory_edges(team_id, project_id, visibility, subject_entity_id, relation, authority_status, content_digest)
    WHERE expired_at IS NULL;
CREATE INDEX IF NOT EXISTS memory_edges_scope_active
    ON memory_edges(team_id, project_id, visibility, authority_status, expired_at);
CREATE INDEX IF NOT EXISTS memory_edges_subject
    ON memory_edges(subject_entity_id, relation, expired_at);
CREATE INDEX IF NOT EXISTS memory_edges_object
    ON memory_edges(object_entity_id, expired_at);
CREATE INDEX IF NOT EXISTS memory_edges_rule_key
    ON memory_edges(project_id, rule_key, expired_at);

CREATE TABLE IF NOT EXISTS memory_edge_sources (
    edge_id TEXT NOT NULL REFERENCES memory_edges(id),
    source_id TEXT NOT NULL REFERENCES sources(id),
    source_digest TEXT NOT NULL,
    quote TEXT NOT NULL,
    recorded_at REAL NOT NULL,
    PRIMARY KEY (edge_id, source_id)
);
CREATE INDEX IF NOT EXISTS memory_edge_sources_source
    ON memory_edge_sources(source_id);

CREATE TABLE IF NOT EXISTS memory_conflicts (
    id TEXT PRIMARY KEY,
    team_id TEXT NOT NULL DEFAULT '',
    project_id TEXT NOT NULL REFERENCES projects(id),
    visibility TEXT NOT NULL CHECK (visibility IN ('project', 'owners')),
    conflict_kind TEXT NOT NULL CHECK (conflict_kind IN (
        'direct_override', 'dependency_impact', 'pending_contradiction', 'condition_conflict'
    )),
    trigger_edge_id TEXT NOT NULL REFERENCES memory_edges(id),
    affected_edge_id TEXT NOT NULL REFERENCES memory_edges(id),
    affected_source_id TEXT NOT NULL REFERENCES sources(id),
    affected_source_digest TEXT NOT NULL,
    hop_distance INTEGER NOT NULL DEFAULT 0 CHECK (hop_distance >= 0 AND hop_distance <= 2),
    summary TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('open', 'acknowledged', 'resolved', 'dismissed')),
    created_at REAL NOT NULL,
    created_revision INTEGER NOT NULL DEFAULT 0,
    resolved_at REAL,
    resolved_by TEXT REFERENCES users(id),
    resolution_note TEXT,
    UNIQUE (trigger_edge_id, affected_edge_id, conflict_kind)
);
CREATE INDEX IF NOT EXISTS memory_conflicts_scope
    ON memory_conflicts(team_id, project_id, visibility, status, created_at DESC);

CREATE TABLE IF NOT EXISTS project_role_memories (
    id TEXT PRIMARY KEY,
    team_id TEXT NOT NULL DEFAULT '',
    project_id TEXT NOT NULL REFERENCES projects(id),
    visibility TEXT NOT NULL CHECK (visibility IN ('project', 'owners')),
    user_id TEXT NOT NULL REFERENCES users(id),
    facet TEXT NOT NULL CHECK (facet IN ('role', 'tasks', 'workflow', 'knowhow')),
    domain_key TEXT NOT NULL,
    summary TEXT NOT NULL,
    origin TEXT NOT NULL CHECK (origin IN ('extracted', 'stat', 'user_corrected')),
    status TEXT NOT NULL CHECK (status IN ('active', 'superseded', 'retracted')),
    confidence REAL NOT NULL DEFAULT 0.7 CHECK (confidence >= 0.0 AND confidence <= 1.0),
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    created_revision INTEGER NOT NULL DEFAULT 0,
    expired_at REAL,
    expired_revision INTEGER,
    corrected_by TEXT REFERENCES users(id)
);
CREATE UNIQUE INDEX IF NOT EXISTS project_role_memories_active
    ON project_role_memories(team_id, project_id, visibility, user_id, facet, domain_key)
    WHERE status = 'active' AND expired_at IS NULL;
CREATE INDEX IF NOT EXISTS project_role_memories_scope
    ON project_role_memories(team_id, project_id, visibility, status, user_id);

CREATE TABLE IF NOT EXISTS project_role_memory_sources (
    role_memory_id TEXT NOT NULL REFERENCES project_role_memories(id),
    source_id TEXT NOT NULL REFERENCES sources(id),
    source_digest TEXT NOT NULL,
    quote TEXT NOT NULL,
    recorded_at REAL NOT NULL,
    PRIMARY KEY (role_memory_id, source_id)
);
CREATE INDEX IF NOT EXISTS project_role_memory_sources_source
    ON project_role_memory_sources(source_id);

CREATE TABLE IF NOT EXISTS memory_extract_jobs (
    id TEXT PRIMARY KEY,
    team_id TEXT NOT NULL DEFAULT '',
    project_id TEXT NOT NULL REFERENCES projects(id),
    visibility TEXT NOT NULL CHECK (visibility IN ('project', 'owners')),
    trigger_kind TEXT NOT NULL CHECK (trigger_kind IN (
        'review_approved', 'publication', 'document_ready', 'manual'
    )),
    source_id TEXT NOT NULL REFERENCES sources(id),
    source_digest TEXT NOT NULL,
    review_id TEXT REFERENCES schedule_reviews(id),
    version_id TEXT REFERENCES knowledge_publications(version_id),
    actor_id TEXT NOT NULL REFERENCES users(id),
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'completed', 'failed', 'skipped')),
    attempts INTEGER NOT NULL DEFAULT 0,
    lease_token TEXT,
    lease_until REAL,
    usage_json TEXT,
    error TEXT,
    queued_at REAL NOT NULL,
    completed_at REAL,
    UNIQUE (source_id, source_digest, trigger_kind)
);
CREATE INDEX IF NOT EXISTS memory_extract_jobs_queue
    ON memory_extract_jobs(status, queued_at);

CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
    item_id UNINDEXED,
    item_kind UNINDEXED,
    project_id UNINDEXED,
    visibility UNINDEXED,
    tokens
);
"""
