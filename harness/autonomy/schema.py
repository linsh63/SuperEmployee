"""Additive Bot settings and policy lifecycle schema."""

SCHEMA = """
CREATE TABLE IF NOT EXISTS team_bot_settings (
    team_id TEXT PRIMARY KEY REFERENCES teams(id),
    autonomy_level TEXT NOT NULL DEFAULT 'manual'
        CHECK (autonomy_level IN ('manual', 'auto', 'full_access')),
    capabilities_json TEXT NOT NULL
        CHECK (json_valid(capabilities_json) AND json_type(capabilities_json) = 'object'),
    revision INTEGER NOT NULL DEFAULT 1,
    updated_by TEXT REFERENCES users(id),
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS project_policies (
    id TEXT PRIMARY KEY,
    team_id TEXT NOT NULL REFERENCES teams(id),
    project_id TEXT NOT NULL REFERENCES projects(id),
    visibility TEXT NOT NULL CHECK (visibility IN ('project', 'owners')),
    authorized_user_id TEXT NOT NULL REFERENCES users(id),
    scope_kind TEXT NOT NULL CHECK (scope_kind IN ('rule_key', 'domain')),
    scope_key TEXT NOT NULL CHECK (length(trim(scope_key)) > 0),
    scope_label TEXT NOT NULL,
    origin TEXT NOT NULL CHECK (origin IN ('dream_rsi', 'dream_rsi_auto', 'owner_manual')),
    constraints_json TEXT NOT NULL DEFAULT '{}'
        CHECK (json_valid(constraints_json) AND json_type(constraints_json) = 'object'),
    replay_metrics_json TEXT NOT NULL DEFAULT '{}'
        CHECK (json_valid(replay_metrics_json) AND json_type(replay_metrics_json) = 'object'),
    summary TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('proposed', 'active', 'paused', 'tripped', 'rejected', 'revoked')),
    trip_reason TEXT,
    tripped_at REAL,
    cooldown_cleared_at REAL,
    approved_by TEXT REFERENCES users(id),
    approved_at REAL,
    auto_approved_count INTEGER NOT NULL DEFAULT 0 CHECK (auto_approved_count >= 0),
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    created_revision INTEGER NOT NULL DEFAULT 0
);
CREATE UNIQUE INDEX IF NOT EXISTS project_policies_current ON project_policies
    (team_id, project_id, visibility, authorized_user_id, scope_kind, scope_key)
    WHERE status IN ('proposed', 'active', 'paused');
CREATE TABLE IF NOT EXISTS project_policy_evidence (
    policy_id TEXT NOT NULL REFERENCES project_policies(id),
    review_id TEXT NOT NULL REFERENCES schedule_reviews(id),
    source_id TEXT NOT NULL REFERENCES sources(id),
    source_digest TEXT NOT NULL,
    recorded_at REAL NOT NULL,
    PRIMARY KEY (policy_id, review_id)
);
CREATE TABLE IF NOT EXISTS policy_audit (
    id INTEGER PRIMARY KEY,
    policy_id TEXT NOT NULL REFERENCES project_policies(id),
    project_id TEXT NOT NULL REFERENCES projects(id),
    actor_id TEXT REFERENCES users(id),
    operation TEXT NOT NULL,
    detail_json TEXT NOT NULL CHECK (json_valid(detail_json) AND json_type(detail_json) = 'object'),
    occurred_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS project_policy_evidence_source ON project_policy_evidence(source_id);
CREATE INDEX IF NOT EXISTS policy_audit_policy ON policy_audit(policy_id, id);
CREATE TABLE IF NOT EXISTS schedule_review_disputes (
    review_id TEXT PRIMARY KEY REFERENCES schedule_reviews(id),
    version_id TEXT NOT NULL UNIQUE REFERENCES knowledge_publications(version_id),
    project_id TEXT NOT NULL REFERENCES projects(id),
    policy_id TEXT REFERENCES project_policies(id),
    disputed_by TEXT NOT NULL REFERENCES users(id),
    reason TEXT NOT NULL,
    replacement_review_id TEXT REFERENCES schedule_reviews(id),
    disputed_at REAL NOT NULL
);
"""
