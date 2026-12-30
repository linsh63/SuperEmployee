"""SQLite schema for Knowledger scoped tokens, split-flow device auth, and external audit logs."""

SCHEMA = """
CREATE TABLE IF NOT EXISTS knowledger_tokens (
    id TEXT PRIMARY KEY,
    token_digest TEXT NOT NULL UNIQUE,
    token_prefix TEXT NOT NULL,
    user_id TEXT NOT NULL REFERENCES users(id),
    team_id TEXT,
    label TEXT NOT NULL DEFAULT '',
    scopes_json TEXT NOT NULL,
    project_ids_json TEXT,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    revoked_at REAL,
    last_used_at REAL
);
CREATE INDEX IF NOT EXISTS knowledger_tokens_user ON knowledger_tokens(user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS knowledger_device_codes (
    device_code_digest TEXT PRIMARY KEY,
    user_code TEXT NOT NULL UNIQUE,
    scopes_json TEXT NOT NULL,
    label TEXT NOT NULL DEFAULT 'knowledger-cli',
    status TEXT NOT NULL CHECK (status IN ('pending', 'approved', 'denied', 'consumed', 'expired')),
    approved_user_id TEXT REFERENCES users(id),
    approved_team_id TEXT,
    approved_project_ids_json TEXT,
    provider TEXT NOT NULL DEFAULT 'local',
    feishu_device_code TEXT,
    purpose TEXT NOT NULL DEFAULT 'knowledger_token',
    verification_uri TEXT,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS knowledger_device_codes_status ON knowledger_device_codes(status, expires_at);

CREATE TABLE IF NOT EXISTS knowledger_audit_logs (
    id TEXT PRIMARY KEY,
    actor_id TEXT NOT NULL REFERENCES users(id),
    token_id TEXT,
    channel TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    scope_required TEXT NOT NULL,
    team_id TEXT,
    project_ids_json TEXT NOT NULL,
    ok INTEGER NOT NULL,
    error_code TEXT,
    summary_json TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS knowledger_audit_logs_actor ON knowledger_audit_logs(actor_id, created_at DESC);
"""

ADDITIVE_COLUMNS = {
    "knowledger_device_codes": {
        "provider": "TEXT NOT NULL DEFAULT 'local'",
        "feishu_device_code": "TEXT",
        "purpose": "TEXT NOT NULL DEFAULT 'knowledger_token'",
        "verification_uri": "TEXT",
    },
}
