"""Team-scoped Chat session metadata. Answers remain in the existing QA run log."""

SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_sessions (
    id TEXT NOT NULL,
    actor_id TEXT NOT NULL REFERENCES users(id),
    team_id TEXT NOT NULL REFERENCES teams(id),
    conversation_id TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    title_pending INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL,
    deleted_at REAL,
    lease_token TEXT,
    lease_until REAL,
    session_state TEXT,
    PRIMARY KEY(actor_id, id)
);
CREATE INDEX IF NOT EXISTS chat_sessions_team ON chat_sessions(actor_id, team_id, updated_at);
"""
