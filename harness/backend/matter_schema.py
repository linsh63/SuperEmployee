"""Durable matter events, source-backed timelines and publication links."""

SCHEMA = """
CREATE TABLE IF NOT EXISTS matters (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id),
    state TEXT NOT NULL CHECK (state IN ('open', 'decided', 'cancelled')),
    opened_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS matters_project_state ON matters(project_id, state, updated_at DESC);
CREATE TABLE IF NOT EXISTS matter_events (
    source_id TEXT PRIMARY KEY REFERENCES segment_change_evidence(source_id),
    matter_id TEXT REFERENCES matters(id),
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'linked', 'needs_review', 'failed')),
    attempts INTEGER NOT NULL DEFAULT 0,
    lease_token TEXT,
    lease_until REAL,
    error TEXT
);
CREATE INDEX IF NOT EXISTS matter_events_queue ON matter_events(status);
CREATE INDEX IF NOT EXISTS matter_events_timeline ON matter_events(matter_id);
CREATE TABLE IF NOT EXISTS matter_publications (
    version_id TEXT PRIMARY KEY REFERENCES knowledge_publications(version_id),
    matter_id TEXT NOT NULL REFERENCES matters(id),
    regression_question TEXT NOT NULL,
    dispatch_config TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS matter_publications_matter ON matter_publications(matter_id);
"""
