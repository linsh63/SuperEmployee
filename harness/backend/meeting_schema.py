"""Persistent observations and leases for external meeting maintenance."""

SCHEMA = """
CREATE TABLE IF NOT EXISTS feishu_minutes_checks (
    import_id TEXT PRIMARY KEY REFERENCES feishu_meeting_imports(id),
    app_id TEXT NOT NULL, tenant_id TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'active' CHECK(state IN ('active','denied')),
    readers TEXT, reason TEXT, last_error TEXT,
    version INTEGER NOT NULL DEFAULT 0,
    checked_at REAL, next_at REAL NOT NULL DEFAULT 0,
    lease_token TEXT, lease_until REAL
);
CREATE TABLE IF NOT EXISTS feishu_minutes_grants (
    import_id TEXT NOT NULL REFERENCES feishu_meeting_imports(id),
    user_id TEXT NOT NULL REFERENCES users(id),
    PRIMARY KEY(import_id,user_id)
);
CREATE TABLE IF NOT EXISTS feishu_calendar_events (
    app_id TEXT NOT NULL, tenant_id TEXT NOT NULL, team_id TEXT NOT NULL REFERENCES teams(id),
    calendar_id TEXT NOT NULL, event_id TEXT NOT NULL, meeting_no TEXT NOT NULL,
    title TEXT NOT NULL, starts_at REAL NOT NULL, ends_at REAL NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('active','cancelled','unavailable')),
    reason TEXT, version INTEGER NOT NULL DEFAULT 1, checked_at REAL NOT NULL,
    PRIMARY KEY(app_id,tenant_id,team_id,calendar_id,event_id)
);
CREATE TABLE IF NOT EXISTS feishu_calendar_admissions (
    session_id TEXT PRIMARY KEY REFERENCES feishu_live_meetings(id),
    app_id TEXT NOT NULL, tenant_id TEXT NOT NULL, team_id TEXT NOT NULL,
    calendar_id TEXT NOT NULL, event_id TEXT NOT NULL, version INTEGER NOT NULL,
    starts_at REAL NOT NULL, ends_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS feishu_calendar_numbers (
    app_id TEXT NOT NULL, tenant_id TEXT NOT NULL, team_id TEXT NOT NULL,
    calendar_id TEXT NOT NULL, event_id TEXT NOT NULL, meeting_no TEXT NOT NULL,
    PRIMARY KEY(app_id,tenant_id,team_id,calendar_id,event_id,meeting_no)
);
INSERT OR IGNORE INTO feishu_calendar_numbers
    SELECT app_id,tenant_id,team_id,calendar_id,event_id,meeting_no FROM feishu_calendar_events;
CREATE TABLE IF NOT EXISTS feishu_meeting_sync (
    app_id TEXT NOT NULL, tenant_id TEXT NOT NULL, team_id TEXT NOT NULL REFERENCES teams(id),
    task TEXT NOT NULL, next_at REAL NOT NULL DEFAULT 0,
    lease_token TEXT, lease_until REAL,
    PRIMARY KEY(app_id,tenant_id,team_id,task)
);
CREATE TABLE IF NOT EXISTS feishu_meeting_links (
    session_id TEXT NOT NULL REFERENCES feishu_live_meetings(id),
    project_id TEXT NOT NULL REFERENCES projects(id),
    import_id TEXT NOT NULL REFERENCES feishu_meeting_imports(id),
    equivalent INTEGER NOT NULL CHECK(equivalent IN (0,1)),
    verified_at REAL NOT NULL,
    PRIMARY KEY(session_id,project_id,import_id)
);
CREATE TABLE IF NOT EXISTS feishu_recording_checks (
    session_id TEXT PRIMARY KEY REFERENCES feishu_live_meetings(id),
    checked_at REAL NOT NULL, error TEXT
);
"""
