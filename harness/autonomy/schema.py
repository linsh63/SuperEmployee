"""Additive M2-A team Bot settings schema."""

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
"""
