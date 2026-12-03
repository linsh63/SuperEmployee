"""Organization metadata layered on the existing project authorization tables."""

SCHEMA = """
CREATE TABLE IF NOT EXISTS teams (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL,
    shared_project_id TEXT NOT NULL UNIQUE REFERENCES projects(id),
    invite_code TEXT NOT NULL UNIQUE,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS team_members (
    team_id TEXT NOT NULL REFERENCES teams(id),
    user_id TEXT NOT NULL REFERENCES users(id),
    role TEXT NOT NULL CHECK (role IN ('owner', 'admin', 'member')),
    joined_at REAL NOT NULL,
    PRIMARY KEY (team_id, user_id)
);
CREATE INDEX IF NOT EXISTS team_members_user ON team_members(user_id, team_id);
CREATE TABLE IF NOT EXISTS team_groups (
    id TEXT PRIMARY KEY,
    team_id TEXT NOT NULL REFERENCES teams(id),
    platform TEXT NOT NULL,
    platform_label TEXT NOT NULL,
    name TEXT NOT NULL,
    is_multi_project INTEGER NOT NULL CHECK (is_multi_project IN (0, 1))
);
CREATE TABLE IF NOT EXISTS team_projects (
    project_id TEXT PRIMARY KEY REFERENCES projects(id),
    team_id TEXT NOT NULL REFERENCES teams(id),
    main_group_id TEXT NOT NULL REFERENCES team_groups(id),
    description TEXT NOT NULL,
    data_sources TEXT NOT NULL DEFAULT '[]',
    created_at REAL NOT NULL,
    archived_at REAL
);
CREATE UNIQUE INDEX IF NOT EXISTS team_projects_main_group ON team_projects(main_group_id)
    WHERE archived_at IS NULL;
CREATE INDEX IF NOT EXISTS team_projects_team ON team_projects(team_id);
CREATE TABLE IF NOT EXISTS team_feishu_identities (
    team_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    app_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    open_id TEXT NOT NULL,
    PRIMARY KEY (team_id, user_id, app_id, tenant_id),
    UNIQUE (app_id, tenant_id, open_id, team_id),
    FOREIGN KEY (team_id, user_id) REFERENCES team_members(team_id, user_id) ON DELETE CASCADE
);
"""
