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
CREATE TABLE IF NOT EXISTS team_project_creation_requests (
    id TEXT PRIMARY KEY,
    team_id TEXT NOT NULL REFERENCES teams(id),
    actor_id TEXT NOT NULL REFERENCES users(id),
    payload TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'running', 'ready', 'failed')),
    queued_at REAL NOT NULL,
    lease_token TEXT,
    lease_until REAL,
    attempts INTEGER NOT NULL DEFAULT 0,
    target_project_id TEXT REFERENCES projects(id),
    project_id TEXT REFERENCES projects(id),
    error TEXT
);
CREATE INDEX IF NOT EXISTS team_project_creation_queue ON team_project_creation_requests(status, queued_at);
CREATE TABLE IF NOT EXISTS team_directory_profiles (
    team_id TEXT NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    display_name TEXT NOT NULL,
    avatar_color TEXT NOT NULL,
    phone TEXT NOT NULL,
    contact_email TEXT NOT NULL,
    demo_feishu TEXT NOT NULL,
    demo_wechat TEXT NOT NULL,
    PRIMARY KEY (team_id, user_id)
);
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
CREATE VIEW IF NOT EXISTS team_feishu_sources AS
    SELECT DISTINCT project.team_id, project.project_id, source_group.id AS chat_id,
           source_group.name AS name
    FROM team_projects project JOIN json_each(project.data_sources) source
    JOIN team_groups source_group ON source_group.id = json_extract(source.value, '$.externalRefId')
        AND source_group.team_id = project.team_id AND source_group.platform = 'feishu'
    WHERE project.archived_at IS NULL AND json_extract(source.value, '$.kind') = 'group_chat'
        AND json_extract(source.value, '$.provider') = 'feishu';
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
