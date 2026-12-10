"""Organization metadata layered on the existing project authorization tables."""

ROOM_ORIGINS_VIEW = """
CREATE VIEW IF NOT EXISTS feishu_room_origins AS
    SELECT f.app_id, f.tenant_id, f.chat_id, f.room_id, f.primary_project_id,
           COALESCE(extra.team_id, p.team_id) AS team_id
    FROM feishu_rooms f LEFT JOIN feishu_source_rooms extra ON extra.room_id = f.room_id
    LEFT JOIN team_projects p ON p.project_id = f.primary_project_id
    UNION ALL
    SELECT app_id, tenant_id, chat_id, room_id, primary_project_id, team_id FROM feishu_room_archives
"""

INACTIVE_MESSAGE_PROJECTS_VIEW = """
CREATE VIEW IF NOT EXISTS inactive_feishu_message_projects AS
    SELECT m.container_id, p.project_id FROM room_messages m
    JOIN feishu_room_origins f ON f.room_id = m.room_id
    JOIN container_projects p ON p.container_id = m.container_id
    WHERE f.team_id IS NOT NULL AND p.project_id IS NOT f.primary_project_id
      AND NOT EXISTS (
        SELECT 1 FROM team_projects main WHERE main.team_id = f.team_id AND main.archived_at IS NULL
          AND main.main_group_id = f.chat_id AND main.project_id = p.project_id
      ) AND NOT EXISTS (
        SELECT 1 FROM team_feishu_sources active WHERE active.team_id = f.team_id
          AND active.chat_id = f.chat_id AND active.project_id = p.project_id
      )
"""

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
CREATE TABLE IF NOT EXISTS feishu_project_access (
    project_id TEXT NOT NULL REFERENCES team_projects(project_id),
    user_id TEXT NOT NULL REFERENCES users(id),
    app_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    chat_id TEXT NOT NULL,
    open_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('owner', 'member')),
    active INTEGER NOT NULL CHECK (active IN (0, 1)),
    observed_at REAL NOT NULL,
    PRIMARY KEY (project_id, user_id, app_id, tenant_id, chat_id)
);
CREATE INDEX IF NOT EXISTS feishu_project_access_user ON feishu_project_access(user_id, project_id, active);
CREATE TABLE IF NOT EXISTS feishu_binding_epochs (
    project_id TEXT PRIMARY KEY REFERENCES team_projects(project_id),
    app_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    chat_id TEXT NOT NULL,
    started_at REAL NOT NULL
);
CREATE VIEW IF NOT EXISTS team_feishu_sources AS
    SELECT DISTINCT project.team_id, project.project_id, source_group.id AS chat_id,
           source_group.name AS name
    FROM team_projects project JOIN json_each(project.data_sources) source
    JOIN team_groups source_group ON source_group.id = json_extract(source.value, '$.externalRefId')
        AND source_group.team_id = project.team_id AND source_group.platform = 'feishu'
    WHERE project.archived_at IS NULL AND json_extract(source.value, '$.kind') = 'group_chat'
        AND json_extract(source.value, '$.provider') = 'feishu';
""" + ROOM_ORIGINS_VIEW + ";" + INACTIVE_MESSAGE_PROJECTS_VIEW + ";" + """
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
CREATE TABLE IF NOT EXISTS feishu_meeting_imports (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES team_projects(project_id),
    source_id TEXT NOT NULL,
    url TEXT NOT NULL,
    minute_token TEXT NOT NULL,
    actor_id TEXT NOT NULL REFERENCES users(id),
    container_id TEXT UNIQUE REFERENCES containers(id),
    recorded_at REAL,
    active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1)),
    status TEXT NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'running', 'imported', 'failed')),
    available_at REAL NOT NULL,
    lease_token TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    error TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS active_feishu_meeting_import ON feishu_meeting_imports(project_id, minute_token)
    WHERE active = 1;
CREATE INDEX IF NOT EXISTS feishu_meeting_queue ON feishu_meeting_imports(active, status, available_at);
CREATE VIEW IF NOT EXISTS team_feishu_meeting_bindings AS
    SELECT p.team_id, p.project_id, json_extract(source.value, '$.externalRefId') AS meeting_no
    FROM team_projects p JOIN json_each(p.data_sources) source
    WHERE p.archived_at IS NULL AND json_extract(source.value, '$.kind') = 'meeting'
        AND json_extract(source.value, '$.provider') = 'feishu_meeting';
CREATE TABLE IF NOT EXISTS feishu_live_meetings (
    id TEXT PRIMARY KEY,
    app_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    meeting_id TEXT NOT NULL,
    meeting_no TEXT NOT NULL,
    team_id TEXT NOT NULL REFERENCES teams(id),
    actor_id TEXT NOT NULL REFERENCES users(id),
    inviter_open_id TEXT NOT NULL,
    project_id TEXT REFERENCES team_projects(project_id),
    title TEXT NOT NULL,
    call_id TEXT,
    invited_at REAL NOT NULL,
    ended_at REAL,
    available_at REAL NOT NULL,
    lease_until REAL,
    lease_token TEXT,
    status TEXT NOT NULL CHECK (status IN ('queued','joining','joined','ending','summarizing','archived','private','failed')),
    attempts INTEGER NOT NULL DEFAULT 0,
    summary TEXT,
    error TEXT,
    container_id TEXT UNIQUE REFERENCES containers(id),
    UNIQUE (app_id, tenant_id, meeting_id)
);
CREATE INDEX IF NOT EXISTS feishu_live_meetings_queue ON feishu_live_meetings(app_id, tenant_id, team_id, status, available_at);
CREATE TABLE IF NOT EXISTS feishu_live_captions (
    session_id TEXT NOT NULL REFERENCES feishu_live_meetings(id),
    sentence_id TEXT NOT NULL,
    updated_ms INTEGER NOT NULL,
    started_ms INTEGER NOT NULL,
    speaker TEXT NOT NULL,
    text TEXT NOT NULL,
    PRIMARY KEY (session_id, sentence_id)
);
CREATE TABLE IF NOT EXISTS feishu_live_polls (
    session_id TEXT PRIMARY KEY REFERENCES feishu_live_meetings(id),
    cursor TEXT,
    successful INTEGER NOT NULL DEFAULT 0,
    errors INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS feishu_live_auto_joins (
    session_id TEXT PRIMARY KEY REFERENCES feishu_live_meetings(id)
);
CREATE TABLE IF NOT EXISTS feishu_live_meeting_projects (
    session_id TEXT NOT NULL REFERENCES feishu_live_meetings(id),
    project_id TEXT NOT NULL REFERENCES team_projects(project_id),
    container_id TEXT UNIQUE REFERENCES containers(id),
    PRIMARY KEY (session_id, project_id)
);
CREATE TABLE IF NOT EXISTS feishu_live_polled_events (
    session_id TEXT NOT NULL REFERENCES feishu_live_meetings(id),
    event_id TEXT NOT NULL,
    PRIMARY KEY (session_id, event_id)
);
"""

MEETING_ARCHIVES_VIEW = """
CREATE VIEW IF NOT EXISTS feishu_meeting_archives AS
    SELECT f.container_id, f.project_id, f.url, f.recorded_at, 'minutes' AS provider,
        (f.active AND f.status = 'imported') AS active, NULL AS session_id
    FROM feishu_meeting_imports f WHERE f.container_id IS NOT NULL
    UNION ALL
    SELECT m.container_id, m.project_id, NULL, m.invited_at, 'live' AS provider,
        EXISTS (SELECT 1 FROM team_feishu_meeting_bindings b WHERE b.team_id = m.team_id
                   AND b.project_id = m.project_id AND b.meeting_no = m.meeting_no), m.id
    FROM feishu_live_meetings m WHERE m.container_id IS NOT NULL
    UNION ALL
    SELECT p.container_id, p.project_id, NULL, m.invited_at, 'live' AS provider,
        EXISTS (SELECT 1 FROM team_feishu_meeting_bindings b WHERE b.team_id = m.team_id
                   AND b.project_id = p.project_id AND b.meeting_no = m.meeting_no), m.id
    FROM feishu_live_meeting_projects p JOIN feishu_live_meetings m ON m.id = p.session_id
    WHERE p.container_id IS NOT NULL AND p.container_id IS NOT m.container_id;
"""
