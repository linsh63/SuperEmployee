"""Space document revisions and per-member labels."""

SCHEMA = """
CREATE TABLE IF NOT EXISTS space_source_profiles (
    source_id TEXT PRIMARY KEY REFERENCES sources(id) ON DELETE CASCADE,
    label TEXT NOT NULL,
    avatar_color TEXT NOT NULL,
    detail TEXT NOT NULL,
    recorded_at REAL
);
CREATE TABLE IF NOT EXISTS space_source_speakers (
    source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    speaker_key TEXT NOT NULL,
    user_id TEXT NOT NULL REFERENCES users(id),
    PRIMARY KEY (source_id, speaker_key)
);
CREATE TABLE IF NOT EXISTS space_items (
    id TEXT PRIMARY KEY,
    team_id TEXT NOT NULL REFERENCES teams(id),
    author_id TEXT NOT NULL REFERENCES users(id),
    title TEXT NOT NULL,
    file_name TEXT NOT NULL,
    digest TEXT NOT NULL,
    source_kind TEXT NOT NULL CHECK (source_kind IN ('manual','upload')),
    project_ids TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 0,
    active_version INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL,
    deleted_at REAL
);
CREATE INDEX IF NOT EXISTS space_items_team ON space_items(team_id);
CREATE TABLE IF NOT EXISTS space_sources (
    source_id TEXT PRIMARY KEY REFERENCES sources(id),
    item_id TEXT NOT NULL REFERENCES space_items(id),
    version INTEGER NOT NULL,
    task_id TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS space_sources_version ON space_sources(item_id, version);
CREATE INDEX IF NOT EXISTS space_sources_task ON space_sources(task_id);
CREATE TABLE IF NOT EXISTS space_edits (
    id TEXT PRIMARY KEY,
    item_id TEXT NOT NULL REFERENCES space_items(id),
    version INTEGER NOT NULL,
    actor_id TEXT NOT NULL REFERENCES users(id),
    action TEXT NOT NULL,
    previous_scopes TEXT NOT NULL,
    new_scopes TEXT NOT NULL,
    request_id TEXT NOT NULL,
    occurred_at REAL NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS space_edits_revision ON space_edits(item_id, version) WHERE action != 'delete';
CREATE TABLE IF NOT EXISTS space_record_scopes (
    source_id TEXT PRIMARY KEY REFERENCES sources(id),
    project_ids TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS space_record_scope_edits (
    id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES sources(id),
    actor_id TEXT NOT NULL REFERENCES users(id),
    previous_scopes TEXT NOT NULL,
    new_scopes TEXT NOT NULL,
    request_id TEXT NOT NULL,
    occurred_at REAL NOT NULL
);
CREATE TRIGGER IF NOT EXISTS space_activate_revision AFTER INSERT ON qa_index_availability
BEGIN
    UPDATE space_items SET active_version = version
    WHERE deleted_at IS NULL AND EXISTS (
        SELECT 1 FROM space_sources x
        WHERE x.source_id = NEW.source_id AND x.item_id = space_items.id AND x.version = space_items.version
    ) AND NOT EXISTS (
        SELECT 1 FROM space_sources x
        LEFT JOIN qa_index_availability ready ON ready.source_id = x.source_id
        WHERE x.item_id = space_items.id AND x.version = space_items.version AND ready.source_id IS NULL
    );
END;
CREATE TABLE IF NOT EXISTS space_tags (
    team_id TEXT NOT NULL REFERENCES teams(id),
    user_id TEXT NOT NULL REFERENCES users(id),
    name TEXT NOT NULL,
    PRIMARY KEY (team_id, user_id, name)
);
CREATE TABLE IF NOT EXISTS space_item_tags (
    team_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    tag TEXT NOT NULL,
    item_id TEXT NOT NULL,
    PRIMARY KEY (team_id, user_id, tag, item_id),
    FOREIGN KEY (team_id, user_id, tag) REFERENCES space_tags(team_id, user_id, name)
      ON UPDATE CASCADE ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS space_item_tags_item ON space_item_tags(team_id, user_id, item_id);
"""
