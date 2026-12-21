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
CREATE TABLE IF NOT EXISTS project_policy_votes (
    policy_id TEXT NOT NULL REFERENCES project_policies(id),
    user_id TEXT NOT NULL REFERENCES users(id),
    vote INTEGER NOT NULL CHECK (vote IN (-1, 1)),
    updated_at REAL NOT NULL,
    PRIMARY KEY (policy_id, user_id)
);
CREATE TABLE IF NOT EXISTS project_policy_vote_requests (
    user_id TEXT NOT NULL REFERENCES users(id),
    request_id TEXT NOT NULL,
    policy_id TEXT NOT NULL REFERENCES project_policies(id),
    vote INTEGER NOT NULL CHECK (vote IN (-1, 1)),
    response_json TEXT NOT NULL,
    PRIMARY KEY (user_id, request_id)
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
CREATE TABLE IF NOT EXISTS autonomy_replay_watermarks (
    team_id TEXT NOT NULL REFERENCES teams(id),
    project_id TEXT NOT NULL REFERENCES projects(id),
    visibility TEXT NOT NULL CHECK (visibility IN ('project', 'owners')),
    last_reviewed_revision INTEGER NOT NULL DEFAULT 0,
    replayed_at REAL NOT NULL,
    PRIMARY KEY (team_id, project_id, visibility)
);
CREATE TABLE IF NOT EXISTS autonomy_reconcile_queue (
    id INTEGER PRIMARY KEY,
    scope_key TEXT NOT NULL
);
DROP TRIGGER IF EXISTS autonomy_dirty_membership_upd;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_membership_upd AFTER UPDATE ON memberships
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES (OLD.project_id);
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES (NEW.project_id);
    DELETE FROM autonomy_replay_watermarks WHERE project_id IN (OLD.project_id, NEW.project_id);
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_membership_del AFTER DELETE ON memberships
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES (OLD.project_id);
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_feishu_access_upd AFTER UPDATE ON feishu_project_access
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES (OLD.project_id);
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES (NEW.project_id);
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_feishu_access_del AFTER DELETE ON feishu_project_access
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES (OLD.project_id);
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_team_member_upd AFTER UPDATE OF role ON team_members
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_team_member_del AFTER DELETE ON team_members
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
DROP TRIGGER IF EXISTS autonomy_dirty_team_project_upd;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_team_project_upd AFTER UPDATE OF archived_at, data_sources, main_group_id, team_id ON team_projects
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES (OLD.project_id);
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_source_upd AFTER UPDATE OF digest, status, visibility, project_id ON sources
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES (OLD.project_id);
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES (NEW.project_id);
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_source_del AFTER DELETE ON sources
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES (OLD.project_id);
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_projection_ins AFTER INSERT ON source_projections
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
DROP TRIGGER IF EXISTS autonomy_dirty_projection_upd;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_projection_upd AFTER UPDATE OF retired, segment_id ON source_projections
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_projection_del AFTER DELETE ON source_projections
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_segment_upd AFTER UPDATE ON segments
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_segment_del AFTER DELETE ON segments
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_container_reader_del AFTER DELETE ON container_readers
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_group_audience_ins AFTER INSERT ON group_audiences
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_group_audience_upd AFTER UPDATE ON group_audiences
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_group_audience_del AFTER DELETE ON group_audiences
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_room_source_grant_ins AFTER INSERT ON room_source_grants
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_room_source_grant_upd AFTER UPDATE ON room_source_grants
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_room_source_grant_del AFTER DELETE ON room_source_grants
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_feishu_minutes_ins AFTER INSERT ON feishu_minutes_checks
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_feishu_minutes_upd AFTER UPDATE ON feishu_minutes_checks
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_feishu_minutes_del AFTER DELETE ON feishu_minutes_checks
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_feishu_meeting_import_upd AFTER UPDATE OF active, status, container_id ON feishu_meeting_imports
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_feishu_live_meeting_upd AFTER UPDATE ON feishu_live_meetings
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_feishu_live_meeting_del AFTER DELETE ON feishu_live_meetings
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_feishu_live_meeting_proj_del AFTER DELETE ON feishu_live_meeting_projects
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_memory_edge_ins AFTER INSERT ON memory_edges
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES (NEW.project_id);
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_memory_edge_upd AFTER UPDATE OF authority_status, expired_at, valid_at, invalid_at, relation, object_entity_id, subject_entity_id, visibility, project_id ON memory_edges
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES (OLD.project_id);
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES (NEW.project_id);
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_memory_edge_del AFTER DELETE ON memory_edges
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES (OLD.project_id);
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_memory_entity_upd AFTER UPDATE OF name, aliases_json, visibility, project_id ON memory_entities
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES (OLD.project_id);
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES (NEW.project_id);
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_memory_entity_del AFTER DELETE ON memory_entities
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES (OLD.project_id);
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_memory_edge_source_ins AFTER INSERT ON memory_edge_sources
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_memory_edge_source_upd AFTER UPDATE OF source_digest ON memory_edge_sources
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_memory_edge_source_del AFTER DELETE ON memory_edge_sources
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_space_item_upd AFTER UPDATE OF deleted_at, active_version, project_ids ON space_items
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_space_item_del AFTER DELETE ON space_items
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_feishu_recall_ins AFTER INSERT ON feishu_message_recalls
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_feishu_group_ins AFTER INSERT ON feishu_group_states WHEN NEW.status != 'active'
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_feishu_group_upd AFTER UPDATE ON feishu_group_states
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_feishu_group_del AFTER DELETE ON feishu_group_states
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_vote_oppose_ins AFTER INSERT ON schedule_votes WHEN NEW.vote = -1
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_vote_oppose_upd AFTER UPDATE OF vote ON schedule_votes WHEN NEW.vote = -1
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_review_rel_ins AFTER INSERT ON schedule_review_relations
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_review_rej_upd AFTER UPDATE OF status ON schedule_reviews WHEN NEW.status = 'rejected'
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES (NEW.project_id);
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_role_mem_ins AFTER INSERT ON project_role_memories
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES (NEW.project_id);
    DELETE FROM autonomy_replay_watermarks WHERE team_id=NEW.team_id AND project_id=NEW.project_id AND visibility=NEW.visibility;
END;
DROP TRIGGER IF EXISTS autonomy_dirty_role_mem_upd;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_role_mem_upd AFTER UPDATE OF status, expired_at, domain_key, visibility, user_id ON project_role_memories
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES (OLD.project_id);
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES (NEW.project_id);
    DELETE FROM autonomy_replay_watermarks WHERE team_id=OLD.team_id AND project_id=OLD.project_id AND visibility=OLD.visibility;
    DELETE FROM autonomy_replay_watermarks WHERE team_id=NEW.team_id AND project_id=NEW.project_id AND visibility=NEW.visibility;
END;
DROP TRIGGER IF EXISTS autonomy_dirty_role_mem_del;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_role_mem_del AFTER DELETE ON project_role_memories
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES (OLD.project_id);
    DELETE FROM autonomy_replay_watermarks WHERE team_id=OLD.team_id AND project_id=OLD.project_id AND visibility=OLD.visibility;
END;
CREATE TRIGGER IF NOT EXISTS autonomy_dirty_bot_settings_upd AFTER UPDATE OF autonomy_level, capabilities_json ON team_bot_settings
BEGIN
    INSERT INTO autonomy_reconcile_queue(scope_key) VALUES ('all');
END;
"""
