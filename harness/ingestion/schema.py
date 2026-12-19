"""Mixed uploads and protected projections into the existing source table."""

SQL_NOW = "(CAST(strftime('%s','now') AS REAL) + CAST(substr(strftime('%f','now'), 3) AS REAL))"

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS containers (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('document', 'meeting', 'chat')),
    digest TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    actor_id TEXT NOT NULL REFERENCES users(id),
    request_id TEXT NOT NULL,
    created_at REAL NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'classified', 'failed')),
    attempts INTEGER NOT NULL DEFAULT 0,
    lease_until REAL,
    lease_token TEXT,
    model_calls INTEGER,
    duration_ms REAL,
    error TEXT,
    UNIQUE (actor_id, fingerprint)
);
CREATE INDEX IF NOT EXISTS containers_queue ON containers(status, created_at);
CREATE TABLE IF NOT EXISTS container_projects (
    container_id TEXT NOT NULL REFERENCES containers(id),
    project_id TEXT NOT NULL REFERENCES projects(id),
    aliases TEXT NOT NULL,
    PRIMARY KEY (container_id, project_id)
);
CREATE TABLE IF NOT EXISTS container_readers (
    container_id TEXT NOT NULL REFERENCES containers(id),
    user_id TEXT NOT NULL REFERENCES users(id),
    PRIMARY KEY (container_id, user_id)
);
CREATE TABLE IF NOT EXISTS segments (
    id TEXT PRIMARY KEY,
    container_id TEXT NOT NULL REFERENCES containers(id),
    ordinal INTEGER NOT NULL,
    kind TEXT NOT NULL,
    method TEXT NOT NULL,
    project_ids TEXT NOT NULL,
    origin TEXT NOT NULL,
    reference_origins TEXT NOT NULL,
    UNIQUE (container_id, ordinal)
);
CREATE TABLE IF NOT EXISTS source_projections (
    source_id TEXT PRIMARY KEY REFERENCES sources(id),
    segment_id TEXT NOT NULL REFERENCES segments(id),
    retired INTEGER NOT NULL DEFAULT 0 CHECK (retired IN (0, 1))
);
CREATE UNIQUE INDEX IF NOT EXISTS source_projection_active ON source_projections(segment_id) WHERE retired = 0;
CREATE TABLE IF NOT EXISTS membership_history (
    id INTEGER PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id),
    project_id TEXT NOT NULL REFERENCES projects(id),
    role TEXT CHECK (role IN ('owner', 'member')),
    observed_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS membership_history_lookup
    ON membership_history(user_id, project_id, observed_at DESC, id DESC);
CREATE TRIGGER IF NOT EXISTS membership_history_insert AFTER INSERT ON memberships
BEGIN
    INSERT INTO membership_history(user_id, project_id, role, observed_at)
    VALUES (NEW.user_id, NEW.project_id, NEW.role, {SQL_NOW});
END;
CREATE TRIGGER IF NOT EXISTS membership_history_update AFTER UPDATE OF role ON memberships
WHEN NEW.role != OLD.role
BEGIN
    INSERT INTO membership_history(user_id, project_id, role, observed_at)
    VALUES (NEW.user_id, NEW.project_id, NEW.role, {SQL_NOW});
END;
CREATE TRIGGER IF NOT EXISTS membership_history_delete AFTER DELETE ON memberships
BEGIN
    INSERT INTO membership_history(user_id, project_id, role, observed_at)
    VALUES (OLD.user_id, OLD.project_id, NULL, {SQL_NOW});
END;
CREATE TRIGGER IF NOT EXISTS shared_owner_history AFTER INSERT ON users WHEN NEW.is_admin = 1
BEGIN
    INSERT INTO membership_history(user_id, project_id, role, observed_at)
    VALUES (NEW.id, 'shared', 'owner', {SQL_NOW});
END;
CREATE TABLE IF NOT EXISTS container_record_provenance (
    container_id TEXT NOT NULL REFERENCES containers(id),
    record_id TEXT NOT NULL,
    author_id TEXT NOT NULL REFERENCES users(id),
    occurred_at REAL NOT NULL,
    PRIMARY KEY (container_id, record_id)
);
CREATE TABLE IF NOT EXISTS segment_change_evidence (
    source_id TEXT PRIMARY KEY REFERENCES source_projections(source_id),
    kind TEXT NOT NULL CHECK (kind IN ('proposal', 'owner_decision', 'reported_decision',
                                     'suspected_rule_change', 'schedule_change', 'cancellation')),
    occurred_at REAL NOT NULL,
    owner_verified INTEGER NOT NULL CHECK (owner_verified IN (0, 1))
);
CREATE TABLE IF NOT EXISTS group_audiences (
    container_id TEXT PRIMARY KEY REFERENCES containers(id),
    members TEXT NOT NULL,
    complete INTEGER NOT NULL CHECK (complete IN (0, 1))
);
CREATE TABLE IF NOT EXISTS room_messages (
    room_id TEXT NOT NULL REFERENCES containers(id),
    actor_id TEXT NOT NULL REFERENCES users(id),
    event_id TEXT NOT NULL,
    container_id TEXT NOT NULL UNIQUE REFERENCES containers(id),
    PRIMARY KEY (room_id, actor_id, event_id)
);
CREATE TABLE IF NOT EXISTS room_replies (
    room_id TEXT NOT NULL REFERENCES containers(id),
    run_id TEXT PRIMARY KEY REFERENCES qa_runs(id),
    recipients TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS room_message_context (
    container_id TEXT PRIMARY KEY REFERENCES containers(id),
    thread_id TEXT,
    parent_message_id TEXT,
    root_message_id TEXT
);
CREATE INDEX IF NOT EXISTS room_replies_history ON room_replies(room_id);

-- A source binding fixes scope, not semantic truth or publication authority.
CREATE TABLE IF NOT EXISTS unclassified_chat_sources (
    source_id TEXT PRIMARY KEY REFERENCES sources(id)
);
INSERT OR IGNORE INTO unclassified_chat_sources(source_id)
    SELECT sp.source_id FROM source_projections sp JOIN segments g ON g.id=sp.segment_id
    JOIN room_messages rm ON rm.container_id=g.container_id WHERE g.method='source_binding';

"""

CHANGE_EVIDENCE = "EXISTS (SELECT 1 FROM segment_change_evidence AS x WHERE x.source_id = s.id)"

# Native messages require both the intake reader grant and current room membership.
CONTAINER_READER_ACCESS = """NOT EXISTS (
    SELECT 1 FROM feishu_recalled_containers recalled WHERE recalled.container_id=a.container_id
) AND NOT EXISTS (
    SELECT 1 FROM room_messages AS m WHERE m.container_id = a.container_id AND NOT EXISTS (
        SELECT 1 FROM group_audiences AS r JOIN json_each(r.members) AS member
        WHERE r.container_id = m.room_id AND r.complete = 1 AND member.value = a.user_id
    )
) AND NOT EXISTS (
    SELECT 1 FROM feishu_files AS f WHERE f.container_id = a.container_id AND NOT EXISTS (
        SELECT 1 FROM group_audiences AS r JOIN json_each(r.members) AS member
        WHERE r.container_id = f.room_id AND r.complete = 1 AND member.value = a.user_id
    )
) AND NOT EXISTS (
    SELECT 1 FROM feishu_meeting_archives AS f WHERE f.container_id = a.container_id AND f.active = 0
) AND NOT EXISTS (
    SELECT 1 FROM room_messages m JOIN feishu_room_origins origin ON origin.room_id=m.room_id
    JOIN feishu_group_states state ON state.app_id=origin.app_id AND state.tenant_id=origin.tenant_id
        AND state.chat_id=origin.chat_id AND state.status!='active'
    WHERE m.container_id=a.container_id
) AND NOT EXISTS (
    SELECT 1 FROM feishu_files f JOIN feishu_room_origins origin ON origin.room_id=f.room_id
    JOIN feishu_group_states state ON state.app_id=origin.app_id AND state.tenant_id=origin.tenant_id
        AND state.chat_id=origin.chat_id AND state.status!='active'
    WHERE f.container_id=a.container_id
) AND NOT EXISTS (
    SELECT 1 FROM feishu_meeting_imports f JOIN feishu_minutes_checks check_state ON check_state.import_id=f.id
    WHERE f.container_id=a.container_id AND (check_state.state='denied' OR (
        check_state.readers IS NOT NULL AND NOT EXISTS (
            SELECT 1 FROM json_each(check_state.readers) reader WHERE reader.value=a.user_id
        )
    ))
)"""

# The caller's SQL must use s as the alias of sources. Ordinary sources keep
# their original authorization; projected ones also need a current origin grant.
PROJECTION_ACCESS = f"""EXISTS (
    SELECT 1 FROM (SELECT ? AS user_id) AS viewer WHERE NOT EXISTS (
        SELECT 1 FROM source_projections AS p
        JOIN segments AS g ON g.id = p.segment_id
        WHERE p.source_id = s.id AND (p.retired = 1 OR NOT EXISTS (
            SELECT 1 FROM container_readers AS a
            WHERE a.container_id = g.container_id AND a.user_id = viewer.user_id AND {CONTAINER_READER_ACCESS}
        ))
    ) AND NOT EXISTS (
        SELECT 1 FROM room_source_grants AS g WHERE g.source_id = s.id AND NOT EXISTS (
            SELECT 1 FROM group_audiences AS r JOIN json_each(r.members) AS member
            WHERE r.container_id = g.room_id AND r.complete = 1 AND member.value = viewer.user_id
        )
    )
)"""
PROJECTION_ACCESS += """ AND NOT EXISTS (
    SELECT 1 FROM feishu_recalled_sources recalled WHERE recalled.source_id=s.id
)"""

# An append-only dispute revokes the derived conclusion, including cached Chat
# references and M1 provenance. Original evidence and immutable run rows remain.
PROJECTION_ACCESS += """ AND NOT EXISTS (
    SELECT 1 FROM knowledge_publications published JOIN schedule_review_disputes disputed
      ON disputed.version_id=published.version_id WHERE published.source_id=s.id
)"""

PROJECTION_ACCESS += """ AND NOT EXISTS (
    SELECT 1 FROM space_sources AS sx JOIN space_items AS item ON item.id = sx.item_id
    WHERE sx.source_id = s.id AND (
        item.deleted_at IS NOT NULL OR sx.version != item.active_version OR NOT EXISTS (
            SELECT 1 FROM json_each(item.project_ids) AS selected WHERE selected.value = s.project_id
        )
    )
)"""

PROJECTION_ACCESS += """ AND NOT EXISTS (
    SELECT 1 FROM room_source_grants grant_for_room
    JOIN feishu_room_origins origin ON origin.room_id=grant_for_room.room_id
    JOIN feishu_group_states state ON state.app_id=origin.app_id AND state.tenant_id=origin.tenant_id
        AND state.chat_id=origin.chat_id AND state.status!='active'
    WHERE grant_for_room.source_id=s.id
)"""

# Unlinking an additional group source excludes its project projections and citations.
PROJECTION_ACCESS += """ AND NOT EXISTS (
    SELECT 1 FROM source_projections p
    JOIN segments g ON g.id = p.segment_id
    JOIN inactive_feishu_message_projects f ON f.container_id = g.container_id AND f.project_id = s.project_id
    WHERE p.source_id = s.id
)"""

# A derived review source inherits its original source's current reader gates.
# Keep one bound actor parameter for every existing caller. The inner checks use
# correlated viewer IDs, including Space revisions and dynamic external grants.
_BASE_PROJECTION_ACCESS = PROJECTION_ACCESS
_SELF_REVIEW_ACCESS = _BASE_PROJECTION_ACCESS.replace('SELECT ? AS user_id', 'SELECT review_viewer.user_id AS user_id')
_ORIGIN_REVIEW_ACCESS = _SELF_REVIEW_ACCESS.replace('s.', 'review_origin.')
_DEPENDENCY_REVIEW_ACCESS = _SELF_REVIEW_ACCESS.replace('s.', 'review_dependency.')
PROJECTION_ACCESS = f"""EXISTS (
    SELECT 1 FROM (SELECT ? AS user_id) review_viewer
    WHERE {_SELF_REVIEW_ACCESS} AND NOT EXISTS (
        SELECT 1 FROM schedule_review_publications review_link WHERE review_link.source_id=s.id
          AND NOT EXISTS (
            SELECT 1 FROM sources review_origin WHERE review_origin.id=review_link.origin_source_id
              AND review_origin.digest=review_link.origin_digest AND review_origin.status='ready'
              AND review_origin.project_id=s.project_id AND review_origin.visibility=s.visibility
              AND {_ORIGIN_REVIEW_ACCESS}
              AND NOT EXISTS (
                SELECT 1 FROM schedule_review_dependencies dependency
                WHERE dependency.review_id=review_link.review_id AND NOT EXISTS (
                    SELECT 1 FROM sources review_dependency WHERE review_dependency.id=dependency.source_id
                      AND review_dependency.digest=dependency.source_digest AND review_dependency.status='ready'
                      AND review_dependency.project_id=s.project_id
                      AND (review_dependency.visibility='project' OR s.visibility='owners')
                      AND {_DEPENDENCY_REVIEW_ACCESS}
                )
              )
          )
    )
)"""
