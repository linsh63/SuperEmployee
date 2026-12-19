"""Additive tables for source intake, member reviews and personal schedules."""

SCHEMA = """
CREATE TABLE IF NOT EXISTS write_intakes (
    source_id TEXT PRIMARY KEY REFERENCES sources(id),
    team_id TEXT NOT NULL REFERENCES teams(id),
    project_id TEXT NOT NULL REFERENCES projects(id),
    source_digest TEXT NOT NULL,
    actor_id TEXT NOT NULL REFERENCES users(id),
    status TEXT NOT NULL CHECK (status IN ('queued','running','completed','failed','superseded')),
    queued_at REAL NOT NULL,
    completed_at REAL,
    lease_token TEXT,
    lease_until REAL,
    attempts INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    result TEXT
);
CREATE INDEX IF NOT EXISTS write_intakes_queue ON write_intakes(status, queued_at);
CREATE TABLE IF NOT EXISTS write_admission_runs (
    source_id TEXT NOT NULL REFERENCES sources(id),
    attempt INTEGER NOT NULL,
    source_digest TEXT NOT NULL,
    result TEXT NOT NULL,
    completed_at REAL NOT NULL,
    PRIMARY KEY(source_id,attempt)
);
CREATE TABLE IF NOT EXISTS write_context_dependencies (
    source_id TEXT NOT NULL REFERENCES sources(id),
    dependency_id TEXT NOT NULL REFERENCES sources(id),
    dependency_digest TEXT NOT NULL,
    PRIMARY KEY(source_id,dependency_id)
);
CREATE TABLE IF NOT EXISTS schedule_reviews (
    id TEXT PRIMARY KEY,
    team_id TEXT NOT NULL REFERENCES teams(id),
    project_id TEXT NOT NULL REFERENCES projects(id),
    source_id TEXT NOT NULL REFERENCES sources(id),
    source_digest TEXT NOT NULL,
    statement TEXT NOT NULL,
    quote TEXT NOT NULL,
    subject TEXT NOT NULL,
    rule_key TEXT NOT NULL,
    base_version_id TEXT REFERENCES knowledge_publications(version_id),
    content_digest TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending','approved','rejected','superseded')),
    queued_at REAL NOT NULL,
    reviewed_at REAL,
    created_revision INTEGER NOT NULL DEFAULT 0,
    reviewed_revision INTEGER,
    error TEXT,
    version_id TEXT REFERENCES knowledge_publications(version_id),
    initiator_user_id TEXT REFERENCES users(id),
    domain_key TEXT,
    approval_mode TEXT NOT NULL DEFAULT 'manual_vote',
    policy_id TEXT,
    auto_approval_state TEXT,
    disputed_at REAL,
    disputed_by TEXT REFERENCES users(id),
    dispute_reason TEXT,
    UNIQUE(source_id, source_digest, content_digest)
);
CREATE INDEX IF NOT EXISTS schedule_reviews_pending ON schedule_reviews(team_id,status,queued_at,id);
CREATE INDEX IF NOT EXISTS schedule_reviews_completed ON schedule_reviews(team_id,status,reviewed_at DESC,id DESC);
CREATE TABLE IF NOT EXISTS schedule_review_dependencies (
    review_id TEXT NOT NULL REFERENCES schedule_reviews(id),
    source_id TEXT NOT NULL REFERENCES sources(id),
    source_digest TEXT NOT NULL,
    PRIMARY KEY(review_id,source_id)
);
CREATE TABLE IF NOT EXISTS schedule_review_evidence (
    review_id TEXT NOT NULL REFERENCES schedule_reviews(id),
    source_id TEXT NOT NULL REFERENCES sources(id),
    source_digest TEXT NOT NULL,
    quote TEXT NOT NULL,
    recorded_at REAL NOT NULL,
    PRIMARY KEY(review_id,source_id,source_digest,quote)
);
CREATE TABLE IF NOT EXISTS schedule_review_relations (
    review_id TEXT PRIMARY KEY REFERENCES schedule_reviews(id),
    reconsiders_id TEXT NOT NULL REFERENCES schedule_reviews(id)
);
CREATE TABLE IF NOT EXISTS schedule_review_matters (
    review_id TEXT PRIMARY KEY REFERENCES schedule_reviews(id),
    matter_id TEXT NOT NULL REFERENCES matters(id)
);
CREATE TABLE IF NOT EXISTS schedule_votes (
    review_id TEXT NOT NULL REFERENCES schedule_reviews(id),
    user_id TEXT NOT NULL REFERENCES users(id),
    vote INTEGER NOT NULL CHECK(vote IN (-1,1)),
    updated_at REAL NOT NULL,
    PRIMARY KEY(review_id,user_id)
);
CREATE TABLE IF NOT EXISTS schedule_vote_requests (
    user_id TEXT NOT NULL REFERENCES users(id),
    request_id TEXT NOT NULL,
    review_id TEXT NOT NULL REFERENCES schedule_reviews(id),
    content_digest TEXT NOT NULL,
    vote INTEGER NOT NULL CHECK(vote IN (-1,1)),
    response TEXT NOT NULL,
    PRIMARY KEY(user_id,request_id)
);
CREATE TABLE IF NOT EXISTS schedule_review_publications (
    source_id TEXT PRIMARY KEY REFERENCES sources(id),
    review_id TEXT NOT NULL UNIQUE REFERENCES schedule_reviews(id),
    origin_source_id TEXT NOT NULL REFERENCES sources(id),
    origin_digest TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS schedule_review_acknowledgements (
    review_id TEXT NOT NULL REFERENCES schedule_reviews(id),
    user_id TEXT NOT NULL REFERENCES users(id),
    acknowledged_at REAL NOT NULL,
    PRIMARY KEY(review_id,user_id)
);
CREATE TABLE IF NOT EXISTS schedule_notices (
    review_id TEXT NOT NULL REFERENCES schedule_reviews(id),
    user_id TEXT NOT NULL REFERENCES users(id),
    created_at REAL NOT NULL,
    PRIMARY KEY(review_id,user_id)
);
CREATE TABLE IF NOT EXISTS schedule_audit (
    id INTEGER PRIMARY KEY,
    review_id TEXT NOT NULL REFERENCES schedule_reviews(id),
    actor_id TEXT REFERENCES users(id),
    operation TEXT NOT NULL,
    detail TEXT NOT NULL,
    occurred_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS personal_schedules (
    id TEXT PRIMARY KEY,
    team_id TEXT NOT NULL REFERENCES teams(id),
    user_id TEXT NOT NULL REFERENCES users(id),
    title TEXT NOT NULL,
    kind TEXT NOT NULL CHECK(kind IN ('reminder','report')),
    instruction TEXT NOT NULL,
    project_ids TEXT NOT NULL,
    recurrence TEXT NOT NULL CHECK(recurrence IN ('once','weekly')),
    timezone TEXT NOT NULL,
    local_time TEXT NOT NULL,
    weekday INTEGER CHECK(weekday BETWEEN 0 AND 6),
    next_run_at REAL NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('active','paused','cancelled','completed')),
    revision INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS personal_schedules_due ON personal_schedules(status,next_run_at);
CREATE TABLE IF NOT EXISTS personal_schedule_requests (
    user_id TEXT NOT NULL REFERENCES users(id),
    request_id TEXT NOT NULL,
    payload_digest TEXT NOT NULL,
    schedule_id TEXT NOT NULL REFERENCES personal_schedules(id),
    PRIMARY KEY(user_id,request_id)
);
CREATE TABLE IF NOT EXISTS personal_schedule_runs (
    id TEXT PRIMARY KEY,
    schedule_id TEXT NOT NULL REFERENCES personal_schedules(id),
    schedule_revision INTEGER NOT NULL,
    due_at REAL NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('queued','running','completed','failed','cancelled')),
    payload TEXT NOT NULL,
    lease_token TEXT,
    lease_until REAL,
    result TEXT,
    error TEXT,
    completed_at REAL,
    UNIQUE(schedule_id,due_at)
);
CREATE TABLE IF NOT EXISTS chat_topic_boards (
    scope_key TEXT PRIMARY KEY,
    team_id TEXT NOT NULL REFERENCES teams(id),
    project_id TEXT NOT NULL REFERENCES projects(id),
    room_id TEXT NOT NULL REFERENCES containers(id),
    visibility TEXT NOT NULL CHECK(visibility IN ('project','owners')),
    topics_json TEXT NOT NULL,
    last_source_id TEXT REFERENCES sources(id),
    last_message_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS chat_topic_leases (
    scope_key TEXT PRIMARY KEY,
    lease_token TEXT NOT NULL,
    lease_until REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS chat_topic_boards_scope ON chat_topic_boards(team_id,project_id,room_id);
CREATE TABLE IF NOT EXISTS chat_topic_windows (
    id TEXT PRIMARY KEY,
    scope_key TEXT NOT NULL REFERENCES chat_topic_boards(scope_key),
    team_id TEXT NOT NULL REFERENCES teams(id),
    project_id TEXT NOT NULL REFERENCES projects(id),
    room_id TEXT NOT NULL REFERENCES containers(id),
    source_ids TEXT NOT NULL,
    window_opened_at REAL NOT NULL,
    window_closed_at REAL NOT NULL,
    topics_before TEXT NOT NULL,
    topics_after TEXT NOT NULL,
    result TEXT NOT NULL,
    review_ids TEXT NOT NULL,
    usage TEXT NOT NULL,
    completed_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS chat_topic_windows_scope ON chat_topic_windows(scope_key,completed_at DESC);
CREATE TABLE IF NOT EXISTS chat_topic_attempts (
    id TEXT PRIMARY KEY,
    scope_key TEXT NOT NULL,
    team_id TEXT NOT NULL REFERENCES teams(id),
    project_id TEXT NOT NULL REFERENCES projects(id),
    room_id TEXT NOT NULL REFERENCES containers(id),
    visibility TEXT NOT NULL,
    sources_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('running','completed','failed')),
    lease_token TEXT NOT NULL UNIQUE,
    started_at REAL NOT NULL,
    completed_at REAL,
    error TEXT,
    retry_of TEXT REFERENCES chat_topic_attempts(id)
);
CREATE INDEX IF NOT EXISTS chat_attempts_team ON chat_topic_attempts(team_id,status,started_at,id);
CREATE TABLE IF NOT EXISTS chat_window_retries (
    window_id TEXT PRIMARY KEY REFERENCES chat_topic_attempts(id),
    requested_by TEXT NOT NULL REFERENCES users(id),
    requested_at REAL NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('queued','claimed','failed')),
    next_attempt_id TEXT REFERENCES chat_topic_attempts(id),
    error TEXT
);
CREATE TABLE IF NOT EXISTS chat_window_retry_audit (
    id INTEGER PRIMARY KEY,
    window_id TEXT NOT NULL REFERENCES chat_topic_attempts(id),
    actor_id TEXT REFERENCES users(id),
    status TEXT NOT NULL,
    error TEXT,
    recorded_at REAL NOT NULL
);

-- Repair pre-fix dependency rows as well as protecting newly created reviews.
WITH RECURSIVE lineage(review_id,source_id,source_digest) AS (
    SELECT review_id,source_id,source_digest FROM schedule_review_dependencies
    UNION
    SELECT l.review_id,p.origin_source_id,p.origin_digest FROM lineage l
        JOIN schedule_review_publications p ON p.source_id=l.source_id
    UNION
    SELECT l.review_id,d.source_id,d.source_digest FROM lineage l
        JOIN schedule_review_publications p ON p.source_id=l.source_id
        JOIN schedule_review_dependencies d ON d.review_id=p.review_id
)
INSERT OR IGNORE INTO schedule_review_dependencies SELECT * FROM lineage;
WITH RECURSIVE lineage(owner_id,dependency_id,dependency_digest) AS (
    SELECT source_id,dependency_id,dependency_digest FROM write_context_dependencies
    UNION
    SELECT l.owner_id,p.origin_source_id,p.origin_digest FROM lineage l
        JOIN schedule_review_publications p ON p.source_id=l.dependency_id
    UNION
    SELECT l.owner_id,d.source_id,d.source_digest FROM lineage l
        JOIN schedule_review_publications p ON p.source_id=l.dependency_id
        JOIN schedule_review_dependencies d ON d.review_id=p.review_id
)
INSERT OR IGNORE INTO write_context_dependencies SELECT * FROM lineage;
"""
