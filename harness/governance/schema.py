"""Additive governance state; raw content stays in immutable Space revisions."""
SCHEMA = """
CREATE TABLE IF NOT EXISTS space_revision_drafts (
 id TEXT PRIMARY KEY, team_id TEXT NOT NULL REFERENCES teams(id),
 item_id TEXT NOT NULL REFERENCES space_items(id), base_version INTEGER NOT NULL,
 base_digest TEXT NOT NULL, title TEXT NOT NULL, proposed_content TEXT NOT NULL,
 proposed_digest TEXT NOT NULL, diff_text TEXT NOT NULL, summary TEXT NOT NULL,
 origin_mode TEXT NOT NULL CHECK(origin_mode IN ('manual','auto_draft','auto_applied')),
 status TEXT NOT NULL CHECK(status IN ('draft','applied','dismissed','superseded_by_newer_version')),
 source_edge_ids_json TEXT NOT NULL CHECK(json_valid(source_edge_ids_json)),
 proof_source_ids_json TEXT NOT NULL CHECK(json_valid(proof_source_ids_json)),
 context_json TEXT NOT NULL CHECK(json_valid(context_json)),
 created_by TEXT NOT NULL REFERENCES users(id), applied_by TEXT REFERENCES users(id),
 applied_version INTEGER, created_at REAL NOT NULL, updated_at REAL NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS space_revision_one_draft
 ON space_revision_drafts(item_id,base_version) WHERE status='draft';
CREATE TABLE IF NOT EXISTS space_item_revisions (
 item_id TEXT NOT NULL REFERENCES space_items(id), version INTEGER NOT NULL,
 title TEXT NOT NULL, file_name TEXT NOT NULL, digest TEXT NOT NULL,
 project_ids TEXT NOT NULL, actor_id TEXT NOT NULL REFERENCES users(id),
 origin_draft_id TEXT REFERENCES space_revision_drafts(id), created_at REAL NOT NULL,
 title_recovered INTEGER NOT NULL DEFAULT 0,
 PRIMARY KEY(item_id,version)
);
CREATE TABLE IF NOT EXISTS governance_gap_states (
 team_id TEXT NOT NULL REFERENCES teams(id), project_id TEXT NOT NULL REFERENCES projects(id),
 actor_id TEXT NOT NULL REFERENCES users(id), gap_key TEXT NOT NULL,
 status TEXT NOT NULL CHECK(status IN ('open','dismissed','resolved')),
 updated_at REAL NOT NULL, PRIMARY KEY(team_id,project_id,actor_id,gap_key)
);
CREATE TABLE IF NOT EXISTS governance_requests (
 actor_id TEXT NOT NULL REFERENCES users(id), request_id TEXT NOT NULL,
 operation TEXT NOT NULL, target TEXT NOT NULL, payload_json TEXT NOT NULL,
 response_json TEXT NOT NULL, PRIMARY KEY(actor_id,request_id)
);
CREATE TABLE IF NOT EXISTS governance_doc_leases (
 item_id TEXT PRIMARY KEY REFERENCES space_items(id), lease_token TEXT NOT NULL,
 lease_until REAL NOT NULL
);
"""


def backfill_revisions(connection):
    """Current titles are exact. Legacy historical UI titles may be unrecoverable.

    For pre-K3 historical revisions retain the immutable source filename and mark
    title_recovered=1, rather than pretend an absent UI title was preserved.
    """
    connection.execute('''INSERT OR IGNORE INTO space_item_revisions
        (item_id,version,title,file_name,digest,project_ids,actor_id,created_at)
        SELECT id,version,title,file_name,digest,project_ids,author_id,updated_at
        FROM space_items WHERE version>0''')
    connection.execute('''INSERT OR IGNORE INTO space_item_revisions
        (item_id,version,title,file_name,digest,project_ids,actor_id,created_at,title_recovered)
        SELECT x.item_id,x.version,min(s.name),min(s.name),min(s.digest),
            COALESCE((SELECT new_scopes FROM space_edits e WHERE e.item_id=x.item_id
                AND e.version=x.version AND e.action!='delete'),json_group_array(s.project_id)),
            min(s.imported_by),coalesce(min(e.occurred_at),0),1
        FROM space_sources x JOIN sources s ON s.id=x.source_id
        LEFT JOIN space_edits e ON e.item_id=x.item_id AND e.version=x.version AND e.action!='delete'
        GROUP BY x.item_id,x.version HAVING count(DISTINCT s.digest)=1''')
