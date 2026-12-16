"""Shared source queue, called inside the existing source-write transaction."""

from time import time


def project_team(connection, project_id):
    row = connection.execute("""
        SELECT team_id FROM team_projects WHERE project_id=? AND archived_at IS NULL
        UNION SELECT id FROM teams WHERE shared_project_id=?
    """, (project_id, project_id)).fetchone()
    return row[0] if row else None


def enqueue_source(connection, source_id):
    source = connection.execute('SELECT * FROM sources WHERE id=?', (source_id,)).fetchone()
    team_id = project_team(connection, source['project_id'])
    if team_id is None:
        return
    connection.execute("""
        INSERT OR IGNORE INTO write_intakes
            (source_id,team_id,project_id,source_digest,actor_id,status,queued_at)
        VALUES (?,?,?,?,?,'queued',?)
    """, (source_id, team_id, source['project_id'], source['digest'], source['imported_by'], time()))
