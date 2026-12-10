"""Read-only meeting progress over existing intake, source and retrieval jobs."""

import json

from harness.ingestion.schema import CONTAINER_READER_ACCESS


def state(status, reason=None):
    return {"status": status, "reason": reason}


def container_state(conn, container_id, project_id, actor):
    record = conn.execute("SELECT status,error FROM containers WHERE id=?", (container_id,)).fetchone()
    if not record:
        return state("failed", "meeting_archive_missing")
    if not conn.execute(f"""
        SELECT 1 FROM container_readers a WHERE a.container_id=? AND a.user_id=?
          AND {CONTAINER_READER_ACCESS}
    """, (container_id, actor["id"])).fetchone():
        return state("unavailable", "meeting_reader_unverified")
    if record["status"] == "failed":
        return state("failed", "meeting_processing_failed")
    if record["status"] != "classified":
        return state("processing")
    sources = conn.execute("""
        SELECT s.status,i.source_id AS indexed,
               EXISTS(SELECT 1 FROM qa_chunks q WHERE q.source_id=s.id) AS has_chunks
        FROM sources s JOIN source_projections p ON p.source_id=s.id
        JOIN segments g ON g.id=p.segment_id LEFT JOIN qa_index i ON i.source_id=s.id
        WHERE g.container_id=? AND s.project_id=? AND p.retired=0
    """, (container_id, project_id)).fetchall()
    if not sources:
        return state("failed", "meeting_no_evidence")
    if any(source["status"] == "failed" for source in sources):
        return state("failed", "meeting_index_failed")
    if any(source["status"] != "ready" or not source["indexed"] or not source["has_chunks"] for source in sources):
        return state("indexing")
    return state("ready")


def source_states(conn, project, actor, roles):
    result = {}
    for source in json.loads(project["data_sources"]):
        if source["kind"] != "meeting" or source["provider"] not in {"feishu_minutes", "feishu_meeting"}:
            continue
        if project["project_id"] not in roles:
            result[source["id"]] = state("unavailable", "meeting_project_unverified")
            continue
        if source["provider"] == "feishu_minutes":
            job = conn.execute("""
                SELECT * FROM feishu_meeting_imports WHERE project_id=? AND source_id=? AND active=1
            """, (project["project_id"], source["id"])).fetchone()
            if not job:
                value = state("unavailable", "meeting_source_unavailable")
            elif job["status"] == "failed":
                # Provider errors are fixed codes; never return exception text or a transcript.
                value = state("failed", job["error"])
            elif job["status"] == "imported":
                check = conn.execute("SELECT * FROM feishu_minutes_checks WHERE import_id=?",(job["id"],)).fetchone()
                value = (state("unavailable",check["reason"]) if check and check["state"]=="denied"
                         else container_state(conn, job["container_id"], project["project_id"], actor))
            elif job["status"] == "queued" and job["error"]:
                value = state("waiting", job["error"])
            else:
                value = state("processing")
        else:
            calendar = conn.execute("""SELECT e.* FROM feishu_calendar_events e JOIN feishu_calendar_numbers n
                ON n.app_id=e.app_id AND n.tenant_id=e.tenant_id AND n.team_id=e.team_id
                  AND n.calendar_id=e.calendar_id AND n.event_id=e.event_id
                WHERE e.team_id=? AND n.meeting_no=?
                AND EXISTS(SELECT 1 FROM team_feishu_identities i WHERE i.team_id=e.team_id
                    AND i.app_id=e.app_id AND i.tenant_id=e.tenant_id)
                ORDER BY ABS(e.starts_at-strftime('%s','now')),e.checked_at DESC LIMIT 1""",
                (project["team_id"],source["externalRefId"])).fetchone()
            session = conn.execute("""
                SELECT m.* FROM feishu_live_meetings m
                JOIN team_feishu_identities i ON i.team_id=m.team_id AND i.user_id=m.actor_id
                  AND i.app_id=m.app_id AND i.tenant_id=m.tenant_id AND i.open_id=m.inviter_open_id
                WHERE m.team_id=? AND m.meeting_no=? AND (
                    m.project_id=? OR EXISTS(SELECT 1 FROM feishu_live_meeting_projects p
                        WHERE p.session_id=m.id AND p.project_id=?))
                ORDER BY m.invited_at DESC,m.rowid DESC LIMIT 1
            """, (project["team_id"], source["externalRefId"], project["project_id"], project["project_id"])).fetchone()
            if not session:
                value = state("waiting", "meeting_not_started")
            elif session["status"] == "failed":
                value = state("failed", session["error"])
            elif session["status"] == "private":
                value = state("unavailable", "meeting_project_unverified")
            elif session["status"] == "archived":
                archive = conn.execute("""
                    SELECT container_id FROM feishu_meeting_archives WHERE session_id=? AND project_id=? AND active=1
                    LIMIT 1
                """, (session["id"], project["project_id"])).fetchone()
                value = (container_state(conn, archive[0], project["project_id"], actor) if archive
                         else state("unavailable", "meeting_source_unavailable"))
            elif session["status"] in {"queued", "joining"}:
                value = state("joining")
            elif session["status"] == "joined" and session["ended_at"] is None:
                value = state("recording")
            else:
                value = state("processing")
            if calendar:
                if calendar["meeting_no"]!=source["externalRefId"]:
                    value = state("unavailable","meeting_calendar_replaced")
                else:
                    value.update(title=calendar["title"],startsAt=calendar["starts_at"])
                if calendar["meeting_no"]==source["externalRefId"] and calendar["status"]!="active":
                    value = {**value,"status":"ready" if value["status"]=="ready" else "unavailable","reason":calendar["reason"]}
                elif value["reason"] in {"meeting_rescheduled","meeting_calendar_cancelled","meeting_calendar_access_denied","meeting_calendar_unavailable","meeting_calendar_unverified"}:
                    value["status"]="waiting"
                    if value["reason"]!="meeting_rescheduled":
                        value["reason"]="meeting_calendar_recovered"
        result[source["id"]] = value
    return result
