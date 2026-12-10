"""Retire live Feishu routing without deleting evidence or reusing its intake."""

from time import time


def binding_time(transport):
    clock = getattr(type(transport), "meeting_time", None)
    return transport.meeting_time() if callable(clock) else time()


def record_epoch(conn, project_id, app_id, tenant_id, chat_id, started_at):
    conn.execute("""
        INSERT INTO feishu_binding_epochs VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(project_id) DO UPDATE SET app_id = excluded.app_id, tenant_id = excluded.tenant_id,
            chat_id = excluded.chat_id, started_at = excluded.started_at
    """, (project_id, app_id, tenant_id, chat_id, started_at))


def retire_room(conn, room_id):
    room = conn.execute("""
        SELECT f.*, COALESCE(extra.team_id, p.team_id) AS team_id
        FROM feishu_rooms f LEFT JOIN feishu_source_rooms extra ON extra.room_id = f.room_id
        LEFT JOIN team_projects p ON p.project_id = f.primary_project_id
        WHERE f.room_id = ?
    """, (room_id,)).fetchone()
    if room is None:
        return
    conn.execute("""
        INSERT OR IGNORE INTO feishu_room_archives
            (room_id, app_id, tenant_id, chat_id, primary_project_id, team_id, retired_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (room_id, room["app_id"], room["tenant_id"], room["chat_id"],
          room["primary_project_id"], room["team_id"], time()))
    conn.execute("DELETE FROM feishu_source_rooms WHERE room_id = ?", (room_id,))
    conn.execute("DELETE FROM feishu_rooms WHERE room_id = ?", (room_id,))
