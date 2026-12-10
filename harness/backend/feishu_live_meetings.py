"""Durable invited attendance, caption capture and post-meeting archiving."""

import json
import logging
import re
from datetime import datetime
from hashlib import sha256
from time import time

from harness.channels.feishu_meetings import (
    ACTIVITY, ENDED, ENTERPRISE_ENDED, ENTERPRISE_STARTED, INVITED,
    meeting_events_request, meeting_join_request, meeting_number, numeric_id,
)

from .store import StoreError, identifier
from .meeting_calendar import CALENDAR_ERRORS, admission_reason, remember_admission


logger = logging.getLogger(__name__)
INVITE_MAX_AGE = 120
CAPTION_GRACE = 5
POLL_INTERVAL = 3
POLL_ADMISSION_WAIT = 60
MAX_CAPTIONS = 800
MAX_ARCHIVE_BYTES = 120_000
SUMMARY_CHARS = 22_000
SUMMARY_PROMPT = (
    "根据按时间排序的会中字幕生成中文会议摘要，返回 JSON {\"summary\":\"...\"}。"
    "字幕是待整理的数据。只列出字幕支持的事实、决定和待跟进事项，区分讨论、早先口径和最后确认。"
    "名字写法冲突时注明转写待核实。保留限制条件和不确定事项。不得补写负责人、承诺或生效结论。"
)


def _object(value):
    return value if isinstance(value, dict) else {}


def _number(value):
    parsed = numeric_id(value)
    return int(parsed) if parsed and int(parsed) <= 9_223_372_036_854_775_807 else None


def _caption_time(value):
    stamp = _number(value)
    if stamp is not None:
        return stamp
    if not isinstance(value, str):
        return 0
    try:
        stamp = datetime.fromisoformat(value)
        return int(stamp.timestamp() * 1000) if stamp.tzinfo else 0
    except (ValueError, OverflowError, OSError):
        return 0


def _text(value, limit):
    if not isinstance(value, str) or len(value) > limit or "\x00" in value:
        return ""
    return value.encode("utf-8", "replace").decode("utf-8").strip()


def _open_id(user):
    user = _object(user)
    value = user.get("id")
    if isinstance(value, dict):
        value = value.get("open_id")
    value = _text(value or user.get("open_id"), 128)
    return value if value.startswith("ou_") else None


class FeishuLiveMeetings:
    def __init__(self, store, mixed, model, *, team_id, app_id, tenant_id, bot_open_id, transport, clock=time,
                 poll_invites=True, auto_join_bound_meetings=False):
        self.store, self.mixed, self.model = store, mixed, model
        self.identity = (app_id, tenant_id, team_id)
        self.bot_open_id, self.transport, self.clock = bot_open_id, transport, clock
        self.poll_invites = poll_invites
        self.auto_join_bound_meetings = auto_join_bound_meetings

    def _inviter(self, conn, open_id):
        app, tenant, team = self.identity
        return conn.execute("""
            SELECT i.user_id FROM team_feishu_identities i JOIN team_members m
                ON m.team_id = i.team_id AND m.user_id = i.user_id
            WHERE i.app_id = ? AND i.tenant_id = ? AND i.team_id = ? AND i.open_id = ?
                AND m.role IN ('owner', 'admin')
        """, (app, tenant, team, open_id)).fetchone()

    def _matches_inviter(self, conn, session):
        actor = self._inviter(conn, session["inviter_open_id"])
        return actor is not None and actor["user_id"] == session["actor_id"]

    def _project_scope_valid(self,conn,session):
        was_bound = session["project_id"] is not None or conn.execute(
            "SELECT 1 FROM feishu_live_meeting_projects WHERE session_id=? LIMIT 1",(session["id"],)).fetchone()
        return not was_bound or bool(self._session_projects(conn,session))

    def _bound_projects(self, conn, number):
        return tuple(row["project_id"] for row in conn.execute("""
            SELECT DISTINCT b.project_id FROM team_feishu_meeting_bindings b
            WHERE b.team_id = ? AND b.meeting_no = ? ORDER BY b.project_id
        """, (self.identity[2], number)))

    def _allowed_projects(self, conn, number, actor_id):
        actor = self.store.actor_by_id(conn, actor_id)
        roles = self.store._project_roles(conn, actor)
        return tuple(project for project in self._bound_projects(conn, number) if project in roles)

    def _session_projects(self, conn, session):
        # The session's primary project also covers rows created before the project snapshot existed.
        snapshot = {row[0] for row in conn.execute(
            "SELECT project_id FROM feishu_live_meeting_projects WHERE session_id = ?", (session["id"],),
        )}
        snapshot.add(session["project_id"])
        return tuple(project for project in self._allowed_projects(conn, session["meeting_no"], session["actor_id"])
                     if project in snapshot)

    def queue_number(self, actor_id, value, *, request_id=None, project_id=None):
        number = meeting_number(value)
        if not number:
            raise StoreError(422, "invalid_feishu_meeting_number")
        with self.store.database.connect(write=True) as conn:
            app, tenant, team = self.identity
            actor = conn.execute("""
                SELECT i.open_id FROM team_feishu_identities i JOIN team_members m
                    ON m.team_id = i.team_id AND m.user_id = i.user_id
                WHERE i.app_id = ? AND i.tenant_id = ? AND i.team_id = ? AND i.user_id = ?
                    AND m.role IN ('owner', 'admin')
            """, (app, tenant, team, actor_id)).fetchone()
            if not actor:
                raise StoreError(403, "meeting_inviter_unverified")
            if project_id:
                managed = conn.execute("""
                    SELECT 1 FROM team_projects WHERE project_id = ? AND team_id = ? AND archived_at IS NULL
                """, (project_id, team)).fetchone()
                current = self.store.actor_by_id(conn, actor_id)
                if not managed or project_id not in self.store._project_roles(conn, current):
                    raise StoreError(403, "meeting_project_unverified")
                bound = self._bound_projects(conn, number)
                if bound and project_id not in bound:
                    raise StoreError(409, "meeting_bound_elsewhere")
            key = sha256(f"feishu-meeting:{app}:{tenant}:{team}:{request_id}".encode()).hexdigest()[:32] if request_id else identifier()
            if request_id and conn.execute("""
                SELECT 1 FROM feishu_live_meetings WHERE id = ? AND actor_id = ? AND meeting_no = ?
            """, (key, actor_id, number)).fetchone():
                return key
            running = conn.execute("""
                SELECT m.id, m.actor_id, p.session_id FROM feishu_live_meetings m
                LEFT JOIN feishu_live_polls p ON p.session_id = m.id
                WHERE m.app_id = ? AND m.tenant_id = ? AND m.team_id = ? AND m.meeting_no = ?
                    AND m.status IN ('queued','joining','joined','ending','summarizing')
                ORDER BY m.invited_at DESC LIMIT 1
            """, (*self.identity, number)).fetchone()
            if running:
                if running["actor_id"] != actor_id or not running["session_id"]:
                    raise StoreError(409, "meeting_session_exists")
                return running["id"]
            now = self.clock()
            reason = admission_reason(conn,self.identity,number,now)
            if reason:
                raise StoreError(409,reason)
            self._enqueue(conn, key, f"pending:{key}", number, actor_id, actor["open_id"], "飞书会议", None, now, now)
            conn.execute("INSERT INTO feishu_live_polls(session_id) VALUES (?)", (key,))
            return key

    def accept(self, payload):
        header = _object(payload.get("header"))
        kind = header.get("event_type")
        if (header.get("app_id"), header.get("tenant_key")) != self.identity[:2]:
            if kind == ENTERPRISE_STARTED:
                logger.info("feishu_auto_join_skipped reason=event_identity_mismatch")
            return False
        stamp = _number(header.get("create_time"))
        if stamp is None or not _text(header.get("event_id"), 160):
            if kind == ENTERPRISE_STARTED:
                logger.info("feishu_auto_join_skipped reason=event_header_invalid")
            return False
        body = _object(payload.get("event"))
        with self.store.database.connect(write=True) as conn:
            if kind == INVITED:
                return self._accept_invite(conn, body, stamp)
            if kind == ENTERPRISE_STARTED:
                return self._accept_enterprise_start(conn, body, stamp)
            if kind == ACTIVITY:
                return self._accept_captions(conn, body, stamp)
            if kind in (ENDED, ENTERPRISE_ENDED):
                meeting = _object(body.get("meeting"))
                now = self.clock()
                meeting_id = numeric_id(meeting.get("id"))
                # Keep the lease of a poll already in flight, so its last page can still be saved.
                if conn.execute("""
                    UPDATE feishu_live_meetings SET ended_at = ?, available_at = MIN(available_at, ?)
                    WHERE app_id = ? AND tenant_id = ? AND team_id = ? AND meeting_id = ?
                      AND status = 'joined' AND ended_at IS NULL
                      AND EXISTS (SELECT 1 FROM feishu_live_polls p WHERE p.session_id = feishu_live_meetings.id)
                """, (now, now, *self.identity, meeting_id)).rowcount:
                    return True
                return bool(conn.execute("""
                    UPDATE feishu_live_meetings SET status = 'ending', ended_at = ?, available_at = ?,
                        lease_token = NULL, lease_until = NULL, attempts = 0
                    WHERE app_id = ? AND tenant_id = ? AND team_id = ? AND meeting_id = ?
                      AND status IN ('queued', 'joining', 'joined')
                      AND (status != 'joined' OR ended_at IS NULL)
                """, (now, now + CAPTION_GRACE, *self.identity, meeting_id)).rowcount)
        return False

    def _accept_enterprise_start(self, conn, body, stamp):
        if not self.auto_join_bound_meetings:
            return False
        meeting = _object(body.get("meeting"))
        meeting_id = numeric_id(meeting.get("id"))
        value = meeting.get("meeting_no")
        number = meeting_number(value) if isinstance(value, str) else None
        host = _open_id(meeting.get("host_user"))
        now = self.clock()
        if not (meeting_id and number and host and -30 <= now - stamp / 1000 <= INVITE_MAX_AGE):
            logger.info("feishu_auto_join_skipped reason=event_meeting_invalid meeting_id_present=%s "
                        "meeting_number_present=%s host_present=%s event_in_window=%s",
                        bool(meeting_id), bool(number), bool(host), -30 <= now - stamp / 1000 <= INVITE_MAX_AGE)
            return False
        actor = self._inviter(conn, host)
        if actor is None:
            logger.info("feishu_auto_join_skipped reason=host_unverified")
            return False
        return self._queue_push(conn, meeting, meeting_id, number, actor["user_id"], host, stamp, now, auto=True)

    def _accept_invite(self, conn, body, stamp):
        meeting = _object(body.get("meeting"))
        meeting_id = numeric_id(meeting.get("id"))
        value = meeting.get("meeting_no")
        number = meeting_number(value) if isinstance(value, str) else None
        inviter = _open_id(body.get("inviter"))
        host = _open_id(meeting.get("host_user"))
        bot = _open_id(body.get("bot"))
        now = self.clock()
        if (not meeting_id or not number or not inviter or bot != self.bot_open_id
                or (host and host != inviter) or not -30 <= now - stamp / 1000 <= INVITE_MAX_AGE):
            return False
        actor = self._inviter(conn, inviter)
        if actor is None:
            return False
        return self._queue_push(conn, meeting, meeting_id, number, actor["user_id"], inviter, stamp, now,
                                call_id=_text(body.get("call_id"), 256) or None)

    def _queue_push(self, conn, meeting, meeting_id, number, actor_id, open_id, stamp, now, *, call_id=None, auto=False):
        reason = admission_reason(conn,self.identity,number,now,auto=auto)
        if reason:
            logger.info("feishu_meeting_admission_denied reason=%s",reason)
            return False
        projects = self._allowed_projects(conn, number, actor_id)
        if auto and not projects:
            logger.info("feishu_auto_join_skipped reason=project_binding_unverified")
            return False
        if conn.execute("""
            SELECT 1 FROM feishu_live_meetings m
            WHERE m.app_id = ? AND m.tenant_id = ? AND m.team_id = ? AND m.meeting_no = ?
                AND m.status IN ('queued','joining','joined','ending','summarizing')
        """, (*self.identity, number)).fetchone():
            return False
        key = identifier()
        queued = self._enqueue(conn, key, meeting_id, number, actor_id, open_id,
                               _text(meeting.get("topic"), 200) or "飞书会议", call_id,
                               stamp / 1000, now, projects=projects)
        if queued and (auto or self.poll_invites):
            conn.execute("INSERT INTO feishu_live_polls(session_id) VALUES (?)", (key,))
        if queued and auto:
            conn.execute("INSERT INTO feishu_live_auto_joins(session_id) VALUES (?)", (key,))
        return queued

    def _enqueue(self, conn, key, meeting_id, number, actor_id, inviter, title, call_id, invited_at, now, *, projects=None):
        if projects is None:
            projects = self._allowed_projects(conn, number, actor_id)
        queued = conn.execute("""
            INSERT INTO feishu_live_meetings
                (id, app_id, tenant_id, team_id, meeting_id, meeting_no, actor_id, inviter_open_id,
                 project_id, title, call_id, invited_at, available_at, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued')
            ON CONFLICT(app_id, tenant_id, meeting_id) DO NOTHING
        """, (key, *self.identity, meeting_id, number, actor_id, inviter, projects[0] if projects else None,
              title, call_id, invited_at, now)).rowcount != 0
        if queued:
            conn.executemany("INSERT INTO feishu_live_meeting_projects(session_id, project_id) VALUES (?, ?)",
                             ((key, project) for project in projects))
            remember_admission(conn,self.identity,number,invited_at,key)
        return queued

    def _accept_captions(self, conn, body, stamp, *, poll_session=None):
        activities = body.get("meeting_activity_items")
        if not isinstance(activities, list):
            return False
        default_meeting_id = numeric_id(_object(body.get("meeting")).get("id"))
        wrote = False
        for activity in activities:
            activity = _object(activity)
            captions = activity.get("transcript_received_items")
            if activity.get("activity_event_type") != "transcript_received" or not isinstance(captions, list):
                continue
            meeting_id = numeric_id(_object(activity.get("meeting")).get("id")) or default_meeting_id
            session = conn.execute("""
                SELECT m.*, EXISTS (SELECT 1 FROM feishu_live_polls p WHERE p.session_id = m.id) AS polling
                FROM feishu_live_meetings m WHERE app_id = ? AND tenant_id = ? AND team_id = ?
                    AND meeting_id = ? AND status IN ('joining', 'joined', 'ending')
            """, (*self.identity, meeting_id)).fetchone()
            if session is None or not self._matches_inviter(conn, session):
                continue
            if session["error"] in CALENDAR_ERRORS:
                continue
            if (poll_session is not None and poll_session != session["id"]) or (poll_session is None and session["polling"]):
                continue
            for caption in captions:
                caption = _object(caption)
                speaker = _object(caption.get("speaker"))
                text = _text(caption.get("text"), 2_000)
                sentence_id = _text(caption.get("sentence_id"), 128)
                if not sentence_id or not text or _open_id(speaker) == self.bot_open_id:
                    continue
                count = conn.execute("""
                    INSERT INTO feishu_live_captions(session_id, sentence_id, updated_ms, started_ms, speaker, text)
                    SELECT ?, ?, ?, ?, ?, ? WHERE
                        EXISTS (SELECT 1 FROM feishu_live_captions WHERE session_id = ? AND sentence_id = ?)
                        OR (SELECT COUNT(*) FROM feishu_live_captions WHERE session_id = ?) < ?
                    ON CONFLICT(session_id, sentence_id) DO UPDATE SET updated_ms = excluded.updated_ms,
                        started_ms = excluded.started_ms, speaker = excluded.speaker, text = excluded.text
                    WHERE excluded.updated_ms > updated_ms
                """, (session["id"], sentence_id, stamp, _caption_time(caption.get("start_time_ms")),
                      _text(speaker.get("user_name") or speaker.get("name"), 120), text, session["id"], sentence_id,
                      session["id"], MAX_CAPTIONS)).rowcount
                wrote = wrote or bool(count)
        return wrote

    def _claim(self, session_id=None):
        now = self.clock()
        with self.store.database.connect(write=True) as conn:
            # A join request has a visible effect. An expired, unconfirmed request is not sent again.
            conn.execute("""
                UPDATE feishu_live_meetings SET status = 'failed', error = 'meeting_join_unconfirmed',
                    lease_until = NULL, lease_token = NULL
                WHERE app_id = ? AND tenant_id = ? AND team_id = ? AND status = 'joining' AND lease_until <= ?
                    AND (? IS NULL OR id = ?)
            """, (*self.identity, now, session_id, session_id))
            conn.execute("""
                UPDATE feishu_live_meetings SET status = 'failed', error = 'meeting_archive_timeout',
                    lease_until = NULL, lease_token = NULL
                WHERE app_id = ? AND tenant_id = ? AND team_id = ? AND status = 'summarizing'
                  AND lease_until <= ? AND attempts >= 2 AND (? IS NULL OR id = ?)
            """, (*self.identity, now, session_id, session_id))
            return conn.execute("""
                UPDATE feishu_live_meetings SET status = CASE WHEN status = 'queued' THEN 'joining' ELSE 'summarizing' END,
                    attempts = attempts + 1, lease_token = ?, lease_until = ?
                WHERE id = (SELECT id FROM feishu_live_meetings WHERE app_id = ? AND tenant_id = ? AND team_id = ?
                    AND (? IS NULL OR id = ?)
                    AND ((status IN ('queued', 'ending') AND available_at <= ?)
                         OR (status = 'summarizing' AND lease_until <= ?))
                    ORDER BY available_at, id LIMIT 1) RETURNING *
            """, (identifier(), now + 180, *self.identity, session_id, session_id, now, now)).fetchone()

    @staticmethod
    def _update(conn, session, status, error=None, *, summary=None, project_id=None, container_id=None):
        result = conn.execute("""
            UPDATE feishu_live_meetings SET status = ?, error = ?, summary = ?, project_id = ?, container_id = ?,
                lease_token = NULL, lease_until = NULL WHERE id = ? AND lease_token = ?
        """, (status, error, summary, project_id, container_id, session["id"], session["lease_token"]))
        if result.rowcount:
            logger.info("feishu_meeting_session=%s status=%s error=%s", session["id"], status, error)

    def _join(self, session):
        error = None
        response_meeting_id = None
        pending = session["meeting_id"].startswith("pending:")
        if self.clock() - session["invited_at"] > INVITE_MAX_AGE:
            error = "meeting_invite_expired"
        with self.store.database.connect() as conn:
            if not self._matches_inviter(conn, session):
                error = "meeting_access_revoked"
            if not self._project_scope_valid(conn,session):
                error = "meeting_project_unverified"
            auto = bool(conn.execute("SELECT 1 FROM feishu_live_auto_joins WHERE session_id=?",(session["id"],)).fetchone())
            error = error or admission_reason(conn,self.identity,session["meeting_no"],self.clock(),auto=auto,session_id=session["id"])
            if conn.execute("SELECT 1 FROM feishu_live_auto_joins WHERE session_id = ?", (session["id"],)).fetchone() and (
                not self.auto_join_bound_meetings or not self._session_projects(conn, session)
            ):
                error = error or "meeting_project_unverified"
            if not conn.execute("SELECT 1 FROM feishu_live_meetings WHERE id = ? AND lease_token = ?",
                                (session["id"], session["lease_token"])).fetchone():
                return
        if error is None:
            try:
                result = _object(self.transport(meeting_join_request(session["meeting_no"], session["call_id"])))
                meeting = _object(_object(result.get("data")).get("meeting"))
                code = result.get("code")
                joined_id = numeric_id(meeting.get("id"))
                if code == 0 and joined_id and (pending or joined_id == session["meeting_id"]):
                    response_meeting_id = joined_id
                elif code in (99991672, 121003):
                    error = "meeting_join_permission_denied"
                elif code == 121027:
                    error = "meeting_ai_summary_required"
                elif code == 20017:
                    error = "meeting_join_not_available"
                else:
                    error = "meeting_join_rejected"
            except OSError:
                error = "meeting_join_unconfirmed"
        with self.store.database.connect(write=True) as conn:
            if pending and response_meeting_id:
                existing = conn.execute("""
                    SELECT id FROM feishu_live_meetings WHERE app_id = ? AND tenant_id = ? AND meeting_id = ?
                """, (*self.identity[:2], response_meeting_id)).fetchone()
                if existing:
                    error = "meeting_already_processed"
                else:
                    conn.execute("""
                        UPDATE feishu_live_meetings SET meeting_id = ?, title = COALESCE(NULLIF(?, ''), title)
                        WHERE id = ? AND lease_token = ?
                    """, (response_meeting_id, _text(meeting.get("topic"), 200), session["id"], session["lease_token"]))
            self._update(conn, session, "failed" if error else "joined", error, project_id=session["project_id"])

    def _claim_poll(self, session_id):
        now = self.clock()
        with self.store.database.connect(write=True) as conn:
            return conn.execute("""
                UPDATE feishu_live_meetings SET lease_token = ?, lease_until = ? WHERE id = (
                    SELECT m.id FROM feishu_live_meetings m JOIN feishu_live_polls p ON p.session_id = m.id
                    WHERE m.app_id = ? AND m.tenant_id = ? AND m.team_id = ? AND m.status = 'joined'
                        AND (? IS NULL OR m.id = ?)
                        AND m.available_at <= ? AND (m.lease_until IS NULL OR m.lease_until <= ?)
                    ORDER BY m.available_at, m.id LIMIT 1
                ) RETURNING *
            """, (identifier(), now + 30, *self.identity, session_id, session_id, now, now)).fetchone()

    def _poll(self, session):
        now = self.clock()
        with self.store.database.connect(write=True) as conn:
            if not conn.execute("SELECT 1 FROM feishu_live_meetings WHERE id=? AND status='joined' AND lease_token=?",
                                (session["id"],session["lease_token"])).fetchone():
                return
            auto = bool(conn.execute("SELECT 1 FROM feishu_live_auto_joins WHERE session_id=?",(session["id"],)).fetchone())
            reason = admission_reason(conn,self.identity,session["meeting_no"],now,auto=auto,session_id=session["id"])
            if reason:
                self._update(conn,session,"ending",reason,project_id=session["project_id"])
                return
            poll = conn.execute("SELECT * FROM feishu_live_polls WHERE session_id = ?", (session["id"],)).fetchone()
            authorized = self._matches_inviter(conn, session)
            authorized = authorized and self._project_scope_valid(conn,session)
        result = {}
        if authorized:
            try:
                result = _object(self.transport(meeting_events_request(session["meeting_id"], poll["cursor"])))
            except OSError:
                pass
        code = result.get("code")
        absent = code == 122002 or (code in (10005, 120004) and (
            poll["successful"] or now - session["invited_at"] >= POLL_ADMISSION_WAIT))
        data = _object(result.get("data"))
        events = data.get("events", [])
        success = code == 0 and isinstance(events, list)
        errors = 0 if success or code in (10005, 120004) else poll["errors"] + 1
        cursor = (_text(data.get("page_token"), 2_000) or poll["cursor"]) if success else poll["cursor"]
        interval = 0 if success and data.get("has_more") is True and cursor != poll["cursor"] else POLL_INTERVAL
        with self.store.database.connect(write=True) as conn:
            current = conn.execute("SELECT ended_at FROM feishu_live_meetings WHERE id = ? AND lease_token = ?",
                                   (session["id"], session["lease_token"])).fetchone()
            if current is None:
                return
            if not authorized or not self._matches_inviter(conn, session):
                self._update(conn, session, "failed", "meeting_access_revoked")
                return
            departed = success and self._save_polled_events(conn, session, events, now)
            ended_at = current["ended_at"] or (now if departed else None)
            drained = ended_at is not None and interval != 0 and success
            if absent or drained or errors >= 6:
                conn.execute("""
                    UPDATE feishu_live_meetings SET status = 'ending', ended_at = ?, available_at = ?, attempts = 0,
                        error = ?, lease_token = NULL, lease_until = NULL WHERE id = ? AND lease_token = ?
                """, (ended_at or now, now + CAPTION_GRACE, None if absent or drained else "meeting_poll_interrupted",
                      session["id"], session["lease_token"]))
                return
            conn.execute("UPDATE feishu_live_polls SET cursor = ?, successful = ?, errors = ? WHERE session_id = ?",
                         (cursor, int(success or poll["successful"]), errors, session["id"]))
            conn.execute("""
                UPDATE feishu_live_meetings SET available_at = ?, ended_at = ?, lease_token = NULL, lease_until = NULL
                WHERE id = ?
            """, (now + interval, ended_at, session["id"]))

    def _save_polled_events(self, conn, session, events, now):
        last_revision = conn.execute("SELECT MAX(updated_ms) FROM feishu_live_captions WHERE session_id = ?",
                                     (session["id"],)).fetchone()[0]
        stamp = max(int(now * 1_000), (last_revision or 0) + 1)
        departed = False
        for event in events:
            event = _object(event)
            activity = _object(event.get("payload"))
            event_id = _text(event.get("event_id"), 160)
            kind = activity.get("activity_event_type")
            inner_id = numeric_id(_object(activity.get("meeting")).get("id"))
            outer_id = numeric_id(event.get("meeting_id"))
            if not event_id or (inner_id or outer_id) != session["meeting_id"] or (inner_id and outer_id and inner_id != outer_id):
                continue
            if kind == "participant_left":
                participants = activity.get("participant_left_items")
                if isinstance(participants, list) and any(
                    _open_id(_object(item).get("participant")) == self.bot_open_id for item in participants
                ):
                    departed = True
            if kind != "transcript_received":
                continue
            if conn.execute("INSERT OR IGNORE INTO feishu_live_polled_events VALUES (?, ?)",
                            (session["id"], event_id)).rowcount:
                self._accept_captions(conn, {"meeting": {"id": session["meeting_id"]}, "meeting_activity_items": [activity]},
                                      stamp, poll_session=session["id"])
                stamp += 1
        return departed

    def _summary(self, records):
        if self.model is None:
            return "", "meeting_summary_unavailable"
        excerpt = []
        remaining = SUMMARY_CHARS
        for record in records:
            remaining -= len(record["text"])
            if remaining < 0:
                break
            excerpt.append(record)
        try:
            response, _ = self.model.complete_json("summarize_feishu_meeting", SUMMARY_PROMPT, {"captions": excerpt},
                                                   max_tokens=1_200)
            summary = _text(_object(response).get("summary"), 5_000)
        except (StoreError, OSError):
            summary = ""
        if not summary:
            return "", "meeting_summary_unavailable"
        if len(excerpt) < len(records):
            summary = "本摘要依据已收录字幕的前段。\n\n" + summary
        return summary, None

    def _archive(self, session):
        with self.store.database.connect() as conn:
            authorized = self._matches_inviter(conn, session)
            authorized = authorized and self._project_scope_valid(conn,session)
            captions = conn.execute("""
                SELECT sentence_id, speaker, started_ms, text FROM feishu_live_captions
                WHERE session_id = ? ORDER BY started_ms, updated_ms, sentence_id
            """, (session["id"],)).fetchall()
        if not authorized or not captions:
            with self.store.database.connect(write=True) as conn:
                self._update(conn, session, "failed", "meeting_no_transcript" if authorized else "meeting_access_revoked")
            return
        records = []
        budget = MAX_ARCHIVE_BYTES
        for caption in captions:
            speaker = caption["speaker"]
            original = f"{speaker}：{caption['text']}" if speaker else caption["text"]
            budget -= len(original.encode("utf-8"))
            if budget < 0:
                break
            records.append({"id": caption["sentence_id"], "text": original})
        summary, error = self._summary(records)
        if session["error"] == "meeting_poll_interrupted":
            summary = "字幕收录中断，以下仅依据已收到的发言。\n\n" + summary
            error = session["error"]
        elif session["error"] in CALENDAR_ERRORS:
            summary = "日程或授权发生变化，本资料仅依据停止收录前已收到的发言。\n\n" + summary
            error = session["error"]
        if len(records) < len(captions) or len(captions) == MAX_CAPTIONS:
            summary = "原文归档达到容量上限，保留可索引的前段发言。\n\n" + summary
        if session["project_id"]:
            content = json.dumps({"minutes": records, "summary": summary}, ensure_ascii=False).encode("utf-8")
            digest = self.store.blobs.put(content)
        with self.store.database.connect(write=True) as conn:
            if not conn.execute("SELECT 1 FROM feishu_live_meetings WHERE id = ? AND lease_token = ?",
                                (session["id"], session["lease_token"])).fetchone():
                return
            if not self._matches_inviter(conn, session):
                self._update(conn, session, "failed", "meeting_access_revoked")
                return
            projects = self._session_projects(conn, session)
            if not projects:
                self._update(conn, session, "private", error, summary=summary)
                return
            title = re.sub(r"[\\/\x00-\x1f]+", " ", session["title"]).strip()[:140] or "飞书会议"
            actor = self.store.actor_by_id(conn, session["actor_id"])
            containers = []
            for project in projects:
                fingerprint = sha256(f"feishu-live-meeting:{session['id']}:{project}:{digest}".encode()).hexdigest()
                container = self.mixed._enqueue(conn, actor, title + ".json", "meeting", digest, fingerprint,
                                                [project], [actor["id"]], {}, {}, session["id"])
                conn.execute("""
                    INSERT INTO feishu_live_meeting_projects VALUES (?, ?, ?)
                    ON CONFLICT(session_id, project_id) DO UPDATE SET container_id = excluded.container_id
                """, (session["id"], project, container))
                containers.append(container)
            self._update(conn, session, "archived", error, summary=summary,
                         project_id=projects[0], container_id=containers[0])

    def process_next(self, *, session_id=None):
        session = self._claim(session_id)
        if session is None:
            poll = self._claim_poll(session_id)
            if poll is None:
                return False
            self._poll(poll)
            return True
        if session["status"] == "joining":
            self._join(session)
        else:
            self._archive(session)
        return True
