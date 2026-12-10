"""Team metadata, dedicated groups and verified membership grants."""

from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import json
import logging
from secrets import token_urlsafe
from time import time

from harness.channels.feishu_meetings import meeting_number
from harness.channels.feishu_minutes import FeishuMinutesClient, MinutesError

from .feishu_minutes import meeting_link
from .feishu_memberships import grant_access, identity_map, record_access, reconcile_roster
from .feishu_bindings import binding_time, record_epoch, retire_room
from .group_lifecycle import GroupLifecycle, group_active, group_state, require_group_active
from .meeting_sources import source_states
from .meeting_calendar import MeetingCalendar
from .meeting_artifacts import MeetingArtifacts
from .store import StoreError, identifier


logger = logging.getLogger(__name__)


def _stamp(value):
    return datetime.fromtimestamp(value, timezone.utc).isoformat()


def _name(value):
    if not (name := value.strip()):
        raise StoreError(422, "invalid_name")
    return name


def team_role(conn, team_id, user_id):
    row = conn.execute("SELECT role FROM team_members WHERE team_id = ? AND user_id = ?",
                       (team_id, user_id)).fetchone()
    return row["role"] if row else None


def directory_profile(conn, user_id, team_id=None):
    return conn.execute("""
        SELECT p.display_name, p.avatar_color
        FROM team_directory_profiles p JOIN teams t ON t.id = p.team_id
        WHERE p.user_id = ? AND (? IS NULL OR p.team_id = ?)
        ORDER BY t.created_at, t.id LIMIT 1
    """, (user_id, team_id, team_id)).fetchone()


def _manage(conn, team_id, actor, *, owner=False):
    role = team_role(conn, team_id, actor["id"])
    if role is None:
        raise StoreError(404, "not_found")
    if role not in ({"owner"} if owner else {"owner", "admin"}):
        raise StoreError(403, "team_management_required")


def _require_member(conn, team_id, actor):
    role = team_role(conn, team_id, actor["id"])
    if role is None:
        raise StoreError(404, "not_found")
    return role


def _grant(conn, user_id, project_id, role):
    conn.execute("""
        INSERT INTO memberships VALUES (?, ?, ?)
        ON CONFLICT(user_id, project_id) DO UPDATE SET role = excluded.role WHERE role != excluded.role
    """, (user_id, project_id, role))


def _retire_sessions(conn,store,team_id,*,project_id=None,actor_id=None):
    sessions=conn.execute("""SELECT * FROM feishu_live_meetings WHERE team_id=?
        AND status IN ('queued','joining','joined','ending','summarizing')
        AND (? IS NULL OR actor_id=?) AND (? IS NULL OR project_id=? OR EXISTS(
            SELECT 1 FROM feishu_live_meeting_projects p WHERE p.session_id=feishu_live_meetings.id AND p.project_id=?))""",
        (team_id,actor_id,actor_id,project_id,project_id,project_id)).fetchall()
    for session in sessions:
        snapshot={row[0] for row in conn.execute("SELECT project_id FROM feishu_live_meeting_projects WHERE session_id=?",(session["id"],))}
        if session["project_id"]:
            snapshot.add(session["project_id"])
        actor=store.actor_by_id(conn,session["actor_id"])
        roles=store._project_roles(conn,actor)
        bound={row[0] for row in conn.execute("SELECT project_id FROM team_feishu_meeting_bindings WHERE team_id=? AND meeting_no=?",
                                           (team_id,session["meeting_no"]))}
        current=team_role(conn,team_id,actor["id"])
        if current in {"owner","admin"} and (not snapshot or snapshot & bound & roles.keys()):
            continue
        conn.execute("""UPDATE feishu_live_meetings SET status='failed',error=?,lease_token=NULL,lease_until=NULL,
            ended_at=COALESCE(ended_at,?) WHERE id=?""",
            ("meeting_project_archived" if project_id else "meeting_access_revoked",time(),session["id"]))


def _project_result(row):
    return {"id": row["project_id"], "teamId": row["team_id"], "name": row["name"],
            "description": row["description"], "boundGroupIds": [row["main_group_id"]],
            "dataSources": json.loads(row["data_sources"]), "createdAt": _stamp(row["created_at"])}


def managed_project(conn, project_id):
    return conn.execute("""
        SELECT tp.*, p.name, g.platform FROM team_projects tp JOIN projects p ON p.id = tp.project_id
        JOIN team_groups g ON g.id = tp.main_group_id WHERE tp.project_id = ?
    """, (project_id,)).fetchone()


def verify_room_binding(conn, project, actor, chat_id):
    if (project["archived_at"] is not None or project["platform"] != "feishu"
            or project["main_group_id"] != chat_id):
        raise StoreError(404, "not_found")
    _manage(conn, project["team_id"], actor)


def grant_feishu_member(conn, project, room, user_id, open_id):
    require_group_active(conn, room["app_id"], room["tenant_id"], room["chat_id"])
    if (project["archived_at"] is not None or project["platform"] != "feishu"
            or project["main_group_id"] != room["chat_id"]
            or team_role(conn, project["team_id"], user_id) is None):
        raise StoreError(404, "feishu_member_not_verified")
    scope = (project["team_id"], room["app_id"], room["tenant_id"])
    existing = conn.execute("""
        SELECT user_id, open_id FROM team_feishu_identities
        WHERE team_id = ? AND app_id = ? AND tenant_id = ? AND (user_id = ? OR open_id = ?)
    """, (*scope, user_id, open_id)).fetchall()
    if any(row["user_id"] != user_id or row["open_id"] != open_id for row in existing):
        raise StoreError(409, "duplicate_feishu_identity_mapping")
    conn.execute("""
        INSERT INTO team_feishu_identities(team_id, app_id, tenant_id, user_id, open_id)
        VALUES (?, ?, ?, ?, ?) ON CONFLICT DO NOTHING
    """, (*scope, user_id, open_id))
    return grant_access(conn, project, room, user_id, open_id)


class TeamService:
    def __init__(self, store, feishu_setup=None, feishu_minutes=None):
        self.store = store
        self.feishu_setup = feishu_setup
        self.feishu_minutes = feishu_minutes
        self.meeting_calendar = MeetingCalendar(store,feishu_setup) if feishu_setup else None
        self.meeting_artifacts = MeetingArtifacts(store,feishu_setup) if feishu_setup else None
        self.lifecycle = GroupLifecycle(store, feishu_setup.adapter, team_id=feishu_setup.team_id) if feishu_setup else None

    def _feishu_identity(self, conn, team_id, actor):
        setup = self.feishu_setup
        if not setup or setup.team_id != team_id:
            raise StoreError(404, "feishu_not_connected")
        found = conn.execute("""
            SELECT open_id FROM team_feishu_identities
            WHERE team_id = ? AND user_id = ? AND app_id = ? AND tenant_id = ?
        """, (team_id, actor["id"], setup.adapter.application_id, setup.adapter.workspace_id)).fetchone()
        if not found:
            raise StoreError(403, "feishu_identity_required")
        return found["open_id"]

    def feishu_groups(self, actor, team_id):
        with self.store.database.connect() as conn:
            _require_member(conn, team_id, actor)
            open_id = self._feishu_identity(conn, team_id, actor)
            metadata = {row["id"]: bool(row["is_multi_project"]) for row in conn.execute(
                "SELECT id, is_multi_project FROM team_groups WHERE team_id = ? AND platform = 'feishu'", (team_id,),
            )}
        items = self.feishu_setup.list_groups(open_id)
        if items is not None:
            with self.store.database.connect() as conn:
                adapter=self.feishu_setup.adapter
                items=[item for item in items if group_active(conn,adapter.application_id,adapter.workspace_id,item["id"])]
        return {"appId": self.feishu_setup.adapter.application_id, "ready": items is not None, "groups": [
            {**item, "isMultiProject": metadata.get(item["id"], False)} for item in (items or ())
        ]}

    def feishu_calendar_meetings(self, actor, team_id):
        with self.store.database.connect() as conn:
            _require_member(conn, team_id, actor)
            self._feishu_identity(conn, team_id, actor)
        return self.feishu_setup.calendar.list_meetings(observer=self.meeting_calendar.observe)

    def reconcile_feishu_memberships(self):
        """Repair missed departures for the connected team's configured main groups."""
        setup = self.feishu_setup
        if setup is None:
            return False
        lifecycle_changed = self.lifecycle.reconcile_all()
        with self.store.database.connect() as conn:
            projects = [dict(row) for row in conn.execute("""
                SELECT p.* FROM team_projects p JOIN team_groups g ON g.id = p.main_group_id
                WHERE p.team_id = ? AND p.archived_at IS NULL AND g.platform = 'feishu'
            """, (setup.team_id,))]

        def fetch(project):
            started = time()
            return project, setup.adapter.fetch_audience(project["main_group_id"]), started

        changed = lifecycle_changed
        with ThreadPoolExecutor(max_workers=6) as pool:
            for prior, roster, started in pool.map(fetch, projects):
                with self.store.database.connect(write=True) as conn:
                    project = managed_project(conn, prior["project_id"])
                    if (project is None or project["team_id"] != setup.team_id
                            or project["main_group_id"] != prior["main_group_id"]):
                        continue
                    room = {"app_id": setup.adapter.application_id, "tenant_id": setup.adapter.workspace_id,
                            "chat_id": project["main_group_id"]}
                    if reconcile_roster(conn, project, room, roster, started_at=started):
                        self._changed(conn)
                        changed = True
        return changed

    def _source_project(self, conn, actor, team_id, project_id):
        role = _require_member(conn, team_id, actor)
        project = managed_project(conn, project_id)
        if project is None or project["team_id"] != team_id or project["archived_at"] is not None:
            raise StoreError(404, "not_found")
        if role == "member" and project_id not in self.store._project_roles(conn, actor):
            raise StoreError(404, "not_found")
        return project

    @staticmethod
    def _member_additions(project, body, *, append=False):
        existing = {source["id"]: source for source in json.loads(project["data_sources"])}
        incoming = {source.id: source.model_dump(exclude_none=True) for source in body.data_sources}
        if ((not append and existing.keys() - incoming.keys())
                or any(incoming[key] != existing[key] for key in incoming.keys() & existing.keys())):
            raise StoreError(403, "source_add_only")
        groups = {source.externalRefId for source in body.data_sources
                  if source.kind == "group_chat" and source.provider == "feishu"}
        if any(group.id not in groups or group.platform != "feishu" for group in body.new_external_groups):
            raise StoreError(403, "verified_source_required")
        return [source for source in body.data_sources if source.id not in existing]

    def _verify_member_sources(self, actor, team_id, sources):
        if not sources:
            return
        with self.store.database.connect() as conn:
            open_id = self._feishu_identity(conn, team_id, actor)
        numbers = set()
        for source in sources:
            if source.kind == "group_chat" and source.provider == "feishu" and source.externalRefId:
                self.feishu_setup.verify_group(source.externalRefId, open_id)
            elif source.kind == "meeting" and source.provider in {"feishu_meeting", "feishu_minutes"}:
                if number := meeting_number(source.externalRefId or source.name):
                    numbers.add(number)
                elif link := meeting_link(source.model_dump(exclude_none=True)):
                    try:
                        FeishuMinutesClient(self.feishu_setup.adapter.transport).verify_access(link, open_id)
                    except MinutesError as error:
                        raise StoreError(503 if error.retryable else 403, error.code) from None
                else:
                    raise StoreError(403, "verified_source_required")
            else:
                raise StoreError(403, "verified_source_required")
        if numbers:
            directory = self.feishu_setup.calendar.list_meetings()
            if directory["status"] != "ready":
                status = directory["status"]
                raise StoreError(503 if status == "unavailable" else 403, status)
            visible = {meeting["meetingNumber"] for meeting in directory["meetings"]}
            if not numbers <= visible:
                raise StoreError(404, "source_not_visible")

    def _verify_feishu_groups(self, actor, team_id, refs, new_groups):
        if not self.feishu_setup:
            return set()
        with self.store.database.connect() as conn:
            _manage(conn, team_id, actor)
            known = {row[0] for row in conn.execute(
                "SELECT id FROM team_groups WHERE team_id = ? AND platform = 'feishu'", (team_id,),
            )}
            feishu = set(refs) & (known | {group.id for group in new_groups if group.platform == "feishu"})
            if not feishu:
                return set()
            open_id = self._feishu_identity(conn, team_id, actor)
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(lambda group: self.feishu_setup.verify_group(group, open_id), sorted(feishu)))
        return feishu

    def queue_project(self, actor, team_id, body, *, target_project_id=None):
        key = identifier()
        payload = body.model_dump_json()
        with self.store.database.connect(write=True) as conn:
            if target_project_id:
                project = self._source_project(conn, actor, team_id, target_project_id)
                if team_role(conn, team_id, actor["id"]) == "member":
                    self._member_additions(project, body, append=True)
            else:
                _manage(conn, team_id, actor)
            self._feishu_identity(conn, team_id, actor)
            if target_project_id and not conn.execute("""
                SELECT 1 FROM team_projects WHERE team_id = ? AND project_id = ? AND archived_at IS NULL
            """, (team_id, target_project_id)).fetchone():
                raise StoreError(404, "not_found")
            duplicate = conn.execute("""
                SELECT id FROM team_project_creation_requests
                WHERE team_id = ? AND actor_id = ? AND payload = ? AND target_project_id IS ?
                  AND (status IN ('pending', 'running') OR (target_project_id IS NULL AND status = 'ready' AND EXISTS (
                      SELECT 1 FROM team_projects p WHERE p.project_id = team_project_creation_requests.project_id
                          AND p.archived_at IS NULL
                  )))
                ORDER BY queued_at DESC LIMIT 1
            """, (team_id, actor["id"], payload, target_project_id)).fetchone()
            if duplicate:
                key = duplicate["id"]
            else:
                conn.execute("""
                    INSERT INTO team_project_creation_requests (id, team_id, actor_id, payload, status, queued_at,
                                                                target_project_id)
                    VALUES (?, ?, ?, ?, 'pending', ?, ?)
                """, (key, team_id, actor["id"], payload, time(), target_project_id))
        return self.project_request(actor, team_id, key)

    def project_request(self, actor, team_id, key):
        with self.store.database.connect() as conn:
            _require_member(conn, team_id, actor)
            row = conn.execute("""
                SELECT id, status, project_id, error, target_project_id FROM team_project_creation_requests
                WHERE id = ? AND actor_id = ? AND team_id = ?
            """, (key, actor["id"], team_id)).fetchone()
            if row is None:
                raise StoreError(404, "not_found")
            if row["target_project_id"]:
                self._source_project(conn, actor, team_id, row["target_project_id"])
            else:
                _manage(conn, team_id, actor)
            return {key: row[key] for key in ("id", "status", "project_id", "error")}

    def process_project_request(self):
        from .team_api import ProjectInput, SourcesInput

        with self.store.database.connect(write=True) as conn:
            now = time()
            conn.execute("""
                UPDATE team_project_creation_requests SET status = 'failed', error = 'feishu_creation_timeout',
                    lease_token = NULL, lease_until = NULL
                WHERE status = 'running' AND lease_until <= ? AND attempts >= 2
            """, (now,))
            job = conn.execute("""
                UPDATE team_project_creation_requests SET status = 'running', lease_token = ?, lease_until = ?,
                    attempts = attempts + 1
                WHERE id = (SELECT id FROM team_project_creation_requests
                            WHERE status = 'pending' OR (status = 'running' AND lease_until <= ?)
                            ORDER BY queued_at, id LIMIT 1) RETURNING *
            """, (identifier(), now + 900, now)).fetchone()
            if job is None:
                return False
            actor = self.store.actor_by_id(conn, job["actor_id"])
        try:
            if job["target_project_id"]:
                self.update_project(actor, job["team_id"], job["target_project_id"], "sources",
                                    SourcesInput.model_validate_json(job["payload"]), source_request=job)
            else:
                self.create_project(actor, job["team_id"], ProjectInput.model_validate_json(job["payload"]), request=job)
        except Exception as error:
            code = error.code if isinstance(error, StoreError) else "feishu_creation_failed"
            if not isinstance(error, StoreError):
                logger.warning("feishu_project_creation_failed type=%s", type(error).__name__)
            with self.store.database.connect(write=True) as conn:
                conn.execute("""
                    UPDATE team_project_creation_requests SET status = 'failed', error = ?,
                        lease_token = NULL, lease_until = NULL
                    WHERE id = ? AND lease_token = ?
                """, (code, job["id"], job["lease_token"]))
        return True

    def _changed(self, conn, *, access=False):
        self.store.database.bump_team_revision(conn,access=access)
        self.store.cache.invalidate()

    def _workspace(self, conn, team, role, actor):
        key = team["id"]
        projects = conn.execute("""
            SELECT tp.*, p.name FROM team_projects tp JOIN projects p ON p.id = tp.project_id
            WHERE tp.team_id = ? AND tp.archived_at IS NULL AND ((? != 'member' AND EXISTS (
                SELECT 1 FROM feishu_group_states state WHERE state.team_id=tp.team_id
                  AND state.chat_id=tp.main_group_id AND state.status!='active'
            )) OR NOT EXISTS (
                SELECT 1 FROM feishu_project_access a
                WHERE a.project_id = tp.project_id AND a.chat_id = tp.main_group_id
                    AND a.user_id = ? AND a.active = 0
            )) AND (? != 'member' OR (NOT EXISTS (
                SELECT 1 FROM feishu_group_states state WHERE state.team_id=tp.team_id
                  AND state.chat_id=tp.main_group_id AND state.status!='active'
            ) AND EXISTS (
                SELECT 1 FROM memberships m WHERE m.project_id = tp.project_id AND m.user_id = ?
            ))) ORDER BY tp.created_at, tp.project_id
        """, (key, role, actor["id"], role, actor["id"])).fetchall()
        members = []
        for member in conn.execute("""
            SELECT tm.*, u.email, profile.display_name, profile.avatar_color, profile.phone,
                   profile.contact_email, profile.demo_feishu, profile.demo_wechat,
                   (SELECT MIN(i.open_id) FROM team_feishu_identities i
                                  WHERE i.team_id = tm.team_id AND i.user_id = tm.user_id) AS feishu_id
            FROM team_members tm JOIN users u ON u.id = tm.user_id
            LEFT JOIN team_directory_profiles profile ON profile.team_id = tm.team_id AND profile.user_id = tm.user_id
            WHERE tm.team_id = ? ORDER BY tm.joined_at, tm.user_id
        """, (key,)):
            name = member["display_name"] or member["email"].split("@", 1)[0]
            members.append({"userId": member["user_id"], "name": name, "title": "", "role": member["role"],
                            "avatarText": name[:1], "avatarColor": member["avatar_color"] or "primary",
                            "email": member["contact_email"] or member["email"],
                            "phone": member["phone"], "wechatId": member["demo_wechat"],
                            "joinedAt": _stamp(member["joined_at"]),
                            "feishuId": member["feishu_id"] or member["demo_feishu"]})
        group_ids = {row["main_group_id"] for row in projects}
        group_ids.update(source["externalRefId"] for row in projects for source in json.loads(row["data_sources"])
                         if source["kind"] == "group_chat" and source.get("externalRefId"))
        groups = []
        for group in conn.execute("SELECT * FROM team_groups WHERE team_id = ? ORDER BY name, id", (key,)):
            if role == "member" and group["id"] not in group_ids:
                continue
            users = [row[0] for row in conn.execute("""
                SELECT m.user_id FROM team_projects tp JOIN memberships m ON m.project_id = tp.project_id
                JOIN team_members tm ON tm.team_id = tp.team_id AND tm.user_id = m.user_id
                WHERE tp.main_group_id = ? AND tp.archived_at IS NULL ORDER BY m.user_id
            """, (group["id"],))]
            groups.append({"id": group["id"], "platform": group["platform"], "platformLabel": group["platform_label"],
                           "groupName": group["name"], "isMultiProject": bool(group["is_multi_project"]),
                           "memberCount": len(users), "memberUserIds": users})
        project_items=[]
        roles = self.store._project_roles(conn, actor)
        for project in projects:
            item=_project_result(project)
            def state_of(chat):
                row=conn.execute("SELECT status,reason FROM feishu_group_states WHERE team_id=? AND chat_id=? ORDER BY observed_at DESC LIMIT 1",
                                 (key,chat)).fetchone()
                return dict(row) if row else {"status":"active","reason":None}
            item["primaryGroupState"]=state_of(project["main_group_id"])
            item["sourceStates"]={source["id"]:state_of(source["externalRefId"])
                                  for source in json.loads(project["data_sources"])
                                  if source["kind"]=="group_chat" and source.get("externalRefId")}
            item["meetingSourceStates"] = source_states(conn, project, actor, roles)
            project_items.append(item)
        return {"id": key, "name": team["name"], "description": team["description"],
                "inviteCode": team["invite_code"] if role != "member" else "",
                "sharedProjectId": team["shared_project_id"], "createdAt": _stamp(team["created_at"]),
                "members": members, "projects": project_items,
                "externalGroups": groups}

    def list(self, actor):
        with self.store.database.connect() as conn:
            return [self._workspace(conn, row, row["role"], actor) for row in conn.execute("""
                SELECT teams.*, m.role FROM teams JOIN team_members m ON m.team_id = teams.id
                WHERE m.user_id = ? ORDER BY teams.created_at, teams.id
            """, (actor["id"],))]

    def create(self, actor, name, description):
        key, common, invite = identifier(), identifier(), token_urlsafe(12)
        title, now = _name(name), time()
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT INTO projects VALUES (?, ?)", (common, title + " · 通用"))
            conn.execute("INSERT INTO teams VALUES (?, ?, ?, ?, ?, ?)", (key, title, description, common, invite, now))
            conn.execute("INSERT INTO team_members VALUES (?, ?, 'owner', ?)", (key, actor["id"], now))
            _grant(conn, actor["id"], common, "owner")
            self._changed(conn)
            return self._workspace(conn, conn.execute("SELECT * FROM teams WHERE id = ?", (key,)).fetchone(),
                                   "owner", actor)

    def join(self, actor, invite):
        with self.store.database.connect(write=True) as conn:
            team = conn.execute("SELECT * FROM teams WHERE invite_code = ?", (invite.strip(),)).fetchone()
            if team is None:
                raise StoreError(404, "not_found")
            role = team_role(conn, team["id"], actor["id"])
            if role is None:
                role = "member"
                conn.execute("INSERT INTO team_members VALUES (?, ?, ?, ?)", (team["id"], actor["id"], role, time()))
                _grant(conn, actor["id"], team["shared_project_id"], role)
                self._changed(conn)
            return self._workspace(conn, team, role, actor)

    def rename(self, actor, team_id, name):
        name = _name(name)
        with self.store.database.connect(write=True) as conn:
            _manage(conn, team_id, actor)
            row = conn.execute("UPDATE teams SET name = ? WHERE id = ? RETURNING shared_project_id",
                               (name, team_id)).fetchone()
            conn.execute("UPDATE projects SET name = ? WHERE id = ?", (name + " · 通用", row["shared_project_id"]))
            self._changed(conn)

    def change_member(self, actor, team_id, user_id, role):
        with self.store.database.connect(write=True) as conn:
            _manage(conn, team_id, actor, owner=True)
            target = team_role(conn, team_id, user_id)
            if target is None:
                raise StoreError(404, "not_found")
            if target == "owner":
                raise StoreError(403, "team_owner_required")
            common = conn.execute("SELECT shared_project_id FROM teams WHERE id = ?", (team_id,)).fetchone()[0]
            if role is None:
                conn.execute("""
                    DELETE FROM memberships WHERE user_id = ? AND (project_id = ? OR project_id IN (
                        SELECT project_id FROM team_projects WHERE team_id = ?
                    ))
                """, (user_id, common, team_id))
                conn.execute("DELETE FROM team_members WHERE team_id = ? AND user_id = ?", (team_id, user_id))
            else:
                conn.execute("UPDATE team_members SET role = ? WHERE team_id = ? AND user_id = ?",
                             (role, team_id, user_id))
                _grant(conn, user_id, common, "owner" if role == "admin" else "member")
            if role in (None,"member"):
                _retire_sessions(conn,self.store,team_id,actor_id=user_id)
            if role is None:
                conn.execute("""UPDATE jobs SET status='failed',error='access_revoked',lease_token=NULL,lease_until=NULL
                    WHERE actor_id=? AND status IN ('queued','running') AND source_id IN (
                        SELECT id FROM sources WHERE project_id=? OR project_id IN (SELECT project_id FROM team_projects WHERE team_id=?))""",
                    (user_id,common,team_id))
                conn.execute("""UPDATE sources SET status='failed' WHERE status='queued' AND id IN (
                    SELECT source_id FROM jobs WHERE actor_id=? AND status='failed' AND error='access_revoked')""",(user_id,))
                conn.execute("""UPDATE team_project_creation_requests SET status='failed',error='access_revoked',lease_token=NULL,lease_until=NULL
                    WHERE actor_id=? AND team_id=? AND status IN ('pending','running')""",(user_id,team_id))
            self._changed(conn,access=True)

    @staticmethod
    def _add_groups(conn, team_id, groups):
        for group in groups:
            existing = conn.execute("SELECT team_id, platform, is_multi_project FROM team_groups WHERE id = ?",
                                    (group.id,)).fetchone()
            if existing:
                if tuple(existing) != (team_id, group.platform, int(group.isMultiProject)):
                    raise StoreError(409, "group_already_registered")
                continue
            conn.execute("INSERT INTO team_groups VALUES (?, ?, ?, ?, ?, ?)",
                         (group.id, team_id, group.platform, _name(group.platformLabel), _name(group.groupName),
                          group.isMultiProject))

    @staticmethod
    def _dedicated_group(conn, team_id, group_id, project_id):
        group = conn.execute("SELECT * FROM team_groups WHERE team_id = ? AND id = ?", (team_id, group_id)).fetchone()
        if not group or group["is_multi_project"]:
            raise StoreError(422, "dedicated_group_required")
        # Older archives can still have a live routing row. Raw messages and
        # evidence remain on their original containers and project.
        archived = conn.execute("""
            SELECT room_id FROM feishu_rooms WHERE chat_id = ? AND primary_project_id IN (
                SELECT project_id FROM team_projects WHERE team_id = ?
                    AND main_group_id = ? AND archived_at IS NOT NULL
            )
        """, (group_id, team_id, group_id)).fetchall()
        for room in archived:
            retire_room(conn, room["room_id"])
        if conn.execute("""
            SELECT 1 FROM team_projects WHERE main_group_id = ? AND project_id != ? AND archived_at IS NULL
            UNION ALL SELECT 1 FROM feishu_rooms f LEFT JOIN feishu_source_rooms extra ON extra.room_id = f.room_id
              WHERE f.chat_id = ? AND f.primary_project_id IS NOT ?
                AND (f.primary_project_id IS NOT NULL OR extra.team_id IS NOT ?)
        """, (group_id, project_id, group_id, project_id, team_id)).fetchone():
            raise StoreError(409, "group_already_bound")

    def _replace_main_group(self, actor, team_id, project_id, body):
        from .team_api import GroupInput

        group, = body.bound_group_ids
        with self.store.database.connect() as conn:
            _manage(conn, team_id, actor)
            prior = managed_project(conn, project_id)
            if prior is None or prior["team_id"] != team_id or prior["archived_at"] is not None:
                raise StoreError(404, "not_found")
            target_state = group_state(conn,self.feishu_setup.adapter.application_id,self.feishu_setup.adapter.workspace_id,group) if self.feishu_setup else None
            target_version=target_state["version"] if target_state else 0
            if target_state and target_state["status"]=="disbanded":
                raise StoreError(422,"feishu_group_disbanded")
            if group == prior["main_group_id"] and (target_state is None or target_state["status"]=="active"):
                return
            expected = getattr(body, "expected_bound_group_id", None)
            if expected is not None and expected != prior["main_group_id"]:
                raise StoreError(409, "group_binding_changed")
            setup = self.feishu_setup
            if not setup or setup.team_id != team_id:
                raise StoreError(503, "feishu_not_connected")
            open_id = self._feishu_identity(conn, team_id, actor)
            old_group = prior["main_group_id"]
        # Provider IO happens before the write transaction. No half-switched ACLs
        # are exposed while the platform verifies membership or times out.
        verified = setup.verify_group(group, open_id)
        with self.store.database.connect(write=True) as conn:
            _manage(conn, team_id, actor)
            row = managed_project(conn, project_id)
            if row is None or row["team_id"] != team_id or row["archived_at"] is not None:
                raise StoreError(404, "not_found")
            if row["main_group_id"] != old_group:
                raise StoreError(409, "group_binding_changed")
            current_state=group_state(conn,setup.adapter.application_id,setup.adapter.workspace_id,group)
            if (current_state["version"] if current_state else 0)!=target_version:
                raise StoreError(409,"feishu_connection_changed")
            self.lifecycle.activate_verified(conn,group,team_id,verified,expected_version=target_version)
            if row["main_group_id"]==group:
                self._changed(conn)
                return
            existing = conn.execute("SELECT * FROM team_groups WHERE id = ?", (group,)).fetchone()
            proposed = next((item for item in body.new_external_groups if item.id == group), None)
            self._add_groups(conn, team_id, [GroupInput(
                id=group, platform="feishu", platformLabel="飞书", groupName=verified["name"],
                isMultiProject=bool(existing["is_multi_project"]) if existing else bool(proposed and proposed.isMultiProject),
            )])
            self._dedicated_group(conn, team_id, group, project_id)
            conn.execute("UPDATE team_groups SET name = ? WHERE id = ?", (_name(verified["name"]), group))
            routes = conn.execute("""
                SELECT * FROM feishu_rooms WHERE primary_project_id = ? OR chat_id = ?
            """, (project_id, group)).fetchall()
            for route in routes:
                if (route["app_id"], route["tenant_id"]) != (setup.adapter.application_id, setup.adapter.workspace_id):
                    raise StoreError(409, "feishu_connection_changed")
                retire_room(conn, route["room_id"])
            roles = {entry["user_id"]: entry["role"] for entry in conn.execute(
                "SELECT user_id, role FROM memberships WHERE project_id = ?", (project_id,))}
            for entry in conn.execute("""
                SELECT user_id, role FROM feishu_project_access WHERE project_id = ? AND app_id = ? AND tenant_id = ?
                ORDER BY observed_at DESC
            """, (project_id, setup.adapter.application_id, setup.adapter.workspace_id)):
                roles.setdefault(entry["user_id"], entry["role"])
            sources = [item for item in json.loads(row["data_sources"])
                       if not (item["kind"] == "group_chat" and item.get("externalRefId") == group)]
            conn.execute("UPDATE team_projects SET main_group_id = ?, data_sources = ? WHERE project_id = ?",
                         (group, json.dumps(sources, ensure_ascii=False), project_id))
            record_epoch(conn, project_id, setup.adapter.application_id, setup.adapter.workspace_id,
                         group, verified["verified_at"])
            conn.execute("DELETE FROM memberships WHERE project_id = ?", (project_id,))
            conn.execute("UPDATE feishu_project_access SET active = 0, observed_at = ? WHERE project_id = ? AND active = 1",
                         (time(), project_id))
            project = managed_project(conn, project_id)
            binding = {"app_id": setup.adapter.application_id, "tenant_id": setup.adapter.workspace_id, "chat_id": group}
            present = {member.id for member in verified["roster"].members
                       if member.namespace == "open_id" and member.tenant_id in (None, binding["tenant_id"])}
            for external_id, user_id in identity_map(conn, project, binding).items():
                role = roles.get(user_id, "member")
                if external_id in present:
                    conn.execute("INSERT INTO memberships VALUES (?, ?, ?)", (user_id, project_id, role))
                    grant_feishu_member(conn, project, binding, user_id, external_id)
                else:
                    record_access(conn, project, binding, user_id, external_id, role, False)
            self._changed(conn)

    @staticmethod
    def _sources(conn, team_id, main_group, sources):
        if len({source.id for source in sources}) != len(sources):
            raise StoreError(422, "duplicate_data_source")
        entries = []
        minutes = set()
        meeting_numbers = set()
        for source in sources:
            entry = source.model_dump(exclude_none=True)
            if source.kind == "meeting" and source.provider in {"feishu_meeting", "feishu_minutes"}:
                number = meeting_number(source.externalRefId or source.name)
                if number:
                    if number in meeting_numbers:
                        continue
                    meeting_numbers.add(number)
                    entries.append({**entry, "provider": "feishu_meeting", "providerLabel": "飞书会议",
                                    "name": entry["name"] if source.externalRefId else "飞书会议", "externalRefId": number})
                    continue
                if source.provider == "feishu_meeting":
                    raise StoreError(422, "invalid_feishu_meeting_number")
            if link := meeting_link(entry):
                if link.token in minutes:
                    continue
                minutes.add(link.token)
                entry["externalRefId"] = link.url
                if "://" in entry["name"]:
                    entry["name"] = "飞书妙记"
            entries.append(entry)
            if source.kind != "group_chat":
                continue
            match = conn.execute("SELECT platform FROM team_groups WHERE team_id = ? AND id = ?",
                                 (team_id, source.externalRefId)).fetchone()
            if not match or source.externalRefId == main_group or source.provider != match["platform"]:
                raise StoreError(422, "invalid_group_data_source")
        return json.dumps(entries, ensure_ascii=False)

    def live_meetings(self, actor, team_id):
        with self.store.database.connect() as conn:
            if not team_role(conn, team_id, actor["id"]):
                raise StoreError(404, "not_found")
            roles = self.store._project_roles(conn, actor)
            return [dict(row) for row in conn.execute("""
                SELECT m.meeting_id, m.title, m.status, m.error, m.summary,
                    COALESCE(a.project_id, m.project_id) AS project_id, a.container_id
                FROM feishu_live_meetings m JOIN team_feishu_identities i
                  ON i.team_id = m.team_id AND i.user_id = m.actor_id AND i.app_id = m.app_id
                  AND i.tenant_id = m.tenant_id AND i.open_id = m.inviter_open_id
                LEFT JOIN feishu_meeting_archives a ON a.container_id = (
                    SELECT f.container_id FROM feishu_meeting_archives f
                    WHERE f.session_id = m.id AND f.active = 1 AND f.project_id IN (SELECT value FROM json_each(?))
                    ORDER BY f.container_id IS NOT (
                        SELECT original.container_id FROM feishu_live_meetings original WHERE original.id = f.session_id
                    ), f.project_id LIMIT 1
                )
                WHERE m.team_id = ? AND m.actor_id = ? AND (m.container_id IS NULL OR a.container_id IS NOT NULL)
                ORDER BY m.invited_at DESC, m.id LIMIT 50
            """, (json.dumps(list(roles)), team_id, actor["id"]))]

    def meeting_import(self, actor, team_id, project_id, source_id):
        with self.store.database.connect() as conn:
            self._source_project(conn, actor, team_id, project_id)
            row = conn.execute("""
                SELECT f.status, f.container_id, f.error FROM feishu_meeting_imports f
                JOIN team_projects p ON p.project_id = f.project_id
                WHERE p.team_id = ? AND p.project_id = ? AND p.archived_at IS NULL
                  AND f.source_id = ? AND f.active = 1 AND f.actor_id = ?
            """, (team_id, project_id, source_id, actor["id"])).fetchone()
            if row is None:
                raise StoreError(404, "not_found")
            return dict(row)

    def meeting_source_states(self, actor, team_id, project_id):
        with self.store.database.connect() as conn:
            project = self._source_project(conn, actor, team_id, project_id)
            return source_states(conn, project, actor, self.store._project_roles(conn, actor))

    def retry_meeting_source(self, actor, team_id, project_id, source_id):
        with self.store.database.connect() as conn:
            project = self._source_project(conn, actor, team_id, project_id)
            source = next((source for source in json.loads(project["data_sources"])
                           if source["id"] == source_id and source["kind"] == "meeting"), None)
            if source is None:
                raise StoreError(404, "not_found")
            if source["provider"] != "feishu_minutes":
                raise StoreError(409, "meeting_retry_requires_new_invitation")
        if self.feishu_minutes is None:
            raise StoreError(503, "feishu_not_connected")
        self.feishu_minutes.retry(actor, team_id, project_id, source_id)
        return self.meeting_source_states(actor, team_id, project_id)[source_id]

    def create_project(self, actor, team_id, body, *, request=None):
        key = identifier()
        group, = body.bound_group_ids
        verified = self._verify_feishu_groups(actor, team_id, [
            group, *(source.externalRefId for source in body.data_sources if source.kind == "group_chat"),
        ], body.new_external_groups)
        with self.store.database.connect(write=True) as conn:
            _manage(conn, team_id, actor)
            if request and not conn.execute("""
                SELECT 1 FROM team_project_creation_requests WHERE id = ? AND lease_token = ?
            """, (request["id"], request["lease_token"])).fetchone():
                raise StoreError(409, "feishu_creation_lease_lost")
            self._add_groups(conn, team_id, body.new_external_groups)
            self._dedicated_group(conn, team_id, group, key)
            sources = self._sources(conn, team_id, group, body.data_sources)
            conn.execute("INSERT INTO projects VALUES (?, ?)", (key, _name(body.name)))
            conn.execute("""
                INSERT INTO team_projects(project_id, team_id, main_group_id, description, data_sources, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (key, team_id, group, body.description or "", sources, time()))
            if self.feishu_minutes:
                self.feishu_minutes.sync_bindings(conn, team_id, key, actor, json.loads(sources))
            if group in verified:
                _grant(conn, actor["id"], key, "member")
                if conn.execute("SELECT 1 FROM feishu_room_archives WHERE chat_id = ?", (group,)).fetchone():
                    adapter = self.feishu_setup.adapter
                    record_epoch(conn, key, adapter.application_id, adapter.workspace_id, group,
                                 binding_time(adapter.transport))
            if request:
                conn.execute("""
                    UPDATE team_project_creation_requests SET status = 'ready', project_id = ?,
                        lease_token = NULL, lease_until = NULL
                    WHERE id = ? AND lease_token = ?
                """, (key, request["id"], request["lease_token"]))
            self._changed(conn)
            return _project_result(managed_project(conn, key))

    def update_project(self, actor, team_id, project_id, operation, body=None, *, source_request=None):
        if operation == "group":
            return self._replace_main_group(actor, team_id, project_id, body)
        verified = set()
        member_sources = False
        if operation == "sources" or (self.feishu_setup and operation == "group"):
            with self.store.database.connect() as conn:
                if operation == "sources":
                    prior = self._source_project(conn, actor, team_id, project_id)
                    member_sources = team_role(conn, team_id, actor["id"]) == "member"
                    additions = self._member_additions(prior, body, append=bool(source_request)) if member_sources else []
                else:
                    _manage(conn, team_id, actor)
                    prior = managed_project(conn, project_id)
                if prior is None or prior["team_id"] != team_id or prior["archived_at"] is not None:
                    raise StoreError(404, "not_found")
            if member_sources:
                self._verify_member_sources(actor, team_id, additions)
            elif self.feishu_setup and operation == "sources":
                existing = {source.get("externalRefId") for source in json.loads(prior["data_sources"])
                            if source["kind"] == "group_chat" and source["provider"] == "feishu"}
                refs = [source.externalRefId for source in body.data_sources
                        if source.kind == "group_chat" and source.externalRefId not in existing]
                verified = self._verify_feishu_groups(actor, team_id, refs, body.new_external_groups)
            elif self.feishu_setup:
                refs = [group for group in body.bound_group_ids if group != prior["main_group_id"]]
                verified = self._verify_feishu_groups(actor, team_id, refs, body.new_external_groups)
        with self.store.database.connect(write=True) as conn:
            if operation == "sources":
                row = self._source_project(conn, actor, team_id, project_id)
                if team_role(conn, team_id, actor["id"]) == "member":
                    if not member_sources:
                        raise StoreError(403, "source_permission_changed")
                    if row["data_sources"] != prior["data_sources"]:
                        raise StoreError(409, "source_configuration_changed")
                    self._member_additions(row, body, append=bool(source_request))
            else:
                _manage(conn, team_id, actor)
                row = managed_project(conn, project_id)
            if row is None or row["team_id"] != team_id or row["archived_at"] is not None:
                raise StoreError(404, "not_found")
            if operation == "metadata":
                conn.execute("UPDATE projects SET name = ? WHERE id = ?", (_name(body.name), project_id))
                if "description" in body.model_fields_set:
                    conn.execute("UPDATE team_projects SET description = ? WHERE project_id = ?",
                                 (body.description or "", project_id))
            elif operation == "sources":
                if getattr(body,"expected_data_sources",None) is not None and source_request is None:
                    expected=[source.model_dump(exclude_none=True) for source in body.expected_data_sources]
                    incoming=[source.model_dump(exclude_none=True) for source in body.data_sources]
                    saved=json.loads(row["data_sources"])
                    if expected!=saved and incoming!=saved:
                        raise StoreError(409,"source_configuration_changed")
                if source_request and not conn.execute("""
                    SELECT 1 FROM team_project_creation_requests WHERE id = ? AND lease_token = ?
                """, (source_request["id"], source_request["lease_token"])).fetchone():
                    raise StoreError(409, "feishu_creation_lease_lost")
                self._add_groups(conn, team_id, body.new_external_groups)
                data = self._sources(conn, team_id, row["main_group_id"], body.data_sources)
                if source_request:
                    existing = json.loads(row["data_sources"])
                    def source_key(source):
                        if link := meeting_link(source):
                            return (source["kind"], source["provider"], link.token)
                        return (source["kind"], source["provider"], source.get("externalRefId") or source["id"])

                    known = {source_key(source) for source in existing}
                    for source in json.loads(data):
                        key = source_key(source)
                        if key not in known:
                            existing.append(source)
                            known.add(key)
                    if len(existing) > 100 or len({source["id"] for source in existing}) != len(existing):
                        raise StoreError(422, "invalid_data_sources")
                    data = json.dumps(existing, ensure_ascii=False)
                    conn.execute("""
                        UPDATE team_project_creation_requests SET status = 'ready', project_id = ?,
                            lease_token = NULL, lease_until = NULL WHERE id = ? AND lease_token = ?
                    """, (project_id, source_request["id"], source_request["lease_token"]))
                conn.execute("UPDATE team_projects SET data_sources = ? WHERE project_id = ?", (data, project_id))
                if data != row["data_sources"]:
                    self.store.database.bump_access_revision(conn)
                if self.feishu_minutes:
                    self.feishu_minutes.sync_bindings(conn, team_id, project_id, actor, json.loads(data))
            elif operation == "archive":
                conn.execute("UPDATE team_projects SET archived_at = ? WHERE project_id = ?", (time(), project_id))
                conn.execute("DELETE FROM memberships WHERE project_id = ?", (project_id,))
                _retire_sessions(conn,self.store,team_id,project_id=project_id)
                for room in conn.execute("SELECT room_id FROM feishu_rooms WHERE primary_project_id = ?", (project_id,)).fetchall():
                    retire_room(conn, room["room_id"])
                conn.execute("UPDATE feishu_meeting_imports SET active=0,lease_token=NULL WHERE project_id=?",(project_id,))
                conn.execute("""UPDATE team_project_creation_requests SET status='failed',error='project_archived',
                    lease_token=NULL,lease_until=NULL WHERE target_project_id=? AND status IN ('pending','running')""",(project_id,))
                conn.execute("""UPDATE jobs SET status='failed',error='project_archived',lease_token=NULL,lease_until=NULL
                    WHERE source_id IN (SELECT id FROM sources WHERE project_id=?) AND status IN ('queued','running')""",(project_id,))
                conn.execute("UPDATE sources SET status='failed' WHERE project_id=? AND status='queued'",(project_id,))
                from .space_schema import activate_ready_documents
                activate_ready_documents(conn,project_id)
            self._changed(conn,access=operation=="archive")
