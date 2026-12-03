"""Team metadata, dedicated groups and verified membership grants."""

from datetime import datetime, timezone
import json
from secrets import token_urlsafe
from time import time

from .store import StoreError, identifier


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


def _manage(conn, team_id, actor, *, owner=False):
    role = team_role(conn, team_id, actor["id"])
    if role is None:
        raise StoreError(404, "not_found")
    if role not in ({"owner"} if owner else {"owner", "admin"}):
        raise StoreError(403, "team_management_required")


def _grant(conn, user_id, project_id, role):
    conn.execute("""
        INSERT INTO memberships VALUES (?, ?, ?)
        ON CONFLICT(user_id, project_id) DO UPDATE SET role = excluded.role WHERE role != excluded.role
    """, (user_id, project_id, role))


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
    # Group verification only adds access. Preserve any previously verified elevated project role.
    conn.execute("""
        INSERT INTO memberships VALUES (?, ?, 'member') ON CONFLICT(user_id, project_id) DO NOTHING
    """, (user_id, project["project_id"]))


class TeamService:
    def __init__(self, store):
        self.store = store

    def _changed(self, conn):
        self.store.database.bump_revision(conn)
        self.store.cache.invalidate()

    @staticmethod
    def _workspace(conn, team, role, actor):
        key = team["id"]
        projects = conn.execute("""
            SELECT tp.*, p.name FROM team_projects tp JOIN projects p ON p.id = tp.project_id
            WHERE tp.team_id = ? AND tp.archived_at IS NULL AND (? != 'member' OR EXISTS (
                SELECT 1 FROM memberships m WHERE m.project_id = tp.project_id AND m.user_id = ?
            )) ORDER BY tp.created_at, tp.project_id
        """, (key, role, actor["id"])).fetchall()
        members = []
        for member in conn.execute("""
            SELECT tm.*, u.email, (SELECT MIN(i.open_id) FROM team_feishu_identities i
                                  WHERE i.team_id = tm.team_id AND i.user_id = tm.user_id) AS feishu_id
            FROM team_members tm JOIN users u ON u.id = tm.user_id
            WHERE tm.team_id = ? ORDER BY tm.joined_at, tm.user_id
        """, (key,)):
            name = member["email"].split("@", 1)[0]
            members.append({"userId": member["user_id"], "name": name, "title": "", "role": member["role"],
                            "avatarText": name[:1], "avatarColor": "primary", "email": member["email"],
                            "joinedAt": _stamp(member["joined_at"]), "feishuId": member["feishu_id"]})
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
        return {"id": key, "name": team["name"], "description": team["description"],
                "inviteCode": team["invite_code"] if role != "member" else "",
                "sharedProjectId": team["shared_project_id"], "createdAt": _stamp(team["created_at"]),
                "members": members, "projects": [_project_result(row) for row in projects],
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
            self._changed(conn)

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
        if conn.execute("""
            SELECT 1 FROM team_projects WHERE main_group_id = ? AND project_id != ? AND archived_at IS NULL
            UNION ALL SELECT 1 FROM feishu_rooms WHERE chat_id = ? AND primary_project_id IS NOT ?
        """, (group_id, project_id, group_id, project_id)).fetchone():
            raise StoreError(409, "group_already_bound")

    @staticmethod
    def _sources(conn, team_id, main_group, sources):
        if len({source.id for source in sources}) != len(sources):
            raise StoreError(422, "duplicate_data_source")
        for source in sources:
            if source.kind != "group_chat":
                continue
            match = conn.execute("SELECT platform FROM team_groups WHERE team_id = ? AND id = ?",
                                 (team_id, source.externalRefId)).fetchone()
            if not match or source.externalRefId == main_group or source.provider != match["platform"]:
                raise StoreError(422, "invalid_group_data_source")
        return json.dumps([source.model_dump(exclude_none=True) for source in sources], ensure_ascii=False)

    def create_project(self, actor, team_id, body):
        key = identifier()
        with self.store.database.connect(write=True) as conn:
            _manage(conn, team_id, actor)
            self._add_groups(conn, team_id, body.new_external_groups)
            group, = body.bound_group_ids
            self._dedicated_group(conn, team_id, group, key)
            sources = self._sources(conn, team_id, group, body.data_sources)
            conn.execute("INSERT INTO projects VALUES (?, ?)", (key, _name(body.name)))
            conn.execute("""
                INSERT INTO team_projects(project_id, team_id, main_group_id, description, data_sources, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (key, team_id, group, body.description or "", sources, time()))
            self._changed(conn)
            return _project_result(managed_project(conn, key))

    def update_project(self, actor, team_id, project_id, operation, body=None):
        with self.store.database.connect(write=True) as conn:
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
                self._add_groups(conn, team_id, body.new_external_groups)
                data = self._sources(conn, team_id, row["main_group_id"], body.data_sources)
                conn.execute("UPDATE team_projects SET data_sources = ? WHERE project_id = ?", (data, project_id))
            elif operation == "group":
                self._add_groups(conn, team_id, body.new_external_groups)
                group, = body.bound_group_ids
                if group != row["main_group_id"]:
                    if conn.execute("SELECT 1 FROM feishu_rooms WHERE primary_project_id = ?", (project_id,)).fetchone():
                        raise StoreError(409, "active_channel_binding")
                    self._dedicated_group(conn, team_id, group, project_id)
                    source_rows = [item for item in json.loads(row["data_sources"]) if item.get("externalRefId") != group]
                    conn.execute("UPDATE team_projects SET main_group_id = ?, data_sources = ? WHERE project_id = ?",
                                 (group, json.dumps(source_rows, ensure_ascii=False), project_id))
                    conn.execute("DELETE FROM memberships WHERE project_id = ?", (project_id,))
            elif operation == "archive":
                conn.execute("UPDATE team_projects SET archived_at = ? WHERE project_id = ?", (time(), project_id))
                conn.execute("DELETE FROM memberships WHERE project_id = ?", (project_id,))
            self._changed(conn)
