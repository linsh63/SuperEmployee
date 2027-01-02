"""Team-scoped Space views and writes over immutable Harness sources."""

from datetime import datetime
import json
from pathlib import PurePosixPath
from time import time
from zoneinfo import ZoneInfo

from harness.ingestion.schema import CONTAINER_READER_ACCESS, PROJECTION_ACCESS

from .store import StoreError, filename, identifier
from .teams import directory_profile, team_role
from .group_archives import GroupArchives
from .meeting_artifacts import unique_archives


COMMON = "通用"
TIMEZONE = ZoneInfo("Asia/Shanghai")
SOURCE_FIELDS = """
    SELECT s.*, p.name AS project_name, u.email, u.id AS source_actor_id,
           c.id AS container_id, c.name AS container_name,
           c.kind AS container_kind,
           COALESCE(meeting.recorded_at, change.occurred_at, profile.recorded_at, provenance.occurred_at,
                    c.created_at, j.enqueued_at, 0) AS updated_at,
           provenance.occurred_at AS message_time,
           profile.label AS origin_label, profile.avatar_color AS origin_color, profile.detail AS origin_detail,
           CASE WHEN grant_for_room.source_id IS NOT NULL OR file_gate.container_id IS NOT NULL THEN 'file'
                WHEN room_gate.room_id IS NOT NULL THEN 'chat' END AS feishu_kind,
           change.kind AS change_kind,
           record_scope.project_ids AS record_scopes, meeting.provider AS meeting_provider,
           archive.id AS group_archive_id, archive_group.name AS archive_name,
           message.container_id AS message_container_id, message.rowid AS message_position,
           segment.ordinal AS segment_ordinal
    FROM sources s JOIN projects p ON p.id = s.project_id
    LEFT JOIN space_source_profiles profile ON profile.source_id = s.id
    LEFT JOIN jobs j ON j.source_id = s.id
    LEFT JOIN source_projections sp ON sp.source_id = s.id
    LEFT JOIN segments segment ON segment.id = sp.segment_id
    LEFT JOIN containers c ON c.id = segment.container_id
    LEFT JOIN feishu_meeting_archives meeting ON meeting.container_id = c.id AND meeting.active = 1
    LEFT JOIN segment_change_evidence change ON change.source_id = s.id
    LEFT JOIN room_source_grants grant_for_room ON grant_for_room.source_id = s.id
    LEFT JOIN room_messages message ON message.container_id = c.id
    LEFT JOIN container_record_provenance provenance ON provenance.container_id = c.id
        AND provenance.record_id = message.event_id
    JOIN users u ON u.id = COALESCE(message.actor_id, s.imported_by)
    LEFT JOIN feishu_room_origins room_gate ON room_gate.room_id = message.room_id
    LEFT JOIN feishu_group_archives archive ON archive.team_id = room_gate.team_id
        AND archive.app_id = room_gate.app_id AND archive.tenant_id = room_gate.tenant_id
        AND archive.chat_id = room_gate.chat_id
    LEFT JOIN team_groups archive_group ON archive_group.id = archive.chat_id AND archive_group.team_id = archive.team_id
    LEFT JOIN feishu_files file_gate ON file_gate.container_id = c.id
    LEFT JOIN space_record_scopes record_scope ON record_scope.source_id = s.id
"""
RECORD_KIND = "c.kind IN ('chat', 'meeting') AND s.visibility = 'project'"
ORIGINAL_ACCESS = f"""
    s.status = 'ready'
    AND s.project_id IN (SELECT value FROM json_each(:team_projects))
    AND NOT EXISTS (SELECT 1 FROM space_sources x WHERE x.source_id = s.id)
    AND NOT EXISTS (SELECT 1 FROM schedule_review_publications publication
        JOIN schedule_reviews review ON review.id=publication.review_id
        WHERE publication.source_id=s.id AND review.status!='approved')
    AND (room_gate.room_id IS NULL OR s.project_id IN (SELECT key FROM json_each(:roles)))
    AND (
        (record_scope.source_id IS NULL AND EXISTS (
            SELECT 1 FROM json_each(:roles) p WHERE p.key = s.project_id
            AND (s.visibility = 'project' OR p.value = 'owner')
        ))
        OR (record_scope.source_id IS NOT NULL AND {RECORD_KIND} AND EXISTS (
            SELECT 1 FROM json_each(record_scope.project_ids) scope
            JOIN json_each(:roles) viewer_role ON viewer_role.key = scope.value
        ))
    )
"""
COLLABORATIVE_SOURCE = """s.visibility = 'project' AND lower(s.name) NOT LIKE '%.json'
    AND NOT EXISTS (SELECT 1 FROM governed_sources g WHERE g.source_id = s.id)
    AND NOT EXISTS (SELECT 1 FROM source_projections p WHERE p.source_id = s.id)
    AND NOT EXISTS (SELECT 1 FROM room_source_grants r WHERE r.source_id = s.id)
    AND NOT EXISTS (SELECT 1 FROM attachments a WHERE a.source_id = s.id)"""


def _label(value):
    normalized = value.strip().lstrip("#").strip()
    if not normalized or len(normalized) > 120:
        raise StoreError(422, "invalid_label")
    return normalized


def _title(value):
    if not (title := value.strip()):
        raise StoreError(422, "invalid_title")
    return title


class Space:
    def __init__(self, store):
        self.store = store
        self.archives = GroupArchives(self)

    @staticmethod
    def _team(conn, actor, team_id):
        role = team_role(conn, team_id, actor["id"])
        if not role:
            raise StoreError(404, "not_found")
        return conn.execute("SELECT * FROM teams WHERE id = ?", (team_id,)).fetchone()

    @staticmethod
    def _projects(conn, team):
        return {team["shared_project_id"]: COMMON, **dict(conn.execute("""
            SELECT p.id, p.name FROM team_projects tp JOIN projects p ON p.id = tp.project_id
            WHERE tp.team_id = ? AND tp.archived_at IS NULL
        """, (team["id"],)).fetchall())}

    def _select_scopes(self, conn, actor, team, names):
        projects = self._projects(conn, team)
        roles = self.store._project_roles(conn, actor)
        result = []
        for name in dict.fromkeys(names):
            matches = [key for key, label in projects.items() if label == _label(name)]
            if len(matches) != 1:
                raise StoreError(422, "unknown_or_ambiguous_project")
            if matches[0] not in roles:
                raise StoreError(404, "not_found")
            result.append(matches[0])
        return result

    @staticmethod
    def _collaborative_source(conn, key):
        return conn.execute(f"SELECT 1 FROM sources s WHERE s.id = ? AND {COLLABORATIVE_SOURCE}", (key,)).fetchone() is not None

    @staticmethod
    def _item_tags(conn, actor, team):
        result = {}
        for row in conn.execute("""
            SELECT item_id, tag FROM space_item_tags WHERE team_id = ? AND user_id = ? ORDER BY tag
        """, (team["id"], actor["id"])):
            result.setdefault(row["item_id"], []).append(row["tag"])
        return result

    def _read_text(self, digest):
        try:
            return self.store.blobs.path(digest).read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            raise StoreError(503, "source_file_unavailable") from None

    @staticmethod
    def _payload(key, team, title, kind, content, author, names, labels, project_ids, source_ids, stamp,
                 source_kind, detail, processing=False, editable=False, assignable=False, avatar_color="primary"):
        return {
            "id": key, "teamId": team["id"], "title": title, "type": kind, "content": content,
            "projectId": project_ids[0] if project_ids else "", "tags": [names[key] for key in project_ids],
            "personalTags": labels.get(key, []), "sourceIds": source_ids, "sourceKind": source_kind,
            "authorName": author, "authorAvatarText": author[:1], "authorAvatarColor": avatar_color,
            "sourceDetail": detail, "sizeLabel": f"{len(content.encode('utf-8'))} B",
            "updatedAt": datetime.fromtimestamp(stamp, TIMEZONE).strftime("%Y-%m-%d %H:%M") if stamp else "",
            "updatedOrder": stamp, "ingestState": "processing" if processing else "ready",
            "editable": editable, "assignable": assignable,
        }

    def _original(self, conn, actor, team, roles, labels, names, row, *, include_content=True):
        if row["meeting_provider"]:
            meeting = self._feishu_meetings(conn, actor, team, roles, row["container_id"]).fetchone()
            if meeting is None:
                raise StoreError(404, "not_found")
            return self._feishu_meeting_item(conn, team, labels, names, meeting, include_content=include_content)
        title = row["name"]
        if row["container_id"] and all(project[0] in roles for project in conn.execute(
            "SELECT project_id FROM container_projects WHERE container_id = ?", (row["container_id"],),
        )):
            title = row["container_name"] or title
        kind = {"meeting": "meeting", "chat": "group_chat"}.get(row["container_kind"], "document")
        content = self._read_text(row["digest"]) if include_content else ""
        profile = None if row["origin_label"] else directory_profile(conn, row["source_actor_id"], team["id"])
        person = profile["display_name"] if profile else row["email"].split("@", 1)[0]
        channel = {"file": "飞书群文件", "chat": "飞书群同步"}.get(row["feishu_kind"])
        author = channel or row["origin_label"] or person
        editable = self._collaborative_source(conn, row["id"])
        record = kind in {"meeting", "group_chat"} and row["visibility"] == "project"
        scopes = json.loads(row["record_scopes"]) if row["record_scopes"] is not None else [row["project_id"]]
        project_ids = [key for key in scopes if key in names and key in roles]
        item = self._payload(row["id"], team, title, kind, content, author, names, labels,
                             project_ids, [row["id"]] if row["project_id"] in roles else [], row["updated_at"],
                             "external_auto" if channel else "upload",
                             f"{channel} · {person}" if channel else row["origin_detail"] or row["name"],
                             editable=editable, assignable=editable or record,
                             avatar_color="info" if channel else
                             row["origin_color"] or (profile["avatar_color"] if profile else "primary"))
        if editable:
            item["revision"]=1
        if record and row["project_id"] in project_ids:
            item["originScopeTag"] = names[row["project_id"]]
        if row["feishu_kind"] == "chat":
            item["messageHeader"] = self._message_header(person, row["message_time"] or row["updated_at"])
            if row["group_archive_id"]:
                item["archiveId"] = row["group_archive_id"]
        if kind == "group_chat" and include_content:
            speakers = dict(conn.execute("""
                SELECT s.speaker_key, p.display_name FROM space_source_speakers s
                JOIN team_directory_profiles p ON p.user_id = s.user_id AND p.team_id = ?
                WHERE s.source_id = ?
            """, (team["id"], row["id"])))
            if speakers:
                item["speakerNames"] = speakers
        return item

    @staticmethod
    def _feishu_meetings(conn, actor, team, roles, key=None):
        return conn.execute(f"""
            SELECT c.id, c.name, c.digest, c.status, f.project_id, f.url, f.provider,
                   COALESCE(f.recorded_at, c.created_at) AS updated_at
            FROM feishu_meeting_archives f JOIN containers c ON c.id = f.container_id
            JOIN team_projects p ON p.project_id = f.project_id AND p.team_id = :team
            JOIN container_readers a ON a.container_id = c.id AND a.user_id = :actor
            WHERE f.active = 1 AND p.archived_at IS NULL AND {CONTAINER_READER_ACCESS}
              AND f.project_id IN (SELECT value FROM json_each(:roles)) AND (:key IS NULL OR c.id = :key)
        """, {"team": team["id"], "actor": actor["id"], "roles": json.dumps(list(roles)), "key": key})

    def _feishu_meeting_item(self, conn, team, labels, names, row, *, include_content=True):
        sources = [source[0] for source in conn.execute("""
            SELECT s.id FROM sources s JOIN source_projections p ON p.source_id = s.id
            JOIN segments g ON g.id = p.segment_id
            WHERE g.container_id = ? AND s.project_id = ? AND p.retired = 0 AND s.status = 'ready'
            ORDER BY g.ordinal, s.id
        """, (row["id"], row["project_id"]))]
        content = ""
        provider = "飞书会议" if row["provider"] == "live" else "飞书妙记"
        if include_content:
            original = json.loads(self._read_text(row["digest"]))
            paragraphs = [f"[飞书妙记原文]({row['url']})"] if row["url"] else []
            if original["summary"]:
                paragraphs.extend([f"## {provider}摘要", original["summary"], "## 会中原文"])
            if original.get("transcript"):
                paragraphs.append(original["transcript"])
            else:
                paragraphs.extend(record["text"] for record in original["minutes"])
            content = "\n\n".join(paragraphs)
        return self._payload(row["id"], team, row["name"].removesuffix(".json"), "meeting", content,
                             provider, names, labels, [row["project_id"]], sources, row["updated_at"],
                             "external_auto", provider, processing=row["status"] in ("queued", "running"),
                             avatar_color="info")

    @staticmethod
    def _originals(conn, actor, names, roles, key=None, *, archive_id=None):
        # The scope selected in Space is bounded by the original reader/audience grant.
        return conn.execute(f"""
            SELECT * FROM (
                {SOURCE_FIELDS} WHERE {ORIGINAL_ACCESS} AND (:key IS NULL OR s.id = :key)
                    AND (:archive IS NULL OR archive.id = :archive)
            ) s WHERE {PROJECTION_ACCESS.replace("?", ":actor")}
        """, {"team_projects": json.dumps(list(names)), "roles": json.dumps(roles),
               "key": key, "actor": actor["id"], "archive": archive_id})

    def _manual(self, conn, actor, team, roles, labels, names, item, *, content=True):
        requested = json.loads(item["project_ids"])
        visible = [key for key in requested if key in names and key in roles]
        owner = item["author_id"] == actor["id"]
        if (requested and not visible) or (not requested and not owner):
            return None
        active = []
        if visible:
            active = conn.execute("""
                SELECT s.id, s.project_id, s.digest, s.name FROM space_sources x JOIN sources s ON s.id = x.source_id
                WHERE x.item_id = ? AND x.version = ? AND s.project_id IN (SELECT value FROM json_each(?))
                ORDER BY s.project_id
            """, (item["id"], item["active_version"], json.dumps(visible))).fetchall()
        last_edit = conn.execute("SELECT actor_id FROM space_edits WHERE item_id = ? AND version = ? AND action != 'delete'",
                                 (item["id"], item["version"])).fetchone()
        preview = (owner and not active) or bool(last_edit and last_edit["actor_id"] == actor["id"])
        if requested and not active and not preview:
            return None
        processing = item["version"] != item["active_version"]
        digest = item["digest"] if preview or not requested else active[0]["digest"]
        project_ids = visible
        matching_sources = [row["id"] for row in active if row["digest"] == digest]
        title = item["title"] if preview or not processing else active[0]["name"]
        profile = directory_profile(conn, item["author_id"], team["id"])
        author = profile["display_name"] if profile else item["email"].split("@", 1)[0]
        result = self._payload(item["id"], team, title, "document", self._read_text(digest) if content else "",
                             author, names, labels, project_ids, matching_sources, item["updated_at"],
                             item["source_kind"], item["file_name"], processing and preview, True, True,
                             avatar_color=profile["avatar_color"] if profile else "primary")
        result["revision"] = item["version"] if preview or not requested else item["active_version"]
        if processing and preview and self._failed_revision(conn,item["id"],item["version"]):
            result["ingestState"]="failed"
        return result

    @staticmethod
    def _failed_revision(conn,item_id,version):
        return conn.execute("""SELECT 1 FROM space_sources x JOIN sources s ON s.id=x.source_id
            LEFT JOIN team_projects project ON project.project_id=s.project_id
            WHERE x.item_id=? AND x.version=? AND s.status='failed'
              AND (project.project_id IS NULL OR project.archived_at IS NULL) LIMIT 1""",(item_id,version)).fetchone() is not None

    @staticmethod
    def _raw_feishu_messages(conn, actor, team, roles, key=None, *, archive_id=None, include_projected=False):
        # The whole raw message is visible only when all its original scopes are readable.
        return conn.execute(f"""
            SELECT c.id, c.digest, u.id AS author_id, u.email, room.name AS room_name,
                   archive.id AS group_archive_id, m.rowid AS message_position,
                   COALESCE(provenance.occurred_at, c.created_at) AS recorded_at,
                   (SELECT json_group_array(p.project_id) FROM container_projects p
                    WHERE p.container_id = c.id) AS projects
            FROM room_messages m
            JOIN feishu_room_origins f ON f.room_id = m.room_id
            LEFT JOIN feishu_group_archives archive ON archive.team_id = f.team_id AND archive.app_id = f.app_id
                AND archive.tenant_id = f.tenant_id AND archive.chat_id = f.chat_id
            JOIN containers c ON c.id = m.container_id AND c.status IN ('classified', 'failed')
            JOIN containers room ON room.id = m.room_id
            JOIN users u ON u.id = m.actor_id
            JOIN container_readers a ON a.container_id = c.id AND a.user_id = :actor
            LEFT JOIN container_record_provenance provenance ON provenance.container_id = c.id
                AND provenance.record_id = m.event_id
            WHERE f.team_id = :team
                AND (:key IS NULL OR c.id = :key)
                AND (:archive IS NULL OR archive.id = :archive)
                AND {CONTAINER_READER_ACCESS}
                AND NOT EXISTS (SELECT 1 FROM inactive_feishu_message_projects inactive WHERE inactive.container_id = c.id)
                AND EXISTS (SELECT 1 FROM container_projects p WHERE p.container_id = c.id)
                AND NOT EXISTS (
                    SELECT 1 FROM container_projects p LEFT JOIN team_projects project
                        ON project.project_id = p.project_id AND project.team_id = :team AND project.archived_at IS NULL
                    WHERE p.container_id = c.id AND (
                        project.project_id IS NULL OR p.project_id NOT IN (SELECT value FROM json_each(:roles))
                    )
                )
                AND (:include_projected OR :key IS NOT NULL OR NOT EXISTS (
                    SELECT 1 FROM segments g JOIN source_projections sp ON sp.segment_id = g.id AND sp.retired = 0
                    WHERE g.container_id = c.id
                ))
        """, {"actor": actor["id"], "team": team["id"], "roles": json.dumps(list(roles)), "key": key,
               "archive": archive_id, "include_projected": include_projected})

    def _raw_message_item(self, conn, team, names, labels, row, *, include_content=True):
        profile = directory_profile(conn, row["author_id"], team["id"])
        person = profile["display_name"] if profile else row["email"].split("@", 1)[0]
        if include_content:
            content = json.loads(self._read_text(row["digest"]))["messages"][0]["text"]
        else:
            content = ""
        item = self._payload(row["id"], team, row["room_name"] + " · 群消息", "group_chat", content,
                             "飞书群同步", names, labels, json.loads(row["projects"]), [], row["recorded_at"],
                             "external_auto", f"飞书群同步 · {person}", avatar_color="info")
        item["messageHeader"] = self._message_header(person, row["recorded_at"])
        if row["group_archive_id"]:
            item["archiveId"] = row["group_archive_id"]
        return item

    @staticmethod
    def _message_header(author, stamp):
        return {"author": author, "sentAt": datetime.fromtimestamp(stamp, TIMEZONE).isoformat(timespec="seconds")}

    def list(self, actor, team_id):
        with self.store.database.connect() as conn:
            team = self._team(conn, actor, team_id)
            roles = self.store._project_roles(conn, actor)
            names = self._projects(conn, team)
            labels = self._item_tags(conn, actor, team)
            originals = self._originals(conn, actor, names, roles).fetchall()
            result = [self._original(conn, actor, team, roles, labels, names, row)
                      for row in originals if not row["meeting_provider"] and not row["group_archive_id"]]
            meetings = self._feishu_meetings(conn,actor,team,roles).fetchall()
            result.extend(self._feishu_meeting_item(conn, team, labels, names, row)
                          for row in unique_archives(conn,actor,meetings))
            raw = self._raw_feishu_messages(conn, actor, team, roles, include_projected=True).fetchall()
            result.extend(self.archives.build(conn, actor, team, roles, labels, names, originals, raw))
            for item in conn.execute("""
                SELECT item.*, u.email FROM space_items item JOIN users u ON u.id = item.author_id
                WHERE team_id = ? AND deleted_at IS NULL
            """, (team_id,)):
                document = self._manual(conn, actor, team, roles, labels, names, item)
                if document is not None:
                    result.append(document)
        return sorted(result, key=lambda item: (-item["updatedOrder"], item["id"]))

    def _item(self, conn, actor, key):
        item = conn.execute("""
            SELECT item.*, u.email FROM space_items item JOIN users u ON u.id = item.author_id
            WHERE item.id = ? AND item.deleted_at IS NULL
        """, (key,)).fetchone()
        if item is None:
            item = conn.execute("""
                SELECT item.*, u.email FROM space_sources x JOIN space_items item ON item.id = x.item_id
                JOIN users u ON u.id = item.author_id WHERE x.source_id = ? AND item.deleted_at IS NULL
            """, (key,)).fetchone()
            if item is not None:
                self.store._source(conn, actor, key)
        if item is not None:
            team = self._team(conn, actor, item["team_id"])
            current = self._manual(conn, actor, team, self.store._project_roles(conn, actor), {},
                                   self._projects(conn, team), item, content=False)
            if current is None:
                raise StoreError(404, "not_found")
            return team, current, item

        archive = self.archives.metadata(conn, key)
        if archive is not None:
            team = self._team(conn, actor, archive["team_id"])
            roles = self.store._project_roles(conn, actor)
            current = self.archives.detail(conn, actor, team, roles, {}, self._projects(conn, team), key,
                                           include_content=False)
            if current is None:
                raise StoreError(404, "not_found")
            return team, {**current, "archive": archive}, None

        team = conn.execute("""
            SELECT teams.* FROM teams JOIN sources s ON s.project_id = teams.shared_project_id WHERE s.id = ?
            UNION ALL SELECT teams.* FROM teams JOIN team_projects tp ON tp.team_id = teams.id
            JOIN sources s ON s.project_id = tp.project_id WHERE s.id = ? AND tp.archived_at IS NULL
        """, (key, key)).fetchone()
        if team is None:
            origin = conn.execute("""
                SELECT f.team_id
                FROM room_messages m JOIN feishu_room_origins f ON f.room_id = m.room_id
                WHERE m.container_id = ?
                UNION ALL SELECT p.team_id FROM feishu_meeting_archives f
                JOIN team_projects p ON p.project_id = f.project_id
                WHERE f.container_id = ? AND f.active = 1 AND p.archived_at IS NULL
            """, (key, key)).fetchone()
            if not origin or not origin["team_id"]:
                raise StoreError(404, "not_found")
            team = self._team(conn, actor, origin["team_id"])
            roles = self.store._project_roles(conn, actor)
            meeting = self._feishu_meetings(conn, actor, team, roles, key).fetchone()
            if meeting is not None:
                return team, {"id": key, "editable": False, "assignable": False, "feishu_meeting": meeting}, None
            raw = self._raw_feishu_messages(conn, actor, team, roles, key).fetchone()
            if raw is None:
                raise StoreError(404, "not_found")
            return team, {"id": key, "editable": False, "assignable": False, "raw_message": raw}, None
        self._team(conn, actor, team["id"])
        roles = self.store._project_roles(conn, actor)
        row = self._originals(conn, actor, self._projects(conn, team), roles, key).fetchone()
        if row is None:
            raise StoreError(404, "not_found")
        editable = self._collaborative_source(conn, key)
        record = (row["container_kind"] in {"meeting", "chat"} and row["visibility"] == "project"
                  and not row["meeting_provider"])
        return team, {"id": key, "editable": editable, "assignable": editable or record, "record": row}, None

    def find_team(self, actor, key):
        with self.store.database.connect() as conn:
            team, _, _ = self._item(conn, actor, key)
            return team["id"]

    def detail(self, actor, key, *, include_content=True, group_view=False):
        with self.store.database.connect() as conn:
            team, current, item = self._item(conn, actor, key)
            archive = current.get("archive")
            if group_view and archive is None:
                record = current.get("record") or current.get("raw_message")
                if record is not None and record["group_archive_id"]:
                    archive = self.archives.metadata(conn, record["group_archive_id"])
            if archive is not None:
                return self.archives.detail(conn, actor, team, self.store._project_roles(conn, actor),
                                            self._item_tags(conn, actor, team), self._projects(conn, team), archive["id"],
                                            include_content=include_content)
            if "feishu_meeting" in current:
                return self._feishu_meeting_item(conn, team, self._item_tags(conn, actor, team),
                                                self._projects(conn, team), current["feishu_meeting"],
                                                include_content=include_content)
            if "raw_message" in current:
                return self._raw_message_item(conn, team, self._projects(conn, team),
                                              self._item_tags(conn, actor, team), current["raw_message"],
                                              include_content=include_content)
            if item is not None and key == item["id"]:
                return self._read_manual(conn, actor, team, current["id"], include_content=include_content)
            row = current["record"] if item is None else conn.execute(f"{SOURCE_FIELDS} WHERE s.id = ?", (key,)).fetchone()
            return self._original(conn, actor, team, self.store._project_roles(conn, actor),
                                  self._item_tags(conn, actor, team), self._projects(conn, team), row,
                                  include_content=include_content)

    @staticmethod
    def _audit(conn, actor, key, version, action, previous, scopes, request_id):
        conn.execute("INSERT INTO space_edits VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     (identifier(), key, version, actor["id"], action, json.dumps(previous),
                      json.dumps(scopes), request_id, time()))

    def _set_record_scopes(self, conn, actor, team, record, tags, request_id):
        key = record["id"]
        roles = self.store._project_roles(conn, actor)
        previous = (json.loads(record["record_scopes"]) if record["record_scopes"] is not None
                    else [record["project_id"]])
        scopes = self._select_scopes(conn, actor, team, tags)
        scopes.extend(project for project in previous if project not in roles)
        if set(scopes) == set(previous):
            return
        if not scopes:
            raise StoreError(422, "record_scope_required")
        conn.execute("""
            INSERT INTO space_record_scopes VALUES (?, ?) ON CONFLICT(source_id)
            DO UPDATE SET project_ids = excluded.project_ids
        """, (key, json.dumps(scopes)))
        conn.execute("INSERT INTO space_record_scope_edits VALUES (?, ?, ?, ?, ?, ?, ?)",
                     (identifier(), key, actor["id"], json.dumps(previous), json.dumps(scopes), request_id, time()))
        self.store.database.bump_revision(conn)

    def _adopt(self, conn, actor, key, team):
        source = self.store._source(conn, actor, key)
        conn.execute("""
            INSERT INTO space_items(id, team_id, author_id, title, file_name, digest, source_kind,
                                    project_ids, version, active_version, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, 'upload', ?, 1, 1, ?)
        """, (key, team["id"], source["imported_by"], source["name"], source["name"], source["digest"],
              json.dumps([source["project_id"]]), time()))
        conn.execute("INSERT INTO space_sources VALUES (?, ?, 1, ?)", (key, key, identifier()))
        self._snapshot(conn, key, actor)
        return conn.execute("SELECT * FROM space_items WHERE id = ?", (key,)).fetchone()

    @staticmethod
    def _snapshot(conn, item_id, actor, origin_draft_id=None):
        conn.execute("""INSERT OR IGNORE INTO space_item_revisions
            (item_id,version,title,file_name,digest,project_ids,actor_id,origin_draft_id,created_at)
            SELECT id,version,title,file_name,digest,project_ids,?,?,updated_at FROM space_items
            WHERE id=? AND version>0""", (actor['id'],origin_draft_id,item_id))

    def _queue(self, conn, actor, item_id, title, name, digest, scopes, request_id, *, action, previous,
               origin_draft_id=None):
        scopes=[project for project in scopes if not conn.execute(
            "SELECT 1 FROM team_projects WHERE project_id=? AND archived_at IS NOT NULL",(project,)).fetchone()]
        task_id = identifier()
        version = conn.execute("""
            UPDATE space_items SET title = ?, file_name = ?, digest = ?, project_ids = ?, updated_at = ?,
                                   version = version + 1, active_version = CASE WHEN ? = 0 THEN version + 1
                                                                                 ELSE active_version END
            WHERE id = ? RETURNING version
        """, (title, name, digest, json.dumps(scopes), time(), len(scopes), item_id)).fetchone()["version"]
        self._snapshot(conn,item_id,actor,origin_draft_id)
        conn.execute("""UPDATE space_revision_drafts SET status='superseded_by_newer_version',updated_at=?
            WHERE item_id=? AND status='draft'""",(time(),item_id))
        self._audit(conn, actor, item_id, version, action, previous, scopes, request_id)
        self._cancel_pending(conn,item_id,"space_revision_superseded",before_version=version)
        if set(previous)-set(scopes):
            self.store.database.bump_access_revision(conn)
        for project in scopes:
            source_id = identifier()
            conn.execute("INSERT INTO sources VALUES (?, ?, ?, ?, ?, 'project', ?, 'queued')",
                         (source_id, project, name, digest, source_id, actor["id"]))
            self.store.jobs.enqueue(conn, source_id, actor["id"], request_id)
            if action not in ("governance_apply", "rollback"):
                from harness.schedule.intake import enqueue_source
                enqueue_source(conn, source_id)
            conn.execute("INSERT INTO space_sources VALUES (?, ?, ?, ?)", (source_id, item_id, version, task_id))
        self.store.database.bump_revision(conn)
        return task_id

    @staticmethod
    def _cancel_pending(conn,item_id,reason,*,before_version=None):
        now = time()
        conn.execute("""UPDATE jobs SET status='failed',error=?,lease_token=NULL,lease_until=NULL
            WHERE status IN ('queued','running') AND source_id IN (
                SELECT source_id FROM space_sources WHERE item_id=? AND (? IS NULL OR version<?))""",
            (reason,item_id,before_version,before_version))
        conn.execute("""UPDATE sources SET status='failed' WHERE status='queued' AND id IN (
            SELECT x.source_id FROM space_sources x JOIN jobs j ON j.source_id=x.source_id
            WHERE x.item_id=? AND j.status='failed' AND j.error=?)""",(item_id,reason))
        conn.execute("""UPDATE write_intakes SET status='failed',error=?,lease_token=NULL,lease_until=NULL,completed_at=?
            WHERE status='queued' AND source_id IN (
                SELECT source_id FROM space_sources WHERE item_id=? AND (? IS NULL OR version<?))""",
            (reason,now,item_id,before_version,before_version))
        conn.execute("""UPDATE memory_extract_jobs SET status='skipped',error=?,completed_at=?
            WHERE status='queued' AND source_id IN (
                SELECT source_id FROM space_sources WHERE item_id=? AND (? IS NULL OR version<?))""",
            (reason,now,item_id,before_version,before_version))
        if before_version is None:
            conn.execute("""UPDATE space_revision_drafts SET status='superseded_by_newer_version',updated_at=?
                WHERE item_id=? AND status='draft'""", (now, item_id))

    @staticmethod
    def _file_name(title, *, upload=False):
        name = filename(title)
        if PurePosixPath(name).name != name:
            raise StoreError(422, "invalid_filename")
        ext = PurePosixPath(name).suffix.lower()
        if upload and ext not in {".md", ".markdown", ".txt", ".json"}:
            raise StoreError(422, "unsupported_source_type")
        return name if ext in {".md", ".markdown", ".txt", ".json"} else name + ".md"

    def _body_digest(self, name, content):
        if "\x00" in content:
            raise StoreError(422, "invalid_source_content")
        if PurePosixPath(name).suffix.lower() == ".json":
            try:
                json.loads(content)
            except (ValueError, RecursionError):
                raise StoreError(422, "invalid_source_json") from None
        try:
            raw = content.encode("utf-8")
        except UnicodeError:
            raise StoreError(422, "invalid_source_content") from None
        return self.store.blobs.put(raw)

    def create(self, actor, body, request_id, *, upload=False):
        title = _title(body.file_name if upload else body.title)
        name = self._file_name(title, upload=upload)
        key = identifier()
        task = key
        with self.store.database.connect(write=True) as conn:
            team = self._team(conn, actor, body.team_id)
            scopes = self._select_scopes(conn, actor, team, body.tags)
            digest = self._body_digest(name, body.content)
            conn.execute("""
                INSERT INTO space_items(id, team_id, author_id, title, file_name, digest, source_kind, project_ids, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, '[]', ?)
            """, (key, team["id"], actor["id"], title, name, digest, "upload" if upload else "manual", time()))
            task = self._queue(conn, actor, key, title, name, digest, scopes, request_id,
                               action="upload" if upload else "create", previous=[])
            if not scopes:
                task = key
            self._set_tags(conn, actor, team, key, body.personal_tags)
            return self._read_manual(conn, actor, team, key), task

    def _read_manual(self, conn, actor, team, key, *, include_content=True):
        item = conn.execute("""
            SELECT item.*, u.email FROM space_items item JOIN users u ON u.id = item.author_id WHERE item.id = ?
        """, (key,)).fetchone()
        return self._manual(conn, actor, team, self.store._project_roles(conn, actor),
                            self._item_tags(conn, actor, team), self._projects(conn, team), item,
                            content=include_content)

    def change(self, actor, key, operation, body, request_id):
        with self.store.database.connect(write=True) as conn:
            team, current, item = self._item(conn, actor, key)
            key = current["id"]
            if item is None and current["editable"] and (operation != "tags" or body.tags is not None):
                item = self._adopt(conn, actor, key, team)
            expected=getattr(body,"expected_revision",None)
            if item is not None and expected is not None and expected!=item["version"] and (
                operation!="tags" or body.tags is not None):
                unchanged = ((operation=="rename" and _title(body.title)==item["title"])
                    or (operation=="content" and _title(body.title)==item["title"] and body.content==self._read_text(item["digest"]))
                    or (operation=="tags" and sorted(body.tags)==sorted(current["tags"])))
                abandoned=False
                if operation in {"content","rename"} and expected==item["active_version"] and item["active_version"]>0 and self._failed_revision(conn,key,item["version"]):
                    last=conn.execute("SELECT actor_id FROM space_edits WHERE item_id=? AND version=? AND action!='delete'",(key,item["version"])).fetchone()
                    if last:
                        previous_actor=self.store.actor_by_id(conn,last["actor_id"])
                        previous_roles=self.store._project_roles(conn,previous_actor)
                        abandoned=not set(json.loads(item["project_ids"])) & previous_roles.keys()
                if not unchanged and not abandoned:
                    raise StoreError(409,"space_revision_conflict")
            if operation == "tags":
                if body.tags is not None:
                    if not current["assignable"]:
                        raise StoreError(403, "space_assignment_forbidden")
                    if item is None:
                        if "archive" in current:
                            if not set(current.get("originScopeTags", ())) <= set(body.tags):
                                raise StoreError(422, "original_project_scope_required")
                            roles = self.store._project_roles(conn, actor)
                            records = self._originals(conn, actor, self._projects(conn, team), roles, archive_id=key).fetchall()
                            for record in records:
                                self._set_record_scopes(conn, actor, team, record, body.tags, request_id)
                        else:
                            self._set_record_scopes(conn, actor, team, current["record"], body.tags, request_id)
                    else:
                        previous = json.loads(item["project_ids"])
                        roles = self.store._project_roles(conn, actor)
                        scopes = self._select_scopes(conn, actor, team, body.tags)
                        scopes.extend(project for project in previous if project not in roles)
                        if set(scopes) != set(previous):
                            self._queue(conn, actor, key, item["title"], item["file_name"], item["digest"], scopes, request_id,
                                        action="scope", previous=previous)
                if body.personal_tags is not None:
                    self._set_tags(conn, actor, team, key, body.personal_tags)
                    self.store.database.bump_revision(conn)
                    if "archive" in current:
                        # Once the user explicitly sets the stable document's tags,
                        # old per-message aliases must not resurrect a removed tag.
                        aliases = set(current["sourceIds"])
                        aliases.update(message["id"] for message in current["archiveMessages"])
                        conn.executemany("DELETE FROM space_item_tags WHERE team_id = ? AND user_id = ? AND item_id = ?",
                                         [(team["id"], actor["id"], alias) for alias in aliases])
                return
            if not current["editable"]:
                raise StoreError(403, "space_item_read_only")
            if operation == "delete":
                conn.execute("UPDATE space_items SET deleted_at = ? WHERE id = ?", (time(), key))
                self._audit(conn, actor, key, item["version"], "delete", json.loads(item["project_ids"]), [], request_id)
                self._cancel_pending(conn,key,"space_item_deleted")
                self.store.database.bump_access_revision(conn)
                return
            title = _title(body.title)
            content = self._read_text(item["digest"]) if operation == "rename" else body.content
            name = self._file_name(title)
            digest = self._body_digest(name, content)
            if (title, name, digest) != (item["title"], item["file_name"], item["digest"]) or self._failed_revision(conn,key,item["version"]):
                scopes = json.loads(item["project_ids"])
                self._queue(conn, actor, key, title, name, digest, scopes, request_id, action=operation, previous=scopes)
            return self._read_manual(conn, actor, team, key)

    def task(self, actor, task_id):
        with self.store.database.connect() as conn:
            rows = conn.execute("""
                SELECT x.item_id, x.version, s.status FROM space_sources x JOIN sources s ON s.id = x.source_id
                WHERE x.task_id = ?
            """, (task_id,)).fetchall()
            key = rows[0]["item_id"] if rows else task_id
            team, current, item = self._item(conn, actor, key)
            if item is None or not current["editable"]:
                raise StoreError(404, "not_found")
            if rows and rows[0]["version"] != item["version"]:
                raise StoreError(409, "space_revision_superseded")
            if any(row["status"] == "failed" for row in rows):
                raise StoreError(409, "space_ingestion_failed")
            item_view = self._read_manual(conn, actor, team, key)
            return item_view, item_view["ingestState"] == "ready"

    def tag_groups(self, actor, team_id):
        with self.store.database.connect() as conn:
            team = self._team(conn, actor, team_id)
            roles = self.store._project_roles(conn, actor)
            return {"team": [name for key, name in self._projects(conn, team).items() if name != COMMON and key in roles],
                    "personal": [row[0] for row in conn.execute("""
                        SELECT name FROM space_tags WHERE team_id = ? AND user_id = ? ORDER BY name
                    """, (team_id, actor["id"]))]}

    def revision(self, actor, team_id):
        with self.store.database.connect() as conn:
            self._team(conn, actor, team_id)
            return self.store.database.revision(conn)

    @staticmethod
    def _set_tags(conn, actor, team, key, tags):
        conn.execute("DELETE FROM space_item_tags WHERE team_id = ? AND user_id = ? AND item_id = ?",
                     (team["id"], actor["id"], key))
        for tag in dict.fromkeys(_label(value) for value in tags):
            conn.execute("INSERT OR IGNORE INTO space_tags VALUES (?, ?, ?)", (team["id"], actor["id"], tag))
            conn.execute("INSERT INTO space_item_tags VALUES (?, ?, ?, ?)", (team["id"], actor["id"], tag, key))

    def change_tag(self, actor, team_id, scope, operation, old=None, name=None):
        with self.store.database.connect(write=True) as conn:
            self._team(conn, actor, team_id)
            if scope != "personal":
                raise StoreError(403, "project_tags_managed_by_team")
            self.store.database.bump_revision(conn)
            params = (team_id, actor["id"])
            if operation == "create":
                tag = _label(name)
                conn.execute("INSERT OR IGNORE INTO space_tags VALUES (?, ?, ?)", (*params, tag))
                return tag
            if operation == "rename":
                tag = _label(name)
                conn.execute("INSERT OR IGNORE INTO space_tags VALUES (?, ?, ?)", (*params, tag))
                if tag == old:
                    return tag
                conn.execute("""
                    INSERT OR IGNORE INTO space_item_tags
                    SELECT team_id, user_id, ?, item_id FROM space_item_tags WHERE team_id = ? AND user_id = ? AND tag = ?
                """, (tag, *params, old))
            conn.execute("DELETE FROM space_tags WHERE team_id = ? AND user_id = ? AND name = ?", (*params, old))
