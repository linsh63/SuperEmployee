"""A stable group document is a permission-filtered view of immutable messages."""

from collections import defaultdict
import json

from harness.channels.base import digest


def register_archives(conn, room_id=None):
    for row in conn.execute("""
        SELECT DISTINCT team_id, app_id, tenant_id, chat_id FROM feishu_room_origins
        WHERE team_id IS NOT NULL AND (? IS NULL OR room_id = ?)
    """, (room_id, room_id)).fetchall():
        scope = tuple(row)
        conn.execute("INSERT OR IGNORE INTO feishu_group_archives VALUES (?, ?, ?, ?, ?)",
                     ("group_" + digest(scope)[:32], *scope))


class GroupArchives:
    def __init__(self, space):
        self.space = space

    @staticmethod
    def metadata(conn, key):
        return conn.execute("""
            SELECT archive.*, g.name FROM feishu_group_archives archive
            JOIN team_groups g ON g.id = archive.chat_id AND g.team_id = archive.team_id
            WHERE archive.id = ?
        """, (key,)).fetchone()

    def build(self, conn, actor, team, roles, labels, names, originals, raw_messages, *, include_content=True):
        groups = defaultdict(lambda: {"records": [], "raw": []})
        for row in originals:
            if row["group_archive_id"]:
                groups[row["group_archive_id"]]["records"].append(row)
        for row in raw_messages:
            if row["group_archive_id"]:
                groups[row["group_archive_id"]]["raw"].append(row)
        result = []
        for key, rows in groups.items():
            metadata = self.metadata(conn, key)
            if metadata is None or metadata["team_id"] != team["id"]:
                continue
            messages = {}
            visible_projects = set()
            origin_projects = set()
            personal = set(labels.get(key, []))
            for row in sorted(rows["records"], key=lambda row: (row["message_position"], row["segment_ordinal"], row["id"])):
                item = self.space._original(conn, actor, team, roles, labels, names, row, include_content=include_content)
                message = messages.setdefault(row["message_container_id"], {
                    "id": row["message_container_id"], **item["messageHeader"], "sourceIds": [],
                    "parts": [], "stamp": row["message_time"] or row["updated_at"], "position": row["message_position"],
                })
                message["parts"].append(item["content"])
                message["sourceIds"].append(row["id"])
                visible_projects.update(project for project in names if names[project] in item["tags"])
                origin_projects.add(row["project_id"])
                personal.update(labels.get(row["id"], []))
            for row in rows["raw"]:
                item = self.space._raw_message_item(conn, team, names, labels, row, include_content=include_content)
                message = messages.setdefault(row["id"], {"id": row["id"], **item["messageHeader"], "sourceIds": []})
                # The raw query has verified every original scope. Otherwise only
                # individually authorized source fragments above enter the document.
                message.update(parts=[item["content"]], stamp=row["recorded_at"], position=row["message_position"])
                visible_projects.update(project for project in json.loads(row["projects"]) if project in roles)
                personal.update(labels.get(row["id"], []))
            ordered = sorted(messages.values(), key=lambda message: (message["stamp"], message["position"], message["id"]))
            if not ordered:
                continue
            public = [{"id": message["id"], "author": message["author"], "sentAt": message["sentAt"],
                       "text": "\n\n".join(message["parts"]), "sourceIds": list(dict.fromkeys(message["sourceIds"]))}
                      for message in ordered]
            source_ids = list(dict.fromkeys(source for message in public for source in message["sourceIds"]))
            visible_projects &= roles.keys()
            item = self.space._payload(key, team, metadata["name"] + " · 群聊归档", "group_chat",
                "\n\n".join(message["text"] for message in public), "飞书群同步", names, {key: sorted(personal)},
                sorted(visible_projects), source_ids, max(message["stamp"] for message in ordered),
                "external_auto", "飞书群同步 · " + metadata["name"],
                assignable=bool(source_ids) and all(message["sourceIds"] for message in public), avatar_color="info")
            item["archiveMessages"] = public
            item["originScopeTags"] = [names[project] for project in sorted(origin_projects) if project in names]
            if len(item["originScopeTags"]) == 1:
                item["originScopeTag"] = item["originScopeTags"][0]
            result.append(item)
        return result

    def detail(self, conn, actor, team, roles, labels, names, key, *, include_content=True):
        originals = self.space._originals(conn, actor, names, roles, archive_id=key).fetchall()
        raw = self.space._raw_feishu_messages(conn, actor, team, roles, archive_id=key, include_projected=True).fetchall()
        items = self.build(conn, actor, team, roles, labels, names, originals, raw, include_content=include_content)
        return items[0] if items else None
