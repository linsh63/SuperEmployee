"""Read-only MemoryContextProvider bridging OperatingMemoryService into Chat QA memory_slot."""

from __future__ import annotations

from harness.backend.knowledge import iso_time
from harness.qa.memory_slot import MAX_MEMORY_ITEMS, MAX_MEMORY_TOTAL_CHARS, MemoryItem
from .service import OperatingMemoryService, _fts_match_expr


class OperatingMemoryProvider:
    """Implements MemoryContextProvider with strict scope, visibility, and snapshot enforcement."""

    def __init__(self, store, service: OperatingMemoryService | None = None):
        self.store = store
        self.service = service if service is not None else OperatingMemoryService(store)

    def fetch_context(
        self,
        actor: dict,
        project_ids: list[str],
        query: str,
        *,
        snapshot: tuple[int, float],
        role_ceiling: dict[str, str] | None = None,
    ) -> list[MemoryItem]:
        if not project_ids or not (query or "").strip():
            return []
        snap_revision, snap_at = snapshot
        terms = self.service._terms(query)
        expr = _fts_match_expr(terms)
        if not expr:
            return []

        items: list[MemoryItem] = []
        used_chars = 0
        seen_ids: set[str] = set()

        with self.store.database.connect() as connection:
            roles = self.store._effective_project_roles(connection, actor, role_ceiling=role_ceiling)
            authorized_projects = [pid for pid in dict.fromkeys(project_ids) if pid in roles]
            if not authorized_projects:
                return []

            # Collect FTS candidates across authorized locked projects only.
            proj_placeholders = ", ".join("?" for _ in authorized_projects)
            fts_rows = connection.execute(
                f"""
                SELECT item_id, item_kind, project_id, visibility
                FROM memory_fts
                WHERE memory_fts MATCH ? AND project_id IN ({proj_placeholders})
                ORDER BY CASE item_kind WHEN 'conflict' THEN 0 WHEN 'edge' THEN 1 ELSE 2 END, bm25(memory_fts) ASC
                LIMIT ?
                """,
                (expr, *authorized_projects, MAX_MEMORY_ITEMS * 8),
            ).fetchall()

            # Split into conflicts first (highest value over raw RAG), then approved states, then role memories.
            conflict_ids: list[str] = []
            edge_ids: list[str] = []
            role_ids: list[str] = []
            for row in fts_rows:
                role = roles.get(row["project_id"])
                if row["visibility"] not in self.service._allowed_visibilities(role):
                    continue
                if row["item_kind"] == "conflict":
                    conflict_ids.append(row["item_id"])
                elif row["item_kind"] == "edge":
                    edge_ids.append(row["item_id"])
                elif row["item_kind"] == "role":
                    role_ids.append(row["item_id"])

            # Also pull open conflicts linked to any matched edge (even if conflict summary used slightly different wording).
            if edge_ids:
                ep = ", ".join("?" for _ in edge_ids)
                linked = connection.execute(
                    f"""
                    SELECT id, project_id, visibility FROM memory_conflicts
                    WHERE status = 'open' AND (trigger_edge_id IN ({ep}) OR affected_edge_id IN ({ep}))
                    ORDER BY hop_distance ASC, created_at DESC
                    """,
                    (*edge_ids, *edge_ids),
                ).fetchall()
                for row in linked:
                    role = roles.get(row["project_id"])
                    if row["visibility"] in self.service._allowed_visibilities(role) and row["id"] not in conflict_ids:
                        conflict_ids.append(row["id"])

            # 1. Emit verified open conflicts (strictly checked against snapshot & live provenance ACL).
            for cid in conflict_ids:
                if len(items) >= MAX_MEMORY_ITEMS:
                    break
                crow = connection.execute(
                    "SELECT * FROM memory_conflicts WHERE id = ? AND status = 'open'",
                    (cid,),
                ).fetchone()
                if crow is None or crow["project_id"] not in authorized_projects or crow['created_at']>snap_at:
                    continue
                if crow["visibility"] not in self.service._allowed_visibilities(roles[crow["project_id"]]):
                    continue
                pair = self.service._conflict_visible(
                    connection, actor["id"], crow, snapshot_revision=snap_revision
                )
                if pair is None:
                    continue
                trigger_edge, _ = pair
                if (
                    trigger_edge['valid_at'] > snap_at
                    or (trigger_edge['invalid_at'] is not None and snap_at >= trigger_edge['invalid_at'])
                    or (trigger_edge['valid_until'] is not None and snap_at >= trigger_edge['valid_until'])
                ):
                    continue
                trig_sources = self.service._edge_sources_visible(
                    connection, actor["id"], trigger_edge, snapshot_revision=snap_revision
                )
                if not trig_sources:
                    continue
                source_ids = list(dict.fromkeys([*(s["source_id"] for s in trig_sources), crow["affected_source_id"]]))
                summary = crow["summary"][:240]
                if not summary or used_chars + len(summary) > MAX_MEMORY_TOTAL_CHARS:
                    continue
                item_id = f"conflict:{crow['id']}"
                if item_id in seen_ids:
                    continue
                seen_ids.add(item_id)
                used_chars += len(summary)
                items.append(
                    MemoryItem(
                        id=item_id,
                        scope_kind=trigger_edge["scope_kind"],
                        project_id=crow["project_id"],
                        category="conflict",
                        summary=summary,
                        source_ids=source_ids,
                        valid_from=iso_time(crow["created_at"]),
                    )
                )

            # 2. Emit verified active approved states valid at snapshot_at & snapshot_revision.
            for eid in edge_ids:
                if len(items) >= MAX_MEMORY_ITEMS:
                    break
                erow = connection.execute(
                    """
                    SELECT * FROM memory_edges
                    WHERE id = ? AND authority_status IN ('approved', 'superseded')
                      AND created_revision <= ?
                      AND (expired_revision IS NULL OR expired_revision > ?)
                    """,
                    (eid, snap_revision, snap_revision),
                ).fetchone()
                if erow is None or erow["project_id"] not in authorized_projects:
                    continue
                if erow["visibility"] not in self.service._allowed_visibilities(roles[erow["project_id"]]):
                    continue
                if erow["valid_at"] > snap_at:
                    continue
                if erow["invalid_at"] is not None and snap_at >= erow["invalid_at"]:
                    continue
                if erow["valid_until"] is not None and snap_at >= erow["valid_until"]:
                    continue
                sources = self.service._edge_sources_visible(
                    connection, actor["id"], erow, snapshot_revision=snap_revision
                )
                if not sources:
                    continue
                summary = erow["fact_text"][:240]
                if not summary or used_chars + len(summary) > MAX_MEMORY_TOTAL_CHARS:
                    continue
                item_id = f"edge:{erow['id']}"
                if item_id in seen_ids:
                    continue
                seen_ids.add(item_id)
                used_chars += len(summary)
                effective_end = min(
                    (ts for ts in (erow["invalid_at"], erow["valid_until"]) if ts is not None),
                    default=None,
                )
                items.append(
                    MemoryItem(
                        id=item_id,
                        scope_kind=erow["scope_kind"],
                        project_id=erow["project_id"],
                        category="state",
                        summary=summary,
                        source_ids=[s["source_id"] for s in sources],
                        valid_from=iso_time(erow["valid_at"]),
                        valid_to=iso_time(effective_end) if effective_end is not None else None,
                        confidence=erow["confidence"],
                    )
                )

            # 3. Emit verified active source-backed project role memories.
            for rid in role_ids:
                if len(items) >= MAX_MEMORY_ITEMS:
                    break
                rrow = connection.execute(
                    """
                    SELECT * FROM project_role_memories
                    WHERE id = ? AND status = 'active' AND expired_at IS NULL
                      AND created_revision <= ? AND created_at <= ?
                      AND (expired_revision IS NULL OR expired_revision > ?)
                    """,
                    (rid, snap_revision, snap_at, snap_revision),
                ).fetchone()
                if rrow is None or rrow["project_id"] not in authorized_projects:
                    continue
                if rrow["visibility"] not in self.service._allowed_visibilities(roles[rrow["project_id"]]):
                    continue
                sources = self.service._role_sources_visible(
                    connection, actor["id"], rrow, snapshot_revision=snap_revision
                )
                if not sources:
                    continue
                _, scope_kind = self.service._scope_partition(connection, rrow["project_id"])
                summary = f"项目职责（{rrow['domain_key']}）：{rrow['summary']}"[:240]
                if not summary or used_chars + len(summary) > MAX_MEMORY_TOTAL_CHARS:
                    continue
                item_id = f"role:{rrow['id']}"
                if item_id in seen_ids:
                    continue
                seen_ids.add(item_id)
                used_chars += len(summary)
                items.append(
                    MemoryItem(
                        id=item_id,
                        scope_kind=scope_kind,
                        project_id=rrow["project_id"],
                        category="state",
                        summary=summary,
                        source_ids=[s["source_id"] for s in sources],
                        valid_from=iso_time(rrow["created_at"]),
                        confidence=rrow["confidence"],
                    )
                )

        return items
