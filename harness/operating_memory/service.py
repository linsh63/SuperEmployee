"""Core bi-temporal operating memory, conflict propagation, and role attribution service."""

from __future__ import annotations

from datetime import datetime
from hashlib import sha256
import json
import math
import re
from threading import Lock
from time import time
from unicodedata import normalize

from harness.backend.knowledge import iso_time
from harness.backend.store import SHARED_PROJECT, StoreError, identifier
from harness.ingestion.schema import PROJECTION_ACCESS
from harness.schedule.intake import project_team
from .catalog import (
    DEPENDENCY_RELATIONS,
    ENTITY_LIFECYCLE_STATUSES,
    MEMBERSHIP_LOCATION_RELATIONS,
    PREDICATE_KINDS,
    chunk_ids_for_span,
    infer_predicate_kind,
    locate_quote_span,
    sync_entity_aliases,
    sync_entity_fts,
)


ENTITY_TYPES = frozenset({
    "policy", "resource", "location", "schedule", "metric",
    "deliverable", "person", "organization", "other",
})
ROLE_FACETS = frozenset({"role", "tasks", "workflow", "knowhow"})
CONFLICT_RESOLUTIONS = frozenset({"acknowledged", "resolved", "dismissed"})

_STOP_WORDS = frozenset("""
    请问 咱们 这边 一下 多少 怎么 什么 哪个 哪些 是否 可以 需要 目前 现在 根据 按照 关于 相关
    的 了 吗 呢 吧 是 在 有 和 与 及 等 您 你 我 他 就 于 即 为 从 以 将 中 啥
    a an the of to and or for is are was were be in on this that what which how please can would
""".split())
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")
_ALNUM_RUN = re.compile(r"[a-z0-9]+(?:[-_./][a-z0-9]+)*")


def normalize_key(value: str) -> str:
    return " ".join(normalize("NFKC", str(value or "")).casefold().split())


def canonical_digest(payload) -> str:
    return sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _collapse_ws(value: str) -> str:
    return " ".join(str(value or "").split())


def _quote_in_text(quote: str, text: str) -> bool:
    q = quote.strip()
    if not q or len(q) > 4000:
        return False
    if q in text:
        return True
    return _collapse_ws(q) in _collapse_ws(text)


def _fts_match_expr(terms: list[str]) -> str:
    cleaned = [t.replace('"', "").strip() for t in terms if t and t.replace('"', "").strip()]
    if not cleaned:
        return ""
    return " OR ".join(f'"{t}"' for t in dict.fromkeys(cleaned))


class OperatingMemoryService:
    """Native SQLite bi-temporal operating memory scoped by (team_id, project_id, visibility)."""

    def __init__(self, store, *, clock=time):
        self.store = store
        self.clock = clock
        from .resources import resources_for
        self._resources=resources_for(store)
        self._tokenizer = self._resources.tokenizer
        self._tokenizer_lock = self._resources.lock
        self._catalog = None

    @property
    def catalog(self):
        if self._catalog is None:
            from .catalog import CanonicalCatalog

            self._catalog = CanonicalCatalog(self.store, self, clock=self.clock)
        return self._catalog

    def _terms(self, text: str) -> list[str]:
        raw = normalize("NFKC", text or "").casefold()
        return self._resources.get_terms(raw,lambda:self._uncached_terms(raw))

    def _uncached_terms(self,raw):
        terms: list[str] = []
        with self._tokenizer_lock:
            if self._tokenizer is None:
                self._tokenizer=self._resources.tokenizer
            if self._tokenizer is None:
                try:
                    from jieba import Tokenizer

                    tok = Tokenizer()
                    tok.tmp_dir = str(self.store.database.path.parent)
                    tok.cache_file = "jieba.cache"
                    self._tokenizer = tok
                except Exception:
                    self._tokenizer = False
                self._resources.tokenizer=self._tokenizer
            tok = self._tokenizer
        if tok:
            for item in tok.cut_for_search(raw):
                token = item.strip()
                if token and any(ch.isalnum() for ch in token):
                    terms.append(token)
        else:
            for run in _CJK_RUN.findall(raw):
                if len(run) == 1:
                    terms.append(run)
                else:
                    terms.append(run)
                    terms.extend(run[i:i + 2] for i in range(len(run) - 1))
        for token in _ALNUM_RUN.findall(raw):
            terms.append(token)
        deduped = list(dict.fromkeys(terms))
        filtered = [t for t in deduped if t not in _STOP_WORDS]
        return filtered or deduped

    def _index_text(self, *parts: str) -> str:
        joined = " ".join(p for p in parts if p)
        return " ".join(self._terms(joined))

    def _fts_upsert(self, connection, item_id: str, item_kind: str, project_id: str, visibility: str, *parts: str):
        connection.execute("DELETE FROM memory_fts WHERE item_id = ? AND item_kind = ?", (item_id, item_kind))
        tokens = self._index_text(*parts)
        if tokens:
            connection.execute(
                "INSERT INTO memory_fts(item_id, item_kind, project_id, visibility, tokens) VALUES (?, ?, ?, ?, ?)",
                (item_id, item_kind, project_id, visibility, tokens),
            )

    def _fts_delete(self, connection, item_id: str, item_kind: str):
        connection.execute("DELETE FROM memory_fts WHERE item_id = ? AND item_kind = ?", (item_id, item_kind))

    @staticmethod
    def _scope_partition(connection, project_id: str) -> tuple[str, str]:
        team_id = project_team(connection, project_id) or ""
        if project_id == SHARED_PROJECT:
            return team_id, "team_shared"
        if team_id:
            shared = connection.execute(
                "SELECT 1 FROM teams WHERE id = ? AND shared_project_id = ?",
                (team_id, project_id),
            ).fetchone()
            if shared:
                return team_id, "team_shared"
        return team_id, "project"

    @staticmethod
    def _allowed_visibilities(role: str | None) -> tuple[str, ...]:
        if role == "owner":
            return ("project", "owners")
        if role == "member":
            return ("project",)
        return ()

    def _require_project_access(
        self,
        connection,
        actor: dict,
        project_id: str,
        *,
        visibility: str | None = None,
        owner_required: bool = False,
        role_ceiling: dict[str, str] | None = None,
    ) -> str:
        roles = self.store._effective_project_roles(connection, actor, role_ceiling=role_ceiling)
        role = roles.get(project_id)
        if role is None:
            raise StoreError(404, "not_found")
        if (owner_required or visibility == "owners") and role != "owner":
            raise StoreError(404, "not_found")
        return role

    @staticmethod
    def _source_visible(
        connection,
        actor_id: str,
        source_id: str,
        expected_digest: str,
        *,
        expected_project_id: str,
        expected_visibility: str,
        allow_project_in_owners: bool = True,
    ) -> bool:
        row = connection.execute(
            f"""
            SELECT s.project_id, s.visibility
            FROM sources AS s
            WHERE s.id = ? AND s.digest = ? AND s.status = 'ready' AND {PROJECTION_ACCESS}
            """,
            (source_id, expected_digest, actor_id),
        ).fetchone()
        if row is None or row["project_id"] != expected_project_id:
            return False
        if expected_visibility == "project":
            return row["visibility"] == "project"
        if allow_project_in_owners:
            return row["visibility"] in ("owners", "project")
        return row["visibility"] == "owners"

    @staticmethod
    def _source_live_system(connection, source_id: str, expected_digest: str, expected_project_id: str) -> bool:
        """System-level liveness check (ignores per-user role, checks recall/retire/Space active version)."""
        row = connection.execute(
            """
            SELECT s.id FROM sources AS s
            WHERE s.id = ? AND s.digest = ? AND s.status = 'ready' AND s.project_id = ?
              AND NOT EXISTS (SELECT 1 FROM knowledge_publications p JOIN schedule_review_disputes d
                              ON d.version_id=p.version_id WHERE p.source_id=s.id)
              AND NOT EXISTS (SELECT 1 FROM feishu_recalled_sources r WHERE r.source_id = s.id)
              AND NOT EXISTS (
                  SELECT 1 FROM source_projections p
                  JOIN segments g ON g.id = p.segment_id
                  WHERE p.source_id = s.id AND (
                      p.retired = 1
                      OR EXISTS (SELECT 1 FROM feishu_recalled_containers rc WHERE rc.container_id = g.container_id)
                  )
              )
              AND NOT EXISTS (
                  SELECT 1 FROM space_sources sx JOIN space_items item ON item.id = sx.item_id
                  WHERE sx.source_id = s.id AND (
                      item.deleted_at IS NOT NULL OR sx.version != item.active_version
                  )
              )
            """,
            (source_id, expected_digest, expected_project_id),
        ).fetchone()
        return row is not None

    def _edge_sources_visible(
        self,
        connection,
        actor_id: str,
        edge_row,
        *,
        snapshot_revision: int | None = None,
    ) -> list[dict] | None:
        if snapshot_revision is not None and edge_row["created_revision"] > snapshot_revision:
            return None
        rows = connection.execute(
            """
            SELECT source_id, source_digest, quote, recorded_at, chunk_ids_json, char_start, char_end
            FROM memory_edge_sources WHERE edge_id = ? ORDER BY recorded_at ASC, source_id ASC
            """,
            (edge_row["id"],),
        ).fetchall()
        if not rows:
            return None
        verified = []
        for src in rows:
            if not self._source_visible(
                connection,
                actor_id,
                src["source_id"],
                src["source_digest"],
                expected_project_id=edge_row["project_id"],
                expected_visibility=edge_row["visibility"],
            ):
                return None
            verified.append(dict(src))
        return verified

    def _edge_live_system(self, connection, edge_row) -> list[dict]:
        rows = connection.execute(
            """
            SELECT source_id, source_digest, quote, recorded_at, chunk_ids_json, char_start, char_end
            FROM memory_edge_sources WHERE edge_id = ? ORDER BY recorded_at ASC, source_id ASC
            """,
            (edge_row["id"],),
        ).fetchall()
        if not rows:
            return []
        for src in rows:
            if not self._source_live_system(connection, src["source_id"], src["source_digest"], edge_row["project_id"]):
                return []
        return [dict(src) for src in rows]

    def _role_sources_visible(
        self,
        connection,
        actor_id: str,
        role_row,
        *,
        snapshot_revision: int | None = None,
    ) -> list[dict] | None:
        if snapshot_revision is not None and role_row["created_revision"] > snapshot_revision:
            return None
        rows = connection.execute(
            "SELECT source_id, source_digest, quote, recorded_at FROM project_role_memory_sources WHERE role_memory_id = ? ORDER BY recorded_at ASC, source_id ASC",
            (role_row["id"],),
        ).fetchall()
        if not rows:
            return [] if role_row["origin"] == "user_corrected" else None
        verified = []
        for src in rows:
            if not self._source_visible(
                connection,
                actor_id,
                src["source_id"],
                src["source_digest"],
                expected_project_id=role_row["project_id"],
                expected_visibility=role_row["visibility"],
            ):
                return None
            verified.append(dict(src))
        return verified

    def _conflict_visible(
        self,
        connection,
        actor_id: str,
        conflict_row,
        *,
        snapshot_revision: int | None = None,
    ) -> tuple[dict, dict] | None:
        if snapshot_revision is not None and conflict_row["created_revision"] > snapshot_revision:
            return None
        if not self._source_visible(
            connection,
            actor_id,
            conflict_row["affected_source_id"],
            conflict_row["affected_source_digest"],
            expected_project_id=conflict_row["project_id"],
            expected_visibility=conflict_row["visibility"],
        ):
            return None
        trigger = connection.execute("SELECT * FROM memory_edges WHERE id = ?", (conflict_row["trigger_edge_id"],)).fetchone()
        affected = connection.execute("SELECT * FROM memory_edges WHERE id = ?", (conflict_row["affected_edge_id"],)).fetchone()
        if trigger is None or affected is None:
            return None
        if trigger["visibility"] != conflict_row["visibility"] or affected["visibility"] != conflict_row["visibility"]:
            return None
        if self._edge_sources_visible(connection, actor_id, trigger, snapshot_revision=snapshot_revision) is None:
            return None
        if self._edge_sources_visible(connection, actor_id, affected, snapshot_revision=snapshot_revision) is None:
            return None
        return dict(trigger), dict(affected)

    def _collect_provenance(self, connection, source: dict, quote: str) -> list[tuple[str, str, str]]:
        """Collect primary source plus transitive upstream review origins/dependencies."""
        items: list[tuple[str, str, str]] = [(source["id"], source["digest"], quote)]
        seen = {source["id"]}
        pub = connection.execute(
            "SELECT review_id, origin_source_id, origin_digest FROM schedule_review_publications WHERE source_id = ?",
            (source["id"],),
        ).fetchone()
        if pub:
            origin_id = pub["origin_source_id"]
            if origin_id not in seen:
                seen.add(origin_id)
                rev_row = connection.execute("SELECT quote FROM schedule_reviews WHERE id = ?", (pub["review_id"],)).fetchone()
                origin_quote = rev_row["quote"] if rev_row and rev_row["quote"] else quote
                items.append((origin_id, pub["origin_digest"], origin_quote))
            for dep in connection.execute(
                "SELECT source_id, source_digest FROM schedule_review_dependencies WHERE review_id = ?",
                (pub["review_id"],),
            ).fetchall():
                if dep["source_id"] not in seen:
                    seen.add(dep["source_id"])
                    ev_row = connection.execute(
                        "SELECT quote FROM schedule_review_evidence WHERE review_id = ? AND source_id = ? LIMIT 1",
                        (pub["review_id"], dep["source_id"]),
                    ).fetchone()
                    items.append((dep["source_id"], dep["source_digest"], ev_row["quote"] if ev_row else ""))
        return items

    @staticmethod
    def _parse_valid_until(value, effective_valid_at: float) -> float | None:
        if value is None or value == "":
            return None
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            parsed = float(value)
        elif isinstance(value, str):
            try:
                dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
                if dt.utcoffset() is None:
                    raise ValueError("timezone_required")
                parsed = dt.timestamp()
            except ValueError as exc:
                raise StoreError(422, "invalid_memory_validity_window") from exc
        else:
            raise StoreError(422, "invalid_memory_validity_window")
        if not math.isfinite(parsed) or parsed <= effective_valid_at:
            raise StoreError(422, "invalid_memory_validity_window")
        return parsed

    def _source_text_for_chunks(self, connection, source_id: str, source_digest: str, primary_source_id: str, primary_raw_text: str) -> str:
        fts_row = connection.execute("SELECT body FROM source_fts WHERE source_id = ?", (source_id,)).fetchone()
        if fts_row is not None and fts_row["body"]:
            return fts_row["body"]
        if source_id == primary_source_id:
            return primary_raw_text
        try:
            return self.store.blobs.path(source_digest).read_text(encoding="utf-8")
        except OSError:
            return ""

    def _insert_edge_source(
        self,
        connection,
        edge_id: str,
        sid: str,
        sdig: str,
        quote: str,
        now: float,
        *,
        primary_source_id: str,
        primary_raw_text: str,
    ) -> None:
        text = self._source_text_for_chunks(connection, sid, sdig, primary_source_id, primary_raw_text) if quote else ""
        span = locate_quote_span(text, quote) if text and quote else None
        chunk_ids = chunk_ids_for_span(connection, sid, span)
        connection.execute(
            """
            INSERT OR IGNORE INTO memory_edge_sources (
                edge_id, source_id, source_digest, quote, recorded_at,
                chunk_ids_json, char_start, char_end
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                edge_id,
                sid,
                sdig,
                quote,
                now,
                json.dumps(chunk_ids, ensure_ascii=False),
                span[0] if span else None,
                span[1] if span else None,
            ),
        )

    def _refresh_dependency_state(self, connection, affected_edge_id: str, now: float) -> None:
        """Recompute dependency_state from remaining open live dependency_impact conflicts."""
        edge = connection.execute(
            "SELECT id, expired_at FROM memory_edges WHERE id = ?",
            (affected_edge_id,),
        ).fetchone()
        if edge is None or edge["expired_at"] is not None:
            return
        remaining = connection.execute(
            """
            SELECT c.trigger_edge_id, c.summary, trig.expired_at AS trig_expired_at,
                   trig.valid_until AS trig_valid_until
            FROM memory_conflicts AS c
            JOIN memory_edges AS trig ON trig.id = c.trigger_edge_id
            WHERE c.affected_edge_id = ? AND c.conflict_kind = 'dependency_impact'
              AND c.status = 'open'
            ORDER BY c.created_at DESC, c.id DESC
            """,
            (affected_edge_id,),
        ).fetchall()
        active_trigger = None
        for cand in remaining:
            if cand["trig_expired_at"] is not None:
                continue
            if cand["trig_valid_until"] is not None and cand["trig_valid_until"] <= now:
                continue
            trig_row = connection.execute("SELECT * FROM memory_edges WHERE id = ?", (cand["trigger_edge_id"],)).fetchone()
            if trig_row is not None and self._edge_live_system(connection, trig_row):
                active_trigger = cand
                break
        if active_trigger is not None:
            connection.execute(
                """
                UPDATE memory_edges
                SET dependency_state = 'stale_recheck', stale_reason = ?, stale_by_edge_id = ?
                WHERE id = ?
                """,
                (active_trigger["summary"], active_trigger["trigger_edge_id"], affected_edge_id),
            )
        else:
            connection.execute(
                """
                UPDATE memory_edges
                SET dependency_state = 'clean', stale_reason = NULL, stale_by_edge_id = NULL
                WHERE id = ?
                """,
                (affected_edge_id,),
            )

    def _upsert_entity(
        self,
        connection,
        *,
        team_id: str,
        project_id: str,
        visibility: str,
        scope_kind: str,
        name: str,
        entity_type: str = "other",
        aliases: list[str] | None = None,
        description: str | None = None,
        canonical_rule_key: str | None = None,
        entity_id: str | None = None,
        now: float,
    ) -> dict:
        clean_name = _collapse_ws(name)
        if not clean_name or len(clean_name) > 120:
            raise StoreError(422, "invalid_memory_entity")
        etype = entity_type if entity_type in ENTITY_TYPES else "other"
        clean_desc = _collapse_ws(description or "")[:300]
        clean_rule_key = (canonical_rule_key or "").strip()[:120] or None
        key = normalize_key(clean_name)
        existing = None
        if entity_id:
            # Explicit canonical reuse strictly fenced inside the exact (team_id, project_id, visibility) partition.
            existing = connection.execute(
                """
                SELECT * FROM memory_entities
                WHERE id = ? AND team_id = ? AND project_id = ? AND visibility = ?
                """,
                (entity_id, team_id, project_id, visibility),
            ).fetchone()
        if existing is None:
            existing = connection.execute(
                """
                SELECT * FROM memory_entities
                WHERE team_id = ? AND project_id = ? AND visibility = ? AND canonical_key = ?
                """,
                (team_id, project_id, visibility, key),
            ).fetchone()
        incoming_aliases = [_collapse_ws(a) for a in (aliases or []) if _collapse_ws(a) and _collapse_ws(a) != clean_name]
        if existing is None:
            # O(log N) indexed alias lookup strictly within the exact same (team_id, project_id, visibility) partition.
            incoming_keys = sorted({k for k in (key, *(normalize_key(a) for a in incoming_aliases)) if k})
            if incoming_keys:
                ph = ", ".join("?" for _ in incoming_keys)
                match_ids = [
                    r["entity_id"]
                    for r in connection.execute(
                        f"""
                        SELECT DISTINCT entity_id FROM memory_entity_aliases
                        WHERE team_id = ? AND project_id = ? AND visibility = ?
                          AND alias_key IN ({ph})
                        """,
                        (team_id, project_id, visibility, *incoming_keys),
                    ).fetchall()
                ]
                if len(match_ids) == 1:
                    existing = connection.execute(
                        "SELECT * FROM memory_entities WHERE id = ?",
                        (match_ids[0],),
                    ).fetchone()
        if existing is not None:
            extra_aliases = [clean_name, *incoming_aliases] if clean_name != existing["name"] else incoming_aliases
            current_aliases = json.loads(existing["aliases_json"])
            merged = list(dict.fromkeys([*current_aliases, *(a for a in extra_aliases if a != existing["name"])]))[:20]
            next_desc = clean_desc or (existing["description"] or "")
            next_rule_key = clean_rule_key or existing["canonical_rule_key"]
            if (
                merged != current_aliases
                or next_desc != (existing["description"] or "")
                or next_rule_key != existing["canonical_rule_key"]
            ):
                connection.execute(
                    """
                    UPDATE memory_entities
                    SET aliases_json = ?, description = ?, canonical_rule_key = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (json.dumps(merged, ensure_ascii=False), next_desc, next_rule_key, now, existing["id"]),
                )
                existing = connection.execute("SELECT * FROM memory_entities WHERE id = ?", (existing["id"],)).fetchone()
            sync_entity_aliases(connection, existing, now=now)
            sync_entity_fts(connection, existing["id"], terms_fn=self._terms)
            return dict(existing)
        eid = identifier()
        connection.execute(
            """
            INSERT INTO memory_entities (
                id, team_id, project_id, visibility, scope_kind,
                canonical_key, name, entity_type, aliases_json,
                description, canonical_rule_key, lifecycle_status,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)
            """,
            (
                eid, team_id, project_id, visibility, scope_kind,
                key, clean_name, etype, json.dumps(incoming_aliases[:20], ensure_ascii=False),
                clean_desc, clean_rule_key, now, now,
            ),
        )
        created = connection.execute("SELECT * FROM memory_entities WHERE id = ?", (eid,)).fetchone()
        sync_entity_aliases(connection, created, now=now)
        sync_entity_fts(connection, eid, terms_fn=self._terms)
        return dict(created)

    def set_entity_lifecycle(
        self,
        actor: dict,
        project_id: str,
        entity_id: str,
        *,
        lifecycle_status: str,
        description: str | None = None,
    ) -> dict:
        if lifecycle_status not in ENTITY_LIFECYCLE_STATUSES:
            raise StoreError(422, "invalid_memory_lifecycle_status")
        with self.store.database.connect(write=True) as connection:
            row = connection.execute(
                "SELECT * FROM memory_entities WHERE id = ? AND project_id = ?",
                (entity_id, project_id),
            ).fetchone()
            if row is None:
                raise StoreError(404, "not_found")
            self._require_project_access(connection, actor, project_id, visibility=row["visibility"], owner_required=True)
            now = self.clock()
            next_desc = _collapse_ws(description)[:300] if description is not None else (row["description"] or "")
            connection.execute(
                """
                UPDATE memory_entities
                SET lifecycle_status = ?, description = ?, updated_at = ?
                WHERE id = ?
                """,
                (lifecycle_status, next_desc, now, entity_id),
            )
            self.store.database.bump_revision(connection)
            updated = connection.execute("SELECT * FROM memory_entities WHERE id = ?", (entity_id,)).fetchone()
            sync_entity_fts(connection, entity_id, terms_fn=self._terms)
            return {
                "id": updated["id"],
                "project_id": updated["project_id"],
                "visibility": updated["visibility"],
                "name": updated["name"],
                "description": updated["description"],
                "lifecycle_status": updated["lifecycle_status"],
                "canonical_rule_key": updated["canonical_rule_key"],
            }

    def record_assertions_in_transaction(
        self,
        connection,
        actor: dict,
        project_id: str,
        source_id: str,
        assertions: list[dict],
        *,
        visibility: str | None = None,
        trigger_review_id: str | None = None,
        trigger_version_id: str | None = None,
        valid_at: float | None = None,
    ) -> dict:
        source = self.store._source(connection, actor, source_id)
        if source["status"] != "ready" or source["project_id"] != project_id:
            raise StoreError(404, "not_found")
        target_visibility = visibility or source["visibility"]
        if target_visibility not in ("project", "owners"):
            raise StoreError(422, "invalid_memory_visibility")
        # Never downgrade owners-only evidence into project-visible memory.
        if source["visibility"] == "owners" and target_visibility == "project":
            raise StoreError(422, "memory_visibility_downgrade")
        self._require_project_access(connection, actor, project_id, visibility=target_visibility,owner_required=True)

        team_id, scope_kind = self._scope_partition(connection, project_id)
        raw_text = self.store.blobs.path(source["digest"]).read_text(encoding="utf-8")
        is_unclassified_chat = connection.execute(
            "SELECT 1 FROM unclassified_chat_sources WHERE source_id = ?",
            (source_id,),
        ).fetchone() is not None
        is_unapproved_proposal = connection.execute(
            """
            SELECT 1 FROM segment_change_evidence
            WHERE source_id = ? AND kind IN ('proposal', 'suspected_rule_change', 'reported_decision')
            """,
            (source_id,),
        ).fetchone() is not None
        now = self.clock()
        effective_valid_at = float(valid_at) if valid_at is not None else now
        revision = self.store.database.bump_revision(connection)

        created_edges: list[str] = []
        deduped_edges: list[str] = []
        superseded_edges: list[str] = []
        created_conflicts: list[str] = []

        for raw in assertions:
            if not isinstance(raw, dict):
                raise StoreError(422, "invalid_memory_assertion")
            operation = str(raw.get("operation") or "upsert")
            if operation not in ("upsert", "keep_unchanged"):
                raise StoreError(422, "invalid_memory_operation")
            if operation == "keep_unchanged":
                continue
            subject_name = _collapse_ws(raw.get("subject") or "")
            relation = normalize_key(raw.get("relation") or "")
            predicate_kind = infer_predicate_kind(relation, raw.get("predicate_kind"))
            value_text = _collapse_ws(raw.get("value") or "")
            condition_text = _collapse_ws(raw.get("condition") or "")
            condition_key = normalize_key(condition_text)
            fact_text = _collapse_ws(raw.get("fact") or "")
            quote = (raw.get("quote") or "").strip()
            object_name = _collapse_ws(raw.get("object") or "") or None
            entity_type = str(raw.get("subject_type") or "other")
            object_type = str(raw.get("object_type") or "other")
            subject_description = raw.get("subject_description")
            rule_key = raw.get("rule_key")
            edge_valid_until = self._parse_valid_until(raw.get("valid_until"), effective_valid_at)
            confidence = float(raw.get("confidence", 0.8))
            if not (0.0 <= confidence <= 1.0):
                raise StoreError(422, "invalid_memory_confidence")
            if not subject_name or not relation or len(relation) > 80 or not value_text:
                raise StoreError(422, "invalid_memory_assertion")
            if not fact_text:
                cond_suffix = f"（{condition_text}）" if condition_text else ""
                fact_text = f"{subject_name}：{value_text}{cond_suffix}"
            if len(fact_text) > 240:
                fact_text = fact_text[:239] + "…"
            if not _quote_in_text(quote, raw_text):
                raise StoreError(422, "invalid_memory_quote")

            authority = str(raw.get("authority_status") or "approved")
            if authority not in ("proposed", "approved"):
                raise StoreError(422, "invalid_memory_authority")
            verified_publication = connection.execute('''SELECT 1 FROM schedule_review_publications p
                JOIN schedule_reviews r ON r.id=p.review_id WHERE p.source_id=? AND r.status='approved'
                AND (? IS NULL OR r.id=?) AND (? IS NULL OR r.version_id=?)''',
                (source_id,trigger_review_id,trigger_review_id,trigger_version_id,trigger_version_id)).fetchone()
            if (is_unclassified_chat or is_unapproved_proposal) and not verified_publication:
                authority = "proposed"

            provenance = self._collect_provenance(connection, source, quote)

            # Optional partition-isolated semantic reconciliation hints (always re-verified inside this transaction!).
            raw_rec_action = raw.get("reconcile_action")
            reconcile_action = (
                str(raw_rec_action)
                if raw_rec_action in ("add", "equivalent", "scoped_coexist", "supersede")
                else None
            )
            raw_target_ids = list(
                dict.fromkeys(str(eid).strip() for eid in (raw.get("reconcile_target_edge_ids") or ()) if str(eid).strip())
            )
            reconcile_evaluated_ids = {
                str(eid).strip() for eid in (raw.get("reconcile_evaluated_edge_ids") or ()) if str(eid).strip()
            }
            verified_reconcile_targets: list[tuple[dict, list[dict]]] = []
            if reconcile_action and raw_target_ids:
                tph = ", ".join("?" for _ in raw_target_ids)
                target_rows = connection.execute(
                    f"""
                    SELECT * FROM memory_edges
                    WHERE id IN ({tph})
                      AND team_id = ? AND project_id = ? AND visibility = ?
                      AND authority_status IN ('approved', 'proposed')
                      AND expired_at IS NULL
                      AND (valid_until IS NULL OR valid_until > ?)
                    """,
                    (*raw_target_ids, team_id, project_id, target_visibility, effective_valid_at),
                ).fetchall()
                by_tid = {r["id"]: r for r in target_rows}
                for tid in raw_target_ids:
                    trow = by_tid.get(tid)
                    if trow is None:
                        continue
                    tsrc = self._edge_live_system(connection, trow)
                    if tsrc:
                        verified_reconcile_targets.append((dict(trow), tsrc))

            # Semantic equivalence short-circuit: merge provenance onto verified same-partition edge with 0 orphan entities.
            if reconcile_action == "equivalent" and verified_reconcile_targets:
                matched_equiv = next(
                    (te for te, _ in verified_reconcile_targets if te["authority_status"] == authority),
                    None,
                )
                if matched_equiv is not None:
                    for sid, sdig, q in provenance:
                        self._insert_edge_source(
                            connection, matched_equiv["id"], sid, sdig, q, now,
                            primary_source_id=source_id, primary_raw_text=raw_text,
                        )
                    self._upsert_entity(
                        connection,
                        team_id=team_id,
                        project_id=project_id,
                        visibility=target_visibility,
                        scope_kind=scope_kind,
                        name=subject_name,
                        entity_type=entity_type,
                        aliases=[*(raw.get("subject_aliases") or []), subject_name],
                        entity_id=matched_equiv["subject_entity_id"],
                        now=now,
                    )
                    sync_entity_fts(connection, matched_equiv["subject_entity_id"], terms_fn=self._terms)
                    deduped_edges.append(matched_equiv["id"])
                    continue

            subject_ent = self._upsert_entity(
                connection,
                team_id=team_id,
                project_id=project_id,
                visibility=target_visibility,
                scope_kind=scope_kind,
                name=subject_name,
                entity_type=entity_type,
                aliases=raw.get("subject_aliases"),
                description=subject_description,
                canonical_rule_key=rule_key,
                entity_id=raw.get("subject_entity_id"),
                now=now,
            )
            object_ent = None
            if object_name:
                object_ent = self._upsert_entity(
                    connection,
                    team_id=team_id,
                    project_id=project_id,
                    visibility=target_visibility,
                    scope_kind=scope_kind,
                    name=object_name,
                    entity_type=object_type,
                    entity_id=raw.get("object_entity_id"),
                    now=now,
                )

            digest_parts = [
                relation,
                normalize_key(value_text),
                condition_key,
                object_ent["canonical_key"] if object_ent else None,
            ]
            if edge_valid_until is not None:
                digest_parts.append(round(edge_valid_until, 3))
            digest = canonical_digest(digest_parts)

            existing_same = connection.execute(
                """
                SELECT * FROM memory_edges
                WHERE team_id = ? AND project_id = ? AND visibility = ?
                  AND subject_entity_id = ? AND relation = ? AND authority_status = ?
                  AND content_digest = ? AND expired_at IS NULL
                """,
                (team_id, project_id, target_visibility, subject_ent["id"], relation, authority, digest),
            ).fetchone()
            if existing_same is not None:
                for sid, sdig, q in provenance:
                    self._insert_edge_source(
                        connection, existing_same["id"], sid, sdig, q, now,
                        primary_source_id=source_id, primary_raw_text=raw_text,
                    )
                deduped_edges.append(existing_same["id"])
                continue

            # Find live active edges on the same semantic slot within the exact same partition.
            if predicate_kind == "depends_on" and object_ent is not None:
                prior_rows = connection.execute(
                    """
                    SELECT * FROM memory_edges
                    WHERE team_id = ? AND project_id = ? AND visibility = ?
                      AND subject_entity_id = ? AND predicate_kind = 'depends_on'
                      AND object_entity_id = ?
                      AND authority_status IN ('approved', 'proposed') AND expired_at IS NULL
                      AND (valid_until IS NULL OR valid_until > ?)
                    ORDER BY valid_at DESC, created_at DESC, id DESC
                    """,
                    (team_id, project_id, target_visibility, subject_ent["id"], object_ent["id"], effective_valid_at),
                ).fetchall()
            elif predicate_kind == "membership_or_location":
                prior_rows = connection.execute(
                    """
                    SELECT * FROM memory_edges
                    WHERE team_id = ? AND project_id = ? AND visibility = ?
                      AND subject_entity_id = ? AND relation = ?
                      AND COALESCE(object_entity_id, '') = COALESCE(?, '')
                      AND authority_status IN ('approved', 'proposed') AND expired_at IS NULL
                      AND (valid_until IS NULL OR valid_until > ?)
                    ORDER BY valid_at DESC, created_at DESC, id DESC
                    """,
                    (
                        team_id, project_id, target_visibility, subject_ent["id"], relation,
                        object_ent["id"] if object_ent else None, effective_valid_at,
                    ),
                ).fetchall()
            else:
                prior_rows = connection.execute(
                    """
                    SELECT * FROM memory_edges
                    WHERE team_id = ? AND project_id = ? AND visibility = ?
                      AND subject_entity_id = ? AND predicate_kind = ?
                      AND (relation = ? OR (? IS NOT NULL AND rule_key = ?))
                      AND authority_status IN ('approved', 'proposed') AND expired_at IS NULL
                      AND (valid_until IS NULL OR valid_until > ?)
                    ORDER BY valid_at DESC, created_at DESC, id DESC
                    """,
                    (
                        team_id, project_id, target_visibility, subject_ent["id"], predicate_kind,
                        relation, rule_key, rule_key, effective_valid_at,
                    ),
                ).fetchall()

            live_priors: list[tuple[dict, list[dict]]] = []
            for prow in prior_rows:
                psrc = self._edge_live_system(connection, prow)
                if psrc:
                    live_priors.append((dict(prow), psrc))

            supersedes_id = None
            edges_to_supersede: list[tuple[dict, list[dict], str]] = []
            pending_contradictions: list[tuple[dict, list[dict]]] = []
            seen_superseded_ids: set[str] = set()
            seen_pending_ids: set[str] = set()

            exempt_edge_ids: set[str] = set()
            if reconcile_action == "scoped_coexist":
                exempt_edge_ids = {te["id"] for te, _ in verified_reconcile_targets} | reconcile_evaluated_ids
            elif reconcile_action == "add":
                exempt_edge_ids = set(reconcile_evaluated_ids)
            elif reconcile_action == "equivalent":
                # Proposed assertion semantically matching an approved rule should not emit a bogus contradiction.
                exempt_edge_ids = {te["id"] for te, _ in verified_reconcile_targets}

            if authority == "approved":
                if reconcile_action == "supersede":
                    for old_edge, old_sources in verified_reconcile_targets:
                        if old_edge["id"] in seen_superseded_ids:
                            continue
                        old_cond_key = old_edge["condition_key"] or normalize_key(old_edge["condition_text"])
                        same_val = normalize_key(old_edge["value_text"]) == normalize_key(value_text)
                        diff_cond = old_cond_key != condition_key
                        ckind = "condition_conflict" if (same_val and diff_cond) else "direct_override"
                        edges_to_supersede.append((old_edge, old_sources, ckind))
                        seen_superseded_ids.add(old_edge["id"])
                        if supersedes_id is None and old_edge["authority_status"] == "approved":
                            supersedes_id = old_edge["id"]
                for old_edge, old_sources in live_priors:
                    if old_edge["id"] in seen_superseded_ids or old_edge["id"] in exempt_edge_ids:
                        continue
                    old_cond_key = old_edge["condition_key"] or normalize_key(old_edge["condition_text"])
                    same_val = normalize_key(old_edge["value_text"]) == normalize_key(value_text)
                    diff_cond = old_cond_key != condition_key
                    # Condition-scope isolation: parallel scoped clauses with distinct non-empty
                    # conditions and distinct values coexist without collateral invalidation.
                    if old_cond_key and condition_key and diff_cond and not same_val:
                        continue
                    ckind = "condition_conflict" if (same_val and diff_cond) else "direct_override"
                    edges_to_supersede.append((old_edge, old_sources, ckind))
                    seen_superseded_ids.add(old_edge["id"])
                    if supersedes_id is None and old_edge["authority_status"] == "approved":
                        supersedes_id = old_edge["id"]
            else:
                # Proposed edge MUST NEVER invalidate an approved edge.
                if reconcile_action == "supersede":
                    for old_edge, old_sources in verified_reconcile_targets:
                        if old_edge["authority_status"] == "approved" and old_edge["id"] not in seen_pending_ids:
                            pending_contradictions.append((old_edge, old_sources))
                            seen_pending_ids.add(old_edge["id"])
                for old_edge, old_sources in live_priors:
                    if old_edge["id"] in seen_pending_ids or old_edge["id"] in exempt_edge_ids:
                        continue
                    old_cond_key = old_edge["condition_key"] or normalize_key(old_edge["condition_text"])
                    same_val = normalize_key(old_edge["value_text"]) == normalize_key(value_text)
                    diff_cond = old_cond_key != condition_key
                    if same_val and not diff_cond:
                        continue
                    if old_cond_key and condition_key and diff_cond and not same_val:
                        continue
                    if old_edge["authority_status"] == "approved":
                        pending_contradictions.append((old_edge, old_sources))
                        seen_pending_ids.add(old_edge["id"])

            edge_id = identifier()
            connection.execute(
                """
                INSERT INTO memory_edges (
                    id, team_id, project_id, visibility, scope_kind,
                    subject_entity_id, object_entity_id, relation, predicate_kind,
                    fact_text, value_text, condition_text, condition_key,
                    authority_status, supersedes_edge_id, rule_key, review_id, version_id,
                    created_at, valid_at, valid_until, invalid_at, expired_at,
                    created_revision, expired_revision, confidence, content_digest,
                    dependency_state, stale_reason, stale_by_edge_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, NULL, ?, ?, 'clean', NULL, NULL)
                """,
                (
                    edge_id, team_id, project_id, target_visibility, scope_kind,
                    subject_ent["id"], object_ent["id"] if object_ent else None, relation, predicate_kind,
                    fact_text, value_text, condition_text, condition_key,
                    authority, supersedes_id, rule_key, trigger_review_id, trigger_version_id,
                    now, effective_valid_at, edge_valid_until, revision, confidence, digest,
                ),
            )
            for sid, sdig, q in provenance:
                self._insert_edge_source(
                    connection, edge_id, sid, sdig, q, now,
                    primary_source_id=source_id, primary_raw_text=raw_text,
                )
            self._fts_upsert(
                connection,
                edge_id,
                "edge",
                project_id,
                target_visibility,
                subject_ent["name"],
                object_ent["name"] if object_ent else "",
                relation,
                fact_text,
                value_text,
                condition_text,
            )
            created_edges.append(edge_id)

            # Apply soft invalidation & direct/condition conflicts (without mutating raw Space sources!).
            affected_to_refresh: set[str] = set()
            for old_edge, old_sources, ckind in edges_to_supersede:
                # 'superseded' is reserved strictly for formerly approved edges so bi-temporal
                # snapshot queries never confuse a retired proposal with historical approved truth.
                next_status = "superseded" if old_edge["authority_status"] == "approved" else "retracted"
                connection.execute(
                    """
                    UPDATE memory_edges
                    SET authority_status = ?,
                        invalid_at = ?,
                        expired_at = ?,
                        expired_revision = ?
                    WHERE id = ?
                    """,
                    (next_status, effective_valid_at, now, revision, old_edge["id"]),
                )
                if next_status == "retracted":
                    self._fts_delete(connection, old_edge["id"], "edge")
                # Dismiss stale open conflicts triggered by the now-superseded edge.
                stale_conflicts = connection.execute(
                    "SELECT id, conflict_kind, affected_edge_id FROM memory_conflicts WHERE trigger_edge_id = ? AND status = 'open'",
                    (old_edge["id"],),
                ).fetchall()
                for sc in stale_conflicts:
                    connection.execute(
                        """
                        UPDATE memory_conflicts
                        SET status = 'dismissed', resolved_at = ?, resolution_note = 'trigger_superseded'
                        WHERE id = ?
                        """,
                        (now, sc["id"]),
                    )
                    self._fts_delete(connection, sc["id"], "conflict")
                    if sc["conflict_kind"] == "dependency_impact":
                        affected_to_refresh.add(sc["affected_edge_id"])
                superseded_edges.append(old_edge["id"])
                old_primary = old_sources[0]
                if old_primary["source_id"] != source_id and old_edge["authority_status"] == "approved":
                    cid = self._insert_conflict(
                        connection,
                        team_id=team_id,
                        project_id=project_id,
                        visibility=target_visibility,
                        conflict_kind=ckind,
                        trigger_edge_id=edge_id,
                        affected_edge_id=old_edge["id"],
                        affected_source_id=old_primary["source_id"],
                        affected_source_digest=old_primary["source_digest"],
                        hop_distance=0,
                        summary=(
                            f"「{subject_ent['name']}」适用条件已变更为「{condition_text or '无限制'}」，原记录「{old_edge['fact_text']}」已过期需核对。"
                            if ckind == "condition_conflict"
                            else f"「{subject_ent['name']}」已更新为「{value_text}」，原文档记录「{old_edge['fact_text']}」已被替代，请核对同步。"
                        ),
                        now=now,
                        revision=revision,
                    )
                    if cid:
                        created_conflicts.append(cid)

            for aff_id in affected_to_refresh:
                self._refresh_dependency_state(connection, aff_id, now)

            # Record pending contradictions without invalidating approved rules.
            for old_edge, old_sources in pending_contradictions:
                old_primary = old_sources[0]
                cid = self._insert_conflict(
                    connection,
                    team_id=team_id,
                    project_id=project_id,
                    visibility=target_visibility,
                    conflict_kind="pending_contradiction",
                    trigger_edge_id=edge_id,
                    affected_edge_id=old_edge["id"],
                    affected_source_id=old_primary["source_id"],
                    affected_source_digest=old_primary["source_digest"],
                    hop_distance=0,
                    summary=f"未审批提议「{fact_text}」与现行正式记录「{old_edge['fact_text']}」存在冲突，现行口径维持不变。",
                    now=now,
                    revision=revision,
                )
                if cid:
                    created_conflicts.append(cid)

            # 1-2 hop dependency impact detection ("搬家联动快递地址") strictly within the same partition!
            if authority == "approved" and (edges_to_supersede or trigger_review_id or trigger_version_id):
                impact_entities: dict[str, dict] = {subject_ent["id"]: subject_ent}
                for old_edge, _old_sources, _ckind in edges_to_supersede:
                    oeid = old_edge["subject_entity_id"]
                    if oeid not in impact_entities:
                        erow = connection.execute(
                            "SELECT * FROM memory_entities WHERE id = ? AND team_id = ? AND project_id = ? AND visibility = ?",
                            (oeid, team_id, project_id, target_visibility),
                        ).fetchone()
                        if erow is not None:
                            impact_entities[oeid] = dict(erow)
                for impact_ent in impact_entities.values():
                    impacts = self._detect_dependency_impacts(
                        connection,
                        team_id=team_id,
                        project_id=project_id,
                        visibility=target_visibility,
                        trigger_edge_id=edge_id,
                        trigger_source_id=source_id,
                        subject_entity=impact_ent,
                        new_value=value_text,
                        now=now,
                        revision=revision,
                    )
                    created_conflicts.extend(impacts)

            sync_entity_fts(connection, subject_ent["id"], terms_fn=self._terms)

        return {
            "project_id": project_id,
            "visibility": target_visibility,
            "scope_kind": scope_kind,
            "created_edge_ids": created_edges,
            "deduped_edge_ids": deduped_edges,
            "superseded_edge_ids": superseded_edges,
            "created_conflict_ids": created_conflicts,
            "revision": revision,
        }

    def record_assertions(
        self,
        actor: dict,
        project_id: str,
        source_id: str,
        assertions: list[dict],
        *,
        visibility: str | None = None,
        trigger_review_id: str | None = None,
        trigger_version_id: str | None = None,
        valid_at: float | None = None,
    ) -> dict:
        with self.store.database.connect(write=True) as connection:
            return self.record_assertions_in_transaction(
                connection,
                actor,
                project_id,
                source_id,
                assertions,
                visibility=visibility,
                trigger_review_id=trigger_review_id,
                trigger_version_id=trigger_version_id,
                valid_at=valid_at,
            )

    def _insert_conflict(
        self,
        connection,
        *,
        team_id: str,
        project_id: str,
        visibility: str,
        conflict_kind: str,
        trigger_edge_id: str,
        affected_edge_id: str,
        affected_source_id: str,
        affected_source_digest: str,
        hop_distance: int,
        summary: str,
        now: float,
        revision: int,
    ) -> str | None:
        clean_summary = _collapse_ws(summary)
        if len(clean_summary) > 240:
            clean_summary = clean_summary[:239] + "…"
        cid = identifier()
        changed = connection.execute(
            """
            INSERT OR IGNORE INTO memory_conflicts (
                id, team_id, project_id, visibility, conflict_kind,
                trigger_edge_id, affected_edge_id, affected_source_id, affected_source_digest,
                hop_distance, summary, status, created_at, created_revision
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?, ?)
            """,
            (
                cid, team_id, project_id, visibility, conflict_kind,
                trigger_edge_id, affected_edge_id, affected_source_id, affected_source_digest,
                hop_distance, clean_summary, now, revision,
            ),
        ).rowcount
        if not changed:
            return None
        self._fts_upsert(connection, cid, "conflict", project_id, visibility, conflict_kind, clean_summary)
        return cid

    def _detect_dependency_impacts(
        self,
        connection,
        *,
        team_id: str,
        project_id: str,
        visibility: str,
        trigger_edge_id: str,
        trigger_source_id: str,
        subject_entity: dict,
        new_value: str,
        now: float,
        revision: int,
    ) -> list[str]:
        """Traverse 1-2 hops of active explicit dependency edges in the exact same partition."""
        created: list[str] = []
        visited_entities = {subject_entity["id"]}
        dep_rels = sorted(DEPENDENCY_RELATIONS)
        dep_placeholders = ", ".join("?" for _ in dep_rels)
        hop1_rows = connection.execute(
            f"""
            SELECT e.*, subj.name AS subject_name
            FROM memory_edges AS e
            JOIN memory_entities AS subj ON subj.id = e.subject_entity_id
            WHERE e.team_id = ? AND e.project_id = ? AND e.visibility = ?
              AND e.object_entity_id = ? AND e.id != ?
              AND (e.predicate_kind = 'depends_on' OR e.relation IN ({dep_placeholders}))
              AND e.authority_status = 'approved' AND e.expired_at IS NULL
              AND (e.valid_until IS NULL OR e.valid_until > ?)
            ORDER BY e.valid_at DESC, e.id ASC
            """,
            (team_id, project_id, visibility, subject_entity["id"], trigger_edge_id, *dep_rels, now),
        ).fetchall()

        hop1_subjects: list[tuple[str, str]] = []
        hop1_subjects_seen: set[str] = set()
        for dep in hop1_rows:
            if dep['subject_entity_id'] in visited_entities:
                continue
            dep_sources = self._edge_live_system(connection, dep)
            if not dep_sources or any(s["source_id"] == trigger_source_id for s in dep_sources):
                continue
            primary = dep_sources[0]
            summary = (
                f"关联变更提示：「{subject_entity['name']}」已变更为「{new_value}」，"
                f"依赖项「{dep['subject_name']}」（{dep['fact_text']}）可能受影响，请核对对应文档。"
            )
            cid = self._insert_conflict(
                connection,
                team_id=team_id,
                project_id=project_id,
                visibility=visibility,
                conflict_kind="dependency_impact",
                trigger_edge_id=trigger_edge_id,
                affected_edge_id=dep["id"],
                affected_source_id=primary["source_id"],
                affected_source_digest=primary["source_digest"],
                hop_distance=1,
                summary=summary,
                now=now,
                revision=revision,
            )
            if cid:
                created.append(cid)
            connection.execute(
                """
                UPDATE memory_edges
                SET dependency_state = 'stale_recheck', stale_reason = ?, stale_by_edge_id = ?
                WHERE id = ? AND expired_at IS NULL
                """,
                (_collapse_ws(summary)[:240], trigger_edge_id, dep["id"]),
            )
            if dep["subject_entity_id"] not in hop1_subjects_seen:
                hop1_subjects_seen.add(dep["subject_entity_id"])
                hop1_subjects.append((dep["subject_entity_id"], dep["subject_name"]))

        visited_entities.update(hop1_subjects_seen)
        hop2_seen_edges: set[str] = set()
        for hop1_entity_id, hop1_name in hop1_subjects:
            hop2_rows = connection.execute(
                f"""
                SELECT e.*, subj.name AS subject_name
                FROM memory_edges AS e
                JOIN memory_entities AS subj ON subj.id = e.subject_entity_id
                WHERE e.team_id = ? AND e.project_id = ? AND e.visibility = ?
                  AND e.object_entity_id = ? AND e.id != ?
                  AND (e.predicate_kind = 'depends_on' OR e.relation IN ({dep_placeholders}))
                  AND e.authority_status = 'approved' AND e.expired_at IS NULL
                  AND (e.valid_until IS NULL OR e.valid_until > ?)
                ORDER BY e.valid_at DESC, e.id ASC
                """,
                (team_id, project_id, visibility, hop1_entity_id, trigger_edge_id, *dep_rels, now),
            ).fetchall()
            for dep2 in hop2_rows:
                if dep2["subject_entity_id"] in visited_entities or dep2["id"] in hop2_seen_edges:
                    continue
                dep2_sources = self._edge_live_system(connection, dep2)
                if not dep2_sources or any(s["source_id"] == trigger_source_id for s in dep2_sources):
                    continue
                hop2_seen_edges.add(dep2["id"])
                primary2 = dep2_sources[0]
                summary2 = (
                    f"二级关联影响：「{subject_entity['name']}」变更→影响「{hop1_name}」→"
                    f"进一步波及「{dep2['subject_name']}」（{dep2['fact_text']}），请核对相关文档。"
                )
                cid2 = self._insert_conflict(
                    connection,
                    team_id=team_id,
                    project_id=project_id,
                    visibility=visibility,
                    conflict_kind="dependency_impact",
                    trigger_edge_id=trigger_edge_id,
                    affected_edge_id=dep2["id"],
                    affected_source_id=primary2["source_id"],
                    affected_source_digest=primary2["source_digest"],
                    hop_distance=2,
                    summary=summary2,
                    now=now,
                    revision=revision,
                )
                if cid2:
                    created.append(cid2)
                connection.execute(
                    """
                    UPDATE memory_edges
                    SET dependency_state = 'stale_recheck', stale_reason = ?, stale_by_edge_id = ?
                    WHERE id = ? AND expired_at IS NULL
                    """,
                    (_collapse_ws(summary2)[:240], trigger_edge_id, dep2["id"]),
                )
        return created

    def record_role_memories_in_transaction(
        self,
        connection,
        actor: dict,
        project_id: str,
        source_id: str,
        role_entries: list[dict],
        *,
        visibility: str | None = None,
    ) -> dict:
        source = self.store._source(connection, actor, source_id)
        if source["status"] != "ready" or source["project_id"] != project_id:
            raise StoreError(404, "not_found")
        target_visibility = visibility or source["visibility"]
        if target_visibility not in ("project", "owners"):
            raise StoreError(422, "invalid_memory_visibility")
        if source["visibility"] == "owners" and target_visibility == "project":
            raise StoreError(422, "memory_visibility_downgrade")
        self._require_project_access(connection, actor, project_id, visibility=target_visibility,owner_required=True)

        team_id, _ = self._scope_partition(connection, project_id)
        raw_text = self.store.blobs.path(source["digest"]).read_text(encoding="utf-8")
        now = self.clock()
        revision = self.store.database.bump_revision(connection)

        created: list[str] = []
        skipped_user_override: list[str] = []
        deduped: list[str] = []

        for entry in role_entries:
            if not isinstance(entry, dict):
                raise StoreError(422, "invalid_role_memory")
            target_user_id = str(entry.get("user_id") or "").strip()
            facet = str(entry.get("facet") or "").strip()
            domain_raw = _collapse_ws(entry.get("domain") or entry.get("domain_key") or "")
            summary = _collapse_ws(entry.get("summary") or "")
            quote = (entry.get("quote") or "").strip()
            origin = str(entry.get("origin") or "extracted")
            confidence = float(entry.get("confidence", 0.7))
            if (
                not target_user_id
                or facet not in ROLE_FACETS
                or not domain_raw
                or not summary
                or len(summary) > 240
                or origin not in ("extracted", "stat")
                or not (0.0 <= confidence <= 1.0)
            ):
                raise StoreError(422, "invalid_role_memory")
            if not _quote_in_text(quote, raw_text):
                raise StoreError(422, "invalid_memory_quote")
            # Must bind to a real user who is a current or historical project member (never prose name).
            member_exists = connection.execute(
                """
                SELECT 1 FROM users u WHERE u.id = ? AND (
                    EXISTS (SELECT 1 FROM memberships m WHERE m.user_id = u.id AND m.project_id = ?)
                )
                """,
                (target_user_id, project_id),
            ).fetchone()
            if member_exists is None:
                raise StoreError(422, "unknown_role_member")

            domain_key = normalize_key(domain_raw)
            provenance = self._collect_provenance(connection, source, quote)
            corrected=connection.execute('''SELECT id FROM project_role_memories WHERE team_id=? AND project_id=?
                AND visibility=? AND user_id=? AND facet=? AND domain_key=?
                AND (origin='user_corrected' OR (status='retracted' AND corrected_by IS NOT NULL))
                ORDER BY updated_at DESC,id DESC LIMIT 1''',
                (team_id,project_id,target_visibility,target_user_id,facet,domain_key)).fetchone()
            if corrected is not None:
                skipped_user_override.append(corrected['id'])
                continue

            existing = connection.execute(
                """
                SELECT * FROM project_role_memories
                WHERE team_id = ? AND project_id = ? AND visibility = ?
                  AND user_id = ? AND facet = ? AND domain_key = ?
                  AND status = 'active' AND expired_at IS NULL
                """,
                (team_id, project_id, target_visibility, target_user_id, facet, domain_key),
            ).fetchone()

            if existing is not None:
                # Human correction ALWAYS wins over automatic extraction/statistics.
                if existing["origin"] == "user_corrected":
                    skipped_user_override.append(existing["id"])
                    continue
                if normalize_key(existing["summary"]) == normalize_key(summary):
                    for sid, sdig, q in provenance:
                        connection.execute(
                            "INSERT OR IGNORE INTO project_role_memory_sources VALUES (?, ?, ?, ?, ?)",
                            (existing["id"], sid, sdig, q, now),
                        )
                    deduped.append(existing["id"])
                    continue
                connection.execute(
                    """
                    UPDATE project_role_memories
                    SET status = 'superseded', expired_at = ?, expired_revision = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (now, revision, now, existing["id"]),
                )
                self._fts_delete(connection, existing["id"], "role")

            rid = identifier()
            connection.execute(
                """
                INSERT INTO project_role_memories (
                    id, team_id, project_id, visibility, user_id, facet, domain_key,
                    summary, origin, status, confidence, created_at, updated_at,
                    created_revision, expired_at, expired_revision, corrected_by
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, ?, NULL, NULL, NULL)
                """,
                (
                    rid, team_id, project_id, target_visibility, target_user_id, facet, domain_key,
                    summary, origin, confidence, now, now, revision,
                ),
            )
            for sid, sdig, q in provenance:
                connection.execute(
                    "INSERT OR IGNORE INTO project_role_memory_sources VALUES (?, ?, ?, ?, ?)",
                    (rid, sid, sdig, q, now),
                )
            self._fts_upsert(connection, rid, "role", project_id, target_visibility, facet, domain_raw, summary)
            created.append(rid)

        return {
            "project_id": project_id,
            "visibility": target_visibility,
            "created_role_ids": created,
            "deduped_role_ids": deduped,
            "skipped_user_override_ids": skipped_user_override,
            "revision": revision,
        }

    def record_role_memories(
        self,
        actor: dict,
        project_id: str,
        source_id: str,
        role_entries: list[dict],
        *,
        visibility: str | None = None,
    ) -> dict:
        with self.store.database.connect(write=True) as connection:
            return self.record_role_memories_in_transaction(
                connection, actor, project_id, source_id, role_entries, visibility=visibility
            )

    def correct_role_memory(
        self,
        actor: dict,
        project_id: str,
        target_user_id: str,
        *,
        facet: str,
        domain: str,
        summary: str = "",
        visibility: str = "project",
        retract: bool = False,
    ) -> dict:
        if facet not in ROLE_FACETS or visibility not in ("project", "owners"):
            raise StoreError(422, "invalid_role_memory")
        domain_key = normalize_key(domain)
        clean_summary = _collapse_ws(summary)
        if not domain_key or (not retract and (not clean_summary or len(clean_summary) > 240)):
            raise StoreError(422, "invalid_role_memory")

        with self.store.database.connect(write=True) as connection:
            self._require_project_access(connection, actor, project_id, visibility=visibility, owner_required=True)
            if not connection.execute("SELECT 1 FROM memberships WHERE user_id = ? AND project_id=?",
                                      (target_user_id,project_id)).fetchone():
                raise StoreError(404, "not_found")
            team_id, _ = self._scope_partition(connection, project_id)
            now = self.clock()
            revision = self.store.database.bump_revision(connection)

            existing = connection.execute(
                """
                SELECT id FROM project_role_memories
                WHERE team_id = ? AND project_id = ? AND visibility = ?
                  AND user_id = ? AND facet = ? AND domain_key = ?
                  AND status = 'active' AND expired_at IS NULL
                """,
                (team_id, project_id, visibility, target_user_id, facet, domain_key),
            ).fetchone()
            if existing is not None:
                new_status = "retracted" if retract else "superseded"
                connection.execute(
                    """
                    UPDATE project_role_memories
                    SET status = ?, expired_at = ?, expired_revision = ?, updated_at = ?, corrected_by = ?
                    WHERE id = ?
                    """,
                    (new_status, now, revision, now, actor["id"], existing["id"]),
                )
                self._fts_delete(connection, existing["id"], "role")

            if retract:
                return {
                    "retracted": existing is not None,
                    "project_id": project_id,
                    "user_id": target_user_id,
                    "facet": facet,
                    "domain_key": domain_key,
                    "visibility": visibility,
                }

            rid = identifier()
            connection.execute(
                """
                INSERT INTO project_role_memories (
                    id, team_id, project_id, visibility, user_id, facet, domain_key,
                    summary, origin, status, confidence, created_at, updated_at,
                    created_revision, expired_at, expired_revision, corrected_by
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'user_corrected', 'active', 1.0, ?, ?, ?, NULL, NULL, ?)
                """,
                (
                    rid, team_id, project_id, visibility, target_user_id, facet, domain_key,
                    clean_summary, now, now, revision, actor["id"],
                ),
            )
            self._fts_upsert(connection, rid, "role", project_id, visibility, facet, domain, clean_summary)
            row = connection.execute("SELECT * FROM project_role_memories WHERE id = ?", (rid,)).fetchone()
            return self._serialize_role(row, [])

    def retract_edge(self, actor: dict, project_id: str, edge_id: str) -> dict:
        with self.store.database.connect(write=True) as connection:
            self._require_project_access(connection, actor, project_id, owner_required=True)
            row = connection.execute(
                "SELECT * FROM memory_edges WHERE id = ? AND project_id = ?",
                (edge_id, project_id),
            ).fetchone()
            if row is None:
                raise StoreError(404, "not_found")
            now = self.clock()
            revision = self.store.database.bump_revision(connection)
            if row["expired_at"] is None:
                connection.execute(
                    """
                    UPDATE memory_edges
                    SET authority_status = 'retracted', invalid_at = COALESCE(invalid_at, ?),
                        expired_at = ?, expired_revision = ?
                    WHERE id = ?
                    """,
                    (now, now, revision, edge_id),
                )
                self._fts_delete(connection, edge_id, "edge")
                # Dismiss open conflicts referencing this retracted edge.
                open_conflicts = connection.execute(
                    """
                    SELECT id, trigger_edge_id, affected_edge_id, conflict_kind FROM memory_conflicts
                    WHERE (trigger_edge_id = ? OR affected_edge_id = ?) AND status = 'open'
                    """,
                    (edge_id, edge_id),
                ).fetchall()
                affected_to_refresh: set[str] = set()
                for c in open_conflicts:
                    note = "trigger_retracted" if c["trigger_edge_id"] == edge_id else "affected_retracted"
                    connection.execute(
                        """
                        UPDATE memory_conflicts
                        SET status = 'dismissed', resolved_at = ?, resolved_by = ?, resolution_note = ?
                        WHERE id = ?
                        """,
                        (now, actor["id"], note, c["id"]),
                    )
                    self._fts_delete(connection, c["id"], "conflict")
                    if c["conflict_kind"] == "dependency_impact" and c["affected_edge_id"] != edge_id:
                        affected_to_refresh.add(c["affected_edge_id"])
                for aff_id in affected_to_refresh:
                    self._refresh_dependency_state(connection, aff_id, now)
                sync_entity_fts(connection, row["subject_entity_id"], terms_fn=self._terms)
            return {"id": edge_id, "project_id": project_id, "authority_status": "retracted", "revision": revision}

    def resolve_conflict(
        self,
        actor: dict,
        project_id: str,
        conflict_id: str,
        *,
        status: str,
        note: str = "",
    ) -> dict:
        if status not in CONFLICT_RESOLUTIONS:
            raise StoreError(422, "invalid_conflict_resolution")
        with self.store.database.connect(write=True) as connection:
            row = connection.execute(
                "SELECT * FROM memory_conflicts WHERE id = ? AND project_id = ?",
                (conflict_id, project_id),
            ).fetchone()
            if row is None:
                raise StoreError(404, "not_found")
            self._require_project_access(connection, actor, project_id, visibility=row["visibility"])
            if self._conflict_visible(connection, actor["id"], row) is None:
                raise StoreError(404, "not_found")
            now = self.clock()
            clean_note = _collapse_ws(note)[:400]
            connection.execute(
                """
                UPDATE memory_conflicts
                SET status = ?, resolved_at = ?, resolved_by = ?, resolution_note = ?
                WHERE id = ?
                """,
                (status, now, actor["id"], clean_note or None, conflict_id),
            )
            if status != "open":
                self._fts_delete(connection, conflict_id, "conflict")
            if row["conflict_kind"] == "dependency_impact" and status in ("resolved", "dismissed"):
                self._refresh_dependency_state(connection, row["affected_edge_id"], now)
            updated = connection.execute("SELECT * FROM memory_conflicts WHERE id = ?", (conflict_id,)).fetchone()
            return self._serialize_conflict(updated)

    @staticmethod
    def _serialize_edge_index(edge_row, subject_name: str, object_name: str | None, sources: list[dict]) -> dict:
        return {
            "id": edge_row["id"],
            "project_id": edge_row["project_id"],
            "scope_kind": edge_row["scope_kind"],
            "visibility": edge_row["visibility"],
            "subject": subject_name,
            "object": object_name,
            "predicate_kind": edge_row["predicate_kind"],
            "relation": edge_row["relation"],
            "fact": edge_row["fact_text"],
            "value": edge_row["value_text"],
            "condition": edge_row["condition_text"],
            "authority_status": edge_row["authority_status"],
            "dependency_state": edge_row["dependency_state"],
            "stale_reason": edge_row["stale_reason"],
            "supersedes_edge_id": edge_row["supersedes_edge_id"],
            "valid_from": iso_time(edge_row["valid_at"]),
            "valid_until": iso_time(edge_row["valid_until"]) if edge_row["valid_until"] is not None else None,
            "valid_to": iso_time(edge_row["invalid_at"]) if edge_row["invalid_at"] is not None else None,
            "confidence": edge_row["confidence"],
            "source_ids": [s["source_id"] for s in sources],
        }

    @staticmethod
    def _serialize_conflict(row) -> dict:
        return {
            "id": row["id"],
            "project_id": row["project_id"],
            "visibility": row["visibility"],
            "conflict_kind": row["conflict_kind"],
            "trigger_edge_id": row["trigger_edge_id"],
            "affected_edge_id": row["affected_edge_id"],
            "affected_source_id": row["affected_source_id"],
            "hop_distance": row["hop_distance"],
            "summary": row["summary"],
            "status": row["status"],
            "created_at": iso_time(row["created_at"]),
            "resolved_at": iso_time(row["resolved_at"]) if row["resolved_at"] is not None else None,
            "resolved_by": row["resolved_by"],
            "resolution_note": row["resolution_note"],
        }

    @staticmethod
    def _serialize_role(row, sources: list[dict]) -> dict:
        return {
            "id": row["id"],
            "project_id": row["project_id"],
            "visibility": row["visibility"],
            "user_id": row["user_id"],
            "facet": row["facet"],
            "domain_key": row["domain_key"],
            "summary": row["summary"],
            "origin": row["origin"],
            "status": row["status"],
            "confidence": row["confidence"],
            "updated_at": iso_time(row["updated_at"]),
            "corrected_by": row["corrected_by"],
            "source_ids": [s["source_id"] for s in sources],
        }

    def search_index(
        self,
        actor: dict,
        project_id: str,
        *,
        query: str = "",
        include_history: bool = False,
        visibility: str | None = None,
        limit: int = 20,
        role_ceiling: dict[str, str] | None = None,
    ) -> dict:
        """Progressive disclosure Layer 1: compact ACL-filtered index of states, conflicts, and roles."""
        limit = max(1, min(100, int(limit)))
        with self.store.database.connect() as connection:
            role = self._require_project_access(
                connection, actor, project_id, visibility=visibility, role_ceiling=role_ceiling
            )
            allowed_vis = (visibility,) if visibility else self._allowed_visibilities(role)
            vis_placeholders = ", ".join("?" for _ in allowed_vis)

            matched_ids: dict[str, list[str]] | None = None
            clean_query = query.strip()
            if clean_query:
                expr = _fts_match_expr(self._terms(clean_query))
                matched_ids = {"edge": [], "conflict": [], "role": []}
                if expr:
                    fts_rows = connection.execute(
                        f"""
                        SELECT item_id, item_kind FROM memory_fts
                        WHERE memory_fts MATCH ? AND project_id = ? AND visibility IN ({vis_placeholders})
                        ORDER BY bm25(memory_fts) ASC
                        LIMIT ?
                        """,
                        (expr, project_id, *allowed_vis, limit * 4),
                    ).fetchall()
                    for r in fts_rows:
                        matched_ids.setdefault(r["item_kind"], []).append(r["item_id"])

            # Edges
            edge_sql = f"""
                SELECT e.*, subj.name AS subject_name, obj.name AS object_name
                FROM memory_edges AS e
                JOIN memory_entities AS subj ON subj.id = e.subject_entity_id
                LEFT JOIN memory_entities AS obj ON obj.id = e.object_entity_id
                WHERE e.project_id = ? AND e.visibility IN ({vis_placeholders})
            """
            edge_args: list = [project_id, *allowed_vis]
            if not include_history:
                edge_sql += (
                    " AND e.expired_at IS NULL AND e.authority_status IN ('approved', 'proposed')"
                    " AND (e.valid_until IS NULL OR e.valid_until > ?)"
                )
                edge_args.append(self.clock())
            if matched_ids is not None:
                if not matched_ids["edge"]:
                    edge_rows = []
                else:
                    p = ", ".join("?" for _ in matched_ids["edge"])
                    edge_rows = connection.execute(
                        f"{edge_sql} AND e.id IN ({p})",
                        (*edge_args, *matched_ids["edge"]),
                    ).fetchall()
                    rank = {eid: idx for idx, eid in enumerate(matched_ids["edge"])}
                    edge_rows.sort(key=lambda r: rank.get(r["id"], 999999))
            else:
                edge_rows = connection.execute(
                    f"{edge_sql} ORDER BY e.valid_at DESC, e.created_at DESC LIMIT ?",
                    (*edge_args, limit * 3),
                ).fetchall()

            visible_edges = []
            for erow in edge_rows:
                sources = self._edge_sources_visible(connection, actor["id"], erow)
                if sources is None:
                    continue
                visible_edges.append(
                    self._serialize_edge_index(erow, erow["subject_name"], erow["object_name"], sources)
                )
                if len(visible_edges) >= limit:
                    break

            # Open conflicts
            conflict_rows = connection.execute(
                f"""
                SELECT * FROM memory_conflicts
                WHERE project_id = ? AND visibility IN ({vis_placeholders}) AND status = 'open'
                ORDER BY hop_distance ASC, created_at DESC LIMIT ?
                """,
                (project_id, *allowed_vis, limit * 3),
            ).fetchall()
            if matched_ids is not None:
                allowed_cids = set(matched_ids["conflict"])
                conflict_rows = [r for r in conflict_rows if r["id"] in allowed_cids]
            visible_conflicts = []
            for crow in conflict_rows:
                if self._conflict_visible(connection, actor["id"], crow) is None:
                    continue
                visible_conflicts.append(self._serialize_conflict(crow))
                if len(visible_conflicts) >= limit:
                    break

            # Role memories
            role_rows = connection.execute(
                f"""
                SELECT * FROM project_role_memories
                WHERE project_id = ? AND visibility IN ({vis_placeholders})
                  AND status = 'active' AND expired_at IS NULL
                ORDER BY CASE origin WHEN 'user_corrected' THEN 0 ELSE 1 END, updated_at DESC LIMIT ?
                """,
                (project_id, *allowed_vis, limit * 3),
            ).fetchall()
            if matched_ids is not None:
                allowed_rids = set(matched_ids["role"])
                role_rows = [r for r in role_rows if r["id"] in allowed_rids]
            visible_roles = []
            for rrow in role_rows:
                rsources = self._role_sources_visible(connection, actor["id"], rrow)
                if rsources is None:
                    continue
                visible_roles.append(self._serialize_role(rrow, rsources))
                if len(visible_roles) >= limit:
                    break

            return {
                "project_id": project_id,
                "states": visible_edges,
                "conflicts": visible_conflicts,
                "roles": visible_roles,
            }

    def edge_detail(self, actor: dict, project_id: str, edge_id: str) -> dict:
        """Progressive disclosure Layer 2: full provenance quotes, bi-temporal chain, and linked conflicts."""
        with self.store.database.connect() as connection:
            row = connection.execute(
                """
                SELECT e.*, subj.name AS subject_name, obj.name AS object_name
                FROM memory_edges AS e
                JOIN memory_entities AS subj ON subj.id = e.subject_entity_id
                LEFT JOIN memory_entities AS obj ON obj.id = e.object_entity_id
                WHERE e.id = ? AND e.project_id = ?
                """,
                (edge_id, project_id),
            ).fetchone()
            if row is None:
                raise StoreError(404, "not_found")
            self._require_project_access(connection, actor, project_id, visibility=row["visibility"])
            sources = self._edge_sources_visible(connection, actor["id"], row)
            if sources is None:
                raise StoreError(404, "not_found")
            linked_conflicts = []
            for crow in connection.execute(
                """
                SELECT * FROM memory_conflicts
                WHERE project_id = ? AND visibility = ?
                  AND (trigger_edge_id = ? OR affected_edge_id = ?)
                ORDER BY created_at DESC
                """,
                (project_id, row["visibility"], edge_id, edge_id),
            ).fetchall():
                if self._conflict_visible(connection, actor["id"], crow) is not None:
                    linked_conflicts.append(self._serialize_conflict(crow))
            base = self._serialize_edge_index(row, row["subject_name"], row["object_name"], sources)
            base.update({
                "created_at": iso_time(row["created_at"]),
                "expired_at": iso_time(row["expired_at"]) if row["expired_at"] is not None else None,
                "rule_key": row["rule_key"],
                "review_id": row["review_id"],
                "version_id": row["version_id"],
                "provenance": [
                    {
                        "source_id": s["source_id"],
                        "source_digest": s["source_digest"],
                        "quote": s["quote"],
                        "recorded_at": iso_time(s["recorded_at"]),
                        "chunk_ids": json.loads(s.get("chunk_ids_json") or "[]"),
                        "char_start": s.get("char_start"),
                        "char_end": s.get("char_end"),
                    }
                    for s in sources
                ],
                "conflicts": linked_conflicts,
            })
            return base

    def list_conflicts(
        self,
        actor: dict,
        project_id: str,
        *,
        status: str = "open",
        visibility: str | None = None,
        limit: int = 50,
    ) -> list[dict]:
        if status not in ("open", "acknowledged", "resolved", "dismissed", "all"):
            raise StoreError(422, "invalid_conflict_filter")
        with self.store.database.connect() as connection:
            role = self._require_project_access(connection, actor, project_id, visibility=visibility)
            allowed_vis = (visibility,) if visibility else self._allowed_visibilities(role)
            vis_placeholders = ", ".join("?" for _ in allowed_vis)
            sql = f"SELECT * FROM memory_conflicts WHERE project_id = ? AND visibility IN ({vis_placeholders})"
            args: list = [project_id, *allowed_vis]
            if status != "all":
                sql += " AND status = ?"
                args.append(status)
            sql += " ORDER BY hop_distance ASC, created_at DESC LIMIT ?"
            args.append(max(1, min(100, int(limit))) * 3)
            items = []
            for crow in connection.execute(sql, args).fetchall():
                if self._conflict_visible(connection, actor["id"], crow) is None:
                    continue
                items.append(self._serialize_conflict(crow))
                if len(items) >= limit:
                    break
            return items

    def list_roles(
        self,
        actor: dict,
        project_id: str,
        *,
        user_id: str | None = None,
        visibility: str | None = None,
        limit: int = 50,
    ) -> list[dict]:
        with self.store.database.connect() as connection:
            role = self._require_project_access(connection, actor, project_id, visibility=visibility)
            allowed_vis = (visibility,) if visibility else self._allowed_visibilities(role)
            vis_placeholders = ", ".join("?" for _ in allowed_vis)
            sql = f"""
                SELECT * FROM project_role_memories
                WHERE project_id = ? AND visibility IN ({vis_placeholders})
                  AND status = 'active' AND expired_at IS NULL
            """
            args: list = [project_id, *allowed_vis]
            if user_id:
                sql += " AND user_id = ?"
                args.append(user_id)
            sql += " ORDER BY CASE origin WHEN 'user_corrected' THEN 0 ELSE 1 END, updated_at DESC LIMIT ?"
            args.append(max(1, min(100, int(limit))) * 3)
            items = []
            for rrow in connection.execute(sql, args).fetchall():
                sources = self._role_sources_visible(connection, actor["id"], rrow)
                if sources is None:
                    continue
                items.append(self._serialize_role(rrow, sources))
                if len(items) >= limit:
                    break
            return items
