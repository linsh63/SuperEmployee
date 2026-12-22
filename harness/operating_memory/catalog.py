"""Partitioned O(log N) Canonical Catalog, alias index, and chunk-level mutual indexing (K1-1)."""

from __future__ import annotations

from array import array
from collections import defaultdict
from hashlib import sha256
import json
import math
import re
from time import time
from unicodedata import normalize

try:
    import numpy as _np
except ImportError:  # pragma: no cover - optional pure-stdlib fallback
    _np = None

from harness.backend.knowledge import active_version, iso_time
from harness.backend.store import StoreError


PREDICATE_KINDS = frozenset({
    "state_value",
    "depends_on",
    "owned_by",
    "membership_or_location",
    "effective_window",
    "other",
})
ENTITY_LIFECYCLE_STATUSES = frozenset({"active", "verified", "deprecated"})
DEPENDENCY_RELATIONS = frozenset({
    "depends_on", "references", "derived_from", "inherits_from", "uses", "follows", "依赖", "引用",
})
MEMBERSHIP_LOCATION_RELATIONS = frozenset({"belongs_to", "member_of", "located_in"})

_STOP_WORDS = frozenset("""
    请问 咱们 这边 一下 多少 怎么 什么 哪个 哪些 是否 可以 需要 目前 现在 根据 按照 关于 相关
    的 了 吗 呢 吧 是 在 有 和 与 及 等 您 你 我 他 就 于 即 为 从 以 将 中 啥
    a an the of to and or for is are was were be in on this that what which how please can would
""".split())
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")
_ALNUM_RUN = re.compile(r"[a-z0-9]+(?:[-_./][a-z0-9]+)*")


def normalize_key(value: str) -> str:
    return " ".join(normalize("NFKC", str(value or "")).casefold().split())


def collapse_ws(value: str) -> str:
    return " ".join(str(value or "").split())


def infer_predicate_kind(relation: str, explicit: str | None = None) -> str:
    if explicit is not None:
        cleaned = str(explicit).strip()
        if cleaned not in PREDICATE_KINDS:
            raise StoreError(422, "invalid_memory_predicate_kind")
        return cleaned
    rel_key = normalize_key(relation)
    if rel_key in DEPENDENCY_RELATIONS:
        return "depends_on"
    if rel_key in MEMBERSHIP_LOCATION_RELATIONS:
        return "membership_or_location"
    return "state_value"


def catalog_terms(text: str, *, tokenizer=None) -> list[str]:
    """Deterministic tokenization shared across FTS indexing and catalog lookup."""
    raw = normalize("NFKC", text or "").casefold()
    terms: list[str] = []
    if tokenizer:
        for item in tokenizer.cut_for_search(raw):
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


def _fts_expr(terms: list[str]) -> str:
    cleaned = [t.replace('"', "").strip() for t in terms if t and t.replace('"', "").strip()]
    if not cleaned:
        return ""
    return " OR ".join(f'"{t}"' for t in dict.fromkeys(cleaned))


def locate_quote_span(text: str, quote: str) -> tuple[int, int] | None:
    """Locate verbatim quote as a half-open [char_start, char_end) span inside text."""
    q = (quote or "").strip()
    if not q or not text:
        return None
    exact = text.find(q)
    if exact >= 0:
        return exact, exact + len(q)
    # Whitespace-collapsed fallback mapping back to exact original offsets.
    compact_chars: list[str] = []
    compact_offsets: list[int] = []
    for idx, ch in enumerate(text):
        if not ch.isspace():
            compact_chars.append(ch)
            compact_offsets.append(idx)
    needle = "".join(ch for ch in q if not ch.isspace())
    if not needle:
        return None
    haystack = "".join(compact_chars)
    pos = haystack.find(needle)
    if pos < 0:
        return None
    start = compact_offsets[pos]
    end = compact_offsets[pos + len(needle) - 1] + 1
    return start, end


def chunk_ids_for_span(connection, source_id: str, span: tuple[int, int] | None) -> list[str]:
    if span is None:
        return []
    start, end = span
    rows = connection.execute(
        """
        SELECT id, char_start, char_end FROM qa_chunks
        WHERE source_id = ? AND char_start IS NOT NULL AND char_end IS NOT NULL
        ORDER BY ordinal ASC
        """,
        (source_id,),
    ).fetchall()
    return [row["id"] for row in rows if row["char_start"] < end and row["char_end"] > start]


def rebind_source_chunks_in_transaction(connection, source_id: str, *, source_text: str | None = None) -> int:
    """Recompute chunk_ids_json and char spans for all memory_edge_sources bound to source_id."""
    rows = connection.execute(
        "SELECT edge_id, quote FROM memory_edge_sources WHERE source_id = ?",
        (source_id,),
    ).fetchall()
    if not rows:
        return 0
    text = source_text
    if text is None:
        fts_row = connection.execute(
            "SELECT body FROM source_fts WHERE source_id = ?",
            (source_id,),
        ).fetchone()
        text = fts_row["body"] if fts_row is not None else ""
    updated = 0
    for row in rows:
        span = locate_quote_span(text, row["quote"]) if text and row["quote"] else None
        chunk_ids = chunk_ids_for_span(connection, source_id, span)
        connection.execute(
            """
            UPDATE memory_edge_sources
            SET chunk_ids_json = ?, char_start = ?, char_end = ?
            WHERE edge_id = ? AND source_id = ?
            """,
            (
                json.dumps(chunk_ids, ensure_ascii=False),
                span[0] if span else None,
                span[1] if span else None,
                row["edge_id"],
                source_id,
            ),
        )
        updated += 1
    return updated


def sync_entity_aliases(connection, entity_row, *, now: float | None = None) -> None:
    """Synchronize O(log N) alias lookup rows strictly inside the entity's partition."""
    stamp = float(now if now is not None else entity_row["updated_at"])
    aliases = json.loads(entity_row["aliases_json"] or "[]")
    pairs: dict[str, str] = {}
    canonical_key = normalize_key(entity_row["name"])
    if canonical_key:
        pairs[canonical_key] = entity_row["name"]
    for alias in aliases:
        clean = collapse_ws(alias)
        akey = normalize_key(clean)
        if akey and akey not in pairs:
            pairs[akey] = clean
    connection.execute("DELETE FROM memory_entity_aliases WHERE entity_id = ?", (entity_row["id"],))
    for akey, atext in pairs.items():
        connection.execute(
            """
            INSERT OR IGNORE INTO memory_entity_aliases (
                team_id, project_id, visibility, alias_key, entity_id, alias_text, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entity_row["team_id"],
                entity_row["project_id"],
                entity_row["visibility"],
                akey,
                entity_row["id"],
                atext,
                stamp,
            ),
        )


def _entity_index_document(connection, entity_row) -> str:
    aliases = json.loads(entity_row["aliases_json"] or "[]")
    parts = [
        entity_row["name"],
        *aliases,
        entity_row["description"] or "",
        entity_row["canonical_rule_key"] or "",
    ]
    edge_rows = connection.execute(
        """
        SELECT relation, value_text, condition_text FROM memory_edges
        WHERE subject_entity_id = ? AND expired_at IS NULL
          AND authority_status IN ('approved', 'proposed')
        ORDER BY valid_at DESC, created_at DESC LIMIT 6
        """,
        (entity_row["id"],),
    ).fetchall()
    for erow in edge_rows:
        parts.extend([erow["relation"], erow["value_text"], erow["condition_text"]])
    return " ".join(p for p in parts if p)


def sync_entity_fts(connection, entity_id: str, *, terms_fn=None) -> str:
    row = connection.execute("SELECT * FROM memory_entities WHERE id = ?", (entity_id,)).fetchone()
    connection.execute("DELETE FROM memory_entity_fts WHERE entity_id = ?", (entity_id,))
    if row is None:
        return ""
    doc = _entity_index_document(connection, row)
    terms = terms_fn(doc) if terms_fn is not None else catalog_terms(doc)
    tokens = " ".join(terms)
    if tokens:
        connection.execute(
            """
            INSERT INTO memory_entity_fts(entity_id, team_id, project_id, visibility, tokens)
            VALUES (?, ?, ?, ?, ?)
            """,
            (row["id"], row["team_id"], row["project_id"], row["visibility"], tokens),
        )
    return doc


def _encode_vector(embedder, text: str) -> bytes | None:
    try:
        embedded = embedder.embed([text])
    except Exception:
        return None
    if not embedded or len(embedded) != 1:
        return None
    vec = array("f", embedded[0])
    if not vec or not any(vec) or not all(map(math.isfinite, vec)):
        return None
    return vec.tobytes()


def _cosine(left: array, right: array) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    norm = math.sqrt(sum(a * a for a in left) * sum(b * b for b in right))
    return dot / norm if norm else 0.0


def backfill_legacy_catalog(connection, *, cache_dir=None) -> None:
    """Idempotent migration backfill for pre-K1 SQLite databases."""
    import sqlite3

    prev_factory = connection.row_factory
    connection.row_factory = sqlite3.Row
    try:
        # 1. Backfill condition_key for existing edges with condition_text.
        for erow in connection.execute(
            "SELECT id, condition_text FROM memory_edges WHERE condition_text != '' AND (condition_key IS NULL OR condition_key = '')"
        ).fetchall():
            connection.execute(
                "UPDATE memory_edges SET condition_key = ? WHERE id = ?",
                (normalize_key(erow["condition_text"]), erow["id"]),
            )
        # 2. Backfill predicate_kind for legacy dependency & membership/location edges.
        for erow in connection.execute(
            "SELECT id, relation FROM memory_edges WHERE predicate_kind = 'state_value'"
        ).fetchall():
            inferred = infer_predicate_kind(erow["relation"])
            if inferred != "state_value":
                connection.execute(
                    "UPDATE memory_edges SET predicate_kind = ? WHERE id = ?",
                    (inferred, erow["id"]),
                )
        # 3. Backfill memory_entity_aliases for entities missing alias index rows.
        missing_aliases = connection.execute(
            """
            SELECT e.* FROM memory_entities AS e
            WHERE NOT EXISTS (SELECT 1 FROM memory_entity_aliases AS a WHERE a.entity_id = e.id)
            """
        ).fetchall()
        for ent in missing_aliases:
            sync_entity_aliases(connection, ent)
        # 4. Backfill memory_entity_fts for entities missing FTS index rows.
        missing_fts = connection.execute(
            """
            SELECT e.id FROM memory_entities AS e
            WHERE NOT EXISTS (SELECT 1 FROM memory_entity_fts AS f WHERE f.entity_id = e.id)
            """
        ).fetchall()
        if missing_fts:
            tokenizer = None
            if cache_dir is not None:
                try:
                    from jieba import Tokenizer

                    tok = Tokenizer()
                    tok.tmp_dir = str(cache_dir)
                    tok.cache_file = "jieba.cache"
                    tokenizer = tok
                except Exception:
                    tokenizer = None
            terms_fn = lambda text: catalog_terms(text, tokenizer=tokenizer)
            for row in missing_fts:
                sync_entity_fts(connection, row["id"], terms_fn=terms_fn)
    finally:
        connection.row_factory = prev_factory


class CanonicalCatalog:
    """Partitioned semantic catalog for O(log N) entity/rule alignment and chunk-edge lookup."""

    def __init__(self, store, service=None, *, clock=time):
        self.store = store
        self._service = service
        self.clock = clock

    @property
    def service(self):
        if self._service is None:
            from .service import OperatingMemoryService

            self._service = OperatingMemoryService(self.store, clock=self.clock)
        return self._service

    def sync_entity_index(self, connection, entity_id: str, *, embedder=None, now: float | None = None) -> bool:
        row = connection.execute("SELECT * FROM memory_entities WHERE id = ?", (entity_id,)).fetchone()
        if row is None:
            connection.execute("DELETE FROM memory_entity_aliases WHERE entity_id = ?", (entity_id,))
            connection.execute("DELETE FROM memory_entity_fts WHERE entity_id = ?", (entity_id,))
            connection.execute("DELETE FROM memory_entity_vectors WHERE entity_id = ?", (entity_id,))
            return False
        stamp = float(now if now is not None else self.clock())
        sync_entity_aliases(connection, row, now=stamp)
        doc = sync_entity_fts(connection, entity_id, terms_fn=self.service._terms)
        if embedder is not None and doc:
            doc_digest = sha256(doc.encode("utf-8")).hexdigest()
            existing = connection.execute(
                """
                SELECT content_digest FROM memory_entity_vectors
                WHERE entity_id = ? AND embedding_model = ?
                """,
                (entity_id, embedder.name),
            ).fetchone()
            if existing is None or existing["content_digest"] != doc_digest:
                blob = _encode_vector(embedder, doc)
                if blob is not None:
                    connection.execute(
                        """
                        INSERT INTO memory_entity_vectors(entity_id, embedding_model, vector, content_digest, updated_at)
                        VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(entity_id, embedding_model) DO UPDATE SET
                            vector = excluded.vector,
                            content_digest = excluded.content_digest,
                            updated_at = excluded.updated_at
                        """,
                        (entity_id, embedder.name, blob, doc_digest, stamp),
                    )
        return True

    def sync_partition_vectors(self, connection, *, team_id: str, project_id: str, visibility: str, embedder) -> int:
        """Write-time helper: embed any entities in the exact partition whose vector is missing or stale."""
        rows = connection.execute(
            """
            SELECT e.* FROM memory_entities AS e
            WHERE e.team_id = ? AND e.project_id = ? AND e.visibility = ?
            """,
            (team_id, project_id, visibility),
        ).fetchall()
        existing_digests = {
            r["entity_id"]: r["content_digest"]
            for r in connection.execute(
                """
                SELECT v.entity_id, v.content_digest FROM memory_entity_vectors AS v
                JOIN memory_entities AS e ON e.id = v.entity_id
                WHERE v.embedding_model = ? AND e.team_id = ? AND e.project_id = ? AND e.visibility = ?
                """,
                (embedder.name, team_id, project_id, visibility),
            ).fetchall()
        }
        to_embed: list[tuple[str, str, str]] = []
        for row in rows:
            doc = _entity_index_document(connection, row)
            if not doc:
                continue
            digest = sha256(doc.encode("utf-8")).hexdigest()
            if existing_digests.get(row["id"]) != digest:
                to_embed.append((row["id"], doc, digest))
        if not to_embed:
            return 0
        now = self.clock()
        written = 0
        for start in range(0, len(to_embed), 32):
            batch = to_embed[start:start + 32]
            try:
                vectors = embedder.embed([item[1] for item in batch])
            except Exception:
                return written
            if not vectors or len(vectors) != len(batch):
                return written
            for (eid, _doc, digest), raw_vec in zip(batch, vectors):
                vec = array("f", raw_vec)
                if not vec or not any(vec) or not all(map(math.isfinite, vec)):
                    continue
                connection.execute(
                    """
                    INSERT INTO memory_entity_vectors(entity_id, embedding_model, vector, content_digest, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(entity_id, embedding_model) DO UPDATE SET
                        vector = excluded.vector,
                        content_digest = excluded.content_digest,
                        updated_at = excluded.updated_at
                    """,
                    (eid, embedder.name, vec.tobytes(), digest, now),
                )
                written += 1
        return written

    def _vector_rank_partition(
        self,
        connection,
        *,
        team_id: str,
        project_id: str,
        visibility: str,
        query_text: str,
        embedder,
        pool: int,
    ) -> list[str]:
        try:
            q_vecs = embedder.embed([query_text])
            if q_vecs is None or len(q_vecs)!=1:return []
            q_arr = array("f", q_vecs[0])
        except Exception:
            return []
        if not q_arr or not any(q_arr) or not all(map(math.isfinite, q_arr)):
            return []
        rows = connection.execute(
            """
            SELECT v.entity_id, v.vector FROM memory_entity_vectors AS v
            JOIN memory_entities AS e ON e.id = v.entity_id
            WHERE v.embedding_model = ? AND e.team_id = ? AND e.project_id = ? AND e.visibility = ?
            """,
            (embedder.name, team_id, project_id, visibility),
        ).fetchall()
        dim = len(q_arr)
        valid = [r for r in rows if len(r["vector"]) == dim * 4]
        if not valid:
            return []
        if _np is not None:
            matrix = _np.frombuffer(b"".join(r["vector"] for r in valid), dtype=_np.float32).reshape(len(valid), dim)
            q_np = _np.asarray(q_arr, dtype=_np.float32)
            norms = _np.linalg.norm(matrix, axis=1) * _np.linalg.norm(q_np)
            dots = matrix @ q_np
            usable = (norms > 0) & _np.isfinite(norms) & _np.isfinite(dots)
            scores = _np.divide(dots, norms, out=_np.zeros_like(dots), where=usable)
            scored = [(r["entity_id"], float(s)) for r, s, ok in zip(valid, scores.tolist(), usable.tolist()) if ok and s > 0.0]
        else:
            scored = []
            for r in valid:
                vec = array("f")
                vec.frombytes(r["vector"])
                if any(vec) and all(map(math.isfinite, vec)):
                    score = _cosine(q_arr, vec)
                    if score > 0.0:
                        scored.append((r["entity_id"], score))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return [eid for eid, _ in scored[:pool]]

    def search_entities(
        self,
        connection,
        actor: dict,
        project_id: str,
        visibility: str,
        query_text: str,
        *,
        embedder=None,
        limit: int = 12,
        snapshot_at: float | None = None,
        role_ceiling: dict[str, str] | None = None,
    ) -> list[dict]:
        """Partition-isolated Top-K canonical entity recall (exact/alias + FTS + optional vector RRF)."""
        if visibility not in ("project", "owners"):
            raise StoreError(422, "invalid_memory_visibility")
        self.service._require_project_access(
            connection, actor, project_id, visibility=visibility, role_ceiling=role_ceiling
        )
        team_id, _ = self.service._scope_partition(connection, project_id)
        limit = max(1, min(100, int(limit)))
        pool = max(40, limit * 5)
        snap_at = float(snapshot_at if snapshot_at is not None else self.clock())
        clean_query = (query_text or "").strip()

        scores: dict[str, float] = defaultdict(float)
        if clean_query:
            # 1. Exact/alias O(log N) lookup strictly inside (team_id, project_id, visibility).
            q_key = normalize_key(clean_query)
            terms = self.service._terms(clean_query)
            alias_keys = list(dict.fromkeys([k for k in [q_key, *(normalize_key(t) for t in terms[:24])] if k]))
            if alias_keys:
                ph = ", ".join("?" for _ in alias_keys)
                for row in connection.execute(
                    f"""
                    SELECT entity_id, alias_key FROM memory_entity_aliases
                    WHERE team_id = ? AND project_id = ? AND visibility = ? AND alias_key IN ({ph})
                    """,
                    (team_id, project_id, visibility, *alias_keys),
                ).fetchall():
                    scores[row["entity_id"]] += 1.0 if row["alias_key"] == q_key else 0.15

            # 2. FTS5 BM25 recall on memory_entity_fts.
            expr = _fts_expr(terms)
            if expr:
                fts_rows = connection.execute(
                    """
                    SELECT entity_id FROM memory_entity_fts
                    WHERE memory_entity_fts MATCH ? AND team_id = ? AND project_id = ? AND visibility = ?
                    ORDER BY bm25(memory_entity_fts) ASC
                    LIMIT ?
                    """,
                    (expr, team_id, project_id, visibility, pool),
                ).fetchall()
                for rank, row in enumerate(fts_rows, start=1):
                    scores[row["entity_id"]] += 1.0 / (60.0 + rank)

            # 3. Optional dense vector recall (strictly inside partition).
            if embedder is not None:
                vec_ids = self._vector_rank_partition(
                    connection,
                    team_id=team_id,
                    project_id=project_id,
                    visibility=visibility,
                    query_text=clean_query,
                    embedder=embedder,
                    pool=pool,
                )
                for rank, eid in enumerate(vec_ids, start=1):
                    scores[eid] += 1.0 / (60.0 + rank)

            ordered_ids = sorted(scores, key=lambda eid: (-scores[eid], eid))[:pool]
        else:
            ordered_ids = [
                r["id"]
                for r in connection.execute(
                    """
                    SELECT id FROM memory_entities
                    WHERE team_id = ? AND project_id = ? AND visibility = ?
                    ORDER BY updated_at DESC, id ASC LIMIT ?
                    """,
                    (team_id, project_id, visibility, pool),
                ).fetchall()
            ]
            for rank, eid in enumerate(ordered_ids, start=1):
                scores[eid] = 1.0 / (60.0 + rank)

        results: list[dict] = []
        for eid in ordered_ids:
            erow = connection.execute(
                """
                SELECT * FROM memory_entities
                WHERE id = ? AND team_id = ? AND project_id = ? AND visibility = ?
                """,
                (eid, team_id, project_id, visibility),
            ).fetchone()
            if erow is None:
                continue
            live_edges = [
                edge
                for edge in connection.execute(
                    """
                    SELECT * FROM memory_edges
                    WHERE team_id = ? AND project_id = ? AND visibility = ?
                      AND expired_at IS NULL
                      AND authority_status IN ('approved', 'proposed')
                      AND valid_at <= ?
                      AND (valid_until IS NULL OR valid_until > ?)
                      AND (subject_entity_id = ? OR object_entity_id = ?)
                    ORDER BY CASE WHEN authority_status = 'approved' THEN 0 ELSE 1 END,
                             valid_at DESC, created_at DESC, id DESC
                    """,
                    (team_id, project_id, visibility, snap_at, snap_at, eid, eid),
                ).fetchall()
                if self.service._edge_sources_visible(connection, actor["id"], edge) is not None
            ]
            if not live_edges:
                continue
            subj_edges = [edge for edge in live_edges if edge["subject_entity_id"] == eid]
            active_states = []
            seen_states = set()
            for edge in subj_edges:
                skey = (edge["predicate_kind"], edge["relation"], edge["value_text"], edge["condition_text"])
                if skey in seen_states:
                    continue
                seen_states.add(skey)
                entry = {
                    "edge_id": edge["id"],
                    "predicate_kind": edge["predicate_kind"],
                    "relation": edge["relation"],
                    "value": edge["value_text"][:160],
                    "authority_status": edge["authority_status"],
                    "dependency_state": edge["dependency_state"],
                }
                if edge["condition_text"]:
                    entry["condition"] = edge["condition_text"][:120]
                if edge["valid_until"] is not None:
                    entry["valid_until"] = iso_time(edge["valid_until"])
                active_states.append(entry)
                if len(active_states) >= 6:
                    break
            results.append({
                "id": erow["id"],
                "name": erow["name"],
                "entity_type": erow["entity_type"],
                "description": erow["description"] or "",
                "aliases": json.loads(erow["aliases_json"] or "[]"),
                "canonical_rule_key": erow["canonical_rule_key"],
                "lifecycle_status": erow["lifecycle_status"] or "active",
                "active_states": active_states,
                "score": round(float(scores[eid]), 6),
            })
            if len(results) >= limit:
                break
        return results

    def search_rules(
        self,
        connection,
        actor: dict,
        project_id: str,
        visibility: str,
        query_text: str,
        *,
        limit: int = 12,
        snapshot: tuple[int, float] | None = None,
        role_ceiling: dict[str, str] | None = None,
    ) -> list[dict]:
        """Retrieve Top-K active published rules in the exact (project_id, visibility) partition."""
        if visibility not in ("project", "owners"):
            raise StoreError(422, "invalid_memory_visibility")
        self.service._require_project_access(
            connection, actor, project_id, visibility=visibility, role_ceiling=role_ceiling
        )
        limit = max(1, min(100, int(limit)))
        snap = snapshot or (self.store.database.revision(connection), self.clock())
        active_sql, active_args = active_version("p", snap)
        rows = connection.execute(
            f"""
            SELECT p.rule_key, p.version_id, p.source_id, p.revision, p.effective_at,
                   s.visibility, s.digest,
                   (
                       SELECT r.subject FROM schedule_reviews AS r
                       WHERE r.project_id = p.project_id AND r.rule_key = p.rule_key
                         AND r.version_id = p.version_id
                         AND r.status = 'approved'
                       ORDER BY r.reviewed_at DESC, r.id DESC LIMIT 1
                   ) AS subject
            FROM knowledge_publications AS p
            JOIN sources AS s ON s.id = p.source_id
            WHERE p.project_id = ? AND s.visibility = ? AND s.status = 'ready' AND {active_sql}
            ORDER BY p.revision DESC
            """,
            (project_id, visibility, *active_args),
        ).fetchall()

        q_key = normalize_key(query_text)
        q_terms = set(self.service._terms(query_text)) if (query_text or "").strip() else set()
        candidates: list[dict] = []
        for row in rows:
            try:
                src = self.store._source(connection, actor, row["source_id"])
            except StoreError:
                continue
            if src["status"] != "ready" or src["visibility"] != visibility or src["digest"] != row["digest"]:
                continue
            statement = self.store.blobs.path(src["digest"]).read_text(encoding="utf-8").strip()
            subject = (row["subject"] or row["rule_key"]).strip()
            if q_terms or q_key:
                subj_key = normalize_key(subject)
                doc_terms = set(self.service._terms(f"{subject} {statement}"))
                overlap = len(q_terms & doc_terms) / len(q_terms) if q_terms else 0.0
                exact_boost = 1.0 if q_key and (q_key == subj_key or q_key in subj_key or subj_key in q_key) else 0.0
                score = exact_boost + overlap
                if score <= 0.0:
                    continue
            else:
                score = 1.0
            candidates.append({
                "rule_key": row["rule_key"],
                "subject": subject,
                "statement": statement[:300],
                "version_id": row["version_id"],
                "source_id": row["source_id"],
                "revision": row["revision"],
                "score": round(float(score), 6),
            })
        candidates.sort(key=lambda item: (-item["score"], -item["revision"], item["rule_key"]))
        return candidates[:limit]

    def _active_replacement_edge(self, connection, actor_id: str, old_edge, *, snap_revision: int, snap_at: float) -> dict | None:
        """Follow supersedes chain (or active slot match) to locate the newest visible authoritative edge."""
        current_id = old_edge["id"]
        visited = {current_id}
        latest_row = None
        for _ in range(16):
            nxt = connection.execute(
                """
                SELECT e.*, subj.name AS subject_name
                FROM memory_edges AS e
                JOIN memory_entities AS subj ON subj.id = e.subject_entity_id
                WHERE e.supersedes_edge_id = ? AND e.project_id = ? AND e.visibility = ?
                  AND e.authority_status IN ('approved', 'superseded')
                  AND e.created_revision <= ? AND e.valid_at <= ?
                ORDER BY e.valid_at DESC, e.created_revision DESC LIMIT 1
                """,
                (current_id, old_edge["project_id"], old_edge["visibility"], snap_revision, snap_at),
            ).fetchone()
            if nxt is None or nxt["id"] in visited:
                break
            visited.add(nxt["id"])
            current_id = nxt["id"]
            if (
                (nxt["expired_revision"] is None or nxt["expired_revision"] > snap_revision)
                and (nxt["invalid_at"] is None or snap_at < nxt["invalid_at"])
                and (nxt["valid_until"] is None or snap_at < nxt["valid_until"])
            ):
                latest_row = nxt
        if latest_row is None:
            latest_row = connection.execute(
                """
                SELECT e.*, subj.name AS subject_name
                FROM memory_edges AS e
                JOIN memory_entities AS subj ON subj.id = e.subject_entity_id
                WHERE e.team_id = ? AND e.project_id = ? AND e.visibility = ?
                  AND e.subject_entity_id = ? AND e.predicate_kind = ?
                  AND (e.relation = ? OR (? IS NOT NULL AND e.rule_key = ?))
                  AND e.id != ? AND e.authority_status = 'approved'
                  AND e.created_revision <= ? AND e.valid_at <= ?
                  AND (e.expired_revision IS NULL OR e.expired_revision > ?)
                  AND (e.invalid_at IS NULL OR e.invalid_at > ?)
                  AND (e.valid_until IS NULL OR e.valid_until > ?)
                ORDER BY e.valid_at DESC, e.created_revision DESC LIMIT 1
                """,
                (
                    old_edge["team_id"], old_edge["project_id"], old_edge["visibility"],
                    old_edge["subject_entity_id"], old_edge["predicate_kind"],
                    old_edge["relation"], old_edge["rule_key"], old_edge["rule_key"],
                    old_edge["id"], snap_revision, snap_at, snap_revision, snap_at, snap_at,
                ),
            ).fetchone()
        if latest_row is None:
            return None
        sources = self.service._edge_sources_visible(connection, actor_id, latest_row, snapshot_revision=snap_revision)
        if not sources:
            return None
        chunk_ids = []
        for s in sources:
            chunk_ids.extend(json.loads(s.get("chunk_ids_json") or "[]"))
        return {
            "id": latest_row["id"],
            "subject": latest_row["subject_name"],
            "relation": latest_row["relation"],
            "fact": latest_row["fact_text"],
            "value": latest_row["value_text"],
            "condition": latest_row["condition_text"],
            "source_ids": [s["source_id"] for s in sources],
            "chunk_ids": list(dict.fromkeys(chunk_ids)),
        }

    def find_edges_by_chunks(
        self,
        connection,
        actor: dict,
        chunk_ids: list[str],
        *,
        project_ids: list[str],
        snapshot: tuple[int, float] | None = None,
        role_ceiling: dict[str, str] | None = None,
    ) -> dict[str, list[dict]]:
        """Reverse mutual-index lookup: qa_chunk_id -> authorized semantic edges & governance states."""
        unique_chunks = [cid for cid in dict.fromkeys(chunk_ids) if isinstance(cid, str) and ":" in cid]
        if not unique_chunks or not project_ids:
            return {}
        roles = self.store._effective_project_roles(connection, actor, role_ceiling=role_ceiling)
        authorized = {pid for pid in project_ids if pid in roles}
        if not authorized:
            return {}
        snap_revision, snap_at = snapshot or (self.store.database.revision(connection), self.clock())
        source_ids = list(dict.fromkeys(cid.rsplit(":", 1)[0] for cid in unique_chunks))
        chunk_set = set(unique_chunks)
        ph = ", ".join("?" for _ in source_ids)
        rows = connection.execute(
            f"""
            SELECT mes.edge_id, mes.source_id, mes.chunk_ids_json, mes.char_start, mes.char_end,
                   e.*, subj.name AS subject_name, subj.lifecycle_status AS subject_lifecycle_status,
                   obj.name AS object_name
            FROM memory_edge_sources AS mes
            JOIN memory_edges AS e ON e.id = mes.edge_id
            JOIN memory_entities AS subj ON subj.id = e.subject_entity_id
            LEFT JOIN memory_entities AS obj ON obj.id = e.object_entity_id
            WHERE mes.source_id IN ({ph})
              AND e.created_revision <= ?
              AND e.valid_at <= ?
            ORDER BY e.valid_at DESC, e.created_revision DESC
            """,
            (*source_ids, snap_revision, snap_at),
        ).fetchall()

        by_chunk: dict[str, list[dict]] = defaultdict(list)
        seen_pair: set[tuple[str, str]] = set()
        for row in rows:
            if row["project_id"] not in authorized:
                continue
            if row["visibility"] not in self.service._allowed_visibilities(roles[row["project_id"]]):
                continue
            if row["authority_status"] == "retracted":
                continue
            bound_chunks = [cid for cid in json.loads(row["chunk_ids_json"] or "[]") if cid in chunk_set]
            if not bound_chunks:
                continue
            sources = self.service._edge_sources_visible(connection, actor["id"], row, snapshot_revision=snap_revision)
            if sources is None:
                continue
            is_superseded = (
                row["authority_status"] == "superseded"
                and (row["expired_revision"] is None or row["expired_revision"] <= snap_revision)
                and (row["invalid_at"] is None or snap_at >= row["invalid_at"])
            )
            is_expired_ttl = row["valid_until"] is not None and snap_at >= row["valid_until"]
            is_stale = False
            stale_by = None
            if row["dependency_state"] == "stale_recheck":
                if row["stale_by_edge_id"]:
                    trig = connection.execute(
                        """
                        SELECT e.*, subj.name AS subject_name
                        FROM memory_edges AS e
                        JOIN memory_entities AS subj ON subj.id = e.subject_entity_id
                        WHERE e.id = ? AND e.project_id = ? AND e.visibility = ?
                        """,
                        (row["stale_by_edge_id"], row["project_id"], row["visibility"]),
                    ).fetchone()
                    if (
                        trig is not None
                        and trig["created_revision"] <= snap_revision
                        and trig["valid_at"] <= snap_at
                        and (trig["expired_revision"] is None or trig["expired_revision"] > snap_revision)
                        and (trig["invalid_at"] is None or snap_at < trig["invalid_at"])
                        and (trig["valid_until"] is None or snap_at < trig["valid_until"])
                    ):
                        trig_sources = self.service._edge_sources_visible(
                            connection, actor["id"], trig, snapshot_revision=snap_revision
                        )
                        if trig_sources:
                            is_stale = True
                            trig_chunks: list[str] = []
                            for ts in trig_sources:
                                trig_chunks.extend(json.loads(ts.get("chunk_ids_json") or "[]"))
                            stale_by = {
                                "id": trig["id"],
                                "subject": trig["subject_name"],
                                "relation": trig["relation"],
                                "fact": trig["fact_text"],
                                "value": trig["value_text"],
                                "condition": trig["condition_text"],
                                "source_ids": [ts["source_id"] for ts in trig_sources],
                                "chunk_ids": list(dict.fromkeys(trig_chunks)),
                            }
                else:
                    is_stale = True
            if is_superseded:
                effective_status = "superseded"
            elif is_expired_ttl:
                effective_status = "expired_ttl"
            elif row["authority_status"] == "proposed":
                effective_status = "proposed"
            elif is_stale:
                effective_status = "stale_recheck"
            else:
                effective_status = "active"
            replacement = (
                self._active_replacement_edge(connection, actor["id"], row, snap_revision=snap_revision, snap_at=snap_at)
                if effective_status == "superseded"
                else None
            )
            payload = {
                "edge_id": row["id"],
                "project_id": row["project_id"],
                "visibility": row["visibility"],
                "subject_entity_id": row["subject_entity_id"],
                "object_entity_id": row["object_entity_id"],
                "subject": row["subject_name"],
                "subject_lifecycle_status": row["subject_lifecycle_status"] or "active",
                "object": row["object_name"],
                "predicate_kind": row["predicate_kind"],
                "relation": row["relation"],
                "fact": row["fact_text"],
                "value": row["value_text"],
                "condition": row["condition_text"],
                "authority_status": row["authority_status"],
                "effective_status": effective_status,
                "dependency_state": row["dependency_state"],
                "stale_reason": row["stale_reason"],
                "stale_by": stale_by,
                "valid_from": iso_time(row["valid_at"]),
                "valid_until": iso_time(row["valid_until"]) if row["valid_until"] is not None else None,
                "replacement": replacement,
            }
            for cid in bound_chunks:
                if (cid, row["id"]) in seen_pair:
                    continue
                seen_pair.add((cid, row["id"]))
                by_chunk[cid].append(payload)
        return dict(by_chunk)
