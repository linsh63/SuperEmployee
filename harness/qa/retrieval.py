"""SQLite lexical and dense retrieval over an authorized scope."""

from array import array
from collections import Counter, defaultdict
import json
import logging
import math
import os
import re
from threading import Lock
from time import perf_counter, time

try:
    import numpy as _np
except ImportError:  # pragma: no cover - optional pure-stdlib fallback
    _np = None

from harness.backend.knowledge import active_version, shared_override_filter, version_filter
from harness.backend.runtime import measure
from harness.backend.store import SHARED_PROJECT, StoreError
from harness.backend.meeting_artifacts import unique_evidence
from harness.ingestion.schema import CHANGE_EVIDENCE, PROJECTION_ACCESS
from .chunking import chunk_document
from .providers import EmbeddingUnavailable, configured_reranker


RETRIEVAL_STAGE_ID_FIELDS = ("lexical_ids", "vector_ids", "shortlist_ids", "graph_expanded_ids",
                             "replacement_ids", "pre_rerank_top_ids", "post_rerank_top_ids", "evidence_ids")


logger = logging.getLogger(__name__)
_STOP_WORDS = frozenset("""
    请问 咱们 这边 一下 多少 怎么 什么 哪个 哪些 是否 可以 需要 目前 现在 根据 按照 关于 相关
    的 了 吗 呢 吧 是 在 有 和 与 及 等 您 你 我 他 就 于 即 为 从 以 将 中 啥
    a an the of to and or for is are was were be in on this that what which how please can would
""".split())
_IDENTIFIER = re.compile(r"[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)*")


def chunks(text):
    for part in chunk_document(text):
        yield part.body


def _identifiers(text):
    return list(dict.fromkeys(token.lower() for token in _IDENTIFIER.findall(text)
                              if any(c.isdigit() for c in token) and any(c.isalpha() for c in token)))


def _identifier_term(value):
    # unicode61 splits punctuation. Encoding preserves an identifier as a single exact FTS term.
    return "qaexact" + value.encode("ascii").hex()


def _rrf_scores(rankings):
    scores = defaultdict(float)
    for ranking in rankings:
        for number, item in enumerate(ranking, start=1):
            scores[item] += 1 / (60 + number)
    return scores


def reciprocal_rank_fusion(rankings, limit):
    scores = _rrf_scores(rankings)
    return sorted(scores, key=lambda item: (-scores[item], item))[:limit]


def _sigmoid(logit):
    exp = math.exp(-abs(logit))
    return 1.0 / (1.0 + exp) if logit >= 0 else exp / (1.0 + exp)


def _select_evidence(ranked, scores, limit):
    selected = []
    overflow = []
    per_source = Counter()
    for item in ranked:
        source = item["source_id"]
        if per_source[source] >= 3:
            overflow.append(item)
            continue
        selected.append(item)
        per_source[source] += 1
        if len(selected) == limit:
            break
    selected.extend(overflow[:limit - len(selected)])
    if selected and not any(item["knowledge_version_id"] is not None for item in selected):
        authority = next((item for item in ranked if item["knowledge_version_id"] is not None), None)
        if authority:
            weakest = min(reversed(selected), key=lambda item: scores[item["id"]])
            if scores[authority["id"]] >= 0.8 * scores[weakest["id"]]:
                same_source = [item for item in selected if item["source_id"] == authority["source_id"]]
                pool = same_source if len(same_source) >= 3 else selected
                replace = min(reversed(pool), key=lambda item: scores[item["id"]])
                selected[selected.index(replace)] = authority
    by_id = {item["id"] for item in selected}
    return [item for item in ranked if item["id"] in by_id]


def scope_filter(roles, projects, snapshot=None, *, inherit_unassigned_shared=False, actor_id=None,
                 channel="knowledge"):
    if not projects or any(project not in roles for project in projects):
        raise StoreError(404, "not_found")

    clauses, args = [], []
    for project in projects:
        visibility = "(s.visibility = 'project' OR ? = 'owner')"
        if project != SHARED_PROJECT:
            clauses.append(f"(s.project_id = ? AND {visibility})")
            args.extend((project, roles[project]))
            if SHARED_PROJECT in roles:
                inherited = """OR (
                    NOT EXISTS (SELECT 1 FROM source_applicability AS a WHERE a.source_id = s.id)
                    AND NOT EXISTS (SELECT 1 FROM governed_sources AS g WHERE g.source_id = s.id)
                )""" if inherit_unassigned_shared else ""
                override, override_args = (
                    shared_override_filter(project, roles[project], snapshot) if snapshot else ("1", ())
                )
                clauses.append(f"""(s.project_id = 'shared' AND {visibility}
                    AND (EXISTS (SELECT 1 FROM source_applicability AS a WHERE a.source_id = s.id
                        AND a.project_id IN (?, 'shared')) {inherited}) AND {override})""")
                args.extend((roles[SHARED_PROJECT], project, *override_args))
        else:
            clauses.append(f"""(s.project_id = 'shared' AND {visibility} AND (
                NOT EXISTS (SELECT 1 FROM source_applicability AS a WHERE a.source_id = s.id)
                OR EXISTS (SELECT 1 FROM source_applicability AS a
                    WHERE a.source_id = s.id AND a.project_id = 'shared')))""")
            args.append(roles[project])
    scope = "(" + " OR ".join(clauses) + ")"
    if snapshot:
        versions, version_args = version_filter(snapshot)
        scope = f"{scope} AND {versions}"
        args.extend(version_args)
    if channel == "knowledge":
        scope += f" AND NOT {CHANGE_EVIDENCE}"
        scope += ' AND NOT EXISTS (SELECT 1 FROM unclassified_chat_sources raw WHERE raw.source_id=s.id)'
    elif channel in {"changes", "decisions", "pending_changes", "discussion"}:
        criteria = {
            "changes": "1",  # Compatibility with explicitly requested change-only searches.
            "decisions": "e.kind IN ('owner_decision', 'cancellation') AND e.owner_verified = 1",
            "pending_changes": "e.kind IN ('proposal', 'suspected_rule_change')",
            "discussion": "e.kind IN ('reported_decision', 'schedule_change') OR "
                          "(e.kind = 'cancellation' AND e.owner_verified = 0)",
        }[channel]
        change_scope=f"EXISTS (SELECT 1 FROM segment_change_evidence AS e WHERE e.source_id = s.id AND ({criteria}))"
        if channel=='discussion':
            change_scope=f"({change_scope} OR EXISTS (SELECT 1 FROM unclassified_chat_sources raw WHERE raw.source_id=s.id))"
        scope += f' AND {change_scope}'
    if snapshot and channel != "knowledge":
        scope += """ AND NOT EXISTS (
            SELECT 1 FROM segment_change_evidence AS x WHERE x.source_id = s.id AND x.occurred_at > ?
        )"""
        args.append(snapshot[1])
    return f"{scope} AND {PROJECTION_ACCESS}", [*args, actor_id]


def _indexed_scope(roles, projects, snapshot, actor_id, channel):
    scope, args = scope_filter(roles, projects, snapshot, actor_id=actor_id, channel=channel)
    if snapshot is not None:
        scope += """ AND EXISTS (SELECT 1 FROM qa_index_availability AS a
                                 WHERE a.source_id = s.id AND a.revision <= ?)"""
        args.append(snapshot[0])
    return scope, args


def _embedding_vectors(embedded, count):
    try:
        if len(embedded) != count:
            return None
        vectors = [array("f", vector) for vector in embedded]
    except (TypeError, ValueError, OverflowError):
        return None
    if not vectors:
        return None
    dimensions = len(vectors[0])
    if not all(len(vector) == dimensions and any(vector) and all(map(math.isfinite, vector)) for vector in vectors):
        return None
    return vectors


def cosine(left, right):
    dot = sum(a * b for a, b in zip(left, right))
    norm = math.sqrt(sum(a * a for a in left) * sum(b * b for b in right))
    return dot / norm if norm else 0.0


class SQLiteRetriever:
    def __init__(self, store, embedder, *, reranker=None, vector_index=None):
        self.store = store
        self.embedder = embedder
        self.reranker = configured_reranker(embedder) if reranker is None else reranker
        from .vector_index import vector_index_for
        self.vector_index=vector_index if vector_index is not None else vector_index_for(store)
        self._tokenizer = None
        self._tokenizer_lock = Lock()

    def warmup(self):
        """Preload jieba dictionary and local embedding/rerank models to eliminate first-query cold start."""
        started = perf_counter()
        tokenizer_ready = False
        try:
            self._terms("预热")
            tokenizer_ready = True
        except Exception as error:
            logger.debug("Retriever tokenizer warmup skipped: %s", type(error).__name__)
        embedder_warmup = getattr(self.embedder, "warmup", None)
        embedder_ready = bool(embedder_warmup()) if callable(embedder_warmup) else False
        reranker_warmup = getattr(self.reranker, "warmup", None) if self.reranker is not None else None
        reranker_ready = bool(reranker_warmup()) if callable(reranker_warmup) else False
        elapsed_ms = round((perf_counter() - started) * 1000, 1)
        logger.info(
            "retriever_warmup_done elapsed_ms=%.1f tokenizer=%s embedder=%s reranker=%s",
            elapsed_ms, tokenizer_ready, embedder_ready, reranker_ready,
        )
        return {
            "elapsed_ms": elapsed_ms,
            "tokenizer": tokenizer_ready,
            "embedder": embedder_ready,
            "reranker": reranker_ready,
        }

    def _terms(self, text):
        with self._tokenizer_lock:
            if self._tokenizer is None:
                from jieba import Tokenizer

                tokenizer = Tokenizer()
                tokenizer.tmp_dir = str(self.store.database.path.parent)
                tokenizer.cache_file = "jieba.cache"
                self._tokenizer = tokenizer
            return [term.strip().casefold() for term in self._tokenizer.cut_for_search(text)
                    if term.strip() and any(char.isalnum() for char in term)]

    def _query_terms(self, text):
        identifiers = _identifiers(text)
        terms = list(dict.fromkeys((*self._terms(text), *identifiers)))
        filtered = [term for term in terms if term not in _STOP_WORDS]
        return filtered or terms, {_identifier_term(identifier) for identifier in identifiers}

    def _index_terms(self, text):
        identifiers = _identifiers(text)
        return " ".join((*self._terms(text), *identifiers, *map(_identifier_term, identifiers)))

    def retry_incomplete(self):
        with self.store.database.connect(write=True) as connection:
            connection.execute("DELETE FROM qa_index WHERE dense_ready = 0")

    def index_next(self):
        with self.store.database.connect() as connection:
            source = connection.execute("""
                SELECT s.id, s.name, f.body FROM sources AS s
                JOIN source_fts AS f ON f.source_id = s.id
                LEFT JOIN qa_index AS i ON i.source_id = s.id
                WHERE s.status = 'ready'
                  AND NOT EXISTS (SELECT 1 FROM feishu_recalled_sources r WHERE r.source_id = s.id)
                  AND NOT EXISTS (
                      SELECT 1 FROM space_sources sx JOIN space_items si ON si.id = sx.item_id
                      WHERE sx.source_id = s.id AND (si.deleted_at IS NOT NULL OR sx.version < si.version)
                  )
                  AND (i.source_id IS NULL OR i.embedding_model != ? OR EXISTS (
                    SELECT 1 FROM qa_chunks AS old WHERE old.source_id = s.id
                    AND (old.char_start IS NULL OR old.char_end IS NULL)
                ))
                ORDER BY s.id LIMIT 1
            """, (self.embedder.name,)).fetchone()
        if source is None:
            return False

        parts = chunk_document(source["body"], filename=source["name"])
        tokenized = [self._index_terms(part.search_text) for part in parts]
        vectors = None
        if parts:
            try:
                embedded = self.embedder.embed([part.search_text for part in parts])
                vectors = _embedding_vectors(embedded, len(parts))
            except EmbeddingUnavailable:
                pass

        with self.store.database.connect(write=True) as connection:
            still_valid = connection.execute("""
                SELECT 1 FROM sources AS s
                WHERE s.id = ? AND s.status = 'ready'
                  AND NOT EXISTS (SELECT 1 FROM feishu_recalled_sources r WHERE r.source_id = s.id)
                  AND NOT EXISTS (
                      SELECT 1 FROM space_sources sx JOIN space_items si ON si.id = sx.item_id
                      WHERE sx.source_id = s.id AND (si.deleted_at IS NOT NULL OR sx.version < si.version)
                  )
            """, (source["id"],)).fetchone()
            if not still_valid:
                connection.execute("DELETE FROM qa_fts WHERE chunk_id IN (SELECT id FROM qa_chunks WHERE source_id = ?)",
                                   (source["id"],))
                connection.execute("DELETE FROM qa_chunks WHERE source_id = ?", (source["id"],))
                connection.execute("DELETE FROM qa_index WHERE source_id = ?", (source["id"],))
                return True
            connection.execute("DELETE FROM qa_fts WHERE chunk_id IN (SELECT id FROM qa_chunks WHERE source_id = ?)",
                               (source["id"],))
            connection.execute("DELETE FROM qa_chunks WHERE source_id = ?", (source["id"],))
            for i, part in enumerate(parts, start=1):
                chunk_id = f"{source['id']}:{i}"
                vector = vectors[i - 1].tobytes() if vectors is not None else None
                connection.execute("""
                    INSERT INTO qa_chunks(id, source_id, ordinal, body, vector, char_start, char_end)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (chunk_id, source["id"], i, part.body, vector, part.char_start, part.char_end))
                connection.execute("INSERT INTO qa_fts(chunk_id, tokens) VALUES (?, ?)", (chunk_id, tokenized[i - 1]))
            connection.execute("""
                INSERT INTO qa_index(source_id, embedding_model, dense_ready) VALUES (?, ?, ?)
                ON CONFLICT(source_id) DO UPDATE SET
                    embedding_model = excluded.embedding_model, dense_ready = excluded.dense_ready
            """, (source["id"], self.embedder.name, int(vectors is not None or not parts)))
            from harness.operating_memory.catalog import rebind_source_chunks_in_transaction
            rebind_source_chunks_in_transaction(connection, source["id"], source_text=source["body"])
            revision = self.store.database.bump_revision(connection)
            connection.execute("INSERT OR IGNORE INTO qa_index_availability VALUES (?, ?)", (source["id"], revision))
            # Enqueue operating-memory extraction for Space revisions strictly AFTER
            # qa_index_availability activates space_items.active_version, skipping rollbacks
            # (never re-extract stale rolled-back history) and unreviewed non-owner edits.
            from harness.operating_memory.extractor import OperatingMemoryExtractor, auto_extract_enabled
            if auto_extract_enabled():
                activated = connection.execute("""
                    SELECT x.item_id, x.version, e.actor_id, e.action
                    FROM space_sources x
                    JOIN space_items i ON i.id = x.item_id
                    LEFT JOIN space_edits e
                        ON e.item_id = x.item_id AND e.version = x.version AND e.action != 'delete'
                    WHERE x.source_id = ? AND i.deleted_at IS NULL AND i.active_version = x.version
                """, (source["id"],)).fetchone()
                if activated is not None and activated["action"] != "rollback":
                    extractor = OperatingMemoryExtractor(self.store, None)
                    for sx in connection.execute("""
                        SELECT x.source_id, s.project_id, s.imported_by
                        FROM space_sources x JOIN sources s ON s.id = x.source_id
                        WHERE x.item_id = ? AND x.version = ? AND s.status = 'ready'
                    """, (activated["item_id"], activated["version"])).fetchall():
                        editor_id = activated["actor_id"] or sx["imported_by"]
                        editor = self.store.actor_by_id(connection, editor_id)
                        is_owner = self.store._project_roles(connection, editor).get(sx["project_id"]) == "owner"
                        if is_owner or activated["action"] == "governance_apply":
                            extractor.enqueue_in_transaction(
                                connection, editor_id, sx["source_id"], trigger_kind="document_ready",
                            )
        return True

    def _lexical(self, connection, scope, args, terms, identifiers, pool):
        query_terms = set(terms)
        matching = " OR ".join('"' + word.replace('"', '""') + '"' for word in sorted(query_terms | identifiers))
        if not matching:
            return [], {}
        # Exact BM25 prefix, then live ACL. Growing the prefix (rather than
        # silently dropping unauthorized hits) preserves legacy top-K semantics
        # without executing the projection predicate for every corpus match.
        capacity=max(64,pool*2)
        cache=getattr(connection,'lexical_prefixes',None)
        stamp=(connection.execute('PRAGMA data_version').fetchone()[0],connection.total_changes) if cache is not None else None
        while True:
            raw=cache.lookup(stamp,(matching,capacity)) if cache is not None else None
            if raw is None:
                raw=connection.execute('''SELECT chunk_id AS id,tokens FROM qa_fts WHERE qa_fts MATCH ?
                    ORDER BY bm25(qa_fts),chunk_id LIMIT ?''',(matching,capacity)).fetchall()
                if cache is not None:cache.save((matching,capacity),raw)
            allowed=connection.execute(f'''SELECT c.id,i.embedding_model,i.dense_ready FROM qa_chunks c
                CROSS JOIN sources s ON s.id=c.source_id LEFT JOIN qa_index i ON i.source_id=s.id
                WHERE c.id IN (SELECT value FROM json_each(?)) AND s.status='ready' AND {scope}''',
                (json.dumps([r['id'] for r in raw]),*args)).fetchall() if raw else []
            by_id={r['id']:dict(r) for r in allowed}
            rows=[{**by_id[r['id']],'tokens':r['tokens']} for r in raw if r['id'] in by_id][:pool]
            if len(rows)>=pool or len(raw)<capacity:break
            capacity*=4
        features = {}
        for row in rows:
            tokens = set(row["tokens"].split())
            features[row["id"]] = (
                len(identifiers & tokens) / len(identifiers) if identifiers else 0.0,
                len(query_terms & tokens) / len(query_terms) if query_terms else 0.0,
            )
        rows.sort(key=lambda row: tuple(-value for value in features[row["id"]]))
        return rows, features

    def _dense(self, connection, scope, args, query_vector, pool, *, project_ids=None):
        if project_ids is not None:
            capacity=max(64,pool*2)
            while True:
                raw=self.vector_index.candidates(connection,self.embedder.name,project_ids,query_vector,capacity)
                allowed={r[0] for r in connection.execute(f'''SELECT c.id FROM qa_chunks c CROSS JOIN sources s ON s.id=c.source_id
                    CROSS JOIN qa_index i ON i.source_id=s.id WHERE c.id IN (SELECT value FROM json_each(?))
                    AND s.status='ready' AND i.embedding_model=? AND {scope}''',
                    (json.dumps(list(dict.fromkeys(item[0] for item in raw))),self.embedder.name,*args))} if raw else set()
                ids=[key for key,_,_ in raw if key in allowed]
                if len(ids)>=pool or len(raw)<capacity:return ids[:pool]
                capacity*=4
        # The expensive authorization predicate runs once per source, not once
        # per chunk. It is always re-evaluated in the caller's read snapshot.
        rows=connection.execute(f'''SELECT s.id,s.project_id FROM sources s JOIN qa_index i ON i.source_id=s.id
            WHERE s.status='ready' AND i.embedding_model=? AND {scope}''',(self.embedder.name,*args)).fetchall()
        partitions=defaultdict(set)
        for row in rows:partitions[row['project_id']].add(row['id'])
        ranked=[]
        for project,allowed in partitions.items():
            ranked.extend(self.vector_index.scores(connection,self.embedder.name,project,query_vector,allowed,pool))
        ranked.sort(key=lambda item: (-item[1], item[0]))
        return [item for item, _ in ranked[:pool]]

    @staticmethod
    def _candidate_scores(lexical, dense, features, has_identifiers):
        fused = _rrf_scores((lexical, dense))
        maximum = max(fused.values(), default=1)
        scores = {}
        for item, score in fused.items():
            exact, coverage = features.get(item, (0.0, 0.0))
            hybrid = 0.75 * score / maximum + 0.25 * coverage
            scores[item] = 0.8 * hybrid + 0.2 * exact if has_identifiers else hybrid
        return scores

    @staticmethod
    def _evidence(connection, shortlist, roles, projects, snapshot, actor_id, channel):
        if not shortlist:
            return []
        active, active_args = active_version("p", snapshot)
        placeholders = ", ".join("?" for _ in shortlist)
        rows = connection.execute(f"""
            SELECT c.id, c.source_id, c.ordinal, c.body, s.project_id, s.name, s.digest, p.version_id,
                   p.rule_key, p.published_at, p.effective_at, review_publication.review_id,
                   g.origin, g.container_id, origin.kind AS origin_kind,
                   e.kind AS change_kind, e.occurred_at, e.owner_verified,
                   COALESCE(e.occurred_at, cp.occurred_at) AS record_occurred_at,
                   cp.occurred_at AS source_recorded_at,
                   me.matter_id, mt.state AS matter_state,
                   EXISTS (SELECT 1 FROM unclassified_chat_sources raw WHERE raw.source_id=s.id) AS unclassified_chat
            FROM qa_chunks AS c JOIN sources AS s ON s.id = c.source_id
            LEFT JOIN knowledge_publications AS p ON p.source_id = s.id AND {active}
            LEFT JOIN schedule_review_publications review_publication ON review_publication.source_id=s.id
            LEFT JOIN source_projections AS xp ON xp.source_id = s.id
            LEFT JOIN segments AS g ON g.id = xp.segment_id
            LEFT JOIN containers AS origin ON origin.id = g.container_id
            LEFT JOIN container_record_provenance AS cp
                ON cp.container_id = g.container_id AND cp.record_id = json_extract(g.origin, '$.record_id')
            LEFT JOIN segment_change_evidence AS e ON e.source_id = s.id
            LEFT JOIN matter_events AS me ON me.source_id = s.id AND me.status = 'linked'
            LEFT JOIN matters AS mt ON mt.id = me.matter_id
            WHERE c.id IN ({placeholders})
        """, (*active_args, *shortlist)).fetchall()
        by_id = {row["id"]: row for row in rows}
        applicability = {}
        team_reviews = {}
        evidence = []
        for item in shortlist:
            row = by_id[item]
            project = row["project_id"]
            source = row["source_id"]
            if source not in applicability:
                applicable = [project]
                if project == SHARED_PROJECT:
                    applicable = []
                    for candidate in projects:
                        scope, args = scope_filter(roles, [candidate], snapshot, actor_id=actor_id, channel=channel)
                        if connection.execute(f"SELECT 1 FROM sources AS s WHERE s.id = ? AND {scope}",
                                              (source, *args)).fetchone():
                            applicable.append(candidate)
                applicability[source] = applicable
            locator = f"索引片段 {row['ordinal']}"
            if row["origin"]:
                origin = json.loads(row["origin"])
                if origin["record_id"] is None:
                    locator = f"原文字符 {origin['char_start']}–{origin['char_end']} · {locator}"
                else:
                    locator = (f"原文记录 {origin['record_id']} 字符 "
                               f"{origin['record_text_start']}–{origin['record_text_end']} · {locator}")
            entry = {
                "id": row["id"], "source_id": source, "name": row["name"],
                "project_id": project, "text": row["body"], "locator": locator,
                "applicable_project_ids": applicability[source], "knowledge_version_id": row["version_id"],
            }
            if row['unclassified_chat']:
                entry['source_review_state']='unclassified_chat'
            if source not in team_reviews:
                team_reviews[source] = [dict(review) for review in connection.execute(f"""
                    SELECT id,statement,CASE WHEN status!='pending' AND reviewed_at<=? AND reviewed_revision<=?
                        THEN status ELSE 'pending' END AS status FROM schedule_reviews
                    WHERE source_id=? AND source_digest=? AND queued_at<=? AND created_revision<=?
                    AND EXISTS (SELECT 1 FROM schedule_review_publications link JOIN sources s ON s.id=link.source_id
                        WHERE link.review_id=schedule_reviews.id AND {PROJECTION_ACCESS})
                    ORDER BY queued_at,id""",(snapshot[1],snapshot[0],source,row['digest'],snapshot[1],snapshot[0],actor_id))]
            if team_reviews[source]:
                entry['team_reviews'] = team_reviews[source]
            if row['version_id'] is not None:
                # Only the already-authorized, snapshot-active publication join
                # can supply these fields. Source prose is never a publication.
                entry['rule_publication'] = {
                    'rule_key': row['rule_key'], 'published_at': row['published_at'],
                    'effective_at': row['effective_at'],
                }
                if row['review_id']:
                    entry['rule_publication'].update(authority='member_vote',review_id=row['review_id'])
            if row["origin"]:
                entry.update(origin_container_id=row["container_id"], origin_start=origin["char_start"],
                             origin_kind=row["origin_kind"])
            if row["record_occurred_at"] is not None:
                entry["record_occurred_at"] = row["record_occurred_at"]
            if row["source_recorded_at"] is not None:
                entry["source_recorded_at"] = row["source_recorded_at"]
            if row["change_kind"]:
                entry["change_evidence"] = {"kind": row["change_kind"], "occurred_at": row["occurred_at"],
                                            "owner_verified": bool(row["owner_verified"])}
                if row["matter_id"]:
                    entry.update(matter_id=row["matter_id"], matter_state=row["matter_state"])
            evidence.append(entry)
        return evidence

    def _rerank(self, query, candidates, scores):
        if not candidates or self.reranker is None or os.environ.get("HARNESS_DISABLE_RERANK") == "1":
            return candidates, scores, False
        try:
            available = getattr(self.reranker, "is_available", None)
            if callable(available) and not available():
                return candidates, scores, False
            with measure("rerank"):
                logits = [float(value) for value in self.reranker.rerank(query, [item["text"] for item in candidates])]
            if len(logits) != len(candidates) or not all(math.isfinite(value) for value in logits):
                return candidates, scores, False
            kind = getattr(self.reranker, "score_kind", "logit")
            if kind == "probability":
                if not all(0 <= value <= 1 for value in logits):
                    return candidates, scores, False
                relevance = logits
            elif kind == "logit":
                relevance = [_sigmoid(value) for value in logits]
            else:
                return candidates, scores, False
        except Exception as error:
            logger.debug("Reranker unavailable: %s", type(error).__name__)
            return candidates, scores, False
        combined = {item["id"]: 0.75 * value + 0.25 * scores[item["id"]]
                    for item, value in zip(candidates, relevance)}
        return sorted(candidates, key=lambda item: (-combined[item["id"]], item["id"])), combined, True

    def prepare_query(self, query):
        with measure("fts"):
            terms, identifiers = self._query_terms(query)
        query_vector = None
        degraded_reason = None
        try:
            with measure("embed"):
                vectors = _embedding_vectors(self.embedder.embed([query]), 1)
            if vectors is not None:
                query_vector = vectors[0]
            else:
                degraded_reason = "embedding_encoding_failed"
        except EmbeddingUnavailable:
            degraded_reason = "embedding_unavailable"
        return terms, identifiers, query_vector, degraded_reason

    def search(self, actor, projects, query, limit=8, *, snapshot=None, channel="knowledge",
               prepared=None, probe=False, role_ceiling=None, source_ids=None):
        pool = max(12, limit * 3) if probe else max(32, limit * 5)
        rerank_pool = limit if probe else max(24, limit * 3)
        terms, identifiers, query_vector, degraded_reason = (
            self.prepare_query(query) if prepared is None else prepared
        )
        with self.store.database.connect() as connection:
            roles = self.store._effective_project_roles(connection, actor, role_ceiling=role_ceiling)
            snapshot = snapshot or (self.store.database.revision(connection), time())
            scope, args = _indexed_scope(roles, projects, snapshot, actor["id"], channel)
            if source_ids is not None:
                keys = list(dict.fromkeys(source_ids))
                if len(keys) > 100 or any(not isinstance(key, str) or not key for key in keys):
                    raise ValueError('Invalid memory source shortlist')
                scope += ' AND s.id IN (SELECT value FROM json_each(?))'
                args = [*args, json.dumps(keys)]
            with measure("fts"):
                lexical_rows, features = self._lexical(connection, scope, args, terms, identifiers, pool)
            lexical = [row["id"] for row in lexical_rows]
            dense = []
            if query_vector:
                with measure("vector"):
                    # A narrow working set is cheaper to authorize directly.
                    partitions=None if source_ids is not None else list(dict.fromkeys([*projects,*([SHARED_PROJECT] if SHARED_PROJECT in roles else [])]))
                    dense = self._dense(connection, scope, args, query_vector, pool,project_ids=partitions)
                if not dense and any(row["embedding_model"] == self.embedder.name and row["dense_ready"] == 0
                                     for row in lexical_rows):
                    degraded_reason = "embedding_index_incomplete"

            scores = self._candidate_scores(lexical, dense, features, bool(identifiers))
            shortlist = sorted(scores, key=lambda item: (-scores[item], item))[:rerank_pool]
            graph_expanded_ids: list[str] = []
            graph_reasons: dict[str, dict] = {}
            edge_map: dict[str, list[dict]] = {}
            replacement_ids: list[str] = []
            governance_refs={}
            gov_active = (not probe) and (channel in {"knowledge", "all"})
            if gov_active:
                from .governance_rag import (
                    apply_governance_assembly,
                    collect_governance_replacements,
                    expand_graph_candidates,
                    governance_rag_enabled,
                )
                gov_active = governance_rag_enabled()
            query_entity_ids: set[str] = set()
            query_terms: set[str] | None = None
            if gov_active:
                from harness.operating_memory.service import OperatingMemoryService
                query_terms = set(OperatingMemoryService(self.store)._terms(query))
                graph_expanded_ids, graph_reasons = expand_graph_candidates(
                    connection,
                    self.store,
                    actor,
                    projects,
                    query,
                    snapshot=snapshot,
                    roles=roles,
                    base_chunk_ids=shortlist,
                    scope_sql=scope,
                    scope_args=args,
                    embedder=self.embedder,
                    role_ceiling=role_ceiling,
                    out_query_entity_ids=query_entity_ids,
                )
                if graph_expanded_ids:
                    base_top = max(scores.values(), default=0.5)
                    for cid in graph_expanded_ids:
                        if cid not in scores:
                            hop = int(graph_reasons.get(cid, {}).get("hop", 1))
                            scores[cid] = min(base_top, 0.65 if hop == 0 else (0.55 if hop == 1 else 0.45))
                    shortlist = [*shortlist, *graph_expanded_ids]
            candidates = self._evidence(connection, shortlist, roles, projects, snapshot, actor["id"], channel)
            candidates = unique_evidence(connection,actor,candidates)
            if gov_active and candidates:
                edge_map, replacement_ids = collect_governance_replacements(
                    connection,
                    self.store,
                    actor,
                    projects,
                    [item["id"] for item in candidates],
                    snapshot=snapshot,
                    scope_sql=scope,
                    scope_args=args,
                    role_ceiling=role_ceiling,
                    query_entity_ids=query_entity_ids,
                    query_terms=query_terms,
                )
                if replacement_ids:
                    base_top = max(scores.values(), default=0.5)
                    for cid in replacement_ids:
                        scores.setdefault(cid, base_top)
                    extra_ev = self._evidence(
                        connection, replacement_ids, roles, projects, snapshot, actor["id"], channel
                    )
                    known_cids = {item["id"] for item in candidates}
                    candidates = unique_evidence(
                        connection, actor, [*candidates, *(item for item in extra_ev if item["id"] not in known_cids)]
                    )
                proof_ids=set()
                for edges in edge_map.values():
                    for edge in edges:
                        proof_ids.update(edge.get('source_ids') or ())
                        for field in ('replacement','stale_by'):
                            proof_ids.update((edge.get(field) or {}).get('source_ids') or ())
                for reason in graph_reasons.values():proof_ids.update(reason.get('_source_ids') or ())
                if proof_ids:
                    governance_refs={r['id']:{'source_id':r['id'],'source_digest':r['digest']} for r in connection.execute(
                        'SELECT id,digest FROM sources WHERE id IN (SELECT value FROM json_each(?))',(json.dumps(sorted(proof_ids)),))}

        if probe:
            return candidates, {
                "project_ids": projects, "lexical_ids": lexical, "vector_ids": dense,
                "evidence_ids": [item["id"] for item in candidates], "degraded": degraded_reason is not None,
                "degraded_reason": degraded_reason, "reranked": False, "stage": "probe",
            }
        shortlist_ids = [item["id"] for item in candidates]
        top_count = max(0, limit)
        candidates, scores, reranked = self._rerank(query, candidates, scores)
        gov_trace = {
            "superseded_chunk_ids": [],
            "expired_chunk_ids": [],
            "stale_chunk_ids": [],
            "promoted_replacement_ids": [],
            "governance_sources_by_chunk": {},
        }
        if gov_active and candidates and (edge_map or graph_reasons):
            candidates, scores, gov_trace = apply_governance_assembly(
                candidates,
                scores,
                edge_map,
                graph_reasons=graph_reasons,
                replacement_ids=replacement_ids,
                query_entity_ids=query_entity_ids,
                query_terms=query_terms,
            )
        rerank_error = (getattr(self.reranker, "last_error", None)
                        if shortlist_ids and not reranked and os.environ.get("HARNESS_DISABLE_RERANK") != "1"
                        else None)
        if rerank_error and degraded_reason is None:
            degraded_reason = "reranker_unavailable"
        evidence = _select_evidence(candidates, scores, limit) if limit > 0 else []
        if channel in {"changes", "decisions", "discussion"} and evidence:
            evidence = self._linked_evidence(actor, projects, snapshot, evidence, role_ceiling=role_ceiling)
        elif channel == "pending_changes" and evidence:
            evidence = self._matter_resolutions(actor, projects, snapshot, evidence, role_ceiling=role_ceiling)
        elif channel == "all" and evidence:
            if any("change_evidence" in item for item in evidence):
                evidence = self._linked_evidence(actor, projects, snapshot, evidence, role_ceiling=role_ceiling)
            if any(
                (item.get("change_evidence") or {}).get("kind") in {"proposal", "suspected_rule_change"}
                for item in evidence
            ):
                evidence = self._matter_resolutions(actor, projects, snapshot, evidence, role_ceiling=role_ceiling)
        gov_sources_by_chunk = gov_trace.get("governance_sources_by_chunk") or {}
        gov_memory_sources = list(dict.fromkeys(
            sid
            for item in evidence
            for sid in gov_sources_by_chunk.get(item["id"], ())
        ))
        all_replacement_ids = list(dict.fromkeys([
            *replacement_ids,
            *(gov_trace.get("promoted_replacement_ids") or ()),
        ]))
        return evidence, {
            "project_ids": projects, "lexical_ids": lexical, "vector_ids": dense,
            "shortlist_ids": shortlist_ids, "graph_expanded_ids": graph_expanded_ids,
            "replacement_ids": all_replacement_ids,
            "superseded_chunk_ids": gov_trace["superseded_chunk_ids"],
            "expired_chunk_ids": gov_trace["expired_chunk_ids"],
            "stale_chunk_ids": gov_trace["stale_chunk_ids"],
            **({"memory_sources": gov_memory_sources} if gov_memory_sources else {}),
            **({'governance_refs':[governance_refs[sid] for sid in gov_memory_sources if sid in governance_refs]} if gov_memory_sources else {}),
            "pre_rerank_top_ids": shortlist_ids[:top_count],
            "post_rerank_top_ids": [item["id"] for item in candidates[:top_count]],
            "rerank_error": rerank_error,
            "evidence_ids": [item["id"] for item in evidence], "degraded": degraded_reason is not None,
            "degraded_reason": degraded_reason, "reranked": reranked,
        }

    def _matter_resolutions(self, actor, projects, snapshot, evidence, *, role_ceiling=None):
        by_source = defaultdict(list)
        for item in evidence:
            by_source[item["source_id"]].append(item)
        placeholders = ", ".join("?" for _ in by_source)
        with self.store.database.connect() as connection:
            roles = self.store._effective_project_roles(connection, actor, role_ceiling=role_ceiling)
            scope, args = _indexed_scope(roles, projects, snapshot, actor["id"], "decisions")
            links = connection.execute(f"""
                WITH ranked AS (
                    SELECT pending.source_id, c.id, ROW_NUMBER() OVER (
                        PARTITION BY pending.source_id
                        ORDER BY decision.occurred_at DESC, decision.kind = 'cancellation' DESC, c.ordinal
                    ) AS rank
                    FROM matter_events AS pending
                    JOIN segment_change_evidence AS event ON event.source_id = pending.source_id
                    JOIN matter_events AS resolved ON resolved.matter_id = pending.matter_id AND resolved.status = 'linked'
                    JOIN segment_change_evidence AS decision ON decision.source_id = resolved.source_id
                    JOIN sources AS s ON s.id = resolved.source_id
                    JOIN sources AS p ON p.id = pending.source_id AND p.project_id = s.project_id
                    JOIN qa_chunks AS c ON c.source_id = s.id
                    WHERE pending.source_id IN ({placeholders}) AND pending.status = 'linked'
                        AND decision.occurred_at >= event.occurred_at AND s.status = 'ready' AND {scope}
                )
                SELECT source_id, id FROM ranked WHERE rank <= 3 ORDER BY source_id, rank
            """, (*by_source, *args)).fetchall()
            earlier_links = connection.execute(f"""
                WITH ranked AS (
                    SELECT pending.source_id, c.id, ROW_NUMBER() OVER (
                        PARTITION BY pending.source_id
                        ORDER BY decision.occurred_at DESC, decision.kind = 'cancellation' DESC, c.ordinal
                    ) AS rank
                    FROM matter_events AS pending
                    JOIN segment_change_evidence AS event ON event.source_id = pending.source_id
                    JOIN matter_events AS resolved ON resolved.matter_id = pending.matter_id AND resolved.status = 'linked'
                    JOIN segment_change_evidence AS decision ON decision.source_id = resolved.source_id
                    JOIN sources AS s ON s.id = resolved.source_id
                    JOIN sources AS p ON p.id = pending.source_id AND p.project_id = s.project_id
                    JOIN qa_chunks AS c ON c.source_id = s.id
                    WHERE pending.source_id IN ({placeholders}) AND pending.status = 'linked'
                        AND event.owner_verified = 0
                        AND decision.occurred_at < event.occurred_at AND s.status = 'ready' AND {scope}
                )
                SELECT source_id, id FROM ranked WHERE rank <= 2 ORDER BY source_id, rank
            """, (*by_source, *args)).fetchall()
            related_ids = list(dict.fromkeys([*(row["id"] for row in links), *(row["id"] for row in earlier_links)]))
            related = self._evidence(connection, related_ids,
                                     roles, projects, snapshot, actor["id"], "decisions")
        for link in links:
            for item in by_source[link["source_id"]]:
                item.setdefault("resolution_ids", []).append(link["id"])
        known = {item["id"] for item in evidence}
        return [*evidence, *(item for item in related if item["id"] not in known)]

    def _linked_evidence(self, actor, projects, snapshot, evidence, *, role_ceiling=None):
        """Recover explicitly linked excerpts in the same scope and snapshot."""
        by_source = defaultdict(list)
        for item in evidence:
            by_source[item["source_id"]].append(item)
        placeholders = ", ".join("?" for _ in by_source)
        with self.store.database.connect() as connection:
            roles = self.store._effective_project_roles(connection, actor, role_ceiling=role_ceiling)
            scope, args = _indexed_scope(roles, projects, snapshot, actor["id"], "all")
            links = connection.execute(f"""
                SELECT xp.source_id AS parent_id, c.id FROM source_projections AS xp
                JOIN segments AS g ON g.id = xp.segment_id
                JOIN json_each(g.reference_origins) AS reference
                JOIN segments AS linked ON linked.container_id = g.container_id AND linked.id != g.id
                    AND json(linked.origin) = json(reference.value)
                JOIN source_projections AS target ON target.segment_id = linked.id AND target.retired = 0
                JOIN sources AS s ON s.id = target.source_id
                JOIN sources AS parent ON parent.id = xp.source_id AND parent.project_id = s.project_id
                JOIN qa_chunks AS c ON c.source_id = s.id
                WHERE xp.source_id IN ({placeholders}) AND xp.retired = 0
                    AND s.status = 'ready' AND {scope}
                ORDER BY xp.source_id, linked.ordinal, c.ordinal LIMIT 12
            """, (*by_source, *args)).fetchall()
            linked = self._evidence(connection, list(dict.fromkeys(row["id"] for row in links)),
                                    roles, projects, snapshot, actor["id"], "all")
        for link in links:
            for parent in by_source[link["parent_id"]]:
                refs = parent.setdefault("linked_evidence_ids", [])
                if link["id"] not in refs:
                    refs.append(link["id"])
        known = {item["id"] for item in evidence}
        return [*evidence, *(item for item in linked if item["id"] not in known)]

    def evidence_visible(self, connection, actor, projects, evidence, *, snapshot=None, role_ceiling=None):
        roles = self.store._effective_project_roles(connection, actor, role_ceiling=role_ceiling)
        if not projects or any(project not in roles for project in projects):
            return False
        combined = _indexed_scope(roles, projects, snapshot, actor["id"], "all")
        scopes = {project: _indexed_scope(roles, [project], snapshot, actor["id"], "all")
                  for project in projects} if len(projects) > 1 else {}
        for item in evidence:
            source_id = item["source_id"]
            requirements = [scopes[project] for project in item.get("applicable_project_ids", []) if project in scopes]
            for required_scope, required_args in requirements or [combined]:
                if not connection.execute(f"""
                    SELECT 1 FROM sources AS s WHERE s.id = ? AND s.status = 'ready'
                    AND (? IS NULL OR s.digest=?) AND {required_scope}
                """, (source_id,item.get('source_digest'),item.get('source_digest'), *required_args)).fetchone():
                    return False
        return True
