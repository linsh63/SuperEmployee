"""SQLite lexical and dense retrieval over an authorized scope."""

from array import array
from collections import defaultdict
import math
import re
from threading import Lock

from harness.backend.runtime import measure
from harness.backend.store import SHARED_PROJECT, StoreError
from .providers import EmbeddingUnavailable


def chunks(text):
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        for index in range(0, len(paragraph), 400):
            part = paragraph[index:index + 400].strip()
            if part:
                yield part


def reciprocal_rank_fusion(rankings, limit):
    scores = defaultdict(float)
    for ranking in rankings:
        for number, item in enumerate(ranking, start=1):
            scores[item] += 1 / (60 + number)
    return sorted(scores, key=lambda item: (-scores[item], item))[:limit]


def scope_filter(roles, projects):
    if not projects or any(project not in roles for project in projects):
        raise StoreError(404, "not_found")

    clauses, args = [], []
    for project in projects:
        visibility = "(s.visibility = 'project' OR ? = 'owner')"
        if project != SHARED_PROJECT:
            clauses.append(f"(s.project_id = ? AND {visibility})")
            args.extend((project, roles[project]))
            if SHARED_PROJECT in roles:
                clauses.append(f"""(s.project_id = 'shared' AND {visibility}
                    AND EXISTS (SELECT 1 FROM source_applicability AS a WHERE a.source_id = s.id
                        AND a.project_id IN (?, 'shared')))""")
                args.extend((roles[SHARED_PROJECT], project))
        else:
            clauses.append(f"""(s.project_id = 'shared' AND {visibility} AND (
                NOT EXISTS (SELECT 1 FROM source_applicability AS a WHERE a.source_id = s.id)
                OR EXISTS (SELECT 1 FROM source_applicability AS a
                    WHERE a.source_id = s.id AND a.project_id = 'shared')))""")
            args.append(roles[project])
    return "(" + " OR ".join(clauses) + ")", args


def cosine(left, right):
    dot = sum(a * b for a, b in zip(left, right))
    norm = math.sqrt(sum(a * a for a in left) * sum(b * b for b in right))
    return dot / norm if norm else 0.0


class SQLiteRetriever:
    def __init__(self, store, embedder):
        self.store = store
        self.embedder = embedder
        self._tokenizer = None
        self._tokenizer_lock = Lock()

    def _terms(self, text):
        with self._tokenizer_lock:
            if self._tokenizer is None:
                from jieba import Tokenizer

                tokenizer = Tokenizer()
                tokenizer.tmp_dir = str(self.store.database.path.parent)
                tokenizer.cache_file = "jieba.cache"
                self._tokenizer = tokenizer
            return [term for term in self._tokenizer.cut_for_search(text)
                    if term.strip() and any(char.isalnum() for char in term)]

    def retry_incomplete(self):
        with self.store.database.connect(write=True) as connection:
            connection.execute("DELETE FROM qa_index WHERE dense_ready = 0")

    def index_next(self):
        with self.store.database.connect() as connection:
            source = connection.execute("""
                SELECT s.id, f.body FROM sources AS s
                JOIN source_fts AS f ON f.source_id = s.id
                LEFT JOIN qa_index AS i ON i.source_id = s.id
                WHERE s.status = 'ready' AND (i.source_id IS NULL OR i.embedding_model != ?)
                ORDER BY s.id LIMIT 1
            """, (self.embedder.name,)).fetchone()
        if source is None:
            return False

        parts = list(chunks(source["body"]))
        tokenized = [" ".join(self._terms(part)) for part in parts]
        vectors = None
        if parts:
            try:
                embedded = self.embedder.embed(parts)
                if len(embedded) == len(parts):
                    vectors = [array("f", vector).tobytes() for vector in embedded]
            except EmbeddingUnavailable:
                pass

        with self.store.database.connect(write=True) as connection:
            if not connection.execute("SELECT 1 FROM sources WHERE id = ? AND status = 'ready'", (source["id"],)).fetchone():
                return True
            connection.execute("DELETE FROM qa_fts WHERE chunk_id IN (SELECT id FROM qa_chunks WHERE source_id = ?)",
                               (source["id"],))
            connection.execute("DELETE FROM qa_chunks WHERE source_id = ?", (source["id"],))
            for i, part in enumerate(parts, start=1):
                chunk_id = f"{source['id']}:{i}"
                vector = vectors[i - 1] if vectors is not None else None
                connection.execute("INSERT INTO qa_chunks VALUES (?, ?, ?, ?, ?)",
                                   (chunk_id, source["id"], i, part, vector))
                connection.execute("INSERT INTO qa_fts VALUES (?, ?)", (chunk_id, tokenized[i - 1]))
            connection.execute("""
                INSERT INTO qa_index VALUES (?, ?, ?)
                ON CONFLICT(source_id) DO UPDATE SET
                    embedding_model = excluded.embedding_model, dense_ready = excluded.dense_ready
            """, (source["id"], self.embedder.name, int(vectors is not None or not parts)))
            self.store.database.bump_revision(connection)
        return True

    def search(self, actor, projects, query, limit=6):
        keywords = list(dict.fromkeys(self._terms(query)))
        matching = " OR ".join('"' + word.replace('"', '""') + '"' for word in keywords)
        query_vector = None
        try:
            vectors = self.embedder.embed([query])
            if vectors:
                query_vector = vectors[0]
        except EmbeddingUnavailable:
            pass

        with self.store.database.connect() as connection:
            roles = self.store._project_roles(connection, actor)
            scope, args = scope_filter(roles, projects)
            lexical = []
            if matching:
                with measure("fts"):
                    lexical = [row["id"] for row in connection.execute(f"""
                        SELECT c.id FROM qa_fts
                        JOIN qa_chunks AS c ON c.id = qa_fts.chunk_id
                        JOIN sources AS s ON s.id = c.source_id
                        WHERE qa_fts MATCH ? AND s.status = 'ready' AND {scope}
                        ORDER BY bm25(qa_fts), c.id LIMIT ?
                    """, (matching, *args, limit))]

            dense = []
            if query_vector:
                with measure("vector"):
                    scores = {}
                    rows = connection.execute(f"""
                        SELECT c.id, c.vector FROM qa_chunks AS c
                        JOIN sources AS s ON s.id = c.source_id
                        JOIN qa_index AS i ON i.source_id = c.source_id
                        WHERE s.status = 'ready' AND {scope} AND c.vector IS NOT NULL
                          AND i.embedding_model = ?
                    """, (*args, self.embedder.name))
                    for row in rows:
                        vector = array("f")
                        vector.frombytes(row["vector"])
                        if len(vector) == len(query_vector):
                            scores[row["id"]] = cosine(query_vector, vector)
                    dense = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))[:limit]

            selected = reciprocal_rank_fusion((lexical, dense), limit)
            evidence = []
            for item in selected:
                row = connection.execute("""
                    SELECT c.id, c.source_id, c.ordinal, c.body, s.project_id, s.name
                    FROM qa_chunks AS c JOIN sources AS s ON s.id = c.source_id WHERE c.id = ?
                """, (item,)).fetchone()
                applies = [row["project_id"]]
                if row["project_id"] == SHARED_PROJECT:
                    labels = {label["project_id"] for label in connection.execute(
                        "SELECT project_id FROM source_applicability WHERE source_id = ?", (row["source_id"],)
                    )}
                    applies = [project for project in projects
                               if project == SHARED_PROJECT or SHARED_PROJECT in labels or project in labels]
                evidence.append({
                    "id": row["id"], "source_id": row["source_id"], "name": row["name"],
                    "project_id": row["project_id"], "text": row["body"], "locator": f"索引片段 {row['ordinal']}",
                    "applicable_project_ids": applies,
                })
        return evidence, {
            "project_ids": projects, "lexical_ids": lexical, "vector_ids": dense,
            "evidence_ids": selected, "degraded": not bool(dense),
        }

    def evidence_visible(self, connection, actor, projects, evidence):
        roles = self.store._project_roles(connection, actor)
        if not projects or any(project not in roles for project in projects):
            return False
        scope, args = scope_filter(roles, projects)
        for item in evidence:
            source_id = item["source_id"]
            visible = connection.execute(f"""
                SELECT 1 FROM sources AS s WHERE s.id = ? AND s.status = 'ready' AND {scope}
            """, (source_id, *args)).fetchone()
            if not visible:
                return False
        return True
