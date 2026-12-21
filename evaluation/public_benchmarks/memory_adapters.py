"""Controlled LongMemEval component adapters: Hybrid Strong RAG and M1 Bi-Temporal OperatingMemory.

Both adapters consume strictly sanitized runtime views (no Gold/question_type/answer_session_ids),
use the exact same hybrid retriever (BM25 + Dense RRF + Cross-Encoder reranker), share the exact
same Reader prompt/model and total context character budget, and account transparently for every
extraction + reader token and wall-clock second.
"""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .common import digest
from .longmemeval import parse_date, read_context
from .memory_ablation import hybrid_context


LONGMEMEVAL_M1_PROMPT_VERSION = "longmemeval-m1-bitemporal-v1"
LONGMEMEVAL_M1_PROMPT = """You are a bi-temporal operating memory extractor for timestamped user-assistant conversations.
Extract ONLY explicit, verifiable facts, preferences, events, schedules, attributes, and state updates stated in the given conversation excerpt.

Strict rules:
1. Extract only facts explicitly stated in the excerpt; never guess or invent unstated details.
2. Distinguish speaker roles strictly: user facts/preferences belong to the user (e.g., subject "User" or the specific entity/project/item discussed); assistant suggestions are NOT user actions unless the user confirms them.
3. Every assertion MUST include a verbatim continuous `quote` copied directly from `content`.
4. Reuse exact canonical `subject` names and `relation` names from `existing_entities` when referring to the same entity/attribute so updates link cleanly across sessions; put alternate names from the text in `subject_aliases`.
5. Use `operation` strictly:
   - `"upsert"` (default): concrete fact, preference, event date, count, or updated state value; `value` must state the concrete value (including any explicit dates/numbers/counts).
   - `"keep_unchanged"`: text only says a previously known state remains unchanged without giving a new value; do not overwrite `active_states` with "unchanged".
6. Preserve scope/time qualifiers in `condition` (e.g., "for weekend trips", "before May 2023") and concrete temporal details in `fact`.
7. If the excerpt has no durable factual state, preference, or update worth recording, return `{"assertions": [], "role_memories": []}`. Limit to at most 10 concise high-signal assertions per excerpt.

Return strict JSON:
{
  "assertions": [
    {
      "operation": "upsert",
      "subject": "Canonical entity or topic name (e.g., User, User's Commute, Running Shoes)",
      "subject_type": "policy|resource|location|schedule|metric|deliverable|person|organization|other",
      "subject_aliases": [],
      "relation": "concise canonical attribute or relation (e.g., home_city, preferred_cuisine, budget, event_date, depends_on)",
      "object": null,
      "object_type": null,
      "value": "concrete concise value",
      "condition": "",
      "fact": "concise factual statement preserving speaker, date/count, and qualifiers (<=200 chars)",
      "quote": "exact verbatim substring from content",
      "confidence": 0.9
    }
  ],
  "role_memories": []
}"""


def _sum_usage(usages: list[dict | None]) -> dict:
    prompt = completion = reasoning = total = 0
    for raw in usages:
        if not isinstance(raw, dict):
            continue
        p = int(raw.get("prompt_tokens") or raw.get("input_tokens") or 0)
        c = int(raw.get("completion_tokens") or raw.get("output_tokens") or 0)
        r = int(
            raw.get("reasoning_tokens")
            or (raw.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
            or (raw.get("output_tokens_details") or {}).get("reasoning_tokens", 0)
            or 0
        )
        t = max(int(raw.get("total_tokens") or 0), p + c + r)
        prompt += p
        completion += c
        reasoning += r
        total += t
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "reasoning_tokens": reasoning,
        "total_tokens": total,
    }


def _select_chronological_sessions(
    view: dict,
    chunks: list[dict],
    *,
    max_sessions: int = 6,
    max_session_chars: int = 5000,
) -> list[dict]:
    """Pick up to max_sessions highest-ranked retrieved sessions, then order chronologically."""
    session_by_id = {s["id"]: s for s in view["sessions"]}
    grouped: dict[str, list[dict]] = {}
    rank_order: list[str] = []
    for chunk in chunks:
        sid = chunk["session_id"]
        if sid not in session_by_id:
            continue
        if sid not in grouped:
            if len(rank_order) >= max_sessions:
                continue
            rank_order.append(sid)
            grouped[sid] = []
        grouped[sid].append(chunk)

    selected = []
    for sid in rank_order:
        session = session_by_id[sid]
        parts = []
        used = 0
        for chunk in grouped[sid]:
            text = chunk["text"]
            if used + len(text) > max_session_chars:
                remain = max_session_chars - used
                if remain > 120:
                    parts.append(text[:remain])
                break
            parts.append(text)
            used += len(text)
        body = "\n\n---\n\n".join(parts)
        selected.append({
            "session_id": sid,
            "date": session["date"],
            "timestamp": parse_date(session["date"]).timestamp(),
            "text": body,
        })
    selected.sort(key=lambda item: (item["timestamp"], item["session_id"]))
    return selected


def _existing_entities_snapshot(store, service, actor_id: str, team_id: str, project_id: str) -> list[dict]:
    """Read live same-partition entities and active_states matching M1 v4 extractor contract."""
    entities = []
    with store.database.connect() as connection:
        for row in connection.execute(
            """
            SELECT id, name, entity_type, aliases_json FROM memory_entities
            WHERE team_id = ? AND project_id = ? AND visibility = 'project'
            ORDER BY updated_at DESC LIMIT 40
            """,
            (team_id, project_id),
        ).fetchall():
            live_edges = [
                edge
                for edge in connection.execute(
                    """
                    SELECT * FROM memory_edges
                    WHERE team_id = ? AND project_id = ? AND visibility = 'project'
                      AND expired_at IS NULL
                      AND (subject_entity_id = ? OR object_entity_id = ?)
                    ORDER BY valid_at DESC, created_at DESC, id DESC
                    """,
                    (team_id, project_id, row["id"], row["id"]),
                ).fetchall()
                if service._edge_sources_visible(connection, actor_id, edge) is not None
            ]
            if not live_edges:
                continue
            subj_edges = [e for e in live_edges if e["subject_entity_id"] == row["id"]]
            relations = list(dict.fromkeys(e["relation"] for e in subj_edges))[:6]
            active_states = []
            seen = set()
            for edge in subj_edges:
                skey = (edge["relation"], edge["value_text"], edge["condition_text"])
                if skey in seen:
                    continue
                seen.add(skey)
                entry = {"relation": edge["relation"], "value": edge["value_text"][:120]}
                if edge["condition_text"]:
                    entry["condition"] = edge["condition_text"][:100]
                active_states.append(entry)
                if len(active_states) >= 6:
                    break
            entities.append({
                "name": row["name"],
                "type": row["entity_type"],
                "aliases": json.loads(row["aliases_json"]),
                "relations": relations,
                "active_states": active_states,
            })
    return entities


def _render_bitemporal_contexts(
    store,
    source_to_session: dict[str, dict],
    *,
    max_memory_chars: int,
) -> tuple[list[dict], dict]:
    """Build verified session-attributed bi-temporal memory ledger entries from SQLite M1 graph."""
    if max_memory_chars < 200:
        return [], {"active_edges": 0, "superseded_edges": 0, "open_conflicts": 0}

    with store.database.connect() as connection:
        entities = {
            r["id"]: r["name"]
            for r in connection.execute("SELECT id, name FROM memory_entities").fetchall()
        }
        all_edges = {
            r["id"]: dict(r)
            for r in connection.execute(
                "SELECT * FROM memory_edges ORDER BY valid_at ASC, created_at ASC, id ASC"
            ).fetchall()
        }
        edge_sources: dict[str, list[str]] = {}
        for r in connection.execute(
            "SELECT edge_id, source_id FROM memory_edge_sources ORDER BY recorded_at ASC, source_id ASC"
        ).fetchall():
            edge_sources.setdefault(r["edge_id"], []).append(r["source_id"])
        open_conflicts = connection.execute(
            "SELECT count(*) FROM memory_conflicts WHERE status = 'open'"
        ).fetchone()[0]

    active_edges = [e for e in all_edges.values() if e["expired_at"] is None and e["authority_status"] == "approved"]
    superseded_count = sum(1 for e in all_edges.values() if e["authority_status"] == "superseded")

    by_session: dict[str, list[tuple[float, str]]] = {}
    for edge in active_edges:
        sids = edge_sources.get(edge["id"]) or []
        session_meta = next((source_to_session[s] for s in sids if s in source_to_session), None)
        if session_meta is None:
            continue
        subj = entities.get(edge["subject_entity_id"], "Unknown")
        obj = entities.get(edge["object_entity_id"]) if edge.get("object_entity_id") else None
        date_str = session_meta["date"]
        cond = f" [condition: {edge['condition_text']}]" if edge["condition_text"] else ""
        target = f" -> {obj}" if obj else ""
        line = f"- [{date_str}] {subj}.{edge['relation']}{target} = {edge['value_text']}{cond}"
        if edge["fact_text"] and edge["value_text"] not in edge["fact_text"]:
            line += f" ({edge['fact_text']})"

        # Surface explicit bi-temporal supersession history for knowledge-update & temporal-reasoning.
        prev_chain = []
        cursor = edge.get("supersedes_edge_id")
        seen_ids = {edge["id"]}
        while cursor and cursor not in seen_ids and cursor in all_edges and len(prev_chain) < 3:
            seen_ids.add(cursor)
            prev = all_edges[cursor]
            prev_sids = edge_sources.get(prev["id"]) or []
            prev_meta = next((source_to_session[s] for s in prev_sids if s in source_to_session), None)
            prev_date = prev_meta["date"] if prev_meta else datetime.fromtimestamp(prev["valid_at"]).strftime("%Y/%m/%d")
            prev_chain.append(f"{prev['value_text']} on {prev_date}")
            cursor = prev.get("supersedes_edge_id")
        if prev_chain:
            line += " [UPDATED; superseded earlier: " + " <- ".join(prev_chain) + "]"

        by_session.setdefault(session_meta["session_id"], []).append((session_meta["timestamp"], line))

    # Emit chronologically ordered session-attributed memory blocks within max_memory_chars.
    ordered_sessions = sorted(
        (
            (min(ts for ts, _ in lines), sid, lines)
            for sid, lines in by_session.items()
        ),
        key=lambda item: (item[0], item[1]),
    )
    session_meta_by_sid = {meta["session_id"]: meta for meta in source_to_session.values()}
    contexts: list[dict] = []
    used = 0
    for _, sid, lines in ordered_sessions:
        if used >= max_memory_chars:
            break
        meta = session_meta_by_sid[sid]
        header = f"[Bi-Temporal Operating Memory · Session Date: {meta['date']}]\n"
        body = header + "\n".join(line for _, line in lines)
        remain = max_memory_chars - used
        if remain < len(header) + 32:
            break
        truncated = len(body) > remain
        text = body[:remain]
        contexts.append({
            "session_id": sid,
            "date": meta["date"],
            "text": text,
            "kind": "operating_memory",
            "truncated": truncated,
        })
        used += len(text)

    stats = {
        "active_edges": len(active_edges),
        "superseded_edges": superseded_count,
        "open_conflicts": open_conflicts,
        "memory_contexts": len(contexts),
        "memory_chars": used,
    }
    return contexts, stats


class HybridRagMemory:
    """Strong raw-history baseline: BM25 + Dense RRF + Cross-Encoder reranker + shared Reader."""

    def __init__(self, embedder, reranker, reader, *, top_k=16, max_chars=24000,
                 candidate_limit=48, reader_profile="v0.1"):
        if top_k < 1 or max_chars < 1 or candidate_limit < top_k:
            raise ValueError("Invalid Hybrid RAG budget")
        self.embedder, self.reranker, self.reader = embedder, reranker, reader
        self.top_k, self.max_chars = top_k, max_chars
        self.candidate_limit, self.reader_profile = candidate_limit, reader_profile
        self.metadata = {
            "kind": "hybrid_strong_rag",
            "retriever": "bm25_plus_dense_rrf_cross_encoder",
            "reranker": getattr(reranker, "name", None),
            "candidate_limit": candidate_limit,
            "top_k": top_k,
            "max_chars": max_chars,
            "reader_profile": reader_profile,
        }

    def answer(self, view: dict) -> dict:
        contexts, stats = hybrid_context(
            view,
            self.embedder,
            self.reranker,
            top_k=self.top_k,
            max_chars=self.max_chars,
            candidate_limit=self.candidate_limit,
        )
        result = read_context(
            view,
            contexts,
            self.reader,
            reader_profile=self.reader_profile,
            max_chars=self.max_chars,
        )
        result["performance"].update(stats)
        return result


class OperatingMemoryAdapter:
    """Real M1 bi-temporal SQLite OperatingMemory layered on Hybrid Strong RAG within equal context budget."""

    def __init__(
        self,
        embedder,
        reranker,
        reader,
        *,
        top_k=16,
        max_chars=24000,
        candidate_limit=48,
        reader_profile="v0.1",
        max_extract_sessions=6,
        max_memory_chars=6000,
    ):
        if top_k < 1 or max_chars < 1 or candidate_limit < top_k or not 1 <= max_extract_sessions <= 12:
            raise ValueError("Invalid OperatingMemory adapter budget")
        self.embedder, self.reranker, self.reader = embedder, reranker, reader
        self.top_k, self.max_chars = top_k, max_chars
        self.candidate_limit, self.reader_profile = candidate_limit, reader_profile
        self.max_extract_sessions = max_extract_sessions
        self.max_memory_chars = min(max_memory_chars, max(200, max_chars // 3))
        self.metadata = {
            "kind": "operating_memory_m1_plus_hybrid_rag",
            "prompt_version": LONGMEMEVAL_M1_PROMPT_VERSION,
            "prompt_sha256": digest(LONGMEMEVAL_M1_PROMPT),
            "retriever": "bm25_plus_dense_rrf_cross_encoder",
            "reranker": getattr(reranker, "name", None),
            "candidate_limit": candidate_limit,
            "top_k": top_k,
            "max_chars": max_chars,
            "max_extract_sessions": max_extract_sessions,
            "max_memory_chars": self.max_memory_chars,
            "reader_profile": reader_profile,
            "scope": "Real SQLite OperatingMemoryService bi-temporal graph over chronologically ordered top retrieved sessions; equal total context budget",
        }

    def answer(self, view: dict) -> dict:
        from harness.backend.store import BackendStore
        from harness.operating_memory.extractor import parse_extraction_output
        from harness.operating_memory.service import OperatingMemoryService, _quote_in_text

        # 1. Run exact same Hybrid Strong RAG retrieval as Adapter A.
        raw_contexts, retrieval_stats = hybrid_context(
            view,
            self.embedder,
            self.reranker,
            top_k=self.top_k,
            max_chars=self.max_chars,
            candidate_limit=self.candidate_limit,
        )

        # 2. Select top retrieved sessions and ingest chronologically into isolated SQLite M1 graph.
        sessions_to_extract = _select_chronological_sessions(
            view,
            raw_contexts,
            max_sessions=self.max_extract_sessions,
        )

        extract_usages: list[dict | None] = []
        extract_seconds = 0.0
        extract_errors = 0
        dropped_quotes = 0
        extracted_assertions = 0
        source_to_session: dict[str, dict] = {}

        with TemporaryDirectory(prefix="longmemeval-m1-") as tmp:
            store = BackendStore(Path(tmp))
            actor = store.create_user("eval-owner@longmemeval.local", "fixture-password")
            with store.database.connect(write=True) as conn:
                conn.execute("UPDATE users SET is_admin = 1 WHERE id = ?", (actor["id"],))
            actor = {**actor, "is_admin": True}
            project = store.create_project(actor, "LongMemEval Session Memory")
            team_id = ""
            current_ts = [0.0]
            service = OperatingMemoryService(store, clock=lambda: current_ts[0])

            for idx, item in enumerate(sessions_to_extract, 1):
                current_ts[0] = item["timestamp"]
                source = store.queue_import(
                    actor,
                    project["id"],
                    f"session-{idx:02d}.md",
                    item["text"],
                    [],
                    "project",
                    f"lme-sess-{idx}-{item['session_id']}",
                )
                while store.process_next():
                    pass
                source_id = source["id"]
                source_to_session[source_id] = item

                existing_entities = _existing_entities_snapshot(store, service, actor["id"], team_id, project["id"])
                payload = {
                    "session_date": item["date"],
                    "question_date": view["question_date"],
                    "existing_entities": existing_entities,
                    "content": item["text"],
                }
                began = perf_counter()
                try:
                    raw_out, usage = self.reader.complete_json(
                        "extract_operating_memory",
                        LONGMEMEVAL_M1_PROMPT,
                        payload,
                        max_tokens=1400,
                    )
                    extract_usages.append(usage)
                    parsed = parse_extraction_output(raw_out)
                except Exception:
                    extract_errors += 1
                    extract_seconds += perf_counter() - began
                    continue
                extract_seconds += perf_counter() - began

                valid_assertions = []
                for assertion in parsed.assertions:
                    if not _quote_in_text(assertion.quote, item["text"]):
                        dropped_quotes += 1
                        continue
                    valid_assertions.append(assertion.model_dump())

                if valid_assertions:
                    service.record_assertions(
                        actor,
                        project["id"],
                        source_id,
                        valid_assertions,
                    )
                    extracted_assertions += len(valid_assertions)

            memory_contexts, mem_stats = _render_bitemporal_contexts(
                store,
                source_to_session,
                max_memory_chars=self.max_memory_chars,
            )

        # 3. Combine M1 bi-temporal ledger + raw hybrid chunks within the EXACT SAME max_chars budget.
        combined: list[dict] = list(memory_contexts)
        used = sum(len(c["text"]) for c in combined)
        raw_used = 0
        for chunk in raw_contexts:
            if used >= self.max_chars:
                break
            remain = self.max_chars - used
            text = chunk["text"][:remain]
            if not text:
                break
            combined.append({
                **chunk,
                "text": text,
                "truncated": chunk.get("truncated", False) or len(text) != len(chunk["text"]),
            })
            used += len(text)
            raw_used += len(text)

        # 4. Feed to exact same shared Reader.
        result = read_context(
            view,
            combined,
            self.reader,
            reader_profile=self.reader_profile,
            max_chars=self.max_chars,
        )
        extract_usage = _sum_usage(extract_usages)
        total_usage = _sum_usage([extract_usage, result.get("usage")])
        result["memory"] = {
            **mem_stats,
            "extracted_sessions": len(sessions_to_extract),
            "extract_calls": len(extract_usages) + extract_errors,
            "extract_errors": extract_errors,
            "extracted_assertions": extracted_assertions,
            "dropped_quotes": dropped_quotes,
            "raw_chars": raw_used,
            "total_context_chars": used,
            "extract_usage": extract_usage,
            "total_usage": total_usage,
        }
        result["performance"].update(
            **retrieval_stats,
            extract_seconds=extract_seconds,
            memory_chars=mem_stats.get("memory_chars", 0),
            context_chars=used,
        )
        return result


def _configured_common_reranker(embedder):
    from harness.backend import create_app  # noqa: F401
    from harness.qa.providers import configured_reranker
    reranker = configured_reranker(embedder)
    if reranker is None:
        raise RuntimeError(
            "Hybrid/M1 LongMemEval adapters require an active reranker (unset HARNESS_DISABLE_RERANK "
            "and verify HARNESS_RERANK_CACHE)"
        )
    return reranker


def create_hybrid_rag(*, embedder, reader, top_k=16, max_chars=24000, reader_profile="v0"):
    candidate_limit = int(os.environ.get("LONGMEMEVAL_CANDIDATE_LIMIT", "48"))
    reranker = _configured_common_reranker(embedder)
    return HybridRagMemory(
        embedder,
        reranker,
        reader,
        top_k=top_k,
        max_chars=max_chars,
        candidate_limit=candidate_limit,
        reader_profile=reader_profile,
    )


def create_operating_memory(*, embedder, reader, top_k=16, max_chars=24000, reader_profile="v0"):
    candidate_limit = int(os.environ.get("LONGMEMEVAL_CANDIDATE_LIMIT", "48"))
    max_sessions = int(os.environ.get("LONGMEMEVAL_M1_MAX_SESSIONS", "6"))
    max_mem_chars = int(os.environ.get("LONGMEMEVAL_M1_MAX_MEMORY_CHARS", "6000"))
    reranker = _configured_common_reranker(embedder)
    return OperatingMemoryAdapter(
        embedder,
        reranker,
        reader,
        top_k=top_k,
        max_chars=max_chars,
        candidate_limit=candidate_limit,
        reader_profile=reader_profile,
        max_extract_sessions=max_sessions,
        max_memory_chars=max_mem_chars,
    )
