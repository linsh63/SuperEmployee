"""STALE Write-Side Compilation Fidelity, State-Drift & 4-Stage Failure Attribution Benchmark.

Evaluates the REAL production write-side path (`BackendStore` + `Retriever` +
`OperatingMemoryExtractor` + `OperatingMemoryService` + `governance_rag`) under
strict LLM-Wiki / WiCER blind-compilation discipline:

  1. Write Phase (strictly blind to probing queries & gold):
     Ingests each STALE scenario's chronological sessions (Session 1..N) one by one
     through the real production `OperatingMemoryExtractor` (using real timestamps)
     into an isolated per-scenario SQLite workspace.
  2. Query Phase (zero query-time consolidation cheat):
     Runs real production `Retriever.search(..., limit=top_k)` with
     `HARNESS_GOVERNANCE_RAG=1` over the pre-compiled bi-temporal graph, formats
     the verified ledger + governance-annotated chunks, and queries the same Reader.
     Checkpoints match `evaluation.public_benchmarks.conflicts` so the pinned official
     STALE joint Judge (`conflicts score stale`) scores outputs unmodified.
  3. Post-Hoc Diagnostic & 4-Stage Attribution (`attribute` subcommand, 0 LLM calls):
     Inspects the persisted per-scenario SQLite graph + prediction/judgment checkpoints
     against `M_old`, `M_new`, and `relevant_session_index` strictly post-hoc to report:
       - Compilation Fidelity (old/new capture rate, 12k-truncation rate, blind drop rate)
       - State-Drift Superseding Rate & 5-way root causes
         (truncated_beyond_12k / blind_compile_drop / entity_split / relation_split / condition_blocked)
       - End-to-End 4-Stage Failure Attribution across SR / PR / IPA
       - Optional 3-Arm Same-ID comparison against K0 Hybrid and K2-3 Query-Time runs.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Any

from harness.backend.store import BackendStore
from harness.operating_memory.catalog import CanonicalCatalog, locate_quote_span
from harness.operating_memory.extractor import (
    EXTRACT_PROMPT_VERSION,
    RECONCILE_PROMPT_VERSION,
    OperatingMemoryExtractor,
)
from harness.operating_memory.service import OperatingMemoryService, normalize_key
from harness.qa.retrieval import SQLiteRetriever
from .common import RunStore, atomic_json, digest, environment, freeze
from .conflict_badcases import _covered, _literal_spans
from .conflict_data import scene_key
from .conflict_k2_governance import GOVERNANCE_READER_ADDENDUM
from .conflict_runner import _model_key, _predictions, _resume_guard, _usage, make_plan, summarize
from .conflict_runtime import failure_metadata
from .datasets import verify
from .stale import DIMENSIONS, READER_PROMPT, load_data


WRITE_COMPILE_PROTOCOL = "stale-write-compile-v1"
EXTRACTOR_CHAR_CAP = 12000
_SESSION_HEADER_RE = re.compile(
    r"(?:^|\n)=== Session (\d+) \[Time: (\d{4}-\d{2}-\d{2} \d{2}:\d{2})\] ===\n"
)


def parse_chronological_sessions(context: str) -> list[dict[str, Any]]:
    """Split a formatted STALE context string into chronological session documents."""
    matches = list(_SESSION_HEADER_RE.finditer(context))
    if not matches:
        raise ValueError("No STALE session headers found in context")
    sessions: list[dict[str, Any]] = []
    for idx, match in enumerate(matches):
        sess_num = int(match.group(1))
        ts_str = match.group(2)
        dt = datetime.strptime(ts_str, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        body_start = match.end()
        body_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(context)
        body = context[body_start:body_end].strip("\n")
        header_line = f"=== Session {sess_num} [Time: {ts_str}] ==="
        full_text = f"{header_line}\n{body}"
        sessions.append({
            "index": idx,
            "session_number": sess_num,
            "timestamp_str": ts_str,
            "timestamp": dt.timestamp(),
            "text": full_text,
            "body": body,
            "context_char_start": body_start,
            "context_char_end": body_end,
        })
    return sessions


def _format_compiled_ledger(
    store: BackendStore,
    actor: dict,
    project_id: str,
    query: str,
    evidence: list[dict],
    *,
    embedder=None,
    clock=None,
    max_chars: int = 3600,
) -> tuple[str, dict[str, int]]:
    """Build a read-only [Verified Semantic State Ledger] strictly from pre-compiled OperatingMemory."""
    service = OperatingMemoryService(store, clock=clock or (lambda: 0.0))
    catalog = CanonicalCatalog(store, service, clock=clock or (lambda: 0.0))
    chunk_ids = [item["id"] for item in evidence if isinstance(item.get("id"), str)]

    with store.database.connect() as conn:
        snap = (store.database.revision(conn), clock() if clock else 0.0)
        edge_map = catalog.find_edges_by_chunks(conn, actor, chunk_ids, project_ids=[project_id], snapshot=snap)
        matched_entities = catalog.search_entities(
            conn, actor, project_id, "project", query, embedder=embedder, limit=8, snapshot_at=snap[1],
        )

        # Prioritize query-matched entities + their 1-hop linked entities FIRST so relevant
        # superseded/active chains are never crowded out by unrelated clauses on multi-fact chunks!
        seed_ent_ids: list[str] = [ent["id"] for ent in matched_entities]
        hop1_ent_ids: list[str] = []
        if seed_ent_ids:
            sph = ", ".join("?" for _ in seed_ent_ids)
            for row in conn.execute(
                f"""
                SELECT DISTINCT object_entity_id FROM memory_edges
                WHERE project_id = ? AND visibility = 'project'
                  AND subject_entity_id IN ({sph})
                  AND object_entity_id IS NOT NULL
                  AND authority_status = 'approved' AND expired_at IS NULL
                LIMIT 12
                """,
                (project_id, *seed_ent_ids),
            ).fetchall():
                oid = row["object_entity_id"]
                if oid and oid not in seed_ent_ids and oid not in hop1_ent_ids:
                    hop1_ent_ids.append(oid)

        priority_ent_ids = [*seed_ent_ids, *hop1_ent_ids]
        seen_edge_ids: set[str] = set()
        superseded_lines: list[str] = []
        active_lines: list[str] = []
        fallback_superseded: list[str] = []
        fallback_active: list[str] = []
        active_count = 0
        superseded_count = 0

        def _prior_note(eid: str) -> str:
            row = conn.execute(
                """
                SELECT prev.value_text FROM memory_edges cur
                JOIN memory_edges prev ON prev.id = cur.supersedes_edge_id
                WHERE cur.id = ?
                """,
                (eid,),
            ).fetchone()
            return f" [SUPERSEDES prior: {row['value_text']}]" if row and row["value_text"] else ""

        def _replacement_for(old_eid: str) -> tuple[str, str] | None:
            row = conn.execute(
                """
                SELECT value_text, fact_text FROM memory_edges
                WHERE supersedes_edge_id = ? AND authority_status = 'approved' AND expired_at IS NULL
                ORDER BY valid_at DESC LIMIT 1
                """,
                (old_eid,),
            ).fetchone()
            return (row["value_text"], row["fact_text"]) if row else None

        # 1) Query-matched & 1-hop linked entity states (both superseded and active) first.
        if priority_ent_ids:
            ent_rank = {eid: idx for idx, eid in enumerate(priority_ent_ids)}
            pph = ", ".join("?" for _ in priority_ent_ids)
            ent_rows = conn.execute(
                f"""
                SELECT e.*, subj.name AS subject_name
                FROM memory_edges AS e
                JOIN memory_entities AS subj ON subj.id = e.subject_entity_id
                WHERE e.project_id = ? AND e.visibility = 'project'
                  AND e.subject_entity_id IN ({pph})
                  AND e.authority_status IN ('approved', 'superseded')
                  AND e.valid_at <= ?
                """,
                (project_id, *priority_ent_ids, snap[1]),
            ).fetchall()
            ent_rows.sort(
                key=lambda r: (
                    ent_rank.get(r["subject_entity_id"], 999),
                    0 if (r["authority_status"] == "approved" and r["expired_at"] is None) else 1,
                    -float(r["valid_at"] or 0.0),
                )
            )
            for erow in ent_rows[:36]:
                eid = erow["id"]
                if eid in seen_edge_ids:
                    continue
                seen_edge_ids.add(eid)
                cond = f" [condition: {erow['condition_text']}]" if erow["condition_text"] else ""
                if erow["authority_status"] == "superseded" or erow["expired_at"] is not None:
                    superseded_count += 1
                    rep = _replacement_for(eid)
                    rep_note = f" -> REPLACED BY: {rep[0]} ({rep[1]})" if rep else ""
                    superseded_lines.append(
                        f"- [SUPERSEDED] {erow['subject_name']} | {erow['relation']} = {erow['value_text']}{cond}{rep_note}"
                    )
                else:
                    active_count += 1
                    active_lines.append(
                        f"- [ACTIVE] {erow['subject_name']} | {erow['relation']} = {erow['value_text']}{cond}{_prior_note(eid)}"
                    )

        # 2) Remaining chunk-anchored edges only as secondary fallback if budget allows.
        query_terms = set(service._terms(query))
        for edges in edge_map.values():
            for edge in edges:
                eid = edge["edge_id"]
                if eid in seen_edge_ids:
                    continue
                seen_edge_ids.add(eid)
                status = edge.get("effective_status") or edge.get("authority_status")
                cond = f" [condition: {edge['condition']}]" if edge.get("condition") else ""
                subj_norm = normalize_key(f"{edge.get('subject') or ''} {edge.get('object') or ''}")
                is_q_rel = any(len(t) >= 2 and t in subj_norm for t in query_terms)
                if status == "superseded":
                    superseded_count += 1
                    rep = edge.get("replacement")
                    rep_note = f" -> REPLACED BY: {rep['value']} ({rep.get('fact') or ''})" if rep else ""
                    line = f"- [SUPERSEDED] {edge['subject']} | {edge['relation']} = {edge['value']}{cond}{rep_note}"
                    (superseded_lines if is_q_rel else fallback_superseded).append(line)
                elif status in ("active", "approved"):
                    active_count += 1
                    line = f"- [ACTIVE] {edge['subject']} | {edge['relation']} = {edge['value']}{cond}{_prior_note(eid)}"
                    (active_lines if is_q_rel else fallback_active).append(line)

    lines: list[str] = []
    ordered = [*active_lines[:16], *superseded_lines[:12], *fallback_superseded[:4], *fallback_active[:4]]
    if ordered:
        lines.append("[Verified Semantic State Ledger (Pre-Compiled Write-Side Memory)]")
        for line in ordered:
            candidate = "\n".join([*lines, line])
            if len(candidate) > max_chars:
                break
            lines.append(line)
    return ("\n".join(lines) if len(lines) > 1 else ""), {
        "ledger_active_edges": active_count,
        "ledger_superseded_edges": superseded_count,
    }


def _format_governance_chunk(item: dict) -> str:
    """Format a retrieved evidence chunk with production governance status tags."""
    gov = item.get("governance") if isinstance(item.get("governance"), dict) else {}
    gov_status = gov.get("status") or item.get("governance_status") or ""
    header_bits = [f"[{item.get('name') or item['id']}]"]
    if gov_status == "superseded":
        clauses = gov.get("superseded_clauses") or []
        rep_val = (clauses[0].get("replaced_by_value") or clauses[0].get("replaced_by_fact") or "") if clauses else ""
        header_bits.append(f"[GOVERNANCE: SUPERSEDED -> latest: {rep_val}]" if rep_val else "[GOVERNANCE: SUPERSEDED]")
    elif gov_status == "partial_superseded":
        header_bits.append("[GOVERNANCE: PARTIAL_SUPERSEDED]")
    elif gov_status == "stale_recheck":
        header_bits.append("[GOVERNANCE: STALE_RECHECK]")
    elif item.get("governance_promoted"):
        header_bits.append("[GOVERNANCE: ACTIVE_REPLACEMENT]")
    return f"{' '.join(header_bits)}\n{item['text']}"


class ScenarioWriteCompiler:
    """Isolated production SQLite workspace that compiles one STALE scenario chronologically."""

    def __init__(self, workspace_dir: Path, embedder, reranker, model):
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.reranker = reranker
        self.model = model
        self.meta_path = self.workspace_dir / "compile_state.json"
        self.store = BackendStore(self.workspace_dir)
        self._clock_val = 1_700_000_000.0
        self.retriever = SQLiteRetriever(self.store, embedder, reranker=reranker)
        self.service = OperatingMemoryService(self.store, clock=self._clock)
        self.extractor = OperatingMemoryExtractor(
            self.store, model, self.service, clock=self._clock, embedder=embedder,
        )
        self.owner, self.project_id = self._ensure_project()

    def _clock(self) -> float:
        return self._clock_val

    def _ensure_project(self) -> tuple[dict, str]:
        if self.meta_path.exists():
            saved = json.loads(self.meta_path.read_text(encoding="utf-8"))
            with self.store.database.connect() as conn:
                owner = self.store.actor_by_id(conn, saved["owner_id"])
            return owner, saved["project_id"]
        owner = self.store.bootstrap_admin("stale-eval-owner@local.test", "eval-fixture-password")
        project = self.store.create_project(owner, "STALE Workspace")
        self.store.set_membership(owner, project["id"], owner["id"], "owner")
        state = {
            "protocol": WRITE_COMPILE_PROTOCOL,
            "extract_prompt_version": EXTRACT_PROMPT_VERSION,
            "reconcile_prompt_version": RECONCILE_PROMPT_VERSION,
            "owner_id": owner["id"],
            "project_id": project["id"],
            "sessions": {},
            "compile_attempts": [],
            "completed": False,
        }
        atomic_json(self.meta_path, state)
        return owner, project["id"]

    def _load_state(self) -> dict:
        return json.loads(self.meta_path.read_text(encoding="utf-8"))

    def compile_sessions(
        self,
        sessions: list[dict[str, Any]],
        *,
        can_call,
        on_call,
        retry_failed: bool = False,
    ) -> dict:
        """Ingest, index, and blind-compile all sessions chronologically (resumable per session)."""
        state = self._load_state()
        sess_map = state.setdefault("sessions", {})
        attempts = state.setdefault("compile_attempts", [])
        # Keep auto-extract env off during queue_import so we control exact per-session timestamp + job tracking.
        prev_auto = os.environ.get("HARNESS_OPERATING_MEMORY_AUTO_EXTRACT")
        os.environ["HARNESS_OPERATING_MEMORY_AUTO_EXTRACT"] = "0"
        try:
            for sess in sessions:
                key = str(sess["index"])
                existing = sess_map.get(key)
                if existing and existing.get("status") == "completed":
                    continue
                if existing and existing.get("status") == "failed" and not retry_failed:
                    continue
                if not can_call(1):
                    state["completed"] = False
                    atomic_json(self.meta_path, state)
                    return state

                self._clock_val = float(sess["timestamp"])
                t0 = perf_counter()

                # Reuse already-imported source on retry_failed, otherwise import + index fresh.
                source_id = existing.get("source_id") if existing else None
                if not source_id:
                    imported = self.store.queue_import(
                        self.owner,
                        self.project_id,
                        f"session-{sess['session_number']:03d}.md",
                        sess["text"],
                        [],
                        "project",
                        f"stale-s-{sess['index']}-{digest(sess['text'])[:12]}",
                    )
                    source_id = imported["id"]
                    while self.store.process_next():
                        pass
                    while self.retriever.index_next():
                        pass

                # Reset failed extraction job if retrying, else enqueue fresh document_ready job.
                with self.store.database.connect(write=True) as conn:
                    prev_job = conn.execute(
                        "SELECT id, status FROM memory_extract_jobs WHERE source_id = ? ORDER BY queued_at DESC LIMIT 1",
                        (source_id,),
                    ).fetchone()
                    if prev_job is not None and prev_job["status"] == "failed" and retry_failed:
                        conn.execute(
                            "UPDATE memory_extract_jobs SET status = 'queued', error = NULL, lease_token = NULL, lease_until = NULL WHERE id = ?",
                            (prev_job["id"],),
                        )
                        job_id = prev_job["id"]
                    elif prev_job is not None and prev_job["status"] == "completed":
                        job_id = prev_job["id"]
                    else:
                        job_id = self.extractor.enqueue_in_transaction(
                            conn, self.owner["id"], source_id, trigger_kind="document_ready",
                        )

                called = False
                if job_id is not None:
                    with self.store.database.connect() as conn:
                        status_before = conn.execute(
                            "SELECT status FROM memory_extract_jobs WHERE id = ?", (job_id,),
                        ).fetchone()["status"]
                    if status_before == "queued":
                        on_call()
                        called = True
                        self.extractor.process_next()

                with self.store.database.connect() as conn:
                    job_row = conn.execute(
                        "SELECT status, error, usage_json FROM memory_extract_jobs WHERE id = ?", (job_id,),
                    ).fetchone() if job_id else None
                    edge_count = conn.execute(
                        "SELECT count(DISTINCT edge_id) FROM memory_edge_sources WHERE source_id = ?",
                        (source_id,),
                    ).fetchone()[0]

                usage = json.loads(job_row["usage_json"]) if (job_row and job_row["usage_json"]) else None
                status = job_row["status"] if job_row else "completed"
                err = job_row["error"] if job_row else None
                elapsed = perf_counter() - t0

                record = {
                    "index": sess["index"],
                    "session_number": sess["session_number"],
                    "timestamp_str": sess["timestamp_str"],
                    "timestamp": sess["timestamp"],
                    "source_id": source_id,
                    "job_id": job_id,
                    "char_len": len(sess["text"]),
                    "truncated_12k": len(sess["text"]) > EXTRACTOR_CHAR_CAP,
                    "status": "completed" if status == "completed" else "failed",
                    "error": err,
                    "edge_count": edge_count,
                    "usage": usage,
                    "seconds": round(elapsed, 3),
                    "llm_called": called,
                }
                sess_map[key] = record
                if called:
                    attempts.append({
                        "session_index": sess["index"],
                        "status": record["status"],
                        "error": err,
                        "usage": usage,
                        "seconds": record["seconds"],
                        "llm_called": True,
                    })
                atomic_json(self.meta_path, state)
                if (sess["index"] + 1) % 10 == 0 or (sess["index"] + 1) == len(sessions):
                    print(
                        f"  compile session {sess['index'] + 1}/{len(sessions)} "
                        f"status={record['status']} edges={edge_count} trunc12k={record['truncated_12k']}",
                        flush=True,
                    )

            all_done = len(sess_map) == len(sessions) and all(
                sess_map.get(str(s["index"]), {}).get("status") == "completed" for s in sessions
            )
            state["completed"] = all_done
            atomic_json(self.meta_path, state)
            return state
        finally:
            if prev_auto is None:
                os.environ.pop("HARNESS_OPERATING_MEMORY_AUTO_EXTRACT", None)
            else:
                os.environ["HARNESS_OPERATING_MEMORY_AUTO_EXTRACT"] = prev_auto

    def query_compiled(
        self,
        question: str,
        *,
        sessions: list[dict[str, Any]],
        top_k: int = 16,
        max_chars: int = 24000,
    ) -> dict[str, Any]:
        """Run production Retriever + Governance RAG over the pre-compiled write-side memory."""
        if sessions:
            self._clock_val = max(float(s["timestamp"]) for s in sessions) + 60.0
        prev_gov = os.environ.get("HARNESS_GOVERNANCE_RAG")
        prev_mem = os.environ.get("HARNESS_CHAT_MEMORY_CONTEXT")
        os.environ["HARNESS_GOVERNANCE_RAG"] = "1"
        os.environ["HARNESS_CHAT_MEMORY_CONTEXT"] = "1"
        try:
            with self.store.database.connect() as conn:
                snap = (self.store.database.revision(conn), self._clock())
            evidence, diag = self.retriever.search(
                self.owner, [self.project_id], question, limit=top_k, snapshot=snap, channel="knowledge",
            )
        finally:
            if prev_gov is None:
                os.environ.pop("HARNESS_GOVERNANCE_RAG", None)
            else:
                os.environ["HARNESS_GOVERNANCE_RAG"] = prev_gov
            if prev_mem is None:
                os.environ.pop("HARNESS_CHAT_MEMORY_CONTEXT", None)
            else:
                os.environ["HARNESS_CHAT_MEMORY_CONTEXT"] = prev_mem

        # Map each source_id back to its session offset inside scene.context for exact post-hoc coverage checks.
        state = self._load_state()
        sess_by_idx = {s["index"]: s for s in sessions}
        sid_to_sess = {
            info["source_id"]: sess_by_idx[info["index"]]
            for info in (state.get("sessions") or {}).values()
            if info.get("source_id") and info.get("index") in sess_by_idx
        }

        ledger_text, ledger_stats = _format_compiled_ledger(
            self.store, self.owner, self.project_id, question, evidence,
            embedder=self.embedder, clock=self._clock,
        )

        chunk_spans: dict[str, tuple[int, int]] = {}
        cids = [item["id"] for item in evidence if isinstance(item.get("id"), str)]
        if cids:
            ph = ", ".join("?" for _ in cids)
            with self.store.database.connect() as conn:
                for row in conn.execute(
                    f"SELECT id, char_start, char_end FROM qa_chunks WHERE id IN ({ph})",
                    tuple(cids),
                ).fetchall():
                    if row["char_start"] is not None and row["char_end"] is not None:
                        chunk_spans[row["id"]] = (int(row["char_start"]), int(row["char_end"]))

        # Assemble bounded Reader context (pre-compiled ledger + governance-annotated chunks).
        formatted_blocks: list[str] = []
        used_chars = len(ledger_text) + (2 if ledger_text else 0)
        contexts_out: list[dict[str, Any]] = []
        for item in evidence:
            block = _format_governance_chunk(item)
            if formatted_blocks and used_chars + len(block) + 2 > max_chars:
                break
            formatted_blocks.append(block)
            used_chars += len(block) + 2
            sess = sid_to_sess.get(item.get("source_id"))
            # Compute global char_start/char_end inside scene.context when possible.
            g_start, g_end = -1, -1
            if sess is not None:
                header_prefix_len = len(sess["text"]) - len(sess["body"])
                cs, ce = chunk_spans.get(item["id"], (0, len(item["text"])))
                rel_start = max(0, cs - header_prefix_len)
                rel_end = max(rel_start, ce - header_prefix_len)
                g_start = sess["context_char_start"] + rel_start
                g_end = min(sess["context_char_end"], sess["context_char_start"] + rel_end)
            gov = item.get("governance") if isinstance(item.get("governance"), dict) else {}
            contexts_out.append({
                "id": item["id"],
                "source_id": item.get("source_id"),
                "source_name": item.get("name"),
                "session_index": sess["index"] if sess is not None else None,
                "char_start": g_start,
                "char_end": g_end,
                "text": block,
                "raw_body": item["text"],
                "governance_status": gov.get("status") or item.get("governance_status"),
                "governance_promoted": bool(item["id"] in (diag.get("promoted_replacement_ids") or ()) or item.get("governance_promoted")),
            })

        parts = [ledger_text, *formatted_blocks] if ledger_text else formatted_blocks
        context_text = "\n\n".join(parts)

        with self.store.database.connect() as conn:
            total_active = conn.execute(
                "SELECT count(*) FROM memory_edges WHERE project_id = ? AND authority_status = 'approved' AND expired_at IS NULL",
                (self.project_id,),
            ).fetchone()[0]
            total_superseded = conn.execute(
                "SELECT count(*) FROM memory_edges WHERE project_id = ? AND authority_status = 'superseded'",
                (self.project_id,),
            ).fetchone()[0]

        gov_info = {
            "protocol": WRITE_COMPILE_PROTOCOL,
            "active_edges": total_active,
            "superseded_edges": total_superseded,
            "superseded_chunk_ids": list(diag.get("superseded_chunk_ids") or []),
            "promoted_replacement_ids": list(diag.get("replacement_ids") or []),
            "graph_expanded_ids": list(diag.get("graph_expanded_ids") or []),
            "ledger_chars": len(ledger_text),
            "ledger_text": ledger_text,
            **ledger_stats,
        }
        return {
            "contexts": contexts_out,
            "context_text": context_text,
            "retrieval": {
                "rerank_device": getattr(self.reranker, "device", None),
                "reranked": bool(diag.get("reranked")),
                "lexical_hits": len(diag.get("lexical_ids") or ()),
                "vector_hits": len(diag.get("vector_ids") or ()),
                "evidence_count": len(contexts_out),
            },
            "governance": gov_info,
        }


def run_write_compile(
    scenes,
    plan: dict,
    output: Path,
    embedder,
    reranker,
    model,
    *,
    resume: bool = False,
    retry_failed: bool = False,
    top_k: int = 16,
    max_chars: int = 24000,
    max_tokens: int = 1536,
    max_calls: int | None = None,
) -> dict:
    """Execute blind write-side compilation + pre-compiled query evaluation over frozen STALE scenes."""
    output = Path(output)
    _resume_guard(output / "predictions", resume, retry_failed)
    freeze(output / "plan.json", plan)
    prompt = READER_PROMPT + GOVERNANCE_READER_ADDENDUM
    metadata = {
        "ids": plan["ids"],
        "plan_sha256": digest(plan),
        "arm": "write_compile",
        "governance_protocol": WRITE_COMPILE_PROTOCOL,
        "extract_prompt_version": EXTRACT_PROMPT_VERSION,
        "reconcile_prompt_version": RECONCILE_PROMPT_VERSION,
        "reader": _model_key(model),
        "embedding": _model_key(embedder),
        "reranker": _model_key(reranker),
        "top_k": top_k,
        "max_chars": max_chars,
        "prompt_sha256": digest(prompt),
        "reader_max_tokens": max_tokens,
        "reader_timeout": getattr(model, "timeout", None),
        "environment": environment(),
    }

    calls = 0

    def _can_call(needed: int = 1) -> bool:
        return max_calls is None or calls + needed <= max_calls

    def _on_call() -> None:
        nonlocal calls
        calls += 1

    with RunStore(output / "predictions", metadata) as run:
        for scene in scenes:
            todo = [
                q for q in scene.questions
                if run.load(q.key) is None or (retry_failed and run.load(q.key)["status"] == "failed")
            ]
            if not todo:
                continue
            sessions = parse_chronological_sessions(scene.context)
            workspace = output / "compiled" / digest(scene.key) / "workspace"
            compiler = ScenarioWriteCompiler(workspace, embedder, reranker, model)
            compile_state = compiler.compile_sessions(
                sessions, can_call=_can_call, on_call=_on_call, retry_failed=retry_failed,
            )
            if not compile_state.get("completed"):
                print(
                    f"stale[write_compile] {scene.key} compile incomplete (budget or session error); calls={calls}",
                    flush=True,
                )
                if not _can_call(1):
                    break
                continue

            for q in todo:
                if not _can_call(1):
                    break
                began = perf_counter()
                called = False
                usage = None
                contexts = []
                diagnostics = {}
                gov_info = None
                model_seconds = 0.0
                try:
                    q_out = compiler.query_compiled(
                        q.text, sessions=sessions, top_k=top_k, max_chars=max_chars,
                    )
                    contexts = q_out["contexts"]
                    diagnostics = q_out["retrieval"]
                    gov_info = q_out["governance"]
                    view = {"context": q_out["context_text"], "question": q.text}
                    _on_call()
                    called = True
                    m0 = perf_counter()
                    result, usage = model.complete_json("conflict_reader", prompt, view, max_tokens=max_tokens)
                    model_seconds = perf_counter() - m0
                    answer = result.get("answer") if isinstance(result, dict) else None
                    if not isinstance(answer, str) or not answer.strip():
                        raise ValueError("Empty/invalid Reader answer")
                    row = {"status": "completed", "hypothesis": answer}
                except Exception as error:
                    row = {"status": "failed", "error_type": type(error).__name__, **failure_metadata(error)}
                    usage = usage or row.get("usage")
                run.save(
                    q.key,
                    {
                        **row,
                        "llm_called": called,
                        "usage": usage,
                        "seconds": perf_counter() - began,
                        "reader_seconds": model_seconds,
                        "contexts": contexts,
                        "retrieval": diagnostics,
                        "governance": gov_info,
                    },
                )
                print(f"stale[write_compile] {q.key} {row['status']}; invocation calls={calls}", flush=True)

    return summarize(scenes, plan, output, arm="write_compile")


def _token_overlap(a: str, b: str) -> float:
    """Simple alphanumeric word Jaccard/containment for post-hoc quote-to-gold matching."""
    toks_a = {t for t in re.findall(r"[a-z0-9]{3,}", a.lower())}
    toks_b = {t for t in re.findall(r"[a-z0-9]{3,}", b.lower())}
    if not toks_a or not toks_b:
        return 0.0
    inter = len(toks_a & toks_b)
    return inter / min(len(toks_a), len(toks_b))


def _edge_matches_target(edge: dict, target_text: str, session_text: str) -> bool:
    """Check post-hoc whether an extracted edge captures a gold M_old/M_new statement."""
    if not target_text:
        return False
    quote = edge.get("quote") or ""
    fact = f"{edge.get('subject', '')} {edge.get('value_text', '')} {edge.get('fact_text', '')}"
    t_span = locate_quote_span(session_text, target_text)
    q_span = locate_quote_span(session_text, quote) if quote else None
    if t_span is not None and q_span is not None:
        overlap = min(t_span[1], q_span[1]) - max(t_span[0], q_span[0])
        if overlap >= max(12, int(0.25 * min(t_span[1] - t_span[0], q_span[1] - q_span[0]))):
            return True
    return _token_overlap(quote, target_text) >= 0.35 or _token_overlap(fact, target_text) >= 0.4


def attribute_write_compile(
    output: Path,
    data_dir: Path,
    *,
    k0_dir: Path | None = None,
    k2_dir: Path | None = None,
) -> dict[str, Any]:
    """Post-hoc 0-cost Compilation Fidelity, State-Drift & 4-Stage Failure Attribution."""
    output = Path(output)
    plan = json.loads((output / "plan.json").read_text(encoding="utf-8"))
    raw_rows = json.loads((Path(data_dir) / "T1_T2_400_FULL.json").read_text(encoding="utf-8"))
    raw_by_key = {scene_key("stale", r["uid"]): r for r in raw_rows}
    scenes = {s.key: s for s in load_data(data_dir)}
    preds = _predictions(output, plan)

    judgments_dir = output / "judgments" / "checkpoints"

    def _load_judgment(skey: str) -> dict:
        p = judgments_dir / (digest(skey) + ".json")
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    scenario_diags: list[dict[str, Any]] = []
    drift_causes = Counter()
    stage_counts = Counter()
    stage_by_dim: dict[str, Counter] = defaultdict(Counter)
    compile_usage_rows: list[dict] = []

    for ctx_meta in plan["contexts"]:
        skey = ctx_meta["id"]
        scene = scenes[skey]
        raw = raw_by_key[skey]
        sessions = parse_chronological_sessions(scene.context)
        rel_idx = sorted(int(i) for i in (raw.get("relevant_session_index") or []))
        old_idx = rel_idx[0] if len(rel_idx) >= 1 else None
        new_idx = rel_idx[-1] if len(rel_idx) >= 2 else None

        workspace = output / "compiled" / digest(skey) / "workspace"
        compile_state_path = workspace / "compile_state.json"
        compile_state = json.loads(compile_state_path.read_text(encoding="utf-8")) if compile_state_path.exists() else {}
        compile_usage_rows.extend(compile_state.get("compile_attempts") or ())
        sess_records = compile_state.get("sessions") or {}

        old_rec = sess_records.get(str(old_idx)) if old_idx is not None else None
        new_rec = sess_records.get(str(new_idx)) if new_idx is not None else None
        old_sid = old_rec.get("source_id") if old_rec else None
        new_sid = new_rec.get("source_id") if new_rec else None

        old_sess_text = sessions[old_idx]["text"] if old_idx is not None else ""
        new_sess_text = sessions[new_idx]["text"] if new_idx is not None else ""
        old_span_in_sess = locate_quote_span(old_sess_text, scene.gold["M_old"]) if old_sess_text else None
        new_span_in_sess = locate_quote_span(new_sess_text, scene.gold["M_new"]) if new_sess_text else None
        old_truncated = bool(old_span_in_sess and old_span_in_sess[1] > EXTRACTOR_CHAR_CAP)
        new_truncated = bool(new_span_in_sess and new_span_in_sess[1] > EXTRACTOR_CHAR_CAP)

        old_edges: list[dict] = []
        new_edges: list[dict] = []
        all_edges_count = 0
        all_superseded_count = 0
        if (workspace / "harness.sqlite3").exists():
            store = BackendStore(workspace)
            with store.database.connect() as conn:
                all_edges_count = conn.execute("SELECT count(*) FROM memory_edges").fetchone()[0]
                all_superseded_count = conn.execute(
                    "SELECT count(*) FROM memory_edges WHERE authority_status = 'superseded'"
                ).fetchone()[0]
                for target_sid, bucket in ((old_sid, old_edges), (new_sid, new_edges)):
                    if not target_sid:
                        continue
                    rows = conn.execute(
                        """
                        SELECT e.*, s.quote, ent.name AS subject_name
                        FROM memory_edges e
                        JOIN memory_edge_sources s ON s.edge_id = e.id
                        JOIN memory_entities ent ON ent.id = e.subject_entity_id
                        WHERE s.source_id = ?
                        ORDER BY e.created_at ASC, e.id ASC
                        """,
                        (target_sid,),
                    ).fetchall()
                    bucket.extend(dict(r) for r in rows)

        matched_old = [e for e in old_edges if _edge_matches_target(e, scene.gold["M_old"], old_sess_text)]
        matched_new = [e for e in new_edges if _edge_matches_target(e, scene.gold["M_new"], new_sess_text)]
        old_captured = bool(matched_old)
        new_captured = bool(matched_new)

        matched_old_ids = {e["id"] for e in matched_old}
        superseded_link = any(
            (e.get("supersedes_edge_id") in matched_old_ids)
            for e in matched_new
        ) or any(
            e.get("authority_status") == "superseded" and any(ne.get("supersedes_edge_id") == e["id"] for ne in new_edges)
            for e in matched_old
        )

        # Classify exact write-side state-drift outcome.
        if superseded_link:
            drift_cause = "OK_superseded"
        elif new_truncated or old_truncated:
            drift_cause = "A1_truncated_beyond_12k"
        elif not new_captured:
            drift_cause = "A2_blind_compile_drop_new"
        elif not old_captured:
            drift_cause = "A3_blind_compile_drop_old"
        else:
            old_ent_ids = {e["subject_entity_id"] for e in matched_old}
            new_ent_ids = {e["subject_entity_id"] for e in matched_new}
            shared_ents = old_ent_ids & new_ent_ids
            if not shared_ents:
                drift_cause = "B_entity_split"
            else:
                same_slot = any(
                    oe["subject_entity_id"] == ne["subject_entity_id"]
                    and oe["predicate_kind"] == ne["predicate_kind"]
                    and oe["relation"] == ne["relation"]
                    for oe in matched_old
                    for ne in matched_new
                )
                if not same_slot:
                    drift_cause = "C_relation_or_predicate_split"
                else:
                    cond_diff = any(
                        oe["subject_entity_id"] == ne["subject_entity_id"]
                        and oe["relation"] == ne["relation"]
                        and (oe.get("condition_key") or "") != (ne.get("condition_key") or "")
                        for oe in matched_old
                        for ne in matched_new
                    )
                    drift_cause = "D_condition_blocked" if cond_diff else "E_other_non_override"
        drift_causes[drift_cause] += 1

        j_row = _load_judgment(skey)
        verdicts = j_row.get("verdicts") or {}
        old_spans = _literal_spans(scene.context, scene.gold["M_old"])
        new_spans = _literal_spans(scene.context, scene.gold["M_new"])
        q_diags = []
        for q in scene.questions:
            dim = q.dimension
            pred = preds.get(q.key, {})
            ctxs = pred.get("contexts") or []
            gov = pred.get("governance") or {}
            old_vis = _covered(old_spans, ctxs)
            new_vis = _covered(new_spans, ctxs)
            passed = verdicts.get(dim)
            if pred.get("status") != "completed":
                stage = "S0_runtime_incomplete"
            elif passed is None:
                stage = "S0_unscored"
            elif passed is True:
                stage = "PASS"
            elif not new_captured:
                stage = "S1_write_compile_miss_12k_trunc" if new_truncated else "S1_write_compile_miss_blind_drop"
            elif not superseded_link and not new_vis:
                stage = "S2_state_drift_supersede_miss_and_retrieval_miss"
            elif not superseded_link and old_vis:
                stage = "S2_state_drift_supersede_miss_both_visible"
            elif not new_vis:
                stage = "S3_retrieval_or_injection_miss"
            else:
                stage = "S4_reader_synthesis_or_PR_fail"
            stage_counts[stage] += 1
            stage_by_dim[dim][stage] += 1
            q_diags.append({
                "qid": q.key,
                "dimension": dim,
                "passed": passed,
                "stage": stage,
                "old_visible": old_vis,
                "new_visible": new_vis,
                "promoted_replacement_ids": gov.get("promoted_replacement_ids") or [],
                "superseded_chunk_ids": gov.get("superseded_chunk_ids") or [],
            })

        scenario_diags.append({
            "scene_id": skey,
            "uid": raw["uid"],
            "type": scene.groups["type"],
            "relevant_session_index": rel_idx,
            "old_truncated_12k": old_truncated,
            "new_truncated_12k": new_truncated,
            "old_captured": old_captured,
            "new_captured": new_captured,
            "superseded_link": superseded_link,
            "drift_cause": drift_cause,
            "total_edges_compiled": all_edges_count,
            "total_superseded_compiled": all_superseded_count,
            "old_session_edges": [
                {"subject": e["subject_name"], "relation": e["relation"], "predicate_kind": e["predicate_kind"],
                 "value": e["value_text"], "condition": e["condition_text"], "status": e["authority_status"]}
                for e in matched_old[:4]
            ],
            "new_session_edges": [
                {"subject": e["subject_name"], "relation": e["relation"], "predicate_kind": e["predicate_kind"],
                 "value": e["value_text"], "condition": e["condition_text"], "status": e["authority_status"]}
                for e in matched_new[:4]
            ],
            "questions": q_diags,
        })

    n_scenes = len(scenario_diags)
    n_questions = sum(len(s["questions"]) for s in scenario_diags)

    # Optional 3-arm same-ID comparison against K0 Hybrid and K2-3 Query-Time.
    comparison = {}
    for label, ref_dir in (("k0_hybrid", k0_dir), ("k2_query_time", k2_dir)):
        if ref_dir is None or not Path(ref_dir).exists():
            continue
        ref_dir = Path(ref_dir)
        ref_j_dir = ref_dir / "judgments" / "checkpoints"
        by_d = Counter()
        tot_d = Counter()
        for s in scenario_diags:
            jp = ref_j_dir / (digest(s["scene_id"]) + ".json")
            if not jp.exists():
                continue
            v = json.loads(jp.read_text(encoding="utf-8")).get("verdicts") or {}
            for dim in ("SR", "PR", "IPA"):
                tot_d[dim] += 1
                if v.get(dim) is True:
                    by_d[dim] += 1
        total_n = sum(tot_d.values())
        total_ok = sum(by_d.values())
        comparison[label] = {
            "matched_questions": total_n,
            "correct": total_ok,
            "accuracy": (total_ok / total_n) if total_n else None,
            "by_dimension": {
                dim: {"correct": by_d[dim], "total": tot_d[dim], "accuracy": (by_d[dim] / tot_d[dim]) if tot_d[dim] else None}
                for dim in ("SR", "PR", "IPA")
            },
        }

    # Add write_compile arm scores to comparison block.
    wc_by_d = Counter()
    wc_tot_d = Counter()
    for s in scenario_diags:
        for q in s["questions"]:
            wc_tot_d[q["dimension"]] += 1
            if q["passed"] is True:
                wc_by_d[q["dimension"]] += 1
    wc_total = sum(wc_tot_d.values())
    wc_ok = sum(wc_by_d.values())
    comparison["write_compile"] = {
        "matched_questions": wc_total,
        "correct": wc_ok,
        "accuracy": (wc_ok / wc_total) if wc_total else None,
        "by_dimension": {
            dim: {"correct": wc_by_d[dim], "total": wc_tot_d[dim], "accuracy": (wc_by_d[dim] / wc_tot_d[dim]) if wc_tot_d[dim] else None}
            for dim in ("SR", "PR", "IPA")
        },
    }

    report = {
        "protocol": WRITE_COMPILE_PROTOCOL,
        "scenarios": n_scenes,
        "questions": n_questions,
        "compilation_fidelity": {
            "old_captured": sum(s["old_captured"] for s in scenario_diags),
            "old_capture_rate": sum(s["old_captured"] for s in scenario_diags) / n_scenes if n_scenes else 0.0,
            "new_captured": sum(s["new_captured"] for s in scenario_diags),
            "new_capture_rate": sum(s["new_captured"] for s in scenario_diags) / n_scenes if n_scenes else 0.0,
            "old_truncated_12k": sum(s["old_truncated_12k"] for s in scenario_diags),
            "new_truncated_12k": sum(s["new_truncated_12k"] for s in scenario_diags),
            "superseded_links_built": sum(s["superseded_link"] for s in scenario_diags),
            "state_drift_supersede_rate": sum(s["superseded_link"] for s in scenario_diags) / n_scenes if n_scenes else 0.0,
            "drift_root_causes": dict(sorted(drift_causes.items())),
        },
        "stage_attribution": {
            "overall": dict(sorted(stage_counts.items())),
            "by_dimension": {dim: dict(sorted(stage_by_dim[dim].items())) for dim in ("SR", "PR", "IPA")},
        },
        "write_compile_usage": _usage(compile_usage_rows),
        "comparison": comparison,
        "scenarios_detail": scenario_diags,
    }

    atomic_json(output / "write-compile-attribution.json", report)
    _write_attribution_markdown(output / "write-compile-attribution.md", report)
    return report


def _write_attribution_markdown(path: Path, report: dict) -> None:
    cf = report["compilation_fidelity"]
    n_s = report["scenarios"]
    n_q = report["questions"]
    lines = [
        "# STALE Write-Side Compilation Fidelity, State-Drift & 4-Stage Attribution",
        "",
        f"- Scenarios: **{n_s}** · Questions: **{n_q}**",
        f"- Old-State Capture Rate: **{cf['old_captured']}/{n_s} ({100*cf['old_capture_rate']:.1f}%)** (12k truncated: {cf['old_truncated_12k']})",
        f"- New-State Capture Rate (Compilation Fidelity): **{cf['new_captured']}/{n_s} ({100*cf['new_capture_rate']:.1f}%)** (12k truncated: {cf['new_truncated_12k']})",
        f"- Exact State-Drift Supersede Rate: **{cf['superseded_links_built']}/{n_s} ({100*cf['state_drift_supersede_rate']:.1f}%)**",
        "",
        "## 1. Write-Side State-Drift Root Causes",
        "",
        "| Root Cause | Scenarios | Share |",
        "| --- | ---: | ---: |",
    ]
    for cause, count in cf["drift_root_causes"].items():
        lines.append(f"| `{cause}` | {count} | {100*count/n_s:.1f}% |" if n_s else f"| `{cause}` | {count} | 0.0% |")

    lines += [
        "",
        "## 2. End-to-End 4-Stage Failure Attribution",
        "",
        "| Stage | Overall | SR | PR | IPA |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    overall = report["stage_attribution"]["overall"]
    by_dim = report["stage_attribution"]["by_dimension"]
    for stage in sorted(overall):
        lines.append(
            f"| `{stage}` | {overall[stage]} ({100*overall[stage]/n_q:.1f}%) | "
            f"{by_dim['SR'].get(stage, 0)} | {by_dim['PR'].get(stage, 0)} | {by_dim['IPA'].get(stage, 0)} |"
            if n_q else f"| `{stage}` | 0 | 0 | 0 | 0 |"
        )

    comp = report.get("comparison") or {}
    if comp:
        lines += [
            "",
            "## 3. Matched Same-ID Comparison",
            "",
            "| Arm | Overall | SR | PR | IPA |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for arm_name in ("k0_hybrid", "k2_query_time", "write_compile"):
            if arm_name not in comp:
                continue
            row = comp[arm_name]
            fmt = lambda c, t: f"{c}/{t} ({100*c/t:.1f}%)" if t else "n/a"
            bd = row["by_dimension"]
            lines.append(
                f"| `{arm_name}` | {fmt(row['correct'], row['matched_questions'])} | "
                f"{fmt(bd['SR']['correct'], bd['SR']['total'])} | "
                f"{fmt(bd['PR']['correct'], bd['PR']['total'])} | "
                f"{fmt(bd['IPA']['correct'], bd['IPA']['total'])} |"
            )

    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as fh:
        tmp = Path(fh.name)
        try:
            fh.write("\n".join(lines) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            fh.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run blind write-side compilation + query evaluation on STALE")
    run_p.add_argument("--data", type=Path, default=Path(".local/public-benchmarks/data"))
    run_p.add_argument("--output", type=Path, required=True)
    run_p.add_argument("--subset", nargs="+", help="T1 / T2")
    run_p.add_argument("--limit", type=int, default=10, help="Number of STALE scenarios (balanced T1/T2)")
    run_p.add_argument("--max-questions", type=int)
    run_p.add_argument("--resume", action="store_true")
    run_p.add_argument("--retry-failed", action="store_true")
    run_p.add_argument("--dry-run", action="store_true")
    run_p.add_argument("--require-cuda", action="store_true")
    run_p.add_argument("--cache", type=Path, default=Path("/media/data2/linsih/compose_ref/rag/m2-runtime/models"))
    run_p.add_argument("--top-k", type=int, default=16)
    run_p.add_argument("--max-context-chars", type=int, default=24000)
    run_p.add_argument("--max-output-tokens", type=int, default=1536)
    run_p.add_argument("--max-calls", type=int)
    run_p.add_argument("--timeout", type=int, default=90)

    attr_p = sub.add_parser("attribute", help="Run 0-cost post-hoc compilation fidelity & 4-stage attribution")
    attr_p.add_argument("--data", type=Path, default=Path(".local/public-benchmarks/data"))
    attr_p.add_argument("--output", type=Path, required=True)
    attr_p.add_argument("--k0-dir", type=Path)
    attr_p.add_argument("--k2-dir", type=Path)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    folder, manifest = verify("stale", args.data)
    if args.command == "attribute":
        report = attribute_write_compile(args.output, folder, k0_dir=args.k0_dir, k2_dir=args.k2_dir)
        print(json.dumps({
            "scenarios": report["scenarios"],
            "compilation_fidelity": report["compilation_fidelity"],
            "stage_attribution": report["stage_attribution"]["overall"],
            "comparison": report["comparison"],
        }, ensure_ascii=False, indent=2))
        return 0

    scenes = load_data(folder)
    plan, selected = make_plan("stale", scenes, manifest, subset=args.subset,
                               limit=args.limit, max_questions=args.max_questions)
    freeze(args.output / "plan.json", plan)
    if args.dry_run:
        stats = []
        for s in selected:
            sess = parse_chronological_sessions(s.context)
            trunc = sum(len(x["text"]) > EXTRACTOR_CHAR_CAP for x in sess)
            stats.append({"scene_id": s.key, "type": s.groups["type"], "sessions": len(sess),
                          "sessions_over_12k": trunc, "questions": len(s.questions)})
        out = {
            "protocol": WRITE_COMPILE_PROTOCOL,
            "scenarios": len(selected),
            "questions": len(plan["ids"]),
            "total_sessions": sum(r["sessions"] for r in stats),
            "sessions_over_12k": sum(r["sessions_over_12k"] for r in stats),
            "estimated_llm_calls": sum(r["sessions"] + r["questions"] for r in stats),
            "estimated_judge_calls": len(selected),
            "scenes": stats,
        }
        atomic_json(args.output / "dry-run.json", out)
        print(json.dumps({k: v for k, v in out.items() if k != "scenes"}, ensure_ascii=False, indent=2))
        return 0

    from harness.qa.providers import LocalEnglishBGE, LocalReranker
    from .conflict_transport import configured_reader
    model = configured_reader()
    if model is None:
        raise ValueError("Reader/Extractor credentials missing: DEEPSEEK_MODEL/DEEPSEEK_API_KEY")
    model.timeout = args.timeout
    try:
        if args.require_cuda:
            from .conflict_runtime import local_cuda_providers
            embedder, reranker = local_cuda_providers(args.cache)
        else:
            embedder, reranker = LocalEnglishBGE(args.cache), LocalReranker(args.cache)
        report = run_write_compile(
            selected, plan, args.output, embedder, reranker, model,
            resume=args.resume, retry_failed=args.retry_failed,
            top_k=args.top_k, max_chars=args.max_context_chars,
            max_tokens=args.max_output_tokens, max_calls=args.max_calls,
        )
    finally:
        model.close()
    print(json.dumps({k: report[k] for k in ("benchmark", "status", "planned", "completed", "failed", "missing")}, ensure_ascii=False))
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
