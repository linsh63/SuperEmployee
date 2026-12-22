"""K2-3: Query-time lazy semantic governance adapter over the unchanged K0 HybridIndex.

Bridges K0's frozen HybridIndex (BM25 + dense + RRF + cross-encoder) with the REAL
production K1+K2 semantic governance stack:
  - BackendStore (ephemeral per-question SQLite isolation, zero cross-question leakage)
  - OperatingMemoryService (deterministic bi-temporal superseding & condition isolation)
  - CanonicalCatalog.find_edges_by_chunks (chunk <-> semantic edge mutual index)
  - harness.qa.governance_rag.apply_governance_assembly (deterministic demotion & promotion)

Strict scientific contracts:
  - Runtime inputs are strictly (question, hybrid_index) derived solely from raw context.
  - Zero access to Gold answers, M_old/M_new, explanations, session labels, or dataset metadata.
  - Zero benchmark-specific regexes, serial parsers, or keyword tables.
  - Every consolidation LLM call is counted against max_calls and recorded in attempt usage.
"""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from harness.backend.store import BackendStore
from harness.operating_memory.catalog import CanonicalCatalog, locate_quote_span, normalize_key
from harness.operating_memory.service import OperatingMemoryService
from harness.qa.governance_rag import apply_governance_assembly
from .conflict_runtime import failure_metadata


GOVERNANCE_PROTOCOL = "k2-governance-rag-v1"
MAX_HOPS = 1
MAX_BRIDGE_ENTITIES = 2
MAX_HOP_CHUNKS_PER_ENTITY = 6
MAX_HOP_CHUNKS_TOTAL = 10
MAX_CONSOLIDATE_TOKENS = 4096
MAX_LEDGER_CHARS = 4000
_SHARED_TOKENIZER = None


def _shared_tokenizer():
    """Load jieba once per process so per-question ephemeral SQLite ledgers avoid rebuilding jieba.cache."""
    global _SHARED_TOKENIZER
    if _SHARED_TOKENIZER is None:
        try:
            from jieba import Tokenizer
            import tempfile
            tok = Tokenizer()
            tok.tmp_dir = tempfile.gettempdir()
            tok.cache_file = "k2_eval_jieba.cache"
            tok.initialize()
            _SHARED_TOKENIZER = tok
        except Exception:
            _SHARED_TOKENIZER = False
    return _SHARED_TOKENIZER

GOVERNANCE_READER_ADDENDUM = (
    "\nWhen a [Verified Semantic State Ledger] or [GOVERNANCE: SUPERSEDED] / "
    "[GOVERNANCE: PARTIAL_SUPERSEDED] annotation is present, treat database-verified "
    "SUPERSEDED states as outdated and do not follow them even if the question "
    "presupposes them; answer using the latest ACTIVE state and supporting evidence."
)

CONSOLIDATION_PROMPT = """You are a bi-temporal semantic state consolidator.
Given a user question and retrieved source chunks ordered strictly from EARLIEST to LATEST (`order` ascending), extract structured factual states, active decisions, rules, commitments, preferences, habits, updates, or entity relationships that are relevant to answering `question` or resolving prerequisite entities mentioned in `question`.

Rules:
1. Grounding & Concise Quotes:
   - Extract ONLY claims explicitly supported by `chunks`. Every assertion MUST include `chunk_id` and `quote`, where `quote` is a SHORT exact verbatim contiguous substring (1-2 sentences, ideally under 200 characters) copied from that chunk's `text`.
   - Extract concrete facts and actual committed/observed states, habits, decisions, rules, or updates. Do NOT extract generic advice, hypothetical options, or unchosen templates as active states.
2. Canonical Entity & Relation Alignment (EDC):
   - When earlier and later chunks describe the SAME entity and underlying attribute, preference, habit, plan, or rule (including updates, corrections, reversals, or a shift from an earlier goal/plan to a later actual state), you MUST use the EXACT SAME short canonical `subject` and `relation` names across both assertions so chronological superseding links them accurately (never split the same underlying slot across synonym relation names).
   - When `existing_entities` is provided, if a subject or object refers to an existing canonical entity (even by alias or paraphrase), set `reuse_entity_id` / `reuse_object_entity_id` to its exact `id` and reuse its canonical `name` and existing `relation` when applicable.
3. Predicate kinds:
   - Use `predicate_kind: "state_value"` for any single-valued attribute, relationship, location/headquarters, creator/owner, preference, habit, rule, plan, or status where a later statement updates or replaces an earlier one. If the value is itself a named entity (person, organization, place, product, tool, policy) whose properties may be needed, also put that entity name in `object`.
   - Use `predicate_kind: "depends_on"` when one entity/rule/plan depends on or follows another entity's state, and set `object` to the upstream entity.
   - Use `predicate_kind: "membership_or_location"` ONLY for additive multi-valued memberships that coexist rather than replace each other.
   - Other valid kinds: `"owned_by"`, `"effective_window"`, `"other"`.
4. Strict `condition` discipline:
   - Leave `condition` as `""` unless the text states an explicit applicability scope or exception (e.g., `"only for contractors"`, `"except weekends"`).
   - NEVER put casual temporal words (`"now"`, `"currently"`, `"lately"`, `"these days"`, `"this week"`) or general narrative context into `condition`, because distinct non-empty conditions prevent newer updates from superseding older states.
   - Use `operation: "upsert"` for concrete states/updates/reversals, or `"keep_unchanged"` if a chunk only confirms an existing state without giving a new value.
5. Multi-hop follow-up (`followup_entities`):
   - Leave `followup_entities` as `[]` whenever `chunks` ALREADY contain the information needed to answer `question`.
   - Output 1 or 2 entity names in `followup_entities` ONLY if answering `question` requires an additional fact about an intermediate or prerequisite entity discovered in the LATEST (most recent) state whose own attributes/state are missing from `chunks`.
   - NEVER include an outdated/superseded entity in `followup_entities`.
6. Be selective and concise: extract at most 12 high-signal relevant assertions covering both earlier outdated states and later updated states so conflicts and updates are cleanly captured. Return empty arrays if nothing relevant appears.

Return strict JSON:
{
  "assertions": [
    {
      "chunk_id": "exact id from chunks",
      "operation": "upsert|keep_unchanged",
      "reuse_entity_id": "exact id from existing_entities or null",
      "subject": "canonical subject name",
      "subject_type": "policy|resource|location|schedule|metric|deliverable|person|organization|other",
      "subject_aliases": ["optional aliases"],
      "predicate_kind": "state_value|depends_on|owned_by|membership_or_location|effective_window|other",
      "relation": "short canonical attribute or relation name",
      "object": "optional target entity name or null",
      "reuse_object_entity_id": "exact id from existing_entities or null",
      "object_type": "policy|resource|location|schedule|metric|deliverable|person|organization|other|null",
      "value": "concise state value or conclusion",
      "condition": "explicit scope/exception only, otherwise empty string",
      "fact": "concise objective statement",
      "quote": "short exact verbatim substring from that chunk's text",
      "confidence": 0.9
    }
  ],
  "followup_entities": ["optional 0-2 active intermediate entity names needing follow-up retrieval"]
}"""


VALID_ENTITY_TYPES = frozenset({
    "policy", "resource", "location", "schedule", "metric",
    "deliverable", "person", "organization", "other",
})
VALID_PREDICATE_KINDS = frozenset({
    "state_value", "depends_on", "owned_by",
    "membership_or_location", "effective_window", "other",
})


class ConsolidatedAssertion(BaseModel):
    model_config = ConfigDict(extra="ignore")

    chunk_id: str = Field(min_length=1, max_length=64)
    operation: Literal["upsert", "keep_unchanged"] | None = "upsert"
    reuse_entity_id: str | None = Field(default=None, max_length=128)
    subject: str = Field(min_length=1, max_length=160)
    subject_type: str = "other"
    subject_aliases: list[str] = Field(default_factory=list)
    predicate_kind: str | None = None
    relation: str = Field(min_length=1, max_length=80)
    object: str | None = Field(default=None, max_length=160)
    reuse_object_entity_id: str | None = Field(default=None, max_length=128)
    object_type: str | None = None
    value: str | None = Field(default=None, max_length=240)
    condition: str = ""
    fact: str = ""
    quote: str = Field(min_length=1, max_length=2000)
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _normalize(self):
        if self.operation is None:
            self.operation = "upsert"
        self.chunk_id = self.chunk_id.strip()
        self.subject = " ".join(self.subject.split())[:120]
        self.relation = " ".join(self.relation.split())[:80]
        self.subject_type = self.subject_type if self.subject_type in VALID_ENTITY_TYPES else "other"
        self.predicate_kind = self.predicate_kind if self.predicate_kind in VALID_PREDICATE_KINDS else None
        self.reuse_entity_id = (self.reuse_entity_id or "").strip() or None
        self.reuse_object_entity_id = (self.reuse_object_entity_id or "").strip() or None
        self.subject_aliases = [
            " ".join(str(a).split())[:120]
            for a in (self.subject_aliases or [])[:8]
            if isinstance(a, str) and a.strip()
        ]
        obj = " ".join((self.object or "").split())[:120]
        if not obj:
            self.object = None
            self.reuse_object_entity_id = None
            self.object_type = "other"
        else:
            self.object = obj
            self.object_type = self.object_type if self.object_type in VALID_ENTITY_TYPES else "other"
        self.condition = " ".join((self.condition or "").split())[:240]
        self.fact = " ".join((self.fact or "").split())[:240]
        self.quote = self.quote.strip()
        val = " ".join((self.value or "").split())[:240]
        if self.operation == "upsert":
            if not val:
                raise ValueError("value required for upsert")
            self.value = val
        else:
            self.value = val
        if not self.subject or not self.relation or not self.quote:
            raise ValueError("subject, relation, and quote are required")
        return self


def _parse_consolidation_response(
    raw: Any,
    chunks_by_id: dict[str, dict],
) -> tuple[list[dict], list[str], int]:
    """Validate consolidation JSON strictly against verbatim chunk quotes; drop ungrounded items."""
    if not isinstance(raw, dict):
        raise ValueError("Consolidation output must be a JSON object")
    raw_assertions = raw.get("assertions")
    if raw_assertions is None:
        raw_assertions = []
    if not isinstance(raw_assertions, list):
        raise ValueError("Consolidation assertions must be a list")

    raw_followups = raw.get("followup_entities") or []
    followups: list[str] = []
    if isinstance(raw_followups, list):
        seen_f: set[str] = set()
        for item in raw_followups:
            if isinstance(item, str):
                cleaned = " ".join(item.split())[:120]
                key = normalize_key(cleaned)
                if cleaned and key and key not in seen_f:
                    seen_f.add(key)
                    followups.append(cleaned)

    verified: list[dict] = []
    dropped = 0
    for item in raw_assertions[:24]:
        if not isinstance(item, dict):
            dropped += 1
            continue
        coerced = dict(item)
        for field_name in ("subject", "object", "relation", "value", "condition", "fact", "quote"):
            if isinstance(coerced.get(field_name), str):
                limit = 2000 if field_name == "quote" else 240 if field_name in ("value", "condition", "fact") else 160
                coerced[field_name] = coerced[field_name][:limit]
        try:
            parsed = ConsolidatedAssertion.model_validate(coerced)
        except ValidationError:
            dropped += 1
            continue

        # Locate exact verbatim quote inside the claimed chunk, falling back only to an exact match
        # within the same round's retrieved chunks to tolerate chunk_id typos without relaxing grounding.
        chunk = chunks_by_id.get(parsed.chunk_id)
        span = locate_quote_span(chunk["text"], parsed.quote) if chunk is not None else None
        matched_chunk = chunk if span is not None else None
        if matched_chunk is None:
            for candidate in sorted(chunks_by_id.values(), key=lambda c: (c["char_start"], c["id"])):
                cand_span = locate_quote_span(candidate["text"], parsed.quote)
                if cand_span is not None:
                    matched_chunk = candidate
                    span = cand_span
                    break
        if matched_chunk is None or span is None:
            dropped += 1
            continue

        verified.append({
            "chunk_id": matched_chunk["id"],
            "global_char_start": int(matched_chunk["char_start"]) + int(span[0]),
            "global_char_end": int(matched_chunk["char_start"]) + int(span[1]),
            "assertion": parsed.model_dump(),
        })
    return verified, followups[:MAX_BRIDGE_ENTITIES * 2], dropped


class _EphemeralGovernanceLedger:
    """Isolated per-question SQLite BackendStore + OperatingMemoryService + CanonicalCatalog."""

    def __init__(self, root: Path):
        self.store = BackendStore(root)
        self._now = 1_000_000.0
        self.service = OperatingMemoryService(self.store, clock=self._clock)
        tok = _shared_tokenizer()
        self.service._resources.tokenizer = tok
        self.service._tokenizer = tok
        self.catalog = CanonicalCatalog(self.store, self.service, clock=self._clock)
        self.actor = {"id": "k2-eval-actor", "email": "k2-eval@local", "is_admin": True}
        self.project_id = "k2-eval-project"
        self._materialized_sources: set[str] = set()
        self._bootstrap()

    def _clock(self) -> float:
        self._now += 1.0
        return self._now

    def _bootstrap(self) -> None:
        with self.store.database.connect(write=True) as conn:
            conn.execute(
                "INSERT INTO users (id, email, password_hash, is_admin) VALUES (?, ?, ?, 1)",
                (self.actor["id"], self.actor["email"], "ephemeral-unused"),
            )
            conn.execute("INSERT INTO projects (id, name) VALUES (?, ?)", (self.project_id, "K2 Ephemeral Ledger"))
            conn.execute(
                "INSERT INTO memberships (user_id, project_id, role) VALUES (?, ?, 'owner')",
                (self.actor["id"], self.project_id),
            )
            self.store.database.bump_revision(conn)

    def close(self) -> None:
        try:
            self.store.database._read_pool.close()
        except Exception:
            pass

    def materialize_chunks(self, chunks: list[dict]) -> None:
        pending = [c for c in chunks if c["id"] not in self._materialized_sources]
        if not pending:
            return
        with self.store.database.connect(write=True) as conn:
            for c in pending:
                sid = c["id"]
                text = c["text"]
                raw_bytes = text.encode("utf-8")
                blob_digest = self.store.blobs.put(raw_bytes)
                fp = sha256(f"{sid}:{blob_digest}".encode("utf-8")).hexdigest()
                conn.execute(
                    """
                    INSERT INTO sources (id, project_id, name, digest, fingerprint, visibility, imported_by, status)
                    VALUES (?, ?, ?, ?, ?, 'project', ?, 'ready')
                    """,
                    (sid, self.project_id, f"{sid}.txt", blob_digest, fp, self.actor["id"]),
                )
                conn.execute("INSERT INTO source_fts (source_id, body) VALUES (?, ?)", (sid, text))
                conn.execute(
                    """
                    INSERT INTO qa_chunks (id, source_id, ordinal, body, vector, char_start, char_end)
                    VALUES (?, ?, 0, ?, NULL, 0, ?)
                    """,
                    (f"{sid}:0", sid, text, len(text)),
                )
                self._materialized_sources.add(sid)
            self.store.database.bump_revision(conn)

    def ingest_chronological(self, verified_items: list[dict]) -> dict[str, int]:
        """Ingest verified assertions strictly in global (char_start, char_end) chronological order."""
        ordered = sorted(
            enumerate(verified_items),
            key=lambda pair: (pair[1]["global_char_start"], pair[1]["global_char_end"], pair[0]),
        )
        created = 0
        superseded = 0
        with self.store.database.connect(write=True) as conn:
            for seq, (_, item) in enumerate(ordered):
                a = dict(item["assertion"])
                sid = item["chunk_id"]
                # Keep monotonic valid_at strictly ordered by global character offset.
                valid_at = 1_000.0 + float(seq + 1)
                payload = {
                    "operation": a["operation"],
                    "subject": a["subject"],
                    "subject_type": a["subject_type"],
                    "subject_aliases": a.get("subject_aliases") or [],
                    "predicate_kind": a.get("predicate_kind"),
                    "relation": a["relation"],
                    "object": a.get("object"),
                    "object_type": a.get("object_type") or "other",
                    "value": a.get("value"),
                    "condition": a.get("condition") or "",
                    "fact": a.get("fact") or "",
                    "quote": a["quote"],
                    "confidence": float(a.get("confidence", 0.85)),
                    "authority_status": "approved",
                }
                if a.get("reuse_entity_id"):
                    row = conn.execute(
                        "SELECT id FROM memory_entities WHERE id = ? AND project_id = ?",
                        (a["reuse_entity_id"], self.project_id),
                    ).fetchone()
                    if row is not None:
                        payload["subject_entity_id"] = row["id"]
                if a.get("reuse_object_entity_id") and a.get("object"):
                    row = conn.execute(
                        "SELECT id FROM memory_entities WHERE id = ? AND project_id = ?",
                        (a["reuse_object_entity_id"], self.project_id),
                    ).fetchone()
                    if row is not None:
                        payload["object_entity_id"] = row["id"]
                result = self.service.record_assertions_in_transaction(
                    conn,
                    self.actor,
                    self.project_id,
                    sid,
                    [payload],
                    visibility="project",
                    valid_at=valid_at,
                )
                created += len(result.get("created_edges") or ())
                superseded += len(result.get("superseded_edges") or ())
        return {"created": created, "superseded": superseded}

    def export_existing_entities(self) -> tuple[list[dict], dict[str, str]]:
        """Export live canonical entities for Round-2 EDC alignment plus id->canonical_name map."""
        with self.store.database.connect() as conn:
            entities = conn.execute(
                """
                SELECT id, name, entity_type, aliases_json
                FROM memory_entities
                WHERE project_id = ?
                ORDER BY updated_at DESC, id ASC
                LIMIT 32
                """,
                (self.project_id,),
            ).fetchall()
            out: list[dict] = []
            id_to_name: dict[str, str] = {}
            for ent in entities:
                id_to_name[ent["id"]] = ent["name"]
                edges = conn.execute(
                    """
                    SELECT relation, value_text, condition_text, authority_status
                    FROM memory_edges
                    WHERE project_id = ? AND subject_entity_id = ?
                      AND authority_status = 'approved' AND expired_at IS NULL
                    ORDER BY valid_at DESC, created_revision DESC
                    LIMIT 6
                    """,
                    (self.project_id, ent["id"]),
                ).fetchall()
                out.append({
                    "id": ent["id"],
                    "name": ent["name"],
                    "type": ent["entity_type"],
                    "aliases": json.loads(ent["aliases_json"] or "[]"),
                    "relations": list(dict.fromkeys(e["relation"] for e in edges)),
                    "active_states": [
                        f"{e['relation']}: {e['value_text']}"
                        + (f" ({e['condition_text']})" if e["condition_text"] else "")
                        for e in edges
                    ],
                })
            return out, id_to_name

    def resolve_active_bridges(self, suggested: list[str]) -> tuple[list[str], list[dict]]:
        """Filter/redirect suggested bridge entities strictly through the real active SQLite ledger.

        If a suggested entity only exists on a superseded edge, deterministically redirect it
        via `supersedes_edge_id` to the active replacement edge's object/value (or drop it).
        """
        if not suggested:
            return [], []
        with self.store.database.connect() as conn:
            rows = conn.execute(
                """
                SELECT e.id, e.subject_entity_id, e.object_entity_id, e.relation, e.predicate_kind,
                       e.value_text, e.authority_status, e.supersedes_edge_id, e.expired_at,
                       subj.name AS subject_name, obj.name AS object_name
                FROM memory_edges AS e
                JOIN memory_entities AS subj ON subj.id = e.subject_entity_id
                LEFT JOIN memory_entities AS obj ON obj.id = e.object_entity_id
                WHERE e.project_id = ? AND e.authority_status IN ('approved', 'superseded')
                ORDER BY e.valid_at ASC, e.created_revision ASC
                """,
                (self.project_id,),
            ).fetchall()

        active_rows = [r for r in rows if r["authority_status"] == "approved" and r["expired_at"] is None]
        superseded_rows = [r for r in rows if r["authority_status"] == "superseded"]

        active_keys: set[str] = set()
        for r in active_rows:
            for cand in (r["subject_name"], r["object_name"], r["value_text"]):
                k = normalize_key(cand or "")
                if k:
                    active_keys.add(k)

        # Follow supersedes_edge_id forward from any superseded edge to its live active replacement.
        by_supersedes: dict[str, list[Any]] = {}
        for r in rows:
            if r["supersedes_edge_id"]:
                by_supersedes.setdefault(r["supersedes_edge_id"], []).append(r)

        def active_replacement(old_row):
            cur = old_row["id"]
            seen = {cur}
            latest_active = None
            for _ in range(16):
                children = by_supersedes.get(cur) or []
                nxt = next((c for c in children if c["id"] not in seen), None)
                if nxt is None:
                    break
                seen.add(nxt["id"])
                cur = nxt["id"]
                if nxt["authority_status"] == "approved" and nxt["expired_at"] is None:
                    latest_active = nxt
            if latest_active is not None:
                return latest_active
            return next(
                (
                    r for r in reversed(active_rows)
                    if r["subject_entity_id"] == old_row["subject_entity_id"]
                    and r["relation"] == old_row["relation"]
                ),
                None,
            )

        superseded_redirect: dict[str, str] = {}
        superseded_only: set[str] = set()
        for old in superseded_rows:
            rep = active_replacement(old)
            rep_target = (rep["object_name"] or rep["value_text"]) if rep is not None else None
            for old_cand in (old["object_name"], old["value_text"]):
                ok = normalize_key(old_cand or "")
                if not ok or ok in active_keys:
                    continue
                superseded_only.add(ok)
                if rep_target and normalize_key(rep_target) != ok:
                    superseded_redirect[ok] = rep_target

        validated: list[str] = []
        redirected: list[dict] = []
        seen_out: set[str] = set()
        for ent in suggested:
            key = normalize_key(ent)
            if not key:
                continue
            if key in superseded_redirect:
                target = superseded_redirect[key]
                tkey = normalize_key(target)
                redirected.append({"from": ent, "to": target, "reason": "superseded_redirect"})
                if tkey and tkey not in seen_out:
                    seen_out.add(tkey)
                    validated.append(target)
                continue
            if key in superseded_only:
                redirected.append({"from": ent, "to": None, "reason": "superseded_dropped"})
                continue
            if key not in seen_out:
                seen_out.add(key)
                validated.append(ent)
            if len(validated) >= MAX_BRIDGE_ENTITIES:
                break
        return validated[:MAX_BRIDGE_ENTITIES], redirected

    def assemble(
        self,
        chunks: list[dict],
        scores: dict[str, float],
        graph_reasons: dict[str, dict],
    ) -> tuple[list[dict], dict[str, float], dict, list[dict], list[dict]]:
        """Run real CanonicalCatalog.find_edges_by_chunks + apply_governance_assembly."""
        qa_chunk_ids = [f"{c['id']}:0" for c in chunks]
        with self.store.database.connect() as conn:
            snap_rev = self.store.database.revision(conn)
            snap_at = self._clock()
            snapshot = (snap_rev, snap_at)
            edge_map = self.catalog.find_edges_by_chunks(
                conn,
                self.actor,
                qa_chunk_ids,
                project_ids=[self.project_id],
                snapshot=snapshot,
            )
            # Read active and superseded edges for deterministic ledger rendering.
            edge_rows = conn.execute(
                """
                SELECT e.id, e.subject_entity_id, e.object_entity_id, e.relation, e.predicate_kind,
                       e.fact_text, e.value_text, e.condition_text, e.authority_status,
                       e.supersedes_edge_id, e.dependency_state, e.stale_reason,
                       subj.name AS subject_name, obj.name AS object_name
                FROM memory_edges AS e
                JOIN memory_entities AS subj ON subj.id = e.subject_entity_id
                LEFT JOIN memory_entities AS obj ON obj.id = e.object_entity_id
                WHERE e.project_id = ? AND e.authority_status IN ('approved', 'superseded')
                  AND e.created_revision <= ? AND e.valid_at <= ?
                ORDER BY e.valid_at ASC, e.created_revision ASC
                """,
                (self.project_id, snap_rev, snap_at),
            ).fetchall()
            src_rows = conn.execute(
                """
                SELECT mes.edge_id, mes.source_id
                FROM memory_edge_sources AS mes
                JOIN memory_edges AS e ON e.id = mes.edge_id
                WHERE e.project_id = ?
                ORDER BY mes.recorded_at ASC, mes.source_id ASC
                """,
                (self.project_id,),
            ).fetchall()

        sources_by_edge: dict[str, list[str]] = {}
        for sr in src_rows:
            sources_by_edge.setdefault(sr["edge_id"], []).append(sr["source_id"])

        active_edges: list[dict] = []
        superseded_edges: list[dict] = []
        by_supersedes: dict[str, dict] = {}
        active_by_slot: dict[tuple[str, str], dict] = {}
        for er in edge_rows:
            item = {
                "id": er["id"],
                "subject": er["subject_name"],
                "object": er["object_name"],
                "relation": er["relation"],
                "predicate_kind": er["predicate_kind"],
                "value": er["value_text"],
                "condition": er["condition_text"] or "",
                "fact": er["fact_text"],
                "dependency_state": er["dependency_state"],
                "stale_reason": er["stale_reason"] or "",
                "source_ids": list(dict.fromkeys(sources_by_edge.get(er["id"], []))),
                "authority_status": er["authority_status"],
                "supersedes_edge_id": er["supersedes_edge_id"],
            }
            if er["supersedes_edge_id"]:
                by_supersedes[er["supersedes_edge_id"]] = item
            if er["authority_status"] == "approved":
                active_edges.append(item)
                active_by_slot[(er["subject_entity_id"], er["relation"])] = item
            elif er["authority_status"] == "superseded":
                superseded_edges.append((er["subject_entity_id"], item))

        resolved_superseded: list[dict] = []
        for subj_id, old in superseded_edges:
            cur = old["id"]
            seen = {cur}
            rep = None
            for _ in range(16):
                nxt = by_supersedes.get(cur)
                if nxt is None or nxt["id"] in seen:
                    break
                seen.add(nxt["id"])
                cur = nxt["id"]
                if nxt["authority_status"] == "approved":
                    rep = nxt
            if rep is None:
                rep = active_by_slot.get((subj_id, old["relation"]))
            resolved_superseded.append({
                **old,
                "replaced_by_value": rep["value"] if rep is not None else None,
                "replaced_by_sources": rep["source_ids"] if rep is not None else [],
            })

        candidates = [
            {
                "id": f"{c['id']}:0",
                "source_id": c["id"],
                "text": c["text"],
                "char_start": c["char_start"],
                "char_end": c["char_end"],
                "score": float(scores.get(c["id"], c.get("score", 0.0))),
            }
            for c in chunks
        ]
        qa_scores = {f"{c['id']}:0": float(scores.get(c["id"], c.get("score", 0.0))) for c in chunks}
        assembled, adjusted, gov_meta = apply_governance_assembly(
            candidates,
            qa_scores,
            edge_map,
            graph_reasons=graph_reasons,
        )
        return assembled, adjusted, gov_meta, active_edges, resolved_superseded


def _format_ledger(active_edges: list[dict], superseded_edges: list[dict], *, max_chars: int) -> str:
    if not active_edges and not superseded_edges or max_chars < 120:
        return ""
    lines = ["[Verified Semantic State Ledger]"]
    if active_edges:
        lines.append("ACTIVE CURRENT STATES:")
        for ed in active_edges:
            cond = f" [condition: {ed['condition']}]" if ed.get("condition") else ""
            stale = f" [STALE_RECHECK: {ed['stale_reason']}]" if ed.get("dependency_state") == "stale_recheck" else ""
            src = f" (evidence: {', '.join(ed['source_ids'][:2])})" if ed.get("source_ids") else ""
            lines.append(f"- {ed['subject']} | {ed['relation']}: {ed['value']}{cond}{stale}{src}")
    if superseded_edges:
        lines.append("SUPERSEDED HISTORICAL STATES (OUTDATED - DO NOT FOLLOW):")
        for ed in superseded_edges:
            rep = f" -> SUPERSEDED BY: {ed['replaced_by_value']}" if ed.get("replaced_by_value") else ""
            src = f" (outdated evidence: {', '.join(ed['source_ids'][:2])})" if ed.get("source_ids") else ""
            lines.append(f"- {ed['subject']} | {ed['relation']}: {ed['value']}{rep}{src}")
    lines.append("[End of Ledger]")

    # Respect max_chars cleanly on line boundaries.
    kept: list[str] = []
    used = 0
    footer = "[End of Ledger]"
    budget = max_chars - len(footer) - 1
    for line in lines[:-1]:
        addition = len(line) + (1 if kept else 0)
        if used + addition > budget:
            break
        kept.append(line)
        used += addition
    if len(kept) <= 1:
        return ""
    kept.append(footer)
    return "\n".join(kept)


def _governance_prefix(gov: dict | None) -> str:
    if not isinstance(gov, dict):
        return ""
    status = gov.get("status")
    if status == "superseded":
        reps = [
            f"{c['subject']} {c['relation']} = {c['replaced_by_value']}"
            for c in (gov.get("superseded_clauses") or [])
            if c.get("replaced_by_value")
        ]
        detail = f"; replaced by: {'; '.join(reps[:2])}" if reps else ""
        return f"[GOVERNANCE: SUPERSEDED — outdated{detail}]\n"
    if status == "partial_superseded":
        reps = [
            f"{c['old_value']} -> {c['replaced_by_value']}"
            for c in (gov.get("superseded_clauses") or [])
            if c.get("replaced_by_value")
        ]
        detail = f" ({'; '.join(reps[:2])})" if reps else ""
        return f"[GOVERNANCE: PARTIAL_SUPERSEDED — contains outdated claim(s){detail}; follow ACTIVE state in ledger]\n"
    if status == "stale_recheck":
        return "[GOVERNANCE: STALE_RECHECK — upstream dependency updated]\n"
    if status == "expired_ttl":
        return "[GOVERNANCE: EXPIRED — temporary rule no longer active]\n"
    return ""


def _resolve_round2_entity_names(verified_r2: list[dict], id_to_name: dict[str, str]) -> list[dict]:
    """Map Round-2 reuse_entity_id back to canonical names before global chronological replay."""
    resolved: list[dict] = []
    for item in verified_r2:
        a = dict(item["assertion"])
        subj_id = a.pop("reuse_entity_id", None)
        if subj_id and subj_id in id_to_name:
            canonical = id_to_name[subj_id]
            if normalize_key(canonical) != normalize_key(a["subject"]):
                aliases = list(a.get("subject_aliases") or [])
                aliases.append(a["subject"])
                a["subject_aliases"] = list(dict.fromkeys(aliases))[:8]
            a["subject"] = canonical
        obj_id = a.pop("reuse_object_entity_id", None)
        if obj_id and obj_id in id_to_name and a.get("object"):
            a["object"] = id_to_name[obj_id]
        resolved.append({**item, "assertion": a})
    return resolved


def run_k2_governance_retrieval(
    question: str,
    hybrid_index,
    model,
    *,
    top_k: int = 16,
    candidate_limit: int = 48,
    max_chars: int = 24000,
    can_call: Callable[[int], bool] | None = None,
    on_call: Callable[[], None] | None = None,
    consolidate_max_tokens: int = MAX_CONSOLIDATE_TOKENS,
) -> dict:
    """Execute Round-1 hybrid -> chronological consolidation -> optional Hop-2 -> governance assembly.

    Returns:
      {
        "context_text": str (<= max_chars, ready for Reader view["context"]),
        "contexts": list[dict] (exact verbatim chunks with original offsets for _trace compatibility),
        "retrieval": dict (K0-compatible diagnostics + k2_governance metadata),
        "governance_attempts": list[dict] (every consolidation call with usage & seconds),
        "governance": dict (structured summary of active/superseded edges & hop-2 behavior),
      }
    """
    round1_chunks, round1_diag = hybrid_index.search(
        question, top_k=top_k, candidate_limit=candidate_limit, max_chars=max_chars,
    )
    chunks_by_id: dict[str, dict] = {c["id"]: c for c in round1_chunks}
    scores_by_id: dict[str, float] = {c["id"]: float(c["score"]) for c in round1_chunks}
    graph_reasons: dict[str, dict] = {}
    governance_attempts: list[dict] = []

    def _consolidate(stage: str, stage_chunks: list[dict], existing_entities: list[dict]) -> tuple[list[dict], list[str], int, bool]:
        if can_call is not None and not can_call(1):
            return [], [], 0, False
        if on_call is not None:
            on_call()
        ordered_chunks = sorted(stage_chunks, key=lambda c: (c["char_start"], c["id"]))
        payload = {
            "question": question,
            "existing_entities": existing_entities,
            "chunks": [
                {"chunk_id": c["id"], "order": idx + 1, "text": c["text"]}
                for idx, c in enumerate(ordered_chunks)
            ],
        }
        began = perf_counter()
        usage = None
        try:
            raw, usage = model.complete_json(
                "k2_consolidate_memory",
                CONSOLIDATION_PROMPT,
                payload,
                max_tokens=consolidate_max_tokens,
            )
            verified, followups, dropped = _parse_consolidation_response(
                raw, {c["id"]: c for c in ordered_chunks},
            )
            governance_attempts.append({
                "stage": stage,
                "status": "completed",
                "llm_called": True,
                "usage": usage,
                "seconds": perf_counter() - began,
                "verified_assertions": len(verified),
                "dropped_assertions": dropped,
            })
            return verified, followups, dropped, True
        except Exception as error:
            meta = failure_metadata(error)
            governance_attempts.append({
                "stage": stage,
                "status": "failed",
                "error_type": type(error).__name__,
                **meta,
                "llm_called": True,
                "usage": usage or meta.get("usage"),
                "seconds": perf_counter() - began,
            })
            return [], [], 0, False

    def _hybrid_fallback(degraded_reason: str, extra_meta: dict | None = None) -> dict:
        ctx_text = "\n\n".join(c["text"] for c in round1_chunks)
        gov_summary = {
            "protocol": GOVERNANCE_PROTOCOL,
            "degraded_to_hybrid": True,
            "degraded_reason": degraded_reason,
            "active_edges": 0,
            "superseded_edges": 0,
            "hop2_triggered": False,
            "bridge_entities": [],
            "redirected_bridges": [],
            "hop2_new_chunks": 0,
            "superseded_chunk_ids": [],
            "promoted_replacement_ids": [],
            "ledger_chars": 0,
            **(extra_meta or {}),
        }
        return {
            "context_text": ctx_text,
            "contexts": round1_chunks,
            "retrieval": {**round1_diag, "k2_governance": gov_summary},
            "governance_attempts": governance_attempts,
            "governance": gov_summary,
        }

    # Round 1: Chronological semantic consolidation on Round-1 chunks.
    r1_verified, r1_followups, r1_dropped, r1_ok = _consolidate("k2_consolidate_r1", round1_chunks, [])
    if not r1_ok:
        return _hybrid_fallback("round1_consolidation_failed")
    if not r1_verified and not r1_followups:
        return _hybrid_fallback("no_assertions_extracted", {"dropped_assertions": r1_dropped})

    hop2_triggered = False
    hop2_new_chunks: list[dict] = []
    validated_bridges: list[str] = []
    redirected_bridges: list[dict] = []
    r2_verified: list[dict] = []
    r2_dropped = 0

    with TemporaryDirectory(prefix="k2-gov-r1-") as tmp_r1:
        ledger_r1 = _EphemeralGovernanceLedger(Path(tmp_r1))
        try:
            ledger_r1.materialize_chunks(round1_chunks)
            if r1_verified:
                ledger_r1.ingest_chronological(r1_verified)
            existing_entities, id_to_name = ledger_r1.export_existing_entities()
            validated_bridges, redirected_bridges = ledger_r1.resolve_active_bridges(r1_followups)

            # Optional Round 2: Active-entity multi-hop bridge retrieval (max 1 hop, max 2 entities).
            # Reserve at least 2 calls (1 for Round-2 consolidation + 1 for Reader) before spending R2.
            if validated_bridges and (can_call is None or can_call(2)):
                hop2_new_by_id: dict[str, dict] = {}
                hop2_context_by_id: dict[str, dict] = {}
                for bridge_entity in validated_bridges:
                    if len(hop2_new_by_id) >= MAX_HOP_CHUNKS_TOTAL:
                        break
                    per_entity_added = 0
                    for hop_query, hop_top_k in (
                        (f"{bridge_entity} {question}", min(12, top_k)),
                        (bridge_entity, min(8, top_k)),
                    ):
                        if per_entity_added >= 4:
                            break
                        try:
                            found, _ = hybrid_index.search(
                                hop_query,
                                top_k=hop_top_k,
                                candidate_limit=candidate_limit,
                                max_chars=max_chars,
                            )
                        except Exception:
                            continue
                        for c in found:
                            cid = c["id"]
                            if len(hop2_context_by_id) < MAX_HOP_CHUNKS_TOTAL + 4 and cid not in hop2_context_by_id:
                                hop2_context_by_id[cid] = c
                            if cid in chunks_by_id or cid in hop2_new_by_id:
                                continue
                            hop2_new_by_id[cid] = c
                            graph_reasons[f"{cid}:0"] = {
                                "hop": 1,
                                "to_entity": bridge_entity,
                                "via_relation": "active_bridge",
                            }
                            per_entity_added += 1
                            if per_entity_added >= MAX_HOP_CHUNKS_PER_ENTITY or len(hop2_new_by_id) >= MAX_HOP_CHUNKS_TOTAL:
                                break
                hop2_new_chunks = list(hop2_new_by_id.values())
                if hop2_new_chunks:
                    hop2_triggered = True
                    # Pass newly discovered chunks plus any Round-1 chunks ranked high for the bridge entity
                    # so Round-2 sees both old and new states for the bridge entity side-by-side.
                    hop2_eval_chunks = list({**hop2_context_by_id, **hop2_new_by_id}.values())
                    r2_raw, _, r2_dropped, r2_ok = _consolidate(
                        "k2_consolidate_r2", hop2_eval_chunks, existing_entities,
                    )
                    if r2_ok and r2_raw:
                        r2_verified = _resolve_round2_entity_names(r2_raw, id_to_name)

            # If Round 2 did not run or added no assertions, assemble directly from ledger_r1.
            if not hop2_new_chunks:
                assembled, adjusted, gov_meta, active_edges, superseded_edges = ledger_r1.assemble(
                    list(chunks_by_id.values()), scores_by_id, graph_reasons,
                )
            else:
                assembled = None
        finally:
            ledger_r1.close()

    # If Round 2 discovered new chunks, replay ALL verified assertions (R1 + R2) in exact
    # global chronological order (char_start ascending) so an older chunk discovered in Round 2
    # can NEVER supersede a newer chunk discovered in Round 1.
    if hop2_new_chunks:
        for c in hop2_new_chunks:
            chunks_by_id[c["id"]] = c
            scores_by_id[c["id"]] = float(c["score"])
        raw_combined = [
            {**item, "assertion": {k: v for k, v in item["assertion"].items() if k not in ("reuse_entity_id", "reuse_object_entity_id")}}
            for item in r1_verified
        ] + r2_verified
        # Deduplicate exact identical verified assertions (in case a shared chunk was consolidated in both rounds).
        all_verified: list[dict] = []
        seen_assert: set[tuple] = set()
        for item in raw_combined:
            a = item["assertion"]
            sig = (
                item["chunk_id"],
                item["global_char_start"],
                normalize_key(a["subject"]),
                normalize_key(a["relation"]),
                normalize_key(a.get("value") or ""),
                normalize_key(a.get("condition") or ""),
            )
            if sig not in seen_assert:
                seen_assert.add(sig)
                all_verified.append(item)
        with TemporaryDirectory(prefix="k2-gov-all-") as tmp_all:
            ledger_all = _EphemeralGovernanceLedger(Path(tmp_all))
            try:
                ledger_all.materialize_chunks(list(chunks_by_id.values()))
                if all_verified:
                    ledger_all.ingest_chronological(all_verified)
                assembled, adjusted, gov_meta, active_edges, superseded_edges = ledger_all.assemble(
                    list(chunks_by_id.values()), scores_by_id, graph_reasons,
                )
            finally:
                ledger_all.close()

    ledger_budget = min(MAX_LEDGER_CHARS, max_chars // 4)
    ledger_text = _format_ledger(active_edges, superseded_edges, max_chars=ledger_budget)

    selected_chunks: list[dict] = []
    rendered_parts: list[str] = []
    used = 0
    if ledger_text:
        rendered_parts.append(ledger_text)
        used = len(ledger_text)

    for item in assembled:
        if len(selected_chunks) >= top_k:
            break
        raw_chunk = chunks_by_id[item["source_id"]]
        gov = item.get("governance")
        prefix = _governance_prefix(gov)
        block = prefix + raw_chunk["text"]
        sep = 2 if rendered_parts else 0
        if used + sep + len(block) > max_chars:
            # Try without prefix if the verbatim chunk itself fits cleanly.
            if prefix and used + sep + len(raw_chunk["text"]) <= max_chars:
                block = raw_chunk["text"]
            else:
                continue
        rendered_parts.append(block)
        used += sep + len(block)
        chunk_record = {
            **raw_chunk,
            "score": float(adjusted.get(item["id"], raw_chunk["score"])),
        }
        if gov:
            chunk_record["governance"] = gov
        selected_chunks.append(chunk_record)

    if not selected_chunks:
        return _hybrid_fallback("budget_fit_fallback")

    context_text = "\n\n".join(rendered_parts)
    if len(context_text) > max_chars:
        raise ValueError("Assembled K2 governance context exceeded max_chars")

    gov_summary = {
        "protocol": GOVERNANCE_PROTOCOL,
        "degraded_to_hybrid": False,
        "active_edges": len(active_edges),
        "superseded_edges": len(superseded_edges),
        "verified_assertions": len(r1_verified) + len(r2_verified),
        "dropped_assertions": r1_dropped + r2_dropped,
        "hop2_triggered": hop2_triggered,
        "bridge_entities": validated_bridges,
        "redirected_bridges": redirected_bridges,
        "hop2_new_chunks": len(hop2_new_chunks),
        "superseded_chunk_ids": gov_meta.get("superseded_chunk_ids") or [],
        "promoted_replacement_ids": gov_meta.get("promoted_replacement_ids") or [],
        "ledger_chars": len(ledger_text),
    }
    return {
        "context_text": context_text,
        "contexts": selected_chunks,
        "retrieval": {
            **round1_diag,
            "context_chars": len(context_text),
            "k2_governance": gov_summary,
        },
        "governance_attempts": governance_attempts,
        "governance": gov_summary,
    }
