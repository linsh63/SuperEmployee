"""K2-1: Deterministic Governance-Aware RAG assembly and 1-2 hop causal graph expansion."""

from __future__ import annotations

import json
import os

from harness.operating_memory.catalog import CanonicalCatalog
from harness.operating_memory.service import OperatingMemoryService
from .memory_slot import memory_context_enabled


MAX_GRAPH_SEED_ENTITIES = 10
MAX_GRAPH_EXTRA_CHUNKS = 12
MAX_REPLACEMENT_CHUNKS = 8
OBSOLETE_SCORE_FACTOR = 0.35
DEPRECATED_ENTITY_FACTOR = 0.45
VERIFIED_ENTITY_BOOST = 1.08
REPLACEMENT_MARGIN = 0.12
UPSTREAM_PAIR_RATIO = 0.92


def governance_rag_enabled() -> bool:
    """Explicit HARNESS_GOVERNANCE_RAG overrides; otherwise inherits HARNESS_CHAT_MEMORY_CONTEXT."""
    explicit = os.environ.get("HARNESS_GOVERNANCE_RAG")
    if explicit is not None and explicit.strip():
        return explicit.strip().lower() in {"1", "true", "yes", "on"}
    return memory_context_enabled()


def _has_project_edges(connection, project_ids: list[str], snap_revision: int) -> bool:
    if not project_ids:
        return False
    ph = ", ".join("?" for _ in project_ids)
    row = connection.execute(
        f"""
        SELECT 1 FROM memory_edges
        WHERE project_id IN ({ph}) AND created_revision <= ?
        LIMIT 1
        """,
        (*project_ids, snap_revision),
    ).fetchone()
    return row is not None


def _filter_authorized_chunks(connection, chunk_ids: list[str], scope_sql: str, scope_args: list) -> list[str]:
    unique = [cid for cid in dict.fromkeys(chunk_ids) if isinstance(cid, str) and ":" in cid]
    if not unique:
        return []
    ph = ", ".join("?" for _ in unique)
    rows = connection.execute(
        f"""
        SELECT c.id FROM qa_chunks AS c
        JOIN sources AS s ON s.id = c.source_id
        WHERE c.id IN ({ph}) AND s.status = 'ready' AND {scope_sql}
        """,
        (*unique, *scope_args),
    ).fetchall()
    allowed = {row["id"] for row in rows}
    return [cid for cid in unique if cid in allowed]


def _chunks_for_sources(connection, source_ids: list[str], chunk_ids: list[str] | None = None) -> list[str]:
    """Return bound chunk IDs, falling back to ordinal-1 chunk for any source missing span bindings."""
    out = [cid for cid in dict.fromkeys(chunk_ids or ()) if isinstance(cid, str) and ":" in cid]
    covered_sources = {cid.rsplit(":", 1)[0] for cid in out}
    missing_sources = [sid for sid in dict.fromkeys(source_ids) if sid and sid not in covered_sources]
    if missing_sources:
        ph = ", ".join("?" for _ in missing_sources)
        rows = connection.execute(
            f"""
            SELECT id, source_id FROM qa_chunks
            WHERE source_id IN ({ph})
            ORDER BY source_id ASC, ordinal ASC
            """,
            tuple(missing_sources),
        ).fetchall()
        seen_src: set[str] = set()
        for row in rows:
            if row["source_id"] not in seen_src:
                seen_src.add(row["source_id"])
                out.append(row["id"])
    return list(dict.fromkeys(out))


def _chunks_from_visible_sources(connection, sources: list[dict]) -> list[str]:
    explicit: list[str] = []
    source_ids: list[str] = []
    for src in sources:
        source_ids.append(src["source_id"])
        explicit.extend(json.loads(src.get("chunk_ids_json") or "[]"))
    return _chunks_for_sources(connection, source_ids, explicit)


def expand_graph_candidates(
    connection,
    store,
    actor: dict,
    projects: list[str],
    query: str,
    *,
    snapshot: tuple[int, float],
    roles: dict[str, str],
    base_chunk_ids: list[str],
    scope_sql: str,
    scope_args: list,
    embedder=None,
    role_ceiling: dict[str, str] | None = None,
    max_extra: int = MAX_GRAPH_EXTRA_CHUNKS,
) -> tuple[list[str], dict[str, dict]]:
    """Expand main RAG candidate pool along 0-2 hop causal/entity links strictly inside authorized scope."""
    snap_revision, snap_at = snapshot
    if not _has_project_edges(connection, projects, snap_revision):
        return [], {}

    service = OperatingMemoryService(store)
    catalog = CanonicalCatalog(store, service)

    # Seed entities strictly within authorized (project_id, allowed_visibility) partitions.
    # key: (entity_id, project_id, visibility, entity_name)
    seeds: dict[str, tuple[str, str, str]] = {}
    for pid in dict.fromkeys(projects):
        role = roles.get(pid)
        for vis in service._allowed_visibilities(role):
            try:
                hits = catalog.search_entities(
                    connection,
                    actor,
                    pid,
                    vis,
                    query,
                    embedder=embedder,
                    limit=6,
                    snapshot_at=snap_at,
                    role_ceiling=role_ceiling,
                )
            except Exception:
                continue
            for ent in hits:
                if ent["id"] not in seeds:
                    seeds[ent["id"]] = (pid, vis, ent["name"])
                if len(seeds) >= MAX_GRAPH_SEED_ENTITIES:
                    break
            if len(seeds) >= MAX_GRAPH_SEED_ENTITIES:
                break
        if len(seeds) >= MAX_GRAPH_SEED_ENTITIES:
            break

    # Also seed from entities anchored directly on base retrieval chunks.
    if base_chunk_ids and len(seeds) < MAX_GRAPH_SEED_ENTITIES:
        base_edges = catalog.find_edges_by_chunks(
            connection,
            actor,
            base_chunk_ids[:24],
            project_ids=projects,
            snapshot=snapshot,
            role_ceiling=role_ceiling,
        )
        for edge_list in base_edges.values():
            for ed in edge_list:
                eid = ed.get("subject_entity_id")
                if eid and eid not in seeds:
                    seeds[eid] = (ed["project_id"], ed["visibility"], ed["subject"])
                if len(seeds) >= MAX_GRAPH_SEED_ENTITIES:
                    break
            if len(seeds) >= MAX_GRAPH_SEED_ENTITIES:
                break

    if not seeds:
        return [], {}

    base_set = set(base_chunk_ids)
    # chunk_id -> best (priority, reason_dict)
    proposed: dict[str, tuple[int, dict]] = {}

    def record_candidate(cids: list[str], priority: int, reason: dict) -> None:
        for cid in cids:
            prev = proposed.get(cid)
            if prev is None or priority < prev[0]:
                proposed[cid] = (priority, reason)

    def active_edges_for_entity(entity_id: str, project_id: str, visibility: str, *, include_object_links: bool = False):
        if include_object_links:
            where_ent = "(e.subject_entity_id = ? OR e.object_entity_id = ?)"
            ent_args = (entity_id, entity_id)
        else:
            where_ent = "e.subject_entity_id = ?"
            ent_args = (entity_id,)
        rows = connection.execute(
            f"""
            SELECT e.*, subj.name AS subject_name, obj.name AS object_name
            FROM memory_edges AS e
            JOIN memory_entities AS subj ON subj.id = e.subject_entity_id
            LEFT JOIN memory_entities AS obj ON obj.id = e.object_entity_id
            WHERE e.project_id = ? AND e.visibility = ?
              AND {where_ent}
              AND e.authority_status IN ('approved', 'superseded')
              AND e.created_revision <= ? AND e.valid_at <= ?
              AND (e.expired_revision IS NULL OR e.expired_revision > ?)
              AND (e.invalid_at IS NULL OR e.invalid_at > ?)
              AND (e.valid_until IS NULL OR e.valid_until > ?)
            ORDER BY CASE WHEN e.predicate_kind = 'depends_on' THEN 0 ELSE 1 END,
                     e.valid_at DESC, e.created_revision DESC
            LIMIT 24
            """,
            (project_id, visibility, *ent_args, snap_revision, snap_at, snap_revision, snap_at, snap_at),
        ).fetchall()
        visible = []
        for row in rows:
            srcs = service._edge_sources_visible(connection, actor["id"], row, snapshot_revision=snap_revision)
            if srcs:
                visible.append((row, srcs))
        return visible

    def entity_name_lookup(entity_id: str) -> str:
        row = connection.execute("SELECT name FROM memory_entities WHERE id = ?", (entity_id,)).fetchone()
        return row["name"] if row is not None else ""

    # Hop 0: Active edges of seed entities + discover Hop 1 neighbors along depends_on / entity-links.
    # neighbor tuple: (neighbor_entity_id, project_id, visibility, from_name, via_relation, direction)
    hop1_frontier: dict[str, tuple[str, str, str, str, str]] = {}
    visited_entities: set[str] = set(seeds.keys())

    for eid, (pid, vis, ename) in seeds.items():
        for edge, srcs in active_edges_for_entity(eid, pid, vis, include_object_links=True):
            cids = _chunks_from_visible_sources(connection, srcs)
            if edge["subject_entity_id"] == eid:
                record_candidate(
                    cids,
                    0,
                    {"hop": 0, "via_relation": edge["relation"], "entity": ename},
                )
            # Traverse causal depends_on in BOTH directions, and general object links (excluding static membership/location).
            is_dep = edge["predicate_kind"] == "depends_on"
            is_link = edge["object_entity_id"] is not None and edge["predicate_kind"] != "membership_or_location"
            if not (is_dep or is_link):
                continue
            if edge["subject_entity_id"] == eid and edge["object_entity_id"]:
                nxt_id = edge["object_entity_id"]
                if nxt_id not in visited_entities and nxt_id not in hop1_frontier:
                    hop1_frontier[nxt_id] = (pid, vis, ename, edge["relation"], "upstream")
                    record_candidate(
                        cids,
                        1,
                        {
                            "hop": 1,
                            "via_relation": edge["relation"],
                            "from_entity": ename,
                            "to_entity": edge["object_name"] or "",
                        },
                    )
            elif edge["object_entity_id"] == eid and is_dep:
                nxt_id = edge["subject_entity_id"]
                if nxt_id not in visited_entities and nxt_id not in hop1_frontier:
                    hop1_frontier[nxt_id] = (pid, vis, ename, edge["relation"], "downstream")
                    record_candidate(
                        cids,
                        1,
                        {
                            "hop": 1,
                            "via_relation": edge["relation"],
                            "from_entity": edge["subject_name"],
                            "to_entity": ename,
                        },
                    )

    # Hop 1 -> collect neighbor active states & discover Hop 2 causal neighbors.
    hop2_frontier: dict[str, tuple[str, str, str, str]] = {}
    for nid, (pid, vis, from_name, via_rel, _direction) in list(hop1_frontier.items())[:16]:
        visited_entities.add(nid)
        nname = entity_name_lookup(nid)
        for edge, srcs in active_edges_for_entity(nid, pid, vis, include_object_links=True):
            cids = _chunks_from_visible_sources(connection, srcs)
            if edge["subject_entity_id"] == nid:
                record_candidate(
                    cids,
                    1,
                    {
                        "hop": 1,
                        "via_relation": via_rel,
                        "from_entity": from_name,
                        "to_entity": nname,
                    },
                )
            is_dep = edge["predicate_kind"] == "depends_on"
            is_link = edge["object_entity_id"] is not None and edge["predicate_kind"] != "membership_or_location"
            if not (is_dep or is_link):
                continue
            if edge["subject_entity_id"] == nid and edge["object_entity_id"]:
                nxt2 = edge["object_entity_id"]
                if nxt2 not in visited_entities and nxt2 not in hop2_frontier:
                    hop2_frontier[nxt2] = (pid, vis, nname, edge["relation"])
            elif edge["object_entity_id"] == nid and is_dep:
                nxt2 = edge["subject_entity_id"]
                if nxt2 not in visited_entities and nxt2 not in hop2_frontier:
                    hop2_frontier[nxt2] = (pid, vis, nname, edge["relation"])

    # Hop 2 -> collect active states of 2-hop neighbors.
    for nid2, (pid, vis, from_name2, via_rel2) in list(hop2_frontier.items())[:16]:
        visited_entities.add(nid2)
        nname2 = entity_name_lookup(nid2)
        for edge, srcs in active_edges_for_entity(nid2, pid, vis, include_object_links=False):
            cids = _chunks_from_visible_sources(connection, srcs)
            record_candidate(
                cids,
                2,
                {
                    "hop": 2,
                    "via_relation": via_rel2,
                    "from_entity": from_name2,
                    "to_entity": nname2,
                },
            )

    if not proposed:
        return [], {}

    ranked_cids = sorted(proposed, key=lambda cid: (proposed[cid][0], cid))
    authorized_all = _filter_authorized_chunks(connection, ranked_cids, scope_sql, scope_args)
    extra_cids = [cid for cid in authorized_all if cid not in base_set][:max_extra]
    extra_set = set(extra_cids)
    reasons = {
        cid: proposed[cid][1]
        for cid in authorized_all
        if cid in extra_set or cid in base_set
    }
    return extra_cids, reasons


def collect_governance_replacements(
    connection,
    store,
    actor: dict,
    projects: list[str],
    candidate_chunk_ids: list[str],
    *,
    snapshot: tuple[int, float],
    scope_sql: str,
    scope_args: list,
    role_ceiling: dict[str, str] | None = None,
    max_replacements: int = MAX_REPLACEMENT_CHUNKS,
) -> tuple[dict[str, list[dict]], list[str]]:
    """Inspect governance edges bound to candidate chunks and pull authorized replacement/upstream chunks."""
    if not candidate_chunk_ids or not _has_project_edges(connection, projects, snapshot[0]):
        return {}, []

    catalog = CanonicalCatalog(store)
    edge_map = catalog.find_edges_by_chunks(
        connection,
        actor,
        candidate_chunk_ids,
        project_ids=projects,
        snapshot=snapshot,
        role_ceiling=role_ceiling,
    )
    if not edge_map:
        return {}, []

    existing = set(candidate_chunk_ids)
    needed: list[str] = []
    for edges in edge_map.values():
        for ed in edges:
            rep = ed.get("replacement")
            if rep:
                rep_chunks = _chunks_for_sources(connection, rep.get("source_ids") or [], rep.get("chunk_ids") or [])
                ed["_resolved_replacement_chunks"] = rep_chunks
                for cid in rep_chunks:
                    if cid not in existing and cid not in needed:
                        needed.append(cid)
            stale_by = ed.get("stale_by")
            if stale_by:
                up_chunks = _chunks_for_sources(
                    connection, stale_by.get("source_ids") or [], stale_by.get("chunk_ids") or []
                )
                ed["_resolved_upstream_chunks"] = up_chunks
                for cid in up_chunks:
                    if cid not in existing and cid not in needed:
                        needed.append(cid)

    if not needed:
        return edge_map, []

    authorized_extra = _filter_authorized_chunks(connection, needed, scope_sql, scope_args)[:max_replacements]
    if authorized_extra:
        extra_map = catalog.find_edges_by_chunks(
            connection,
            actor,
            authorized_extra,
            project_ids=projects,
            snapshot=snapshot,
            role_ceiling=role_ceiling,
        )
        edge_map.update(extra_map)
    return edge_map, authorized_extra


def apply_governance_assembly(
    candidates: list[dict],
    scores: dict[str, float],
    edge_map: dict[str, list[dict]],
    *,
    graph_reasons: dict[str, dict] | None = None,
    replacement_ids: list[str] | None = None,
) -> tuple[list[dict], dict[str, float], dict]:
    """Deterministically annotate, demote obsolete chunks, and promote authoritative replacements."""
    graph_reasons = graph_reasons or {}
    if not candidates or (not edge_map and not graph_reasons):
        return candidates, scores, {
            "superseded_chunk_ids": [],
            "expired_chunk_ids": [],
            "stale_chunk_ids": [],
        }

    adjusted = dict(scores)
    present_ids = {item["id"] for item in candidates}
    base_scores = [adjusted.get(item["id"], 0.0) for item in candidates]
    top_base_score = max(base_scores, default=0.5)

    superseded_chunk_ids: list[str] = []
    expired_chunk_ids: list[str] = []
    stale_chunk_ids: list[str] = []
    promoted_replacement_ids: list[str] = []
    promotions: dict[str, float] = {}
    governance_sources_by_chunk: dict[str, list[str]] = {}
    bridge_candidates: list[tuple[int, float, str]] = []

    enriched: list[dict] = []
    for item in candidates:
        cid = item["id"]
        edges = edge_map.get(cid) or []
        graph_path = graph_reasons.get(cid)
        if not edges and not graph_path:
            enriched.append(item)
            continue
        chunk_gov_sources: list[str] = []

        active_edges = [e for e in edges if e["effective_status"] == "active"]
        stale_edges = [e for e in edges if e["effective_status"] == "stale_recheck"]
        superseded_edges = [e for e in edges if e["effective_status"] == "superseded"]
        expired_edges = [e for e in edges if e["effective_status"] == "expired_ttl"]

        has_active = bool(active_edges)
        has_stale = bool(stale_edges)
        has_superseded = bool(superseded_edges)
        has_expired = bool(expired_edges)
        all_deprecated = has_active and all(
            e.get("subject_lifecycle_status") == "deprecated" for e in active_edges
        )
        any_verified = has_active and any(
            e.get("subject_lifecycle_status") == "verified" for e in active_edges
        )

        old_score = float(adjusted.get(cid, 0.0))
        gov: dict = {}

        if not has_active and not has_stale and (has_superseded or has_expired):
            if has_superseded:
                gov["status"] = "superseded"
                superseded_chunk_ids.append(cid)
            else:
                gov["status"] = "expired_ttl"
                expired_chunk_ids.append(cid)
            adjusted[cid] = old_score * OBSOLETE_SCORE_FACTOR
        elif has_stale:
            gov["status"] = "stale_recheck"
            stale_chunk_ids.append(cid)
        elif has_superseded or has_expired:
            gov["status"] = "partial_superseded"
            if has_superseded:
                superseded_chunk_ids.append(cid)
            if has_expired:
                expired_chunk_ids.append(cid)
        elif all_deprecated:
            gov["status"] = "deprecated"
            adjusted[cid] = old_score * DEPRECATED_ENTITY_FACTOR
        elif any_verified:
            gov["status"] = "verified"
            adjusted[cid] = old_score * VERIFIED_ENTITY_BOOST
        else:
            gov["status"] = "active"

        rep_chunk_ids: list[str] = []
        if superseded_edges:
            clauses = []
            for ed in superseded_edges[:4]:
                rep = ed.get("replacement")
                rcids = [
                    rc for rc in (ed.get("_resolved_replacement_chunks") or (rep.get("chunk_ids") if rep else []) or [])
                    if rc in present_ids and rc != cid
                ]
                rep_chunk_ids.extend(rcids)
                clause = {
                    "subject": ed["subject"],
                    "relation": ed["relation"],
                    "old_value": ed["value"][:120],
                }
                if ed.get("condition"):
                    clause["condition"] = ed["condition"][:100]
                if rep and rcids:
                    clause["replaced_by_value"] = rep["value"][:120]
                    clause["replaced_by_fact"] = rep["fact"][:160]
                    clause["replacement_chunk_ids"] = list(dict.fromkeys(rcids))
                    chunk_gov_sources.extend(rep.get("source_ids") or ())
                clauses.append(clause)
            gov["superseded_clauses"] = clauses
            if rep_chunk_ids:
                dedup_reps = list(dict.fromkeys(rep_chunk_ids))
                gov["replacement_chunk_ids"] = dedup_reps
                promoted_replacement_ids.extend(dedup_reps)
                target_floor = old_score + REPLACEMENT_MARGIN
                for rc in dedup_reps:
                    promotions[rc] = max(promotions.get(rc, 0.0), target_floor)

        if expired_edges:
            gov["expired_clauses"] = [
                {
                    "subject": ed["subject"],
                    "relation": ed["relation"],
                    "value": ed["value"][:120],
                    "valid_until": ed.get("valid_until"),
                }
                for ed in expired_edges[:4]
            ]

        upstream_chunk_ids: list[str] = []
        if stale_edges:
            s_clauses = []
            for ed in stale_edges[:4]:
                up = ed.get("stale_by")
                ucids = [
                    uc for uc in (ed.get("_resolved_upstream_chunks") or (up.get("chunk_ids") if up else []) or [])
                    if uc in present_ids and uc != cid
                ]
                upstream_chunk_ids.extend(ucids)
                clause = {
                    "subject": ed["subject"],
                    "relation": ed["relation"],
                    "value": ed["value"][:120],
                    "stale_reason": (ed.get("stale_reason") or "")[:180],
                }
                if up and ucids:
                    clause["upstream_fact"] = up["fact"][:160]
                    clause["upstream_chunk_ids"] = list(dict.fromkeys(ucids))
                    chunk_gov_sources.extend(up.get("source_ids") or ())
                s_clauses.append(clause)
            gov["stale_clauses"] = s_clauses
            if upstream_chunk_ids:
                dedup_ups = list(dict.fromkeys(upstream_chunk_ids))
                gov["upstream_chunk_ids"] = dedup_ups
                pair_floor = old_score * UPSTREAM_PAIR_RATIO
                for uc in dedup_ups:
                    promotions[uc] = max(promotions.get(uc, 0.0), pair_floor)

        if active_edges and gov["status"] in {"active", "verified", "deprecated", "partial_superseded"}:
            gov["active_clauses"] = [
                {
                    "subject": ed["subject"],
                    "relation": ed["relation"],
                    "value": ed["value"][:120],
                    **({"condition": ed["condition"][:100]} if ed.get("condition") else {}),
                    **({"valid_until": ed["valid_until"]} if ed.get("valid_until") else {}),
                }
                for ed in active_edges[:4]
            ]

        if graph_path:
            gov["graph_path"] = graph_path
            if gov["status"] not in {"superseded", "expired_ttl", "deprecated"}:
                hop = int(graph_path.get("hop", 1))
                bridge_candidates.append((hop, adjusted.get(cid, 0.0), cid))

        if chunk_gov_sources:
            governance_sources_by_chunk[cid] = list(dict.fromkeys(chunk_gov_sources))
        enriched.append({**item, "governance": gov})

    # Promote top bounded 1-2 hop causal bridges strictly below direct Rank #1 so zero-overlap bridges survive Top-K.
    for target_hop, epsilon in ((0, 0.001), (1, 0.002), (2, 0.004)):
        hop_items = [item for item in bridge_candidates if item[0] == target_hop]
        hop_items.sort(key=lambda item: (-item[1], item[2]))
        bridge_floor = max(0.0, top_base_score - epsilon)
        for _hop, _sc, bcid in hop_items[:2]:
            promotions[bcid] = max(promotions.get(bcid, 0.0), bridge_floor)

    for cid, floor in promotions.items():
        if cid in adjusted:
            adjusted[cid] = max(adjusted[cid], floor)

    enriched.sort(key=lambda item: (-adjusted.get(item["id"], 0.0), item["id"]))
    return enriched, adjusted, {
        "superseded_chunk_ids": list(dict.fromkeys(superseded_chunk_ids)),
        "expired_chunk_ids": list(dict.fromkeys(expired_chunk_ids)),
        "stale_chunk_ids": list(dict.fromkeys(stale_chunk_ids)),
        "promoted_replacement_ids": list(dict.fromkeys(promoted_replacement_ids)),
        "governance_sources_by_chunk": governance_sources_by_chunk,
    }
