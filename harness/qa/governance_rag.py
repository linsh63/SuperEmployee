"""K2-1: Deterministic Governance-Aware RAG assembly and 1-2 hop causal graph expansion."""

from __future__ import annotations

import json
import os

from harness.operating_memory.catalog import CanonicalCatalog
from harness.operating_memory.service import OperatingMemoryService, normalize_key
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
        CROSS JOIN sources AS s ON s.id = c.source_id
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


def _edge_matches_query(
    edge: dict,
    *,
    query_entity_ids: set[str] | None,
    query_terms: set[str] | None,
) -> bool:
    """Check whether an operating-memory edge relates to the user's query (entities or subject/object terms)."""
    if query_entity_ids is None and query_terms is None:
        return True
    if query_entity_ids:
        if edge.get("subject_entity_id") in query_entity_ids or edge.get("object_entity_id") in query_entity_ids:
            return True
    if query_terms:
        ent_text = normalize_key(f"{edge.get('subject') or ''} {edge.get('object') or ''}")
        if ent_text and any(len(t) >= 2 and t in ent_text for t in query_terms):
            return True
    return False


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
    out_query_entity_ids: set[str] | None = None,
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
                    snapshot_revision=snap_revision,source_scope=(scope_sql,scope_args),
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

    direct_query_seed_ids = set(seeds.keys())
    if out_query_entity_ids is not None:
        out_query_entity_ids.update(direct_query_seed_ids)

    # Also seed from entities anchored directly on base retrieval chunks.
    if base_chunk_ids and len(seeds) < MAX_GRAPH_SEED_ENTITIES:
        base_edges = catalog.find_edges_by_chunks(
            connection,
            actor,
            base_chunk_ids[:24],
            project_ids=projects,
            snapshot=snapshot,
            role_ceiling=role_ceiling,
            source_scope=(scope_sql,scope_args),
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

    from harness.operating_memory.batch import VisibleEdges, joined_edges
    access=VisibleEdges(connection,actor['id'],snapshot_revision=snap_revision,source_scope=(scope_sql,scope_args))
    visited=set()
    frontier={eid:(pid,vis,name,None,[],eid in direct_query_seed_ids) for eid,(pid,vis,name) in seeds.items()}
    for hop in range(3):
        if not frontier:break
        ids=list(frontier)[:MAX_GRAPH_SEED_ENTITIES if hop==0 else 16]
        rows=joined_edges(connection,"e.project_id IN (SELECT value FROM json_each(?)) AND (e.subject_entity_id IN (SELECT value FROM json_each(?)) OR e.object_entity_id IN (SELECT value FROM json_each(?))) AND e.authority_status IN ('approved','superseded') AND e.created_revision<=? AND e.valid_at<=? AND (e.expired_revision IS NULL OR e.expired_revision>?) AND (e.invalid_at IS NULL OR e.invalid_at>?) AND (e.valid_until IS NULL OR e.valid_until>?) ORDER BY CASE WHEN e.predicate_kind='depends_on' THEN 0 ELSE 1 END,e.valid_at DESC,e.created_revision DESC",
            (json.dumps(projects),json.dumps(ids),json.dumps(ids),snap_revision,snap_at,snap_revision,snap_at,snap_at))
        access.prime(rows)
        by_entity={eid:[] for eid in ids}
        for edge in rows:
            for eid in (edge['subject_entity_id'],edge['object_entity_id']):
                if eid in by_entity and len(by_entity[eid])<24:by_entity[eid].append(edge)
        following={}
        for eid in ids:
            pid,vis,name,previous,prior_sources,is_query_origin=frontier[eid]
            visited.add(eid)
            for edge in by_entity[eid]:
                if edge['project_id']!=pid or edge['visibility']!=vis:continue
                if hop==2 and edge['subject_entity_id']!=eid:continue
                srcs=access.visible(edge)
                if not srcs:continue
                sources=list(dict.fromkeys([*prior_sources,*(r['source_id'] for r in srcs)]))
                cids=_chunks_from_visible_sources(connection,srcs)
                reason={'hop':hop,'via_relation':edge['relation'],'_source_ids':sources}
                if previous:reason.update(from_entity=previous,to_entity=name)
                else:reason['entity']=name
                if edge['subject_entity_id']==eid:record_candidate(cids,hop,reason)
                if hop==2:continue
                dependency=edge['predicate_kind']=='depends_on'
                link=edge['object_entity_id'] is not None and edge['predicate_kind']!='membership_or_location'
                if not (dependency or link):continue
                if edge['subject_entity_id']==eid:
                    nxt=edge['object_entity_id'];nname=edge['object_name']
                elif dependency:
                    nxt=edge['subject_entity_id'];nname=edge['subject_name']
                else:continue
                if not nxt or nxt in visited or nxt in following:continue
                if is_query_origin and out_query_entity_ids is not None:
                    out_query_entity_ids.add(nxt)
                following[nxt]=(pid,vis,nname or '',name,sources,is_query_origin)
                record_candidate(cids,hop+1,{'hop':hop+1,'via_relation':edge['relation'],
                    'from_entity':name,'to_entity':nname or '', '_source_ids':sources})
        frontier=following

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
    query_entity_ids: set[str] | None = None,
    query_terms: set[str] | None = None,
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
        source_scope=(scope_sql,scope_args),
    )
    if not edge_map:
        return {}, []

    query_scoped = query_entity_ids is not None or query_terms is not None
    existing = set(candidate_chunk_ids)
    needed_priority: list[str] = []
    needed_fallback: list[str] = []
    for edges in edge_map.values():
        non_proposed = [e for e in edges if e.get("effective_status") != "proposed"]
        pure_obsolete = bool(non_proposed) and all(
            e.get("effective_status") in ("superseded", "expired_ttl") for e in non_proposed
        ) and len(non_proposed) <= 2
        for ed in edges:
            is_rel = _edge_matches_query(ed, query_entity_ids=query_entity_ids, query_terms=query_terms)
            bucket = needed_priority if (not query_scoped or is_rel) else (needed_fallback if pure_obsolete else None)
            rep = ed.get("replacement")
            if rep:
                rep_chunks = _chunks_for_sources(connection, rep.get("source_ids") or [], rep.get("chunk_ids") or [])
                ed["_resolved_replacement_chunks"] = rep_chunks
                if bucket is not None:
                    for cid in rep_chunks:
                        if cid not in existing and cid not in needed_priority and cid not in needed_fallback:
                            bucket.append(cid)
            stale_by = ed.get("stale_by")
            if stale_by:
                up_chunks = _chunks_for_sources(
                    connection, stale_by.get("source_ids") or [], stale_by.get("chunk_ids") or []
                )
                ed["_resolved_upstream_chunks"] = up_chunks
                if bucket is not None:
                    for cid in up_chunks:
                        if cid not in existing and cid not in needed_priority and cid not in needed_fallback:
                            bucket.append(cid)

    needed = [*needed_priority, *needed_fallback]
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
            source_scope=(scope_sql,scope_args),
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
    query_entity_ids: set[str] | None = None,
    query_terms: set[str] | None = None,
) -> tuple[list[dict], dict[str, float], dict]:
    """Deterministically annotate, demote obsolete chunks, and promote authoritative replacements."""
    graph_reasons = graph_reasons or {}
    if not candidates or (not edge_map and not graph_reasons):
        return candidates, scores, {
            "superseded_chunk_ids": [],
            "expired_chunk_ids": [],
            "stale_chunk_ids": [],
        }

    query_scoped = query_entity_ids is not None or query_terms is not None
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
        # A proposal may be retrieved as a document, but its graph entry must
        # never be advertised as an active authoritative rule.
        all_edges = [e for e in (edge_map.get(cid) or []) if e['effective_status']!='proposed']
        graph_path = graph_reasons.get(cid)
        if not all_edges and not graph_path:
            enriched.append(item)
            continue

        # Query-scoped governance: on multi-clause chunks, evaluate status & promotions strictly
        # over edges relevant to the user's query so unrelated superseded clauses never hijack Rank #1.
        if query_scoped and all_edges:
            rel_edges = [
                e for e in all_edges
                if _edge_matches_query(e, query_entity_ids=query_entity_ids, query_terms=query_terms)
            ]
            if rel_edges:
                edges = rel_edges
                allow_promotions = True
            else:
                # No edge on this chunk matches the query: keep pure single-topic obsolete demotion
                # (for small obsolete chunks), but never let unrelated clauses hijack promotions!
                all_obsolete = all(e["effective_status"] in ("superseded", "expired_ttl") for e in all_edges)
                if all_obsolete and len(all_edges) <= 2:
                    edges = all_edges
                    allow_promotions = float(adjusted.get(cid, 0.0)) >= (top_base_score * 0.85)
                else:
                    edges = [e for e in all_edges if e["effective_status"] == "active"] or []
                    allow_promotions = False
                    if not edges and not graph_path:
                        enriched.append(item)
                        continue
        else:
            edges = all_edges
            allow_promotions = True

        chunk_gov_sources: list[str] = list(dict.fromkeys(sid for edge in edges for sid in edge.get('source_ids',())))
        if graph_path:chunk_gov_sources.extend(graph_path.get('_source_ids') or ())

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
            if rep_chunk_ids and allow_promotions:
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
            if upstream_chunk_ids and allow_promotions:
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
            gov["graph_path"] = {k:v for k,v in graph_path.items() if k!='_source_ids'}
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
