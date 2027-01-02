"""Shared Knowledger service powering MCP tools, REST endpoints, and stateless knowledger CLI."""

from __future__ import annotations

from datetime import datetime
import json
import re
from time import time
from typing import Any

from harness.backend.knowledge import iso_time
from harness.backend.space import Space
from harness.backend.store import StoreError
from harness.backend.teams import directory_profile
from harness.governance.views import GovernanceViews
from harness.operating_memory.catalog import CanonicalCatalog
from harness.operating_memory.service import OperatingMemoryService, normalize_key
from .auth import AuthContext, KnowledgerAuthError, KnowledgerAuthService


_WORD_RE = re.compile(r"[a-z0-9]{2,}|[\u4e00-\u9fff]{2,}", re.IGNORECASE)
_STOP_TERMS = frozenset({
    "what", "who", "where", "when", "which", "whose", "whom", "that", "this", "these", "those",
    "with", "from", "about", "does", "have", "been", "were", "will", "would", "could", "should",
    "their", "there", "current", "currently", "latest", "according", "based", "tell", "give",
    "什么", "多少", "哪些", "如何", "怎么", "是否", "最新", "目前", "现在", "当前", "关于", "请问",
})


def _topic_terms(text: str) -> set[str]:
    terms: set[str] = set()
    for m in _WORD_RE.findall((text or "").casefold()):
        if m in _STOP_TERMS:
            continue
        if len(m) >= 2 and "\u4e00" <= m[0] <= "\u9fff":
            # Include both full CJK span and bigrams for robust Chinese matching.
            terms.add(m)
            for i in range(len(m) - 1):
                bg = m[i:i + 2]
                if bg not in _STOP_TERMS:
                    terms.add(bg)
        else:
            terms.add(m)
    return terms


def _parse_as_of(as_of: str | datetime | None) -> datetime | None:
    if as_of is None:
        return None
    if isinstance(as_of, datetime):
        return as_of
    raw = str(as_of).strip()
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise KnowledgerAuthError(422, "invalid_as_of", message="as_of must be an ISO-8601 timestamp with timezone.") from exc
    if dt.utcoffset() is None:
        raise KnowledgerAuthError(422, "invalid_as_of", message="as_of must include timezone offset.")
    return dt


def _governance_status_from_doc(doc: dict[str, Any] | None) -> tuple[str, list[dict[str, Any]]]:
    if not doc:
        return "fresh", []
    warnings: list[dict[str, Any]] = []
    for edge in doc.get("superseded") or []:
        rep = edge.get("replacement") or {}
        warnings.append({
            "kind": "superseded",
            "subject": edge.get("subject_name") or edge.get("subject") or "",
            "relation": edge.get("relation") or "",
            "obsolete_value": edge.get("value_text") or edge.get("value") or "",
            "replaced_by": rep.get("value_text") or rep.get("value") or "",
            "replacement_source_id": (rep.get("sources") or [{}])[0].get("source_id") if rep.get("sources") else None,
            "message": f"该文档中的旧口径（{edge.get('value_text') or edge.get('value') or ''}）已被新口径覆盖。",
        })
    for edge in doc.get("stale_recheck") or []:
        warnings.append({
            "kind": "stale_recheck",
            "subject": edge.get("subject_name") or edge.get("subject") or "",
            "relation": edge.get("relation") or "",
            "value": edge.get("value_text") or edge.get("value") or "",
            "message": "上游依赖口径已发生变更，该文档相关条款需要核对更新。",
        })
    for edge in doc.get("expired_ttl") or []:
        warnings.append({
            "kind": "expired_ttl",
            "subject": edge.get("subject_name") or edge.get("subject") or "",
            "value": edge.get("value_text") or edge.get("value") or "",
            "message": "该文档中的临时规则已超过有效期。",
        })
    for conflict in doc.get("conflicts") or []:
        warnings.append({
            "kind": "open_conflict",
            "summary": conflict.get("summary") or conflict.get("reason") or "存在未决规则冲突",
            "message": "该文档存在未决规则冲突，引用前请核实。",
        })
    if doc.get("superseded"):
        return "superseded", warnings
    if doc.get("conflicts"):
        return "has_conflicts", warnings
    if doc.get("stale_recheck"):
        return "stale_recheck", warnings
    if doc.get("expired_ttl"):
        return "expired_ttl", warnings
    return "fresh", warnings


class KnowledgerService:
    """Single source of truth for Knowledger's 4 core capabilities with live ACL & audit logging."""

    def __init__(self, store, retriever, qa, auth: KnowledgerAuthService, *, clock=time) -> None:
        self.store = store
        self.retriever = retriever
        self.qa = qa
        self.auth = auth
        self.clock = clock
        self.space = Space(store)
        self.memory = OperatingMemoryService(store, clock=clock)
        self.catalog = CanonicalCatalog(store, self.memory, clock=clock)
        self.gov_views = GovernanceViews(store, qa, clock=clock)

    def _source_titles(self, conn, source_ids: set[str]) -> dict[str, str]:
        if not source_ids:
            return {}
        ids = sorted(source_ids)
        ph = ", ".join("?" for _ in ids)
        return {
            r["id"]: r["name"]
            for r in conn.execute(f"SELECT id, name FROM sources WHERE id IN ({ph})", tuple(ids)).fetchall()
        }

    def ask_verified_knowledge(
        self,
        auth_ctx: AuthContext,
        question: str,
        *,
        project_ids: list[str] | None = None,
        team_id: str | None = None,
        as_of: str | datetime | None = None,
        evidence_mode: str = "governed",
        channel: str = "api",
    ) -> dict[str, Any]:
        self.auth.require_scope(auth_ctx, "qa:read")
        cleaned_q = str(question or "").strip()
        if not cleaned_q:
            raise KnowledgerAuthError(422, "invalid_question", message="question must be non-empty.")
        knowledge_at = _parse_as_of(as_of)

        with self.store.database.connect() as conn:
            fresh_actor, roles = self.auth.effective_roles(
                conn, auth_ctx, team_id=team_id, requested_project_ids=project_ids,
            )
            effective_pids = sorted(roles.keys())

        if not effective_pids:
            result = {
                "status": "insufficient_evidence",
                "answer": "当前令牌或账号在授权范围内没有可访问的项目资料。",
                "citations": [],
                "evidence": [],
                "superseded_warnings": [],
                "scope": {"project_ids": []},
            }
            self.auth.record_audit(
                auth_ctx, channel=channel, tool_name="ask_verified_knowledge", scope_required="qa:read",
                team_id=team_id, project_ids=[], ok=True, summary={"status": "insufficient_evidence", "citations": 0},
            )
            return result

        non_shared = [p for p in effective_pids if p != "shared"]
        if not non_shared:
            scope = {"kind": "team_shared"}
        else:
            scope = {"kind": "projects", "project_ids": non_shared}
        try:
            qa_res = self.qa.answer(
                fresh_actor,
                cleaned_q,
                scope,
                knowledge_at=knowledge_at,
                search_first=False,
                evidence_mode=evidence_mode if evidence_mode in ("governed", "records") else "governed",
                allowed_projects=set(effective_pids),
                team_id=team_id or auth_ctx.team_id,
            )
        except StoreError as err:
            self.auth.record_audit(
                auth_ctx, channel=channel, tool_name="ask_verified_knowledge", scope_required="qa:read",
                team_id=team_id, project_ids=effective_pids, ok=False, error_code=err.code,
            )
            raise

        superseded_warnings: list[dict[str, Any]] = []
        for ev in qa_res.get("evidence") or []:
            gov = ev.get("governance") or {}
            if gov.get("status") in ("superseded", "partial_superseded", "stale_recheck", "expired_ttl"):
                superseded_warnings.append({
                    "source_id": ev.get("source_id"),
                    "source_name": ev.get("source_name") or ev.get("title") or "",
                    "status": gov.get("status"),
                    "superseded_clauses": gov.get("superseded_clauses") or [],
                })

        out = {
            "status": qa_res.get("status", "answered"),
            "answer": qa_res.get("answer", ""),
            "citations": qa_res.get("citations") or [],
            "evidence": qa_res.get("evidence") or [],
            "superseded_warnings": superseded_warnings,
            "run_id": qa_res.get("run_id"),
            "scope": {"project_ids": effective_pids, "as_of": iso_time(knowledge_at.timestamp()) if knowledge_at else None},
        }
        self.auth.record_audit(
            auth_ctx, channel=channel, tool_name="ask_verified_knowledge", scope_required="qa:read",
            team_id=team_id, project_ids=effective_pids, ok=True,
            summary={
                "status": out["status"],
                "citations": len(out["citations"]),
                "superseded_warnings": len(superseded_warnings),
            },
        )
        return out

    def get_verified_brief(
        self,
        auth_ctx: AuthContext,
        topic: str,
        *,
        project_ids: list[str] | None = None,
        team_id: str | None = None,
        as_of: str | datetime | None = None,
        limit: int = 8,
        channel: str = "api",
    ) -> dict[str, Any]:
        """Zero-extra-LLM structured Fact Brief for downstream PPT/Doc/Workflow agents."""
        self.auth.require_scope(auth_ctx, "brief:read")
        cleaned_topic = str(topic or "").strip()
        if not cleaned_topic:
            raise KnowledgerAuthError(422, "invalid_topic", message="topic must be non-empty.")
        dt_as_of = _parse_as_of(as_of)
        snap_at = dt_as_of.timestamp() if dt_as_of else self.clock()
        cap = max(1, min(int(limit), 16))

        with self.store.database.connect() as conn:
            fresh_actor, roles = self.auth.effective_roles(
                conn, auth_ctx, team_id=team_id, requested_project_ids=project_ids,
            )
            effective_pids = sorted(roles.keys())
            snap_rev = self.store.database.revision(conn)

        if not effective_pids:
            empty = {
                "status": "insufficient_evidence",
                "topic": cleaned_topic,
                "scope": {"project_ids": [], "as_of": iso_time(snap_at)},
                "verified_facts": [],
                "superseded_traps": [],
                "open_conflicts": [],
                "stakeholders": [],
                "evidence_catalog": [],
            }
            self.auth.record_audit(
                auth_ctx, channel=channel, tool_name="get_verified_brief", scope_required="brief:read",
                team_id=team_id, project_ids=[], ok=True, summary={"status": "insufficient_evidence"},
            )
            return empty

        evidence_items, _diag = self.retriever.search(
            fresh_actor,
            effective_pids,
            cleaned_topic,
            limit=cap,
            snapshot=(snap_rev, snap_at),
            role_ceiling=roles,
        )

        citation_by_source: dict[str, str] = {}
        evidence_catalog: list[dict[str, Any]] = []

        def _ensure_citation(
            source_id: str,
            title: str,
            excerpt: str,
            *,
            chunk_id: str | None = None,
            gov_status: str = "fresh",
            max_excerpt: int = 1400,
        ) -> str:
            if source_id in citation_by_source:
                # Backfill title if earlier entry had an empty title.
                if title:
                    existing_cid = citation_by_source[source_id]
                    for entry in evidence_catalog:
                        if entry["citation"] == existing_cid and not entry.get("title"):
                            entry["title"] = title
                            break
                return citation_by_source[source_id]
            cid = f"[E{len(evidence_catalog) + 1}]"
            citation_by_source[source_id] = cid
            evidence_catalog.append({
                "citation": cid,
                "source_id": source_id,
                "chunk_id": chunk_id,
                "title": title,
                "excerpt": (excerpt or "")[:max_excerpt],
                "governance_status": gov_status,
            })
            return cid

        ev_source_ids = {ev["source_id"] for ev in evidence_items if ev.get("source_id")}
        with self.store.database.connect() as conn:
            ev_titles = self._source_titles(conn, ev_source_ids)

        for ev in evidence_items:
            gov = ev.get("governance") or {}
            sid = ev["source_id"]
            title = ev.get("name") or ev.get("source_name") or ev.get("title") or ev_titles.get(sid, "")
            _ensure_citation(
                sid,
                title,
                ev.get("text") or ev.get("excerpt") or "",
                chunk_id=ev.get("id") or ev.get("chunk_id"),
                gov_status=gov.get("status") or "fresh",
                max_excerpt=1400,
            )

        verified_facts: list[dict[str, Any]] = []
        superseded_traps: list[dict[str, Any]] = []
        open_conflicts: list[dict[str, Any]] = []
        stakeholders: list[dict[str, Any]] = []
        query_terms = _topic_terms(cleaned_topic)

        with self.store.database.connect() as conn:
            # Tier 0: Directly query-matched entities (ranked by catalog search relevance).
            seed_ent_ids: list[str] = []
            seed_rank: dict[str, int] = {}
            for pid in effective_pids:
                role = roles[pid]
                for vis in self.memory._allowed_visibilities(role):
                    try:
                        hits = self.catalog.search_entities(
                            conn,
                            fresh_actor,
                            pid,
                            vis,
                            cleaned_topic,
                            embedder=self.retriever.embedder,
                            limit=10,
                            snapshot_at=snap_at,
                        )
                    except StoreError:
                        hits = []
                    for ent in hits:
                        eid = ent["id"]
                        if eid not in seed_rank:
                            seed_rank[eid] = len(seed_ent_ids)
                            seed_ent_ids.append(eid)

            # Tier 1: 1-hop graph expansion (object_entity_id + value-to-entity alias bridge) for multi-hop recall.
            hop1_ent_ids: list[str] = []
            hop1_rank: dict[str, int] = {}
            if seed_ent_ids:
                sph = ", ".join("?" for _ in seed_ent_ids[:16])
                pph = ", ".join("?" for _ in effective_pids)
                seed_out_rows = conn.execute(
                    f"""
                    SELECT id, project_id, visibility, subject_entity_id, object_entity_id, value_text
                    FROM memory_edges
                    WHERE project_id IN ({pph})
                      AND subject_entity_id IN ({sph})
                      AND authority_status = 'approved'
                      AND expired_at IS NULL
                      AND created_revision <= ?
                      AND valid_at <= ?
                      AND (invalid_at IS NULL OR invalid_at > ?)
                    ORDER BY valid_at DESC
                    LIMIT 64
                    """,
                    (*effective_pids, *seed_ent_ids[:16], snap_rev, snap_at, snap_at),
                ).fetchall()
                bridge_keys: list[tuple[str, str, str, int]] = []
                for srow in seed_out_rows:
                    role = roles.get(srow["project_id"])
                    if not role or srow["visibility"] not in self.memory._allowed_visibilities(role):
                        continue
                    parent_rank = seed_rank.get(srow["subject_entity_id"], 10)
                    oid = srow["object_entity_id"]
                    if oid and oid not in seed_rank and oid not in hop1_rank:
                        hop1_rank[oid] = len(hop1_ent_ids)
                        hop1_ent_ids.append(oid)
                    val_key = normalize_key(srow["value_text"] or "")
                    if 2 <= len(val_key) <= 120:
                        bridge_keys.append((srow["project_id"], srow["visibility"], val_key, parent_rank))
                if bridge_keys:
                    seen_bkeys: set[tuple[str, str, str]] = set()
                    for bpid, bvis, bkey, _pr in bridge_keys[:40]:
                        if (bpid, bvis, bkey) in seen_bkeys:
                            continue
                        seen_bkeys.add((bpid, bvis, bkey))
                        b_rows = conn.execute(
                            """
                            SELECT id FROM memory_entities
                            WHERE project_id = ? AND visibility = ? AND canonical_key = ?
                            UNION
                            SELECT entity_id AS id FROM memory_entity_aliases
                            WHERE project_id = ? AND visibility = ? AND alias_key = ?
                            LIMIT 4
                            """,
                            (bpid, bvis, bkey, bpid, bvis, bkey),
                        ).fetchall()
                        for br in b_rows:
                            bid = br["id"]
                            if bid not in seed_rank and bid not in hop1_rank:
                                hop1_rank[bid] = len(hop1_ent_ids)
                                hop1_ent_ids.append(bid)
                                if len(hop1_ent_ids) >= 20:
                                    break
                        if len(hop1_ent_ids) >= 20:
                            break

            # Tier 2: Edges anchored on directly retrieved (reranked) chunks, preserving chunk rank order.
            chunk_edge_rank: dict[str, int] = {}
            chunk_ent_rank: dict[str, int] = {}
            chunk_ids = [ev["id"] for ev in evidence_items if ev.get("id")]
            if chunk_ids:
                edge_map = self.catalog.find_edges_by_chunks(
                    conn, fresh_actor, chunk_ids,
                    project_ids=effective_pids,
                    snapshot=(snap_rev, snap_at),
                    role_ceiling=roles,
                )
                for c_idx, cid in enumerate(chunk_ids):
                    for ed in edge_map.get(cid) or ():
                        ed_id = ed.get("edge_id") or ed.get("id")
                        if ed_id and ed_id not in chunk_edge_rank:
                            chunk_edge_rank[ed_id] = c_idx
                        seid = ed.get("subject_entity_id")
                        if seid and seid not in seed_rank and seid not in hop1_rank and seid not in chunk_ent_rank:
                            chunk_ent_rank[seid] = c_idx

            # Fetch candidate edges for Tier 0 + Tier 1 entities AND directly chunk-linked edges.
            priority_ent_ids = [*seed_ent_ids[:16], *hop1_ent_ids[:20]]
            raw_edge_by_id: dict[str, Any] = {}
            pph = ", ".join("?" for _ in effective_pids)
            if priority_ent_ids:
                eph = ", ".join("?" for _ in priority_ent_ids)
                for row in conn.execute(
                    f"""
                    SELECT e.*, subj.name AS subject_name, obj.name AS object_name
                    FROM memory_edges AS e
                    JOIN memory_entities AS subj ON subj.id = e.subject_entity_id
                    LEFT JOIN memory_entities AS obj ON obj.id = e.object_entity_id
                    WHERE e.project_id IN ({pph})
                      AND e.created_revision <= ?
                      AND e.valid_at <= ?
                      AND (e.subject_entity_id IN ({eph}) OR e.object_entity_id IN ({eph}))
                    ORDER BY e.valid_at DESC, e.created_at DESC
                    LIMIT 160
                    """,
                    (*effective_pids, snap_rev, snap_at, *priority_ent_ids, *priority_ent_ids),
                ).fetchall():
                    raw_edge_by_id[row["id"]] = row

            missing_chunk_eids = [eid for eid in chunk_edge_rank if eid not in raw_edge_by_id][:80]
            if missing_chunk_eids:
                cph = ", ".join("?" for _ in missing_chunk_eids)
                for row in conn.execute(
                    f"""
                    SELECT e.*, subj.name AS subject_name, obj.name AS object_name
                    FROM memory_edges AS e
                    JOIN memory_entities AS subj ON subj.id = e.subject_entity_id
                    LEFT JOIN memory_entities AS obj ON obj.id = e.object_entity_id
                    WHERE e.id IN ({cph})
                      AND e.project_id IN ({pph})
                      AND e.created_revision <= ?
                      AND e.valid_at <= ?
                    """,
                    (*missing_chunk_eids, *effective_pids, snap_rev, snap_at),
                ).fetchall():
                    raw_edge_by_id[row["id"]] = row

            # Filter every candidate edge through live ACL + visible source provenance.
            visible_edges: dict[str, tuple[Any, list[dict]]] = {}
            all_src_ids: set[str] = set()
            for eid, row in raw_edge_by_id.items():
                role = roles.get(row["project_id"])
                if not role or row["visibility"] not in self.memory._allowed_visibilities(role):
                    continue
                srcs = self.memory._edge_sources_visible(conn, fresh_actor["id"], row, snapshot_revision=snap_rev)
                if srcs is None:
                    continue
                visible_edges[eid] = (row, srcs)
                for s in srcs:
                    all_src_ids.add(s["source_id"])

            # Direct visible replacement lookup for ANY superseded edge (never silently dropped by slice cap!).
            replacement_by_old: dict[str, tuple[Any, list[dict]]] = {}
            for eid, (row, srcs) in list(visible_edges.items()):
                old_id = row["supersedes_edge_id"]
                if old_id and row["authority_status"] == "approved" and row["expired_at"] is None:
                    replacement_by_old[old_id] = (row, srcs)

            for eid, (row, _srcs) in list(visible_edges.items()):
                if eid in replacement_by_old:
                    continue
                is_old = (
                    (row["invalid_at"] is not None and row["invalid_at"] <= snap_at)
                    or (row["authority_status"] == "superseded" and row["invalid_at"] is None)
                )
                if not is_old:
                    continue
                rep_row = conn.execute(
                    f"""
                    SELECT e.*, subj.name AS subject_name, obj.name AS object_name
                    FROM memory_edges AS e
                    JOIN memory_entities AS subj ON subj.id = e.subject_entity_id
                    LEFT JOIN memory_entities AS obj ON obj.id = e.object_entity_id
                    WHERE e.supersedes_edge_id = ?
                      AND e.project_id IN ({pph})
                      AND e.authority_status = 'approved'
                      AND e.expired_at IS NULL
                      AND e.created_revision <= ?
                      AND e.valid_at <= ?
                    ORDER BY e.valid_at DESC, e.created_at DESC
                    LIMIT 1
                    """,
                    (eid, *effective_pids, snap_rev, snap_at),
                ).fetchone()
                if rep_row is None:
                    continue
                rep_role = roles.get(rep_row["project_id"])
                if not rep_role or rep_row["visibility"] not in self.memory._allowed_visibilities(rep_role):
                    continue
                rep_srcs = self.memory._edge_sources_visible(conn, fresh_actor["id"], rep_row, snapshot_revision=snap_rev)
                if rep_srcs is None:
                    continue
                replacement_by_old[eid] = (rep_row, rep_srcs)
                if rep_row["id"] not in visible_edges:
                    visible_edges[rep_row["id"]] = (rep_row, rep_srcs)
                    for s in rep_srcs:
                        all_src_ids.add(s["source_id"])

            # Propagate high relevance rank from superseded old edges to their live replacement edges.
            boosted_rank: dict[str, float] = {}
            for old_eid, (rep_row, _rep_srcs) in replacement_by_old.items():
                if old_eid in chunk_edge_rank:
                    prev = boosted_rank.get(rep_row["id"], 0.0)
                    boosted_rank[rep_row["id"]] = max(prev, 240.0 - 10.0 * chunk_edge_rank[old_eid])

            def _edge_relevance(eid: str, row: Any) -> tuple[float, float]:
                subj_id = row["subject_entity_id"]
                obj_id = row["object_entity_id"]
                base = boosted_rank.get(eid, 0.0)
                if subj_id in seed_rank:
                    base = max(base, 300.0 - 12.0 * seed_rank[subj_id])
                elif obj_id and obj_id in seed_rank:
                    base = max(base, 245.0 - 10.0 * seed_rank[obj_id])
                elif subj_id in hop1_rank:
                    base = max(base, 230.0 - 6.0 * hop1_rank[subj_id])
                if eid in chunk_edge_rank:
                    base = max(base, 210.0 - 10.0 * chunk_edge_rank[eid])
                elif subj_id in chunk_ent_rank:
                    base = max(base, 130.0 - 8.0 * chunk_ent_rank[subj_id])
                if query_terms:
                    edge_terms = _topic_terms(
                        f"{row['subject_name']} {row['relation']} {row['value_text']} {row['fact_text']}"
                    )
                    overlap = len(query_terms & edge_terms)
                    if overlap:
                        base += min(70.0, 22.0 * overlap)
                return (base, float(row["valid_at"] or 0.0))

            ordered_visible = sorted(
                visible_edges.items(),
                key=lambda kv: _edge_relevance(kv[0], kv[1][0]),
                reverse=True,
            )

            titles = self._source_titles(conn, all_src_ids)
            seen_fact_keys: set[tuple] = set()
            seen_trap_keys: set[tuple] = set()

            for eid, (row, srcs) in ordered_visible:
                primary_src = srcs[0]
                src_id = primary_src["source_id"]
                src_title = titles.get(src_id, "")
                quote = primary_src.get("quote") or row["fact_text"] or ""

                is_superseded = (
                    (row["invalid_at"] is not None and row["invalid_at"] <= snap_at)
                    or (row["authority_status"] == "superseded" and row["invalid_at"] is None)
                    or eid in replacement_by_old
                )
                is_expired_ttl = row["valid_until"] is not None and row["valid_until"] <= snap_at

                if is_superseded:
                    if len(superseded_traps) >= 12:
                        continue
                    rep = replacement_by_old.get(eid)
                    if rep is None:
                        # Never disclose a hidden/unauthorized replacement.
                        continue
                    rep_row, rep_srcs = rep
                    rep_src_id = rep_srcs[0]["source_id"]
                    rep_cit = _ensure_citation(
                        rep_src_id, titles.get(rep_src_id, ""), rep_srcs[0].get("quote") or rep_row["fact_text"],
                        gov_status="fresh", max_excerpt=600,
                    )
                    tkey = (row["subject_name"], row["relation"], row["value_text"], rep_row["value_text"])
                    if tkey not in seen_trap_keys:
                        seen_trap_keys.add(tkey)
                        superseded_traps.append({
                            "subject": row["subject_name"],
                            "relation": row["relation"],
                            "obsolete_value": row["value_text"],
                            "replaced_by": rep_row["value_text"],
                            "obsolete_source": src_title,
                            "replacement_source": titles.get(rep_src_id, ""),
                            "replacement_citation": rep_cit,
                            "warning": f"禁止沿用旧口径「{row['subject_name']}={row['value_text']}」，请以最新口径「{rep_row['value_text']}」({rep_cit}) 为准。",
                        })
                    continue

                if is_expired_ttl:
                    if len(superseded_traps) < 12:
                        superseded_traps.append({
                            "subject": row["subject_name"],
                            "relation": row["relation"],
                            "obsolete_value": row["value_text"],
                            "replaced_by": None,
                            "obsolete_source": src_title,
                            "warning": f"临时口径「{row['subject_name']}={row['value_text']}」已超过有效期（{iso_time(row['valid_until'])}）。",
                        })
                    continue

                if row["authority_status"] == "proposed":
                    if len(open_conflicts) < 12:
                        open_conflicts.append({
                            "kind": "pending_proposal",
                            "subject": row["subject_name"],
                            "value": row["value_text"],
                            "source_title": src_title,
                            "note": "该条为未审批提案，尚未正式生效，引用前请人工确认。",
                        })
                    continue

                if row["authority_status"] == "approved" and row["expired_at"] is None:
                    if len(verified_facts) >= 16:
                        continue
                    cit = _ensure_citation(src_id, src_title, quote, gov_status="fresh", max_excerpt=600)
                    fkey = (row["subject_name"], row["relation"], row["value_text"], row["condition_text"])
                    if fkey not in seen_fact_keys:
                        seen_fact_keys.add(fkey)
                        entry = {
                            "subject": row["subject_name"],
                            "relation": row["relation"],
                            "value": row["value_text"],
                            "fact": row["fact_text"],
                            "condition": row["condition_text"],
                            "authority_status": "approved",
                            "dependency_state": row["dependency_state"],
                            "valid_at": iso_time(row["valid_at"]),
                            "citation": cit,
                            "source_id": src_id,
                            "source_title": src_title,
                        }
                        if row["object_name"]:
                            entry["object"] = row["object_name"]
                        verified_facts.append(entry)

            # Open conflicts strictly inside effective_pids & visible visibilities.
            pph = ", ".join("?" for _ in effective_pids)
            for crow in conn.execute(
                f"SELECT * FROM memory_conflicts WHERE project_id IN ({pph}) AND status = 'open' ORDER BY created_at DESC LIMIT 16",
                tuple(effective_pids),
            ).fetchall():
                role = roles.get(crow["project_id"])
                if not role or crow["visibility"] not in self.memory._allowed_visibilities(role):
                    continue
                if self.memory._conflict_visible(conn, fresh_actor["id"], crow):
                    open_conflicts.append({
                        "kind": "open_conflict",
                        **self.memory._serialize_conflict(crow),
                    })

            # Visible role memories (stakeholders) inside effective_pids.
            role_rows = conn.execute(
                f"""
                SELECT r.*, u.email, p.team_id AS project_team_id
                FROM project_role_memories AS r
                JOIN users AS u ON u.id = r.user_id
                LEFT JOIN team_projects AS p ON p.project_id = r.project_id AND p.archived_at IS NULL
                WHERE r.project_id IN ({pph})
                  AND r.status = 'active'
                  AND r.expired_at IS NULL
                  AND r.created_revision <= ?
                ORDER BY r.confidence DESC, r.updated_at DESC
                LIMIT 20
                """,
                (*effective_pids, snap_rev),
            ).fetchall()
            visible_roles: list[tuple[Any, list[dict]]] = []
            role_src_ids: set[str] = set()
            for rrow in role_rows:
                role = roles.get(rrow["project_id"])
                if not role or rrow["visibility"] not in self.memory._allowed_visibilities(role):
                    continue
                rsrcs = self.memory._role_sources_visible(conn, fresh_actor["id"], rrow, snapshot_revision=snap_rev)
                if rsrcs is None:
                    continue
                visible_roles.append((rrow, rsrcs))
                for rs in rsrcs:
                    role_src_ids.add(rs["source_id"])
            role_titles = self._source_titles(conn, role_src_ids)
            for rrow, rsrcs in visible_roles:
                prof = directory_profile(conn, rrow["user_id"], rrow["project_team_id"])
                name = prof["display_name"] if prof and prof["display_name"] else rrow["email"].split("@", 1)[0]
                cit = None
                if rsrcs:
                    first_rs = rsrcs[0]
                    cit = _ensure_citation(
                        first_rs["source_id"],
                        role_titles.get(first_rs["source_id"], ""),
                        first_rs.get("quote") or rrow["summary"],
                        gov_status="fresh",
                    )
                stakeholders.append({
                    "user_id": rrow["user_id"],
                    "name": name,
                    "project_id": rrow["project_id"],
                    "facet": rrow["facet"],
                    "domain": rrow["domain_key"],
                    "summary": rrow["summary"],
                    "citation": cit,
                })

        status = "ready" if (verified_facts or evidence_catalog or stakeholders) else "insufficient_evidence"
        brief = {
            "status": status,
            "topic": cleaned_topic,
            "scope": {"project_ids": effective_pids, "as_of": iso_time(snap_at)},
            "verified_facts": verified_facts[:24],
            "superseded_traps": superseded_traps[:16],
            "open_conflicts": open_conflicts[:12],
            "stakeholders": stakeholders[:12],
            "evidence_catalog": evidence_catalog[:20],
        }
        self.auth.record_audit(
            auth_ctx, channel=channel, tool_name="get_verified_brief", scope_required="brief:read",
            team_id=team_id, project_ids=effective_pids, ok=True,
            summary={
                "status": status,
                "verified_facts": len(brief["verified_facts"]),
                "superseded_traps": len(brief["superseded_traps"]),
                "open_conflicts": len(brief["open_conflicts"]),
                "stakeholders": len(brief["stakeholders"]),
            },
        )
        return brief

    def list_space_files(
        self,
        auth_ctx: AuthContext,
        *,
        team_id: str | None = None,
        project_ids: list[str] | None = None,
        query: str | None = None,
        kind: str | None = None,
        limit: int = 30,
        channel: str = "api",
    ) -> dict[str, Any]:
        self.auth.require_scope(auth_ctx, "space:read")
        cap = max(1, min(int(limit), 100))
        q_low = (query or "").strip().casefold()

        with self.store.database.connect() as conn:
            fresh_actor, roles = self.auth.effective_roles(
                conn, auth_ctx, team_id=team_id, requested_project_ids=project_ids,
            )
            effective_pids = set(roles.keys())
            if not effective_pids:
                self.auth.record_audit(
                    auth_ctx, channel=channel, tool_name="list_space_files", scope_required="space:read",
                    team_id=team_id, project_ids=[], ok=True, summary={"files_returned": 0},
                )
                return {"files": [], "total": 0, "scope": {"project_ids": []}}

            target_teams: list[str] = []
            if team_id or auth_ctx.team_id:
                target_teams = [team_id or auth_ctx.team_id]
            else:
                target_teams = [
                    r["team_id"]
                    for r in conn.execute(
                        "SELECT team_id FROM team_members WHERE user_id = ? ORDER BY joined_at ASC",
                        (fresh_actor["id"],),
                    ).fetchall()
                ]

        files_out: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for tid in target_teams:
            try:
                items = self.space.list(fresh_actor, tid)
            except StoreError:
                continue
            with self.store.database.connect() as conn:
                for it in items:
                    item_id = it["id"]
                    if item_id in seen_ids:
                        continue
                    item_projects = self._item_project_ids(conn, it)
                    # Enforce token/requested project intersection (never leak unscoped personal notes when project-scoped).
                    if not item_projects:
                        if auth_ctx.allowed_projects is not None or project_ids is not None:
                            continue
                    elif not (set(item_projects) & effective_pids):
                        continue
                    if kind and it.get("type") != kind:
                        continue
                    if q_low:
                        hay = " ".join([
                            it.get("title") or "",
                            " ".join(it.get("tags") or []),
                            it.get("sourceDetail") or "",
                        ]).casefold()
                        if q_low not in hay:
                            continue

                    gov_doc = None
                    try:
                        gov_doc, _ = self.gov_views.document(
                            conn, fresh_actor, item_id,
                            allowed_projects=effective_pids, role_ceiling=roles,
                        )
                    except StoreError:
                        gov_doc = None
                    gov_status, warnings = _governance_status_from_doc(gov_doc)
                    seen_ids.add(item_id)
                    files_out.append({
                        "item_id": item_id,
                        "team_id": tid,
                        "title": it.get("title") or "",
                        "type": it.get("type") or "document",
                        "project_ids": [p for p in item_projects if p in effective_pids],
                        "tags": it.get("tags") or [],
                        "revision": it.get("revision", 1),
                        "size_label": it.get("sizeLabel") or "",
                        "updated_at": it.get("updatedAt") or "",
                        "source_detail": it.get("sourceDetail") or "",
                        "governance_status": gov_status,
                        "issue_count": (gov_doc or {}).get("issue_count", 0),
                        "open_drafts": len((gov_doc or {}).get("drafts") or []),
                        "warnings_count": len(warnings),
                    })
                    if len(files_out) >= cap:
                        break
            if len(files_out) >= cap:
                break

        self.auth.record_audit(
            auth_ctx, channel=channel, tool_name="list_space_files", scope_required="space:read",
            team_id=team_id, project_ids=sorted(effective_pids), ok=True,
            summary={"files_returned": len(files_out)},
        )
        return {"files": files_out, "total": len(files_out), "scope": {"project_ids": sorted(effective_pids)}}

    @staticmethod
    def _item_project_ids(conn, item: dict[str, Any]) -> list[str]:
        pids: list[str] = []
        if item.get("projectId"):
            pids.append(item["projectId"])
        sids = item.get("sourceIds") or []
        if sids:
            ph = ", ".join("?" for _ in sids)
            for row in conn.execute(f"SELECT DISTINCT project_id FROM sources WHERE id IN ({ph})", tuple(sids)).fetchall():
                if row["project_id"] not in pids:
                    pids.append(row["project_id"])
        return pids

    def read_space_file(
        self,
        auth_ctx: AuthContext,
        item_id: str,
        *,
        offset: int = 0,
        max_chars: int = 12000,
        channel: str = "api",
    ) -> dict[str, Any]:
        self.auth.require_scope(auth_ctx, "space:read")
        key = str(item_id or "").strip()
        if not key:
            raise KnowledgerAuthError(422, "invalid_item_id", message="item_id is required.")
        start = max(0, int(offset))
        cap = max(200, min(int(max_chars), 40000))

        with self.store.database.connect() as conn:
            fresh_actor, roles = self.auth.effective_roles(conn, auth_ctx)
            effective_pids = set(roles.keys())

        try:
            detail = self.space.detail(fresh_actor, key, include_content=True)
        except StoreError as err:
            self.auth.record_audit(
                auth_ctx, channel=channel, tool_name="read_space_file", scope_required="space:read",
                project_ids=sorted(effective_pids), ok=False, error_code=err.code,
            )
            raise

        with self.store.database.connect() as conn:
            if auth_ctx.team_id and detail.get("teamId") != auth_ctx.team_id:
                raise KnowledgerAuthError(404, "not_found", message="Space item outside token team scope.")
            item_projects = self._item_project_ids(conn, detail)
            if item_projects:
                if not (set(item_projects) & effective_pids):
                    raise KnowledgerAuthError(404, "not_found", message="Space item outside authorized project scope.")
            elif auth_ctx.allowed_projects is not None:
                raise KnowledgerAuthError(404, "not_found", message="Personal Space item outside project-scoped token.")

            gov_doc = None
            try:
                gov_doc, _ = self.gov_views.document(
                    conn, fresh_actor, key,
                    allowed_projects=effective_pids, role_ceiling=roles,
                )
            except StoreError:
                gov_doc = None
            gov_status, warnings = _governance_status_from_doc(gov_doc)

        full_text = detail.get("content") or ""
        sliced = full_text[start:start + cap]
        out = {
            "item_id": detail["id"],
            "team_id": detail.get("teamId"),
            "title": detail.get("title") or "",
            "type": detail.get("type") or "document",
            "project_ids": [p for p in item_projects if p in effective_pids],
            "revision": detail.get("revision", 1),
            "updated_at": detail.get("updatedAt") or "",
            "governance_status": gov_status,
            "governance_warnings": warnings,
            "offset": start,
            "total_chars": len(full_text),
            "truncated": (start + len(sliced)) < len(full_text),
            "content": sliced,
        }
        self.auth.record_audit(
            auth_ctx, channel=channel, tool_name="read_space_file", scope_required="space:read",
            team_id=detail.get("teamId"), project_ids=out["project_ids"], ok=True,
            summary={"item_id": key, "governance_status": gov_status, "warnings": len(warnings)},
        )
        return out

    def list_stale_docs(
        self,
        auth_ctx: AuthContext,
        *,
        team_id: str | None = None,
        project_ids: list[str] | None = None,
        channel: str = "api",
    ) -> dict[str, Any]:
        self.auth.require_scope(auth_ctx, "governance:read")
        with self.store.database.connect() as conn:
            fresh_actor, roles = self.auth.effective_roles(
                conn, auth_ctx, team_id=team_id, requested_project_ids=project_ids,
            )
            effective_pids = set(roles.keys())
            if not effective_pids:
                return {"documents": [], "total": 0}
            target_teams = (
                [team_id or auth_ctx.team_id]
                if (team_id or auth_ctx.team_id)
                else [
                    r["team_id"]
                    for r in conn.execute(
                        "SELECT team_id FROM team_members WHERE user_id = ? ORDER BY joined_at ASC",
                        (fresh_actor["id"],),
                    ).fetchall()
                ]
            )
            docs_out: list[dict[str, Any]] = []
            for tid in target_teams:
                try:
                    docs = self.gov_views.documents(
                        conn, fresh_actor, tid,
                        allowed_projects=effective_pids, role_ceiling=roles,
                    )
                except StoreError:
                    continue
                for doc in docs:
                    gov_status, warnings = _governance_status_from_doc(doc)
                    docs_out.append({
                        "item_id": doc["id"],
                        "team_id": tid,
                        "title": doc["title"],
                        "project_ids": doc["project_ids"],
                        "governance_status": gov_status,
                        "issue_count": doc["issue_count"],
                        "severity": doc["severity"],
                        "warnings": warnings,
                        "open_drafts": len(doc.get("drafts") or []),
                    })

        self.auth.record_audit(
            auth_ctx, channel=channel, tool_name="list_stale_docs", scope_required="governance:read",
            team_id=team_id, project_ids=sorted(effective_pids), ok=True,
            summary={"stale_docs": len(docs_out)},
        )
        return {"documents": docs_out, "total": len(docs_out)}
