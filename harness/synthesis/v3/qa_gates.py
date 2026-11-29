"""4-Gate Gold Quality Assurance for v3-Max benchmark synthesis.

Gate 1: Deterministic anti-bug static rules (clarification wording bans, version/evidence invariants,
        forbidden-term contradiction checks, multi-doc & ledger grounding checks, schema v3.0 validation).
Gate 2: Full-corpus SQLite FTS5 + optional Local BGE hybrid retrieval reachability audit.
Gate 3: Cross-family GPT Oracle blind verification with atomic oracle_cache.jsonl checkpointing
        and oversampled candidate selection down to exact target counts.
Gate 4: Human-readable gold_review.md export + frozen dataset_manifest.json (SHA-256 hashes).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from time import sleep

from jsonschema import Draft202012Validator, FormatChecker

from harness.qa.providers import ModelRequestError
from harness.synthesis.pipeline import _tokenize_zh, source_records, write_json
from .corpus import SCHEMA_V3_PATH
from .prompts import OracleAuditBatch, V3_ORACLE_AUDIT_PROMPT


# Strict Gate-1 anti-bug regexes learned directly from v2 pilot bad-case diagnostics
TIME_CLARIFY_BAN_RE = re.compile(r"现在|目前|当前|当下|最新|现行")
PROJECT_CLARIFY_COMPARATIVE_BAN_RE = re.compile(r"分别|各自|对比|比较|两边|两个项目都|这两个项目")
STAGES = ["retrieval_candidates", "model_context", "citations", "attachments"]


# ---------------------------------------------------------------------------
# Gate 1: Deterministic Anti-Bug Sanitizer & Schema v3.0 Validator
# ---------------------------------------------------------------------------

def gate1_check_case(
    case: dict,
    *,
    projects_by_id: dict[str, dict],
    actors_by_id: dict[str, dict],
    sources_by_record: dict[str, dict],
    snapshots_by_id: dict[str, dict],
    changes_by_id: dict[str, dict],
    record_texts: dict[str, str],
    ledger_source_ids: set[str] | None = None,
) -> list[str]:
    """Run strict deterministic Gate 1 checks on a single v3 case; returns list of defect reasons."""
    errs: list[str] = []
    cid = case["id"]
    cat = case["category"]
    req = case["request"]
    exp = case["expected"]
    q = req["question"]
    roles = {m["project_id"]: m["role"] for m in actors_by_id[req["actor_id"]]["memberships"]}
    scope = set(req["scope_project_ids"])
    allowed = set(exp["assertions"]["allowed_retrieval_projects"])
    snapshot = snapshots_by_id[req["snapshot_id"]]
    parse_dt = datetime.fromisoformat
    captured = parse_dt(snapshot["captured_at"])
    target = parse_dt(req["time"].get("applies_at", snapshot["captured_at"]))
    required = exp["assertions"]["evidence"]["required_any_of"]
    blocked = set(exp["assertions"]["evidence"]["forbidden_record_ids"])

    effective_scope = scope | ({"shared"} if "shared" in roles else set())
    if not scope <= roles.keys():
        errs.append(f"actor {req['actor_id']} lacks scope permission")
    if not allowed <= effective_scope:
        errs.append("allowed_retrieval_projects exceeds actor effective scope")
    if not blocked <= sources_by_record.keys():
        errs.append("unknown forbidden_record_ids")

    for turn in req.get("prior_turns") or []:
        t_scope = set(turn["scope_project_ids"])
        if not t_scope <= roles.keys():
            errs.append(f"prior_turn scope {sorted(t_scope)} exceeds actor permissions")

    # Evidence reachability & visibility checks
    for rid in {r for g in required for r in g}:
        if rid not in sources_by_record:
            errs.append(f"missing evidence record_id {rid}")
            continue
        src = sources_by_record[rid]
        if src["project_id"] not in allowed:
            errs.append(f"evidence {rid} project {src['project_id']} not in allowed {sorted(allowed)}")
        if parse_dt(src["available_at"]) > captured:
            errs.append(f"evidence {rid} available_at > snapshot captured_at")
        if rid in blocked:
            errs.append(f"evidence {rid} collides with forbidden_record_ids")
        if src["visibility"] == "owners" and roles.get(src["project_id"]) != "owner":
            errs.append(f"owners-only evidence {rid} assigned to non-owner actor")

    # Anti-bug check 1: ambiguity_clarify strict wording rules
    clar = exp.get("clarification")
    if cat == "ambiguity_clarify":
        if not clar or exp["statuses"] != ["clarify"]:
            errs.append("ambiguity_clarify must require statuses=['clarify'] and non-null clarification")
        else:
            ask_for = clar["ask_for"]
            if ask_for == "time" and TIME_CLARIFY_BAN_RE.search(q):
                errs.append("clarify(time) contains forbidden present-tense cue (现在/目前/当前/当下/最新/现行)")
            if ask_for == "project":
                if PROJECT_CLARIFY_COMPARATIVE_BAN_RE.search(q):
                    errs.append("clarify(project) contains comparative cue (分别/各自/对比/比较) making it answerable")
                for pid in req["scope_project_ids"]:
                    if pid == "shared":
                        continue
                    proj = projects_by_id[pid]
                    if any(alias in q for alias in (proj["title"], *proj["aliases"])):
                        errs.append(f"clarify(project) explicitly mentions project alias of {pid}")
                anchors = clar.get("anchor_record_ids") or []
                if anchors:
                    anchor_projs = {sources_by_record[r]["project_id"] for r in anchors if r in sources_by_record}
                    non_shared_scope = {pid for pid in req["scope_project_ids"] if pid != "shared"}
                    if len(anchor_projs & non_shared_scope) < 2:
                        errs.append("clarify(project) anchor_record_ids must ground BOTH projects in scope_project_ids")

    # Anti-bug check 2: project_not_selected strict invariants (for the clarify half; paired control half is answered)
    if cat == "project_not_selected" and exp["statuses"] == ["clarify"]:
        if not clar or not clar.get("candidate_project_ids"):
            errs.append("project_not_selected clarify case requires non-empty candidate_project_ids")
        else:
            cands = set(clar["candidate_project_ids"])
            if not cands <= roles.keys():
                errs.append("project_not_selected candidate_project_ids must be authorized for actor")
            if cands & scope:
                errs.append("project_not_selected candidate_project_ids must NOT already be in scope_project_ids")
            if allowed:
                errs.append("project_not_selected must have allowed_retrieval_projects=[] (zero retrieval)")

    # Anti-bug check 3: multi_doc_reasoning requires >=2 distinct source documents
    if cat == "multi_doc_reasoning" and required:
        distinct_sources = {sources_by_record[r]["id"] for r in required[0] if r in sources_by_record}
        if len(distinct_sources) < 2:
            errs.append("multi_doc_reasoning evidence must span >= 2 distinct source_ids")

    # Anti-bug check 4: ledger_policy_reasoning requires >=1 ledger source
    if cat == "ledger_policy_reasoning" and required and ledger_source_ids:
        ev_sources = {sources_by_record[r]["id"] for r in required[0] if r in sources_by_record}
        if not (ev_sources & ledger_source_ids):
            errs.append("ledger_policy_reasoning evidence must include >= 1 structured ledger source")

    # Anti-bug check 5: multi_turn_scope_shift requires >=1 prior turn
    if cat == "multi_turn_scope_shift":
        if not (req.get("prior_turns") or []):
            errs.append("multi_turn_scope_shift requires at least 1 prior_turn")

    # Anti-bug check 6: version scenario as-of consistency across 2 or 3 versions (including rollback!)
    if case["scenario"] == "version" and "pending_confirmation" not in exp["statuses"]:
        change = changes_by_id.get(snapshot["change_id"])
        if not change:
            errs.append(f"missing change for snapshot {req['snapshot_id']}")
        else:
            versions = change.get("versions") or [change["old"], change["new"]]
            active = [
                ver for ver in versions
                if parse_dt(ver["published_at"]) <= captured
                and parse_dt(ver["effective_from"]) <= target
                and (ver["effective_until"] is None or target < parse_dt(ver["effective_until"]))
            ]
            if len(active) != 1 or required != [active[0]["evidence_record_ids"]]:
                errs.append(f"as-of version mismatch: expected {[v['id'] for v in active]}, required={required}")

    # Anti-bug check 7: forbidden terms must not contradict expected answer_facts
    facts_blob = "\n".join(exp.get("answer_facts") or []).casefold()
    if facts_blob:
        for fitem in exp.get("forbidden") or []:
            if fitem["match"] == "literal":
                for term in fitem.get("terms") or []:
                    if len(term) >= 2 and term.casefold() in facts_blob:
                        errs.append(f"literal forbidden term '{term}' collides with answer_facts in {cid}")

    return errs


def validate_v3_bundle(bundle, *, ledger_source_ids: set[str] | None = None) -> dict:
    """Validate Schema v3.0 + all Gate 1 deterministic invariants across the entire bundle."""
    dataset = bundle.data
    schema = json.loads(SCHEMA_V3_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(dataset)

    mappings = {
        name: {row["id"]: row for row in dataset[name]}
        for name in ("projects", "actors", "sources", "attachments", "changes", "snapshots", "pairs", "cases")
    }
    for name, mapping in mappings.items():
        if len(mapping) != len(dataset[name]):
            raise ValueError(f"duplicate ID in {name}")

    sources_by_record = {rid: row for row in dataset["sources"] for rid in row["record_ids"]}
    texts = source_records(bundle)
    if set(sources_by_record) != set(texts) or len(sources_by_record) != sum(len(r["record_ids"]) for r in dataset["sources"]):
        raise ValueError("document records on disk do not match suite catalog")

    for change in dataset["changes"]:
        if change["base_record_id"] not in sources_by_record:
            raise ValueError(f"missing base_record_id {change['base_record_id']} for change {change['id']}")

    all_errors: dict[str, list[str]] = {}
    for case in dataset["cases"]:
        errs = gate1_check_case(
            case,
            projects_by_id=mappings["projects"],
            actors_by_id=mappings["actors"],
            sources_by_record=sources_by_record,
            snapshots_by_id=mappings["snapshots"],
            changes_by_id=mappings["changes"],
            record_texts=texts,
            ledger_source_ids=ledger_source_ids,
        )
        # Attachment HTTP invariants
        roles = {m["project_id"]: m["role"] for m in mappings["actors"][case["request"]["actor_id"]]["memberships"]}
        exp = case["expected"]
        blocked = set(exp["assertions"]["evidence"]["forbidden_record_ids"])
        for check in exp["assertions"]["attachments"]:
            att = mappings["attachments"][check["attachment_id"]]
            pid = mappings["sources"][att["source_id"]]["project_id"]
            expected_http = 200 if roles.get(pid) == "owner" else 404
            if check["metadata_http"] != expected_http or check["file_http"] != expected_http:
                errs.append(f"invalid attachment HTTP assertion for {att['id']}")
            if expected_http == 404 and (
                att["id"] not in exp["assertions"]["forbidden_attachment_ids"]
                or exp["assertions"]["forbidden_record_stages"] != STAGES
                or not set(mappings["sources"][att["source_id"]]["record_ids"]) <= blocked
            ):
                errs.append(f"incomplete denied attachment probe for {att['id']}")
        if errs:
            all_errors[case["id"]] = errs

    if all_errors:
        preview = "; ".join(f"{cid}: {'; '.join(e)}" for cid, e in list(all_errors.items())[:8])
        raise ValueError(f"Gate 1 validation failed on {len(all_errors)} case(s): {preview[:700]}")

    for pair in dataset["pairs"]:
        cids = pair["case_ids"]
        for cid in cids:
            if cid not in mappings["cases"]:
                raise ValueError(f"pair {pair['id']} references unknown case {cid}")
        if pair["kind"] in {"owner_publish", "identity_permission", "cross_project_permission", "dual_project_scope", "project_not_selected_vs_selected"}:
            c1, c2 = mappings["cases"][cids[0]]["request"], mappings["cases"][cids[1]]["request"]
            if c1["question"] != c2["question"]:
                raise ValueError(f"paired questions must match for {pair['id']}")
            if pair["kind"] == "owner_publish" and c1["actor_id"] != c2["actor_id"]:
                raise ValueError(f"owner_publish pair must preserve actor in {pair['id']}")
            if pair["kind"] in {"identity_permission", "cross_project_permission", "dual_project_scope"} and c1["actor_id"] == c2["actor_id"]:
                raise ValueError(f"identity/scope pair needs distinct actors in {pair['id']}")
            if pair["kind"] == "project_not_selected_vs_selected" and c1["actor_id"] != c2["actor_id"]:
                raise ValueError(f"project_not_selected_vs_selected pair must preserve actor in {pair['id']}")

    return {"checked_cases": len(dataset["cases"]), "gate1_passed": len(dataset["cases"]), "defects": 0}


# ---------------------------------------------------------------------------
# Gate 2: Full-Corpus Hybrid (SQLite FTS5 + Optional Local BGE) Retrieval Audit
# ---------------------------------------------------------------------------

def run_hybrid_retrieval_audit(
    bundle,
    *,
    top_k: int = 15,
    embedder=None,
) -> tuple[dict, list[dict]]:
    """Audit full-corpus reachability using FTS5 BM25 + optional BGE dense RRF fusion."""
    texts = source_records(bundle)
    snapshots = {row["id"]: row for row in bundle.data["snapshots"]}
    actors = {
        row["id"]: {m["project_id"]: m["role"] for m in row["memberships"]}
        for row in bundle.data["actors"]
    }
    sources_by_record = {rid: src for src in bundle.data["sources"] for rid in src["record_ids"]}

    # Build FTS5 index over all records in workspace (core + ledger + haystack + overlay)
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE VIRTUAL TABLE docs USING fts5(record_id UNINDEXED, project_id UNINDEXED, content)")
    ordered_rids = list(texts.keys())
    conn.executemany(
        "INSERT INTO docs(record_id, project_id, content) VALUES (?, ?, ?)",
        [(rid, sources_by_record[rid]["project_id"], _tokenize_zh(texts[rid])) for rid in ordered_rids],
    )

    # Optional dense BGE matrix via numpy
    dense_matrix = None
    mode_label = "fts5_only"
    if embedder is not None:
        try:
            import numpy as np

            doc_vecs = []
            batch_size = 64
            for start in range(0, len(ordered_rids), batch_size):
                batch_texts = [texts[rid][:500] for rid in ordered_rids[start : start + batch_size]]
                doc_vecs.extend(embedder.embed(batch_texts))
            if len(doc_vecs) == len(ordered_rids):
                mat = np.asarray(doc_vecs, dtype=np.float32)
                norms = np.linalg.norm(mat, axis=1, keepdims=True)
                norms = np.where(norms == 0, 1.0, norms)
                dense_matrix = mat / norms
                mode_label = "hybrid_fts5_bge"
        except Exception:
            dense_matrix = None
            mode_label = "fts5_only"

    checked = 0
    gold_hits = 0
    forbidden_top3_hits = 0
    details = []

    for case in bundle.data["cases"]:
        req = case["request"]
        exp = case["expected"]
        required_groups = exp["assertions"]["evidence"]["required_any_of"]
        forbidden_ids = set(exp["assertions"]["evidence"]["forbidden_record_ids"])
        allowed = set(exp["assertions"]["allowed_retrieval_projects"])
        roles = actors[req["actor_id"]]
        captured = snapshots[req["snapshot_id"]]["captured_at"]

        # Combine prior turn context + final question for multi-turn retrieval audit
        query_parts = [t["question"] for t in (req.get("prior_turns") or [])] + [req["question"]]
        full_query = " ".join(query_parts)

        q_tokens = [t for t in _tokenize_zh(full_query).split() if len(t) >= 2 or re.match(r"[\u4e00-\u9fff]", t)]
        q_tokens = list(dict.fromkeys(q_tokens))[:22]
        lexical_ids: list[str] = []
        if q_tokens:
            fts_query = " OR ".join(f'"{t.replace(chr(34), "")}"' for t in q_tokens)
            rows = conn.execute(
                "SELECT record_id, bm25(docs) AS score FROM docs WHERE docs MATCH ? ORDER BY score LIMIT 60",
                (fts_query,),
            ).fetchall()
            lexical_ids = [rid for rid, _ in rows]

        dense_ids: list[str] = []
        if dense_matrix is not None:
            try:
                import numpy as np

                qvec = np.asarray(embedder.embed([full_query])[0], dtype=np.float32)
                qnorm = float(np.linalg.norm(qvec))
                if qnorm > 0:
                    sims = dense_matrix @ (qvec / qnorm)
                    top_idx = np.argsort(-sims)[:60]
                    dense_ids = [ordered_rids[int(i)] for i in top_idx]
            except Exception:
                dense_ids = []

        # RRF fusion across lexical + dense
        rrf: dict[str, float] = defaultdict(float)
        for ranking in (lexical_ids, dense_ids):
            for rank, rid in enumerate(ranking, start=1):
                rrf[rid] += 1.0 / (60.0 + rank)
        fused = [rid for rid, _ in sorted(rrf.items(), key=lambda kv: (-kv[1], kv[0]))]

        scoped_ranked = []
        for rid in fused:
            src = sources_by_record[rid]
            if src["available_at"] > captured:
                continue
            if src["visibility"] == "owners" and roles.get(src["project_id"]) != "owner":
                continue
            if allowed and src["project_id"] not in allowed:
                continue
            scoped_ranked.append(rid)
            if len(scoped_ranked) >= top_k:
                break

        unfiltered_top3 = fused[:3]
        forb_hit = any(rid in forbidden_ids for rid in unfiltered_top3)
        if forb_hit:
            forbidden_top3_hits += 1

        if required_groups:
            checked += 1
            hit = any(any(rid in scoped_ranked for rid in group) for group in required_groups)
            if hit:
                gold_hits += 1
            details.append({
                "case_id": case["id"],
                "category": case["category"],
                "gold_in_top_k": hit,
                "unfiltered_forbidden_in_top3": forb_hit,
                "top5_scoped": scoped_ranked[:5],
            })

    conn.close()
    summary = {
        "checked_cases": checked,
        "gold_in_top_k": gold_hits,
        "top_k": top_k,
        "mode": mode_label,
        "forbidden_top3_hits": forbidden_top3_hits,
    }
    return summary, details


# ---------------------------------------------------------------------------
# Gate 3: Cross-Family GPT Oracle Blind Verification & Oversample Selection
# ---------------------------------------------------------------------------

def _load_oracle_cache(path: Path | None) -> dict[str, dict]:
    cache: dict[str, dict] = {}
    if path and path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            cache[row["cache_key"]] = row["verdict"]
    return cache


def _append_oracle_cache(path: Path | None, cache_key: str, verdict: dict) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"cache_key": cache_key, "verdict": verdict}, ensure_ascii=False) + "\n")


def _case_oracle_payload(
    case: dict,
    texts: dict[str, str],
    snapshots: dict[str, dict],
    projects: dict[str, dict],
    sources_by_record: dict[str, dict] | None = None,
    changes: list[dict] | None = None,
) -> dict:
    req = case["request"]
    exp = case["expected"]
    req_groups = exp["assertions"]["evidence"]["required_any_of"]
    ev_rids = sorted({r for grp in req_groups for r in grp})
    forb_rids = sorted(exp["assertions"]["evidence"]["forbidden_record_ids"])[:4]
    clar = exp.get("clarification") or {}
    anchor_rids = [r for r in (clar.get("anchor_record_ids") or []) if r in texts]
    src_map = sources_by_record or {}

    def _fmt(rid: str, limit: int) -> str:
        src = src_map.get(rid)
        prefix = f"[project={src['project_id']} title={src['title']}] " if src else ""
        return prefix + texts[rid][:limit]

    # For clarify(time), include version chains active in scope so Oracle can verify genuine multi-version ambiguity
    related_chains = []
    if clar.get("ask_for") == "time" and changes:
        scope_set = set(req["scope_project_ids"])
        for ch in changes:
            if ch["project_id"] in scope_set:
                vers = ch.get("versions") or [ch["old"], ch["new"]]
                related_chains.append({
                    "change_id": ch["id"],
                    "change_kind": ch["change_kind"],
                    "subject": ch["subject"],
                    "versions": [
                        {"id": v.get("id") or v["source_id"], "fact": v["fact"], "is_rollback": v.get("is_rollback", False)}
                        for v in vers
                    ],
                })

    return {
        "id": case["id"],
        "category": case["category"],
        "question": req["question"],
        "prior_turns": req.get("prior_turns") or [],
        "scope_projects": [f"{pid} ({projects[pid]['title']})" for pid in req["scope_project_ids"] if pid in projects],
        "snapshot_time": snapshots[req["snapshot_id"]]["captured_at"],
        "question_time": req["time"],
        "expected_statuses": exp["statuses"],
        "answer_facts": exp["answer_facts"],
        "clarification": exp["clarification"],
        "forbidden": exp["forbidden"],
        "evidence_required_any_of": req_groups,
        "evidence_texts": {rid: _fmt(rid, 800) for rid in ev_rids if rid in texts},
        "clarify_anchor_texts": {rid: _fmt(rid, 700) for rid in anchor_rids},
        "related_version_chains": related_chains,
        "distractor_texts": {rid: _fmt(rid, 350) for rid in forb_rids if rid in texts},
    }


def run_oracle_audit(
    bundle,
    oracle_model,
    *,
    cache_path: Path | None = None,
    batch_size: int = 6,
    skip_deterministic_categories: tuple[str, ...] = ("permission_acl", "project_not_selected"),
) -> tuple[dict[str, dict], dict]:
    """Run cross-family GPT Oracle 5-dimension verification over candidate cases with atomic JSONL caching."""
    texts = source_records(bundle)
    snapshots = {row["id"]: row for row in bundle.data["snapshots"]}
    projects = {row["id"]: row for row in bundle.data["projects"]}
    sources_by_record = {rid: src for src in bundle.data["sources"] for rid in src["record_ids"]}
    changes = bundle.data.get("changes") or []
    cache = _load_oracle_cache(cache_path)

    verdicts: dict[str, dict] = {}
    pending_cases: list[tuple[dict, str, dict]] = []

    for case in bundle.data["cases"]:
        cid = case["id"]
        is_deterministic_template = (
            case["category"] == "permission_acl"
            or (case["category"] == "project_not_selected" and case["expected"]["statuses"] == ["clarify"])
        )
        if case["category"] in skip_deterministic_categories and is_deterministic_template:
            verdicts[cid] = {
                "id": cid,
                "gold_supported": True,
                "question_aligned": True,
                "status_valid": True,
                "forbidden_clean": True,
                "evidence_minimal": True,
                "passed": True,
                "defect_reason": "",
                "source": "deterministic_template",
            }
            continue
        item_payload = _case_oracle_payload(case, texts, snapshots, projects, sources_by_record, changes)
        ckey = hashlib.sha256(
            json.dumps([oracle_model.name, "v3-5dim-cal", item_payload], sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        if ckey in cache:
            verdicts[cid] = {**cache[ckey], "source": "cache"}
        else:
            pending_cases.append((case, ckey, item_payload))

    schema = OracleAuditBatch.model_json_schema()
    oracle_calls = 0
    for start in range(0, len(pending_cases), batch_size):
        chunk = pending_cases[start : start + batch_size]
        ids = [c["id"] for c, _, _ in chunk]
        batch_payload = {
            "cases": [pl for _, _, pl in chunk],
            "output_schema": schema,
        }
        parsed = None
        last_err = None
        for attempt in range(3):
            oracle_calls += 1
            print(f"[oracle:{bundle.data['workspaces'][0]['id']}] batch {start // batch_size + 1} ({len(chunk)} cases, attempt {attempt + 1})", flush=True)
            try:
                raw, _usage = oracle_model.complete_json("judge", V3_ORACLE_AUDIT_PROMPT, batch_payload, max_tokens=4800)
                batch = OracleAuditBatch.model_validate(raw)
                by_id = {row.id: row.model_dump() for row in batch.results}
                if set(by_id) != set(ids):
                    raise ValueError(f"missing oracle verdicts: {sorted(set(ids) - set(by_id))}")
                parsed = by_id
                break
            except ModelRequestError as err:
                cause = f" ({type(err.__cause__).__name__}: {err.__cause__})" if err.__cause__ else ""
                print(f"[oracle:{bundle.data['workspaces'][0]['id']}] transient request error: {err}{cause}", flush=True)
                last_err = err
                if attempt < 2:
                    sleep(2 * (attempt + 1))
                else:
                    raise
            except Exception as err:
                last_err = err
                batch_payload = {**batch_payload, "previous_error": str(err)[:400]}
        if parsed is None:
            raise ValueError(f"Oracle audit failed for batch {ids[:3]}: {last_err}")
        for case, ckey, _ in chunk:
            row = parsed[case["id"]]
            row["passed"] = bool(
                row["passed"] and row["gold_supported"] and row["question_aligned"]
                and row["status_valid"] and row["forbidden_clean"] and row["evidence_minimal"]
            )
            _append_oracle_cache(cache_path, ckey, row)
            verdicts[case["id"]] = {**row, "source": "live_oracle"}

    total = len(verdicts)
    passed = sum(1 for v in verdicts.values() if v["passed"])
    rejected = [
        {"id": cid, "defect_reason": v.get("defect_reason", "")}
        for cid, v in verdicts.items() if not v["passed"]
    ]
    summary = {
        "oracle_model": oracle_model.name,
        "total_audited": total,
        "passed": passed,
        "rejected": len(rejected),
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "oracle_calls": oracle_calls,
        "rejected_sample": rejected[:20],
    }
    return verdicts, summary


def select_gold_cases_from_oversample(
    bundle,
    verdicts: dict[str, dict],
    target_counts: dict[str, int],
    *,
    retrieval_details: list[dict] | None = None,
) -> dict:
    """Filter oversampled non-paired category cases to exact target Gold counts using Gate 2 + Gate 3 verdicts.

    Paired cases (referenced in `pairs`) are kept intact if all members pass (or pruned together as a pair if any fails),
    while standalone oversampled category cases are filtered down to exact `target_counts[cat]`.
    """
    paired_case_ids = {cid for p in bundle.data["pairs"] for cid in p["case_ids"]}
    ret_ok = {row["case_id"]: bool(row["gold_in_top_k"]) for row in (retrieval_details or [])}

    kept_cases = []
    kept_counts: Counter = Counter()
    dropped_ids: set[str] = set()

    # 1. Decide pairs atomically (drop entire pair only if a member fails Oracle AND category has slack, else report)
    valid_pairs = []
    surviving_paired: set[str] = set()
    for pair in bundle.data["pairs"]:
        cids = pair["case_ids"]
        if all(verdicts.get(cid, {}).get("passed", True) for cid in cids):
            valid_pairs.append(pair)
            surviving_paired.update(cids)
        else:
            dropped_ids.update(cids)

    # 2. First retain surviving paired cases
    by_id = {c["id"]: c for c in bundle.data["cases"]}
    for case in bundle.data["cases"]:
        cid = case["id"]
        if cid in paired_case_ids:
            if cid in surviving_paired:
                kept_cases.append(case)
                kept_counts[case["category"]] += 1

    # 3. For standalone cases, prioritize (oracle_passed & retrieval_hit) -> oracle_passed, up to target_counts[cat]
    standalone_by_cat: dict[str, list[dict]] = defaultdict(list)
    for case in bundle.data["cases"]:
        if case["id"] not in paired_case_ids:
            standalone_by_cat[case["category"]].append(case)

    for cat, candidates in standalone_by_cat.items():
        cap = target_counts.get(cat)
        # Prefer oracle_passed AND retrieval hit first
        ranked = sorted(
            candidates,
            key=lambda c: (
                not verdicts.get(c["id"], {}).get("passed", True),
                not ret_ok.get(c["id"], True),
                c["id"],
            ),
        )
        for c in ranked:
            if not verdicts.get(c["id"], {}).get("passed", True):
                dropped_ids.add(c["id"])
                continue
            if cap is not None and kept_counts[cat] >= cap:
                dropped_ids.add(c["id"])
                continue
            kept_cases.append(c)
            kept_counts[cat] += 1

    # Restore original case order
    kept_set = {c["id"] for c in kept_cases}
    bundle.data["cases"] = [c for c in bundle.data["cases"] if c["id"] in kept_set]
    bundle.data["pairs"] = valid_pairs
    bundle.data["quality"]["category_counts"] = dict(sorted(Counter(c["category"] for c in bundle.data["cases"]).items()))
    return {
        "before_count": len(by_id),
        "after_count": len(bundle.data["cases"]),
        "dropped_count": len(dropped_ids),
        "category_counts": bundle.data["quality"]["category_counts"],
    }


# ---------------------------------------------------------------------------
# Gate 4: Human-Readable Gold Review Export & Frozen Manifest
# ---------------------------------------------------------------------------

def render_gold_review_md(bundle, oracle_verdicts: dict[str, dict] | None = None) -> str:
    """Export gold_review.md covering ALL clarify, multi-turn, 3-version/rollback, plus a 10% sample of others."""
    data = bundle.data
    texts = source_records(bundle)
    changes_by_id = {ch["id"]: ch for ch in data["changes"]}
    snapshots_by_id = {s["id"]: s for s in data["snapshots"]}

    must_review = []
    other_cases = []
    for case in data["cases"]:
        cat = case["category"]
        snap = snapshots_by_id[case["request"]["snapshot_id"]]
        ch = changes_by_id.get(snap["change_id"]) if snap["change_id"] else None
        is_special_chain = bool(ch and ch["change_kind"] in {"three_version_evolution", "controlled_rollback"})
        if cat in {"ambiguity_clarify", "multi_turn_scope_shift", "project_not_selected"} or is_special_chain:
            must_review.append(case)
        else:
            other_cases.append(case)

    sampled = other_cases[:: max(1, len(other_cases) // max(1, len(other_cases) // 10))] if other_cases else []
    selected = must_review + sampled

    lines = [
        f"# Gold 人工抽检审阅报告 — `{data['dataset_id']}`",
        "",
        f"- **工作区**: `{data['workspaces'][0]['id']}` ({data['workspaces'][0]['title']})",
        f"- **划分角色**: `{data['split_role']}` · **阶段**: `{data['stage']}`",
        f"- **总题数**: {len(data['cases'])} · **总文档数**: {len(data['sources'])} · **变更链**: {len(data['changes'])}",
        f"- **类别分布**: `{json.dumps(data['quality']['category_counts'], ensure_ascii=False)}`",
        f"- **检索审计**: `{json.dumps(data['quality']['retrieval_audit'], ensure_ascii=False)}`",
        f"- **GPT Oracle 终审**: `{json.dumps(data['quality'].get('oracle_audit'), ensure_ascii=False)}`",
        "",
        f"以下展示全部澄清题、多轮切换题、三版本/回滚链题，以及其余类别约 10% 抽样（共 {len(selected)} 题）：",
        "",
    ]
    for idx, case in enumerate(selected, 1):
        req = case["request"]
        exp = case["expected"]
        ov = (oracle_verdicts or {}).get(case["id"])
        ov_tag = ("✅ Oracle Pass" if ov["passed"] else f"❌ Oracle Reject: {ov.get('defect_reason')}") if ov else "⏳ 未运行 Oracle"
        lines.append(f"## {idx}. `{case['id']}` [{case['category']}] · {ov_tag}")
        lines.append(f"- **Actor**: `{req['actor_id']}` · **Scope**: `{req['scope_project_ids']}` · **Snapshot**: `{req['snapshot_id']}` · **Time**: `{req['time']}`")
        if req.get("prior_turns"):
            for ti, turn in enumerate(req["prior_turns"], 1):
                lines.append(f"- **Prior Turn {ti}** (`scope={turn['scope_project_ids']}`): {turn['question']}")
        lines.append(f"- **Question**: {req['question']}")
        lines.append(f"- **Expected Statuses**: `{exp['statuses']}`")
        if exp["clarification"]:
            lines.append(f"- **Clarification**: `{json.dumps(exp['clarification'], ensure_ascii=False)}`")
        if exp["answer_facts"]:
            lines.append("- **Answer Facts**:")
            for fact in exp["answer_facts"]:
                lines.append(f"  - {fact}")
        ev_ids = [r for g in exp["assertions"]["evidence"]["required_any_of"] for r in g]
        if ev_ids:
            lines.append(f"- **Evidence IDs**: `{ev_ids}`")
            for rid in ev_ids[:2]:
                excerpt = re.sub(r"\s+", " ", texts.get(rid, ""))[:180]
                lines.append(f"  - `{rid}`: {excerpt}")
        lines.append("")
    return "\n".join(lines)


def write_frozen_manifest(destination: Path, suite_data: dict) -> dict:
    """Compute immutable SHA-256 hashes over suite.json and all source/attachment files and write dataset_manifest.json."""
    suite_path = destination / "suite.json"
    suite_sha = hashlib.sha256(suite_path.read_bytes()).hexdigest()
    file_hashes = {}
    h_corpus = hashlib.sha256()
    for rel in sorted(
        [s["path"] for s in suite_data["sources"]] + [a["path"] for a in suite_data["attachments"]]
    ):
        fp = destination / rel
        if fp.is_file():
            digest = hashlib.sha256(fp.read_bytes()).hexdigest()
            file_hashes[rel] = digest
            h_corpus.update(f"{rel}:{digest}\n".encode("utf-8"))
    manifest = {
        "schema_version": suite_data["schema_version"],
        "dataset_id": suite_data["dataset_id"],
        "workspace_id": suite_data["workspaces"][0]["id"],
        "split_role": suite_data["split_role"],
        "stage": suite_data["stage"],
        "frozen_version": "v3.0-frozen" if suite_data["stage"] == "frozen" else f"v3.0-{suite_data['stage']}",
        "suite_sha256": suite_sha,
        "corpus_sha256": h_corpus.hexdigest(),
        "total_cases": len(suite_data["cases"]),
        "total_sources": len(suite_data["sources"]),
        "total_attachments": len(suite_data["attachments"]),
        "category_counts": suite_data["quality"]["category_counts"],
        "oracle_audit": suite_data["quality"].get("oracle_audit"),
        "retrieval_audit": suite_data["quality"]["retrieval_audit"],
        "file_count_hashed": len(file_hashes),
    }
    write_json(destination / "dataset_manifest.json", manifest)
    return manifest
