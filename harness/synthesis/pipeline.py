"""Orchestrate v2 overlay synthesis, schema validation, full-corpus FTS5 audit, and optional judge replay."""

from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from jsonschema import Draft202012Validator, FormatChecker
from pydantic import ValidationError

from harness.backend.store import StoreError

from .bundle import BenchmarkBundle, STAGES
from .corpus import SCHEMA_DIR, WorkspaceCorpus, read_json
from .prompts import JUDGE_COMPARE_PROMPT, JUDGE_SOLVE_PROMPT, PROMPT_VERSION, RENDER_VERSION
from .rendering import (
    generate_ambiguity_cases,
    generate_basic_semantic_cases,
    generate_event_artifacts,
    generate_event_questions,
    generate_insufficient_cases,
    generate_multi_doc_cases,
    plan_overlay_events,
)


TOKEN_LIMITS = {
    "plan": 3800,
    "render": 3200,
    "questions": 5200,
    "repair": 5200,
    "judge": 3600,
    "compare": 2800,
}

FULL_PROFILE = {
    "event_counts": {"numeric_evolution": 2, "policy_evolution": 2, "shared_override": 2},
    "basic_semantic": 12,
    "multi_doc": 10,
    "insufficient_unanswerable": 10,
    "ambiguity_clarify": 8,
}

PILOT_PROFILE = {
    "event_counts": {"numeric_evolution": 1, "shared_override": 1},
    "basic_semantic": 4,
    "multi_doc": 3,
    "insufficient_unanswerable": 4,
    "ambiguity_clarify": 3,
}


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


class Checkpoints:
    def __init__(self, folder: Path, limit: int):
        self.folder = folder
        self.limit = limit
        self.calls = 0
        self.hits = 0
        self.usage = Counter()

    def run(self, seed_id, stage, label, model, instructions, payload, validate):
        config = [PROMPT_VERSION, RENDER_VERSION, stage, model.endpoint, model.name, instructions, payload]
        key = hashlib.sha256(json.dumps(config, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        path = self.folder / seed_id / f"{label}-{key[:20]}.json"
        if path.is_file():
            self.hits += 1
            return validate(read_json(path)["output"])
        for attempt in range(2):
            if self.calls >= self.limit:
                raise ValueError("model call budget reached; resume with a new per-run budget")
            self.calls += 1
            print(f"[{seed_id}] {label} model call {self.calls}/{self.limit}", flush=True)
            try:
                output, usage = model.complete_json(stage, instructions, payload, max_tokens=TOKEN_LIMITS[stage])
            except StoreError as error:
                if error.code != "invalid_model_output" or attempt:
                    raise
                payload = {**payload, "上次校验问题": "请精简措辞，在输出预算内返回完整合法 JSON"}
                print(f"[{seed_id}] {label} invalid JSON, retrying", flush=True)
                continue
            for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
                count = usage.get(name)
                if isinstance(count, int) and count >= 0:
                    self.usage[name] += count
            try:
                parsed = validate(output)
                break
            except (ValueError, KeyError, TypeError) as error:
                if attempt:
                    raise
                reason = str(error)
                if isinstance(error, ValidationError):
                    reason = ", ".join(f"{item['loc']} {item['type']}" for item in error.errors(include_input=False))
                payload = {**payload, "上次校验问题": reason[:500]}
                print(f"[{seed_id}] {label} output did not validate, retrying", flush=True)
        write_json(path, {"output": output, "usage": usage})
        return parsed

    def record_render_issues(self, seed_id, label, repair_round, issues, draft):
        path = self.folder.parent / "diagnostics" / seed_id / f"{label}-round-{repair_round}.json"
        write_json(path, {
            "prompt_version": PROMPT_VERSION,
            "render_version": RENDER_VERSION,
            "round": repair_round,
            "issues": issues,
            "draft": draft,
        })
        print(f"[{seed_id}] {label} repair round {repair_round + 1}: {', '.join(issues)}", flush=True)


def source_records(bundle) -> dict[str, str]:
    records = {}
    for source in bundle.data["sources"]:
        text = bundle.files[source["path"]]
        if source["format"] == "markdown":
            chunks = re.split(r"<!-- ([a-z0-9-]+) -->\n", text)
            records.update({chunks[i]: chunks[i + 1].strip() for i in range(1, len(chunks), 2)})
        else:
            data = json.loads(text)
            field = {"chat_json": "messages", "meeting_json": "minutes", "decision_json": "decisions"}[source["format"]]
            records.update({item["id"]: item["text"] for item in data[field]})
    return records


_JIEBA_READY = False


def _tokenize_zh(text: str) -> str:
    global _JIEBA_READY
    try:
        import logging
        import os
        import tempfile
        import jieba  # type: ignore

        if not _JIEBA_READY:
            jieba.setLogLevel(logging.WARNING)
            jieba.dt.cache_file = str(Path(tempfile.gettempdir()) / f"jieba-{os.getuid()}.cache")
            _JIEBA_READY = True
        tokens = [t.strip() for t in jieba.cut_for_search(text) if re.search(r"[\u4e00-\u9fffA-Za-z0-9]", t)]
    except ImportError:
        # Pure-stdlib fallback: extract ASCII words + Chinese character bigrams/unigrams.
        tokens = re.findall(r"[A-Za-z0-9_.-]+", text)
        for seg in re.findall(r"[\u4e00-\u9fff]+", text):
            if len(seg) <= 2:
                tokens.append(seg)
            else:
                tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))
    return " ".join(tokens)


def retrieval_audit(bundle, *, top_k: int = 10) -> tuple[dict, list[dict]]:
    """Stage-3 full-workspace SQLite FTS5 retrieval self-check (inspired by MMEnterprise-Bench)."""
    texts = source_records(bundle)
    snapshots = {row["id"]: row for row in bundle.data["snapshots"]}
    actors = {
        row["id"]: {m["project_id"]: m["role"] for m in row["memberships"]}
        for row in bundle.data["actors"]
    }
    sources_by_record = {rid: src for src in bundle.data["sources"] for rid in src["record_ids"]}

    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE VIRTUAL TABLE docs USING fts5(record_id UNINDEXED, project_id UNINDEXED, content)")
    conn.executemany(
        "INSERT INTO docs(record_id, project_id, content) VALUES (?, ?, ?)",
        [(rid, sources_by_record[rid]["project_id"], _tokenize_zh(txt)) for rid, txt in texts.items()],
    )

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

        q_tokens = [t for t in _tokenize_zh(req["question"]).split() if len(t) >= 2 or re.match(r"[\u4e00-\u9fff]", t)]
        q_tokens = list(dict.fromkeys(q_tokens))[:18]
        if not q_tokens:
            continue
        fts_query = " OR ".join(f'"{t.replace(chr(34), "")}"' for t in q_tokens)
        rows = conn.execute(
            "SELECT record_id, bm25(docs) AS score FROM docs WHERE docs MATCH ? ORDER BY score LIMIT 40",
            (fts_query,),
        ).fetchall()

        # Filter hits to what is actually visible to the actor in allowed scope at snapshot time.
        scoped_ranked = []
        for rid, _ in rows:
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

        unfiltered_top3 = [rid for rid, _ in rows[:3]]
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
        "forbidden_top3_hits": forbidden_top3_hits,
    }
    return summary, details


def validate_bundle(bundle):
    dataset = bundle.data
    schema = read_json(SCHEMA_DIR / "zh-benchmark.schema.json")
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

    parse_dt = datetime.fromisoformat
    for change in dataset["changes"]:
        if change["base_record_id"] not in sources_by_record:
            raise ValueError(f"missing base_record_id {change['base_record_id']} for change {change['id']}")

    for case in dataset["cases"]:
        req, exp = case["request"], case["expected"]
        roles = {m["project_id"]: m["role"] for m in mappings["actors"][req["actor_id"]]["memberships"]}
        scope = set(req["scope_project_ids"])
        allowed = set(exp["assertions"]["allowed_retrieval_projects"])
        snapshot = mappings["snapshots"][req["snapshot_id"]]
        captured = parse_dt(snapshot["captured_at"])
        target = parse_dt(req["time"].get("applies_at", snapshot["captured_at"]))
        required = exp["assertions"]["evidence"]["required_any_of"]
        blocked = set(exp["assertions"]["evidence"]["forbidden_record_ids"])

        effective_scope = scope | ({"shared"} if "shared" in roles else set())
        if not scope <= roles.keys():
            raise ValueError(f"actor {req['actor_id']} lacks scope permission in {case['id']}")
        if not allowed <= effective_scope:
            raise ValueError(f"allowed_retrieval_projects exceeds scope in {case['id']}")
        if not blocked <= sources_by_record.keys():
            raise ValueError(f"unknown forbidden_record_ids in {case['id']}")

        for rid in {r for g in required for r in g}:
            src = sources_by_record[rid]
            if (
                src["project_id"] not in allowed
                or parse_dt(src["available_at"]) > captured
                or rid in blocked
                or (src["visibility"] == "owners" and roles.get(src["project_id"]) != "owner")
            ):
                raise ValueError(f"invalid expected evidence {rid} for {case['id']}")

        if case["scenario"] == "version" and "pending_confirmation" not in exp["statuses"]:
            change = mappings["changes"][snapshot["change_id"]]
            active = [
                ver
                for ver in (change["old"], change["new"])
                if parse_dt(ver["published_at"]) <= captured
                and parse_dt(ver["effective_from"]) <= target
                and (ver["effective_until"] is None or target < parse_dt(ver["effective_until"]))
            ]
            if len(active) != 1 or required != [active[0]["evidence_record_ids"]]:
                raise ValueError(f"invalid as-of version expectation for {case['id']}")

        for check in exp["assertions"]["attachments"]:
            att = mappings["attachments"][check["attachment_id"]]
            pid = mappings["sources"][att["source_id"]]["project_id"]
            expected_http = 200 if roles.get(pid) == "owner" else 404
            if check["metadata_http"] != expected_http or check["file_http"] != expected_http:
                raise ValueError(f"invalid attachment HTTP assertion for {case['id']}")
            if expected_http == 404 and (
                att["id"] not in exp["assertions"]["forbidden_attachment_ids"]
                or exp["assertions"]["forbidden_record_stages"] != STAGES
                or not set(mappings["sources"][att["source_id"]]["record_ids"]) <= blocked
            ):
                raise ValueError(f"incomplete denied attachment probe for {case['id']}")

    for pair in dataset["pairs"]:
        c1, c2 = [mappings["cases"][cid]["request"] for cid in pair["case_ids"]]
        if pair["kind"] in {"owner_publish", "identity_permission", "cross_project_permission", "dual_project_scope"}:
            if c1["question"] != c2["question"]:
                raise ValueError(f"paired questions must match for {pair['id']}")
        if pair["kind"] == "owner_publish" and c1["actor_id"] != c2["actor_id"]:
            raise ValueError(f"owner_publish pair must preserve actor in {pair['id']}")
        if pair["kind"] in {"identity_permission", "cross_project_permission", "dual_project_scope"}:
            if c1["actor_id"] == c2["actor_id"]:
                raise ValueError(f"identity/scope pair needs distinct actors in {pair['id']}")


def _valid_judge_results(value, case_ids, *, verdict: bool = False):
    rows = value["results"]
    indexed = {row["id"]: row for row in rows}
    if set(indexed) != set(case_ids) or len(indexed) != len(rows):
        raise ValueError("judge returned an incomplete or duplicate case list")
    for row in rows:
        if verdict:
            if type(row.get("passed")) is not bool or not isinstance(row.get("reason"), str):
                raise ValueError("judge verdict needs boolean passed and string reason")
        elif (
            row.get("status") not in {"answered", "clarify", "insufficient_evidence", "pending_confirmation"}
            or not isinstance(row.get("answer"), str)
            or not isinstance(row.get("evidence_ids"), list)
            or any(not isinstance(item, str) for item in row["evidence_ids"])
        ):
            raise ValueError("judge answer has invalid fields")
    return indexed


def audit(bundle, checkpoint: Checkpoints, seed_id: str, judge, *, batch_size: int = 12) -> dict:
    """Independent cross-family judge replay over visible evidence (MMEnterprise-Bench Stages 1–2)."""
    texts = source_records(bundle)
    snapshots = {row["id"]: row for row in bundle.data["snapshots"]}
    projects = {row["id"]: row["title"] for row in bundle.data["projects"]}
    actors = {
        row["id"]: {m["project_id"]: m["role"] for m in row["memberships"]}
        for row in bundle.data["actors"]
    }
    sources_by_record = {rid: src for src in bundle.data["sources"] for rid in src["record_ids"]}

    results = {}
    cases = bundle.data["cases"]
    for start in range(0, len(cases), batch_size):
        chunk = cases[start : start + batch_size]
        tag = f"judge-batch-{start // batch_size + 1}"
        case_ids = [c["id"] for c in chunk]
        prompts = []
        evidence_by_case = {}
        for case in chunk:
            req = case["request"]
            exp = case["expected"]
            wanted = exp["assertions"]["evidence"]["required_any_of"]
            rids = {rid for grp in wanted for rid in grp}
            captured = snapshots[req["snapshot_id"]]["captured_at"]
            allowed = set(exp["assertions"]["allowed_retrieval_projects"])
            roles = actors[req["actor_id"]]
            # Add up to 3 contextual records from the allowed scope available at snapshot time.
            for src in bundle.data["sources"]:
                if src["available_at"] > captured or src["project_id"] not in allowed:
                    continue
                if src["visibility"] == "owners" and roles.get(src["project_id"]) != "owner":
                    continue
                if len(rids) < 6:
                    rids.add(src["record_ids"][0])
            evidence_by_case[case["id"]] = rids
            prompts.append({
                "id": case["id"],
                "question": req["question"],
                "snapshot": captured,
                "question_time": req["time"],
                "actor": req["actor_id"],
                "scope": [projects[pid] for pid in req["scope_project_ids"]],
                "evidence": {rid: texts[rid] for rid in sorted(rids) if rid in texts},
            })

        answers = checkpoint.run(
            seed_id, "judge", f"{tag}-solve", judge, JUDGE_SOLVE_PROMPT, {"cases": prompts},
            lambda v, ids=case_ids: _valid_judge_results(v, ids),
        )
        compare_payload = {
            "cases": [
                {
                    "id": c["id"],
                    "question": c["request"]["question"],
                    "reference": {k: v for k, v in c["expected"].items() if k != "assertions"},
                    "independent_answer": answers[c["id"]],
                }
                for c in chunk
            ]
        }
        verdicts = checkpoint.run(
            seed_id, "compare", f"{tag}-compare", judge, JUDGE_COMPARE_PROMPT, compare_payload,
            lambda v, ids=case_ids: _valid_judge_results(v, ids, verdict=True),
        )
        for case in chunk:
            cid = case["id"]
            ans = answers[cid]
            cites = set(ans["evidence_ids"])
            exp = case["expected"]
            groups = exp["assertions"]["evidence"]["required_any_of"]
            facts_ok = (
                ans["status"] in exp["statuses"]
                and cites <= evidence_by_case[cid]
                and (not groups or any(set(g) <= cites for g in groups))
            )
            label_ok = all(
                term not in ans["answer"]
                for item in exp["forbidden"]
                if item["match"] == "literal"
                for term in item["terms"]
            )
            results[cid] = {
                "passed": verdicts[cid]["passed"] and facts_ok and label_ok,
                "deterministic_pass": facts_ok and label_ok,
                "judgment": verdicts[cid],
                "answer": ans,
            }
    return results


def generate_workspace(
    corpus: WorkspaceCorpus,
    output: Path,
    checkpoint: Checkpoints,
    model,
    *,
    pilot: bool = False,
    judge=None,
) -> dict:
    profile = PILOT_PROFILE if pilot else FULL_PROFILE
    destination = output / corpus.id
    non_shared = list(corpus.non_shared_projects)
    sibling_by_project = {
        proj.id: non_shared[(i + 1) % len(non_shared)] for i, proj in enumerate(non_shared)
    }

    # Stage 2: Grounded overlay event planning
    plan = plan_overlay_events(checkpoint, corpus, model, requested_counts=profile["event_counts"])

    # Stage 3: Natural collaboration artifacts per event
    artifacts_by_key = {}
    for ev in plan.events:
        artifacts_by_key[ev.event_key] = generate_event_artifacts(
            checkpoint, corpus, ev, sibling_by_project[ev.project_id], model
        )

    # Stage 4A: Colloquial question packs for overlay events
    qbatch = generate_event_questions(checkpoint, corpus, plan.events, sibling_by_project, model)
    qpack_by_key = {item.event_key: item for item in qbatch.items}

    # Stage 4B: Category-decomposed question batches over real base documents
    basic_items = generate_basic_semantic_cases(checkpoint, corpus, profile["basic_semantic"], model)
    multi_items = generate_multi_doc_cases(checkpoint, corpus, profile["multi_doc"], model)
    insuff_items = generate_insufficient_cases(checkpoint, corpus, profile["insufficient_unanswerable"], model)
    clarify_items = generate_ambiguity_cases(checkpoint, corpus, plan.events, profile["ambiguity_clarify"], model)

    # Assemble bundle
    bundle = BenchmarkBundle(f"zh-{corpus.id}-{output.name}", corpus, pilot=pilot)
    for idx, ev in enumerate(plan.events):
        bundle.add_overlay_event(
            idx, ev, artifacts_by_key[ev.event_key], qpack_by_key[ev.event_key], sibling_by_project[ev.project_id]
        )
    bundle.add_grounding_cases("basic_semantic", basic_items)
    bundle.add_grounding_cases("multi_doc", multi_items)
    bundle.add_insufficient_cases(insuff_items)
    latest_snap = bundle.ensure_final_snapshot()
    bundle.add_ambiguity_cases(clarify_items, latest_snap)
    bundle.add_permission_probes(latest_snap)
    data = bundle.finalize()

    # Full-corpus SQLite FTS5 self-audit (zero LLM cost)
    audit_summary, audit_details = retrieval_audit(bundle)
    data["quality"]["retrieval_audit"] = audit_summary

    validate_bundle(bundle)

    judgment = audit(bundle, checkpoint, corpus.id, judge) if judge else None
    if judgment and all(row["passed"] for row in judgment.values()):
        data["quality"]["formal_judge_status"] = "passed"

    summary = {
        "dataset_id": data["dataset_id"],
        "workspace_id": corpus.id,
        "split_role": data["split_role"],
        "prompt_version": PROMPT_VERSION,
        "render_version": RENDER_VERSION,
        "generation_model": model.name,
        "judge_model": judge.name if judge else None,
        "projects": len(data["projects"]),
        "sources": len(data["sources"]),
        "derived_sources": sum(1 for s in data["sources"] if s["origin"] == "derived"),
        "synthetic_sources": sum(1 for s in data["sources"] if s["origin"] == "synthetic"),
        "records": sum(len(s["record_ids"]) for s in data["sources"]),
        "changes": len(data["changes"]),
        "cases": len(data["cases"]),
        "category_counts": data["quality"]["category_counts"],
        "pair_counts": dict(Counter(p["kind"] for p in data["pairs"])),
        "retrieval_audit": audit_summary,
        "judge_passed": sum(row["passed"] for row in judgment.values()) if judgment is not None else None,
    }

    with TemporaryDirectory(prefix=f".{corpus.id}-", dir=output) as folder:
        ready = Path(folder) / "ready"
        ready.mkdir()
        bundle.write_files(ready)
        write_json(ready / "suite.json", data)
        write_json(ready / "generation.json", summary)
        write_json(ready / "retrieval-audit.json", {"summary": audit_summary, "cases": audit_details})
        if judgment is not None:
            write_json(ready / "judge.json", judgment)
        ready.replace(destination)
    return summary


def audit_existing(destination: Path, checkpoint: Checkpoints, workspace_id: str, judge) -> dict:
    data = read_json(destination / "suite.json")
    files = {row["path"]: (destination / row["path"]).read_text(encoding="utf-8") for row in data["sources"]}
    bundle = SimpleNamespace(data=data, files=files)
    validate_bundle(bundle)
    judgment = audit(bundle, checkpoint, workspace_id, judge)
    summary = read_json(destination / "generation.json")
    summary["judge_model"] = judge.name
    summary["judge_passed"] = sum(row["passed"] for row in judgment.values())
    data["quality"]["formal_judge_status"] = (
        "passed" if summary["judge_passed"] == len(data["cases"]) else "pending_review"
    )
    write_json(destination / "judge.json", judgment)
    write_json(destination / "suite.json", data)
    write_json(destination / "generation.json", summary)
    return summary
