"""Score projected spans against offline Dev labels and probe production retrieval."""

from collections import Counter
import json
from unicodedata import category

from harness.backend.store import SHARED_PROJECT


def ratio(numerator, denominator):
    return {"count": numerator, "total": denominator,
            "rate": round(numerator / denominator, 6) if denominator else None}


def _project_fact(row):
    return (row["classification"] == "fact" and len(row["project_ids"]) == 1
            and row["project_ids"][0] != SHARED_PROJECT)


def _positions(text, start, end):
    return {i for i in range(start, end) if text[i].isalnum() or category(text[i]).startswith("S")}


def _span(sample, origin):
    raw_start, raw_end = origin["char_start"], origin["char_end"]
    if not 0 <= raw_start < raw_end <= len(sample.content):
        raise ValueError("segment origin outside submitted container")
    record_id = origin["record_id"]
    if sample.spec.kind == "document":
        if record_id is not None:
            raise ValueError("unexpected record ID for a text document")
        return raw_start, raw_end
    if record_id not in sample.ranges:
        raise ValueError("unknown origin record ID")
    start, end = sample.ranges[record_id]
    original = sample.raw[start:end]
    row = json.loads(sample.content[raw_start:raw_end])
    lo, hi = origin["record_text_start"], origin["record_text_end"]
    if row["id"] != record_id or row["text"] != original or not 0 <= lo < hi <= len(original):
        raise ValueError("structured origin differs from frozen source")
    return start + lo, start + hi


def score_container(sample, segments, gold, project_names):
    """Align on the immutable text, counting each gold record once even when split."""
    records = {
        record_id: {
            "classification": gold[record_id].classification,
            "project_ids": gold[record_id].project_ids,
            "origin": [start, end], "observed_kinds": Counter(), "projection_ids": [],
            "correct_projection_ids": [], "wrong_project_projection_ids": [],
        }
        for record_id, (start, end) in sample.ranges.items()
    }
    record_positions = {key: _positions(sample.raw, *row["origin"]) for key, row in records.items()}
    covered = {key: set() for key in records}
    projections = {}
    for segment in segments:
        start, end = _span(sample, segment["origin"])
        positions = _positions(sample.raw, start, end)
        overlaps = {key: positions & indices for key, indices in record_positions.items()
                    if start < records[key]["origin"][1] and records[key]["origin"][0] < end}
        overlaps = {key: hit for key, hit in overlaps.items() if hit}
        for key in overlaps:
            records[key]["observed_kinds"][segment["kind"]] += 1
        source_id = segment["source_id"]
        if not source_id:
            continue
        projects = [project_names[p] for p in segment["project_ids"]]
        wrong = [key for key in overlaps if records[key]["project_ids"]
                 and not set(projects) <= set(records[key]["project_ids"])]
        off_target = [key for key in overlaps if records[key]["classification"] != "fact"
                      or len(records[key]["project_ids"]) != 1 or records[key]["project_ids"] != projects]
        correct = bool(overlaps) and not off_target and positions == set().union(*overlaps.values())
        projections[source_id] = {
            "segment_id": segment["id"], "project_ids": projects, "origin": [start, end],
            "record_ids": list(overlaps), "correct": correct, "wrong_project_record_ids": wrong,
            "non_fact_record_ids": [key for key in overlaps if records[key]["classification"] != "fact"],
        }
        for key, hit in overlaps.items():
            records[key]["projection_ids"].append(source_id)
            if correct:
                records[key]["correct_projection_ids"].append(source_id)
                covered[key].update(hit)
            if key in wrong:
                records[key]["wrong_project_projection_ids"].append(source_id)
    for key, row in records.items():
        row["correct_char_coverage"] = ratio(len(covered[key]), len(record_positions[key]))
    return {"records": records, "projections": projections}


def summarize(scored):
    records = [row for result in scored for row in result["records"].values()]
    projections = [row for result in scored for row in result["projections"].values()]
    facts = [row for row in records if _project_fact(row)]
    shared = [row for row in records if row["classification"] == "fact" and row["project_ids"] == [SHARED_PROJECT]]
    projected_facts = [row for row in facts if row["projection_ids"]]
    non_facts = {}
    for row in records:
        if row["classification"] == "fact":
            continue
        entry = non_facts.setdefault(row["classification"], {"records": 0, "projected": 0,
                                                              "observed_kinds": Counter()})
        entry["records"] += 1
        entry["projected"] += bool(row["projection_ids"])
        entry["observed_kinds"].update(row["observed_kinds"])
    return {
        "fact_attribution_accuracy": ratio(sum(row["projection_ids"] == row["correct_projection_ids"]
                                               for row in projected_facts), len(projected_facts)),
        "fact_record_recall": ratio(sum(bool(row["correct_projection_ids"]) for row in facts), len(facts)),
        "fact_char_coverage": ratio(sum(row["correct_char_coverage"]["count"] for row in facts),
                                    sum(row["correct_char_coverage"]["total"] for row in facts)),
        "projection_precision": ratio(sum(row["correct"] for row in projections), len(projections)),
        "cross_project_misprojection": ratio(sum(bool(row["wrong_project_record_ids"]) for row in projections),
                                              len(projections)),
        "shared_facts": {"records": len(shared), "projected_to_other_scope": sum(
            bool(row["wrong_project_projection_ids"]) for row in shared
        )},
        "non_fact": non_facts,
    }


def retrieval_probes(sample, scored, retriever, actor, project_ids, all_projections, *, limit=8):
    # One deterministic source-text probe per single-project fact, including missed projections.
    results = []
    for key, row in scored["records"].items():
        if not _project_fact(row):
            continue
        target, = row["project_ids"]
        start, end = row["origin"]
        query = sample.raw[start:end].strip()[:180]
        probes = []
        for project in sample.spec.project_ids:
            evidence, trace = retriever.search(actor, [project_ids[project]], query, limit=limit)
            stage_ids = {stage: {chunk.rsplit(":", 1)[0] for chunk in trace[stage]}
                         for stage in ("lexical_ids", "vector_ids", "evidence_ids")}
            returned = {item["source_id"] for item in evidence}
            stage_ids["evidence_ids"].update(returned)
            probes.append({
                "project_id": project, "positive": project == target,
                "has_correct_projection": bool(row["correct_projection_ids"]),
                "hit": bool(returned & set(row["correct_projection_ids"])) if project == target else None,
                "dense_candidates": len(trace["vector_ids"]), "degraded": trace["degraded"],
                "reranked": trace["reranked"], "evidence_ids": trace["evidence_ids"],
                "scope_errors": {
                    stage: sorted(source for source in sources
                                  if project not in all_projections.get(source, {}).get("project_ids", ()))
                    for stage, sources in stage_ids.items()
                },
                "wrong_project_content_stages": {
                    stage: sorted(source for source in sources
                                  if all_projections.get(source, {}).get("wrong_project_record_ids"))
                    for stage, sources in stage_ids.items()
                },
                "other_project_record_stages": {
                    stage: sorted(sources & set(row["projection_ids"])) if project != target else []
                    for stage, sources in stage_ids.items()
                },
            })
        results.append({"record_id": key, "probes": probes})
    return results
