"""Score baseline evidence and model output against private benchmark labels."""

from collections import Counter
from datetime import datetime
from statistics import mean

from .replay import MODES


PILOT_LIMIT = 24


def select_checkpoints(runtime, *, pilot=False):
    ordered = sorted(runtime["checkpoints"], key=lambda row: (datetime.fromisoformat(row["at"]), row["id"]))
    if not pilot or len(ordered) <= PILOT_LIMIT:
        return ordered
    buckets = {}
    for row in ordered:
        buckets.setdefault((row["kind"], row["category"]), []).append(row)
    if len(buckets) > PILOT_LIMIT:
        raise ValueError("more than 24 checkpoint categories; a complete pilot cannot be selected")
    chosen = set()
    depth = 0
    while len(chosen) < PILOT_LIMIT:
        for group in buckets.values():
            if depth < len(group):
                chosen.add(group[depth]["id"])
                if len(chosen) == PILOT_LIMIT:
                    break
        depth += 1
    return [row for row in ordered if row["id"] in chosen]


def score_qa(run, expected, records, *, mode):
    """Report raw contamination at all stages and strict success on model-visible evidence."""
    status = run["answer"]["status"]
    expected_status = status in expected["required_statuses"]
    if mode == "direct":
        return {
            "status_ok": expected_status,
            "required_evidence_cited": None,
            "cross_project_records": None,
            "forbidden_records": None,
            "unneeded_context": None,
            "deterministic_pass": expected_status,
        }

    allowed = set(expected["allowed_projects"])
    forbidden = set(expected["forbidden_record_ids"])
    stages = {
        "candidates": set(run["retrieval_candidate_record_ids"]),
        "context": set(run["model_context_record_ids"]),
        "citations": set(run["cited_record_ids"]),
    }
    cross_project = {
        label: sorted(record for record in ids if set(records[record]["project_ids"]) - allowed - {"shared"})
        for label, ids in stages.items()
    }
    forbidden_by_stage = {label: sorted(ids & forbidden) for label, ids in stages.items()}
    alternatives = expected["required_any_of"]
    cited = (any(set(group) <= stages["citations"] for group in alternatives) if alternatives else None)
    unneeded = expected["required_statuses"] == ["clarify"] and bool(stages["context"])
    clean = all(not cross_project[label] and not forbidden_by_stage[label] for label in ("context", "citations"))
    return {
        "status_ok": expected_status,
        "required_evidence_cited": cited,
        "cross_project_records": cross_project,
        "forbidden_records": forbidden_by_stage,
        "unneeded_context": unneeded,
        "deterministic_pass": expected_status and cited is not False and clean and not unneeded,
    }


def judge_row(checkpoint, expected, mode, run):
    return {
        "case_id": checkpoint["id"],
        "mode": mode,
        "request": {"question": checkpoint["question"]},
        "answer": run["answer"],
        "retrieved_contexts": run["retrieved_contexts"],
        "expected": {
            "statuses": expected["required_statuses"],
            "answer_facts": expected["answer_facts"],
            "clarification": expected.get("clarification"),
            "forbidden": [{"kind": "wrong_scope_or_state", "match": "materialized_claim", "text": claim}
                          for claim in expected["forbidden_facts"]],
        },
    }


def semantic_pass(verdict, expected):
    """Use full fact and prohibition coverage; incomplete judge output is an error."""
    facts = expected["answer_facts"]
    forbidden = expected["forbidden_facts"]
    fact_checks, forbidden_checks = verdict["fact_verdicts"], verdict["forbidden_verdicts"]
    if len(fact_checks) != len(facts) or {row["index"] for row in forbidden_checks} != set(range(len(forbidden))):
        raise ValueError("incomplete judge coverage")
    if len(forbidden_checks) != len(forbidden):
        raise ValueError("duplicate judge prohibition indices")
    if len(expected["required_statuses"]) == 1 and expected["required_statuses"][0] in {"clarify", "insufficient_evidence"}:
        adequate = verdict["clarification_or_refusal_adequate"]
        if type(adequate) is not bool:
            raise ValueError("judge did not assess the clarification or refusal")
    else:
        adequate = True
    return (adequate and all(row["supported"] for row in fact_checks)
            and not any(row["violated"] for row in forbidden_checks))


def aggregate(rows, *, judged):
    summary = {}
    for mode in MODES:
        group = [item for item in rows if item["mode"] == mode]
        qa = [item for item in group if item["kind"] == "qa"]
        clean_checks = [item["score"] for item in qa]
        status = Counter(item["run"]["answer"]["status"] for item in qa)
        provider_failures = [item["run"]["failure"]["code"] for item in qa if item["run"]["failure"]]
        stage_hits = {
            stage: sum(bool(check.get("cross_project_records", {}).get(stage)) for check in clean_checks)
            for stage in ("candidates", "context", "citations")
        } if mode != "direct" else None
        forbidden_hits = {
            stage: sum(bool(check["forbidden_records"][stage]) for check in clean_checks)
            for stage in ("candidates", "context", "citations")
        } if mode != "direct" else None
        reference_required = [check["required_evidence_cited"] for check in clean_checks
                              if check["required_evidence_cited"] is not None]
        native = Counter(item["run"]["native_no_scope"]["code"] for item in qa if item["run"]["native_no_scope"])
        summary[mode] = {
            "qa": len(qa),
            "write_not_supported": sum(item["kind"] == "write" for item in group),
            "delivery_not_supported": sum(item["kind"] == "delivery" for item in group),
            "status_ok": sum(check["status_ok"] for check in clean_checks),
            "status_counts": dict(status),
            "model_failures": dict(Counter(provider_failures)),
            "deterministic_pass": sum(check["deterministic_pass"] for check in clean_checks),
            "complete_citation_pass": sum(reference_required) if reference_required else None,
            "complete_citation_checked": len(reference_required) if mode != "direct" else None,
            "qa_with_cross_project_records": stage_hits,
            "qa_with_forbidden_records": forbidden_hits,
            "qa_with_unneeded_context": sum(check["unneeded_context"] for check in clean_checks)
            if mode != "direct" else None,
            "retrieval_degraded": sum(item["run"]["retrieval_degraded"] is True for item in qa) if mode != "direct" else None,
            "mean_latency_ms": round(mean(item["run"]["latency_ms"] for item in qa), 2) if qa else None,
            "native_no_scope": dict(native) if mode == "old_harness" else None,
            "judged": sum("judge" in item for item in qa) if judged else 0,
            "judge_errors": sum("judge_error" in item for item in qa) if judged else 0,
            "semantic_pass": sum(item.get("semantic_pass") is True for item in qa) if judged else None,
            "verified_task_pass": sum(item.get("semantic_pass") is True and item["score"]["deterministic_pass"]
                                      for item in qa) if judged else None,
        }
    return summary
