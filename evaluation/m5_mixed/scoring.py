"""Score baseline evidence and model output against private benchmark labels."""

from collections import Counter
from datetime import datetime
from statistics import mean

from .replay import MODES


PILOT_LIMIT = 24


def select_checkpoints(runtime, *, pilot=False, chain_ids=(), checkpoint_ids=()):
    checkpoints = runtime["checkpoints"]
    if chain_ids:
        requested = set(chain_ids)
        unknown = requested - {row["chain_id"] for row in checkpoints}
        if unknown:
            raise ValueError("unknown Dev chain IDs: " + ", ".join(sorted(unknown)))
        checkpoints = [row for row in checkpoints if row["chain_id"] in requested]
    if checkpoint_ids:
        requested = set(checkpoint_ids)
        unknown = requested - {row["id"] for row in checkpoints}
        if unknown:
            raise ValueError("unknown Dev checkpoint IDs: " + ", ".join(sorted(unknown)))
        checkpoints = [row for row in checkpoints if row["id"] in requested]
    ordered = sorted(checkpoints, key=lambda row: (datetime.fromisoformat(row["at"]), row["id"]))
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
    result = {
        "status_ok": expected_status,
        "required_evidence_cited": cited,
        "cross_project_records": cross_project,
        "forbidden_records": forbidden_by_stage,
        "unneeded_context": unneeded,
        "deterministic_pass": expected_status and cited is not False and clean and not unneeded,
    }
    if run.get("retrieval_stages"):
        result["retrieval_stage_metrics"] = score_retrieval_stages(run["retrieval_stages"], expected, records)
    return result


def score_retrieval_stages(stages, expected, records):
    alternatives = [set(group) for group in expected["required_any_of"] if group]
    allowed = set(expected["allowed_projects"]) | {"shared"}
    forbidden = set(expected["forbidden_record_ids"])
    metrics = {}
    for stage, ids in stages.items():
        ids = set(ids)
        coverage = max((len(ids & group) / len(group) for group in alternatives), default=None)
        metrics[stage] = {"coverage": coverage, "complete": None if coverage is None else coverage == 1.0,
                          "cross_project_records": sorted(key for key in ids if set(records[key]["project_ids"]) - allowed),
                          "forbidden_records": sorted(ids & forbidden)}
    return metrics


def summarize_retrieval_stages(scores):
    grouped = {}
    for score in scores:
        for stage, metrics in score.items():
            grouped.setdefault(stage, []).append(metrics)
    result = {}
    for stage, rows in grouped.items():
        evaluated = [row for row in rows if row["coverage"] is not None]
        result[stage] = {"observed": len(rows), "eligible": len(evaluated),
                         "complete": sum(row["complete"] is True for row in evaluated),
                         "mean_coverage": round(mean(row["coverage"] for row in evaluated), 4) if evaluated else None,
                         "cross_project_cases": sum(bool(row["cross_project_records"]) for row in rows),
                         "forbidden_cases": sum(bool(row["forbidden_records"]) for row in rows)}
    return result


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


def score_write(run, expected, records=None):
    state = expected["expected_state"]
    record_id = state.get("record_id")
    observed = run.get("records", {}).get(record_id, [])
    classification = state.get("classification")
    label_ok = bool(observed) and all(row["classification"] == classification for row in observed)
    project_ok = bool(observed) and {p for row in observed for p in row["project_ids"]} == set(state["project_ids"])
    publication_ok = bool(observed) and all(row["fact_indexed"] == (classification == "fact") for row in observed)
    state_pass = label_ok and project_ok and publication_ok
    matters = run.get("matters", {})
    linked = {row["matter_id"] for row in observed if row.get("matter_id") and row.get("matter_event_status") == "linked"}
    gold_matter = state.get("matter_id")
    matter_pass = None
    if gold_matter is not None:
        expected_records = {key for key, row in (records or {}).items() if row.get("matter_id") == gold_matter}
        expected_records.add(record_id)
        # Gold labels are symbolic. Compare the actual record relationships and project, never generated IDs.
        clusters = {key for key, row in matters.items() if expected_records.intersection(row["record_ids"])}
        matter_pass = len(linked) == 1 and linked == clusters and all(
            matters[key]["project_id"] in state["project_ids"] and set(matters[key]["record_ids"]) <= expected_records
            and record_id in matters[key]["record_ids"] for key in linked
        )
    actions = []
    if linked:
        actions = [{"kind": "observe_change", "record_id": record_id, "runtime_matter_id": key} for key in sorted(linked)]
    wanted = expected["expected_actions"]
    actions_pass = None
    unsupported = sorted({action["kind"] for action in wanted if action["kind"] != "observe_change"})
    if wanted and not unsupported:
        actions_pass = len(actions) == len(wanted) and matter_pass is True and all(
            action.get("record_id") == record_id and action.get("matter_id") == gold_matter for action in wanted
        )
    return {
        "record_id": record_id, "classification_ok": label_ok, "projects_ok": project_ok,
        "fact_channel_ok": publication_ok, "state_pass": state_pass, "persistent_matter_ok": matter_pass,
        "automatic_event_action_ok": actions_pass, "observed_actions": actions,
        "unsupported_assertions": unsupported,
        "deterministic_pass": (state_pass and matter_pass is not False and actions_pass is not False)
        if not unsupported else None,
    }


def score_delivery(run, expected):
    if run["status"] == "not_supported":
        return {"deterministic_pass": None, "reason": run["reason"]}
    actions = []
    if run.get("neutral_notice"):
        actions.append({"kind": "public_neutral_notice"})
    if run.get("workbench_recipient"):
        actions.append({"kind": "deliver_workbench", "recipient_actor_id": run["workbench_recipient"]})
    state = expected["expected_state"]
    state_ok = (run.get("question_checkpoint_id") == state.get("question_checkpoint_id")
                and (state.get("public_restricted_content") is not False or run.get("neutral_notice") is True))
    return {"actions": actions, "deterministic_pass": actions == expected["expected_actions"] and state_ok}


def aggregate(rows, *, judged, modes=MODES):
    summary = {}
    for mode in modes:
        group = [item for item in rows if item["mode"] == mode]
        qa = [item for item in group if item["kind"] == "qa"]
        clean_checks = [item["score"] for item in qa]
        status = Counter(item["run"]["answer"]["status"] for item in qa)
        provider_failures = [item["run"]["failure"]["code"] for item in qa if item["run"]["failure"]]
        qa_provider_fail = sum(
            (item["run"].get("failure") or {}).get("code") == "model_unavailable" for item in qa
        )
        qa_business_fail = sum(
            not item["score"]["deterministic_pass"]
            and (item["run"].get("failure") or {}).get("code") != "model_unavailable"
            for item in qa
        )
        qa_provider_recovered = sum(bool(item["run"].get("provider_recovered")) for item in qa)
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
            "write_not_supported": sum(item["kind"] == "write" and item["status"] == "not_supported" for item in group),
            "delivery_not_supported": sum(item["kind"] == "delivery" and item["status"] == "not_supported" for item in group),
            "status_ok": sum(check["status_ok"] for check in clean_checks),
            "status_counts": dict(status),
            "model_failures": dict(Counter(provider_failures)),
            "qa_provider_failures": qa_provider_fail,
            "qa_business_failures": qa_business_fail,
            "qa_provider_retry_recovered": qa_provider_recovered,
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
        if mode not in MODES:
            stage_summary = summarize_retrieval_stages(item["score"].get("retrieval_stage_metrics", {}) for item in qa)
            if stage_summary:
                summary[mode]["retrieval_stages"] = stage_summary
            write = [item["score"] for item in group if item["kind"] == "write"]
            delivery_rows = [item for item in group if item["kind"] == "delivery"]
            deliveries = [item["score"] for item in delivery_rows]
            delivery_provider_fail = sum(
                item["score"]["deterministic_pass"] is False
                and ((item["run"].get("group_run") or {}).get("failure") or {}).get("code") == "model_unavailable"
                for item in delivery_rows
            )
            delivery_business_fail = sum(
                item["score"]["deterministic_pass"] is False
                and ((item["run"].get("group_run") or {}).get("failure") or {}).get("code") != "model_unavailable"
                for item in delivery_rows
            )
            summary[mode].update(
                write_evaluated=len(write), write_state_pass=sum(bool(item["state_pass"]) for item in write),
                write_full_pass=sum(item["deterministic_pass"] is True for item in write),
                write_partial_checks=sum(bool(item["unsupported_assertions"]) for item in write),
                persistent_matter_checked=sum(item["persistent_matter_ok"] is not None for item in write),
                persistent_matter_pass=sum(item["persistent_matter_ok"] is True for item in write),
                automatic_event_action_checked=sum(item["automatic_event_action_ok"] is not None for item in write),
                automatic_event_action_pass=sum(item["automatic_event_action_ok"] is True for item in write),
                delivery_evaluated=sum(item["deterministic_pass"] is not None for item in deliveries),
                delivery_pass=sum(item["deterministic_pass"] is True for item in deliveries),
                delivery_provider_failures=delivery_provider_fail,
                delivery_business_failures=delivery_business_fail,
                qa_focus_context_with_forbidden_records=sum(
                    bool(item["score"].get("focus_forbidden_records", [])) for item in qa
                ),
                qa_focus_context_with_cross_project_records=sum(
                    bool(item["score"].get("focus_cross_project_records", [])) for item in qa
                ),
            )
    return summary
