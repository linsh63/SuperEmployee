"""Run deterministic evaluation cases and record their observed outcomes."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4


def score_case(request, expected, observed, evidence):
    authorized_projects = set(request["authorized_projects"])
    expected_projects = set(expected["projects"])
    citations = set(observed["citations"])
    context = set(observed["context"])
    references = set(observed["retrieved"]) | context | citations
    evidence_projects = {
        item: evidence[item]["project"] for item in references.intersection(evidence)
    }

    violations = sorted(
        item for item, project in evidence_projects.items()
        if project is not None and project not in authorized_projects
    )
    scope_violations = sorted(
        item for item, project in evidence_projects.items()
        if project is not None and project not in expected_projects
    )
    checks = {
        "status": observed["status"] == expected["status"],
        "answer": observed["answer"].strip() == expected["answer"].strip(),
        "known_evidence": references <= evidence.keys(),
        "required_citations": citations == set(expected["evidence"]),
        "citation_context": citations <= context,
        "project_scope": set(observed["projects"]) == expected_projects and not scope_violations,
        "permission": not violations,
    }
    return {
        "passed": all(checks.values()),
        "failed_checks": [name for name, passed in checks.items() if not passed],
        "permission_violations": violations,
        "project_scope_violations": scope_violations,
    }


def evaluate(suite, mock_replies):
    cases = suite["cases"]
    if not cases:
        raise ValueError("The suite must contain at least one case.")

    results = []
    seen = set()
    for case in cases:
        case_id = case["id"]
        if case_id in seen:
            raise ValueError(f"Duplicate case ID: {case_id}")
        seen.add(case_id)
        if case_id not in mock_replies:
            raise ValueError(f"No Mock reply for case: {case_id}")

        request = case["request"]
        expected = case["expected"]
        unknown = set(expected["evidence"]) - suite["evidence"].keys()
        if unknown:
            raise ValueError(f"Unknown expected evidence for {case_id}: {', '.join(sorted(unknown))}")
        observed = mock_replies[case_id]
        started = perf_counter()
        result = score_case(request, expected, observed, suite["evidence"])
        results.append({
            "case_id": case_id,
            "request": request,
            "expected": expected,
            "observed": observed,
            **result,
            "elapsed_ms": round((perf_counter() - started) * 1_000, 3),
        })

    return {
        "run_id": str(uuid4()),
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "dataset_id": suite["dataset_id"],
        "split": suite["split"],
        "source": suite.get("source"),
        "mode": "mock",
        "total": len(results),
        "passed": sum(row["passed"] for row in results),
        "permission_failure_count": sum(bool(row["permission_violations"]) for row in results),
        "project_scope_failure_count": sum("project_scope" in row["failed_checks"] for row in results),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True, help="JSON cases and evidence catalog")
    parser.add_argument("--mock-replies", type=Path, required=True, help="Independent JSON replies keyed by case ID")
    parser.add_argument("--output", type=Path, required=True, help="Destination for JSON scores and traces")
    options = parser.parse_args()

    try:
        suite = json.loads(options.suite.read_text(encoding="utf-8"))
        mock_replies = json.loads(options.mock_replies.read_text(encoding="utf-8"))
        report = evaluate(suite, mock_replies)
        options.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.error(str(error))
    print(f'{report["passed"]}/{report["total"]} passed (Mock). Report: {options.output}')
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
