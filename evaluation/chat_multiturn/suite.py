"""Build data-driven multi-turn Chat scenarios from a frozen v3 enterprise suite."""

from __future__ import annotations

from collections import defaultdict
import re


def _bigrams(text: str) -> set[str]:
    compact = "".join(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]+", text or ""))
    return {compact[i:i + 2] for i in range(len(compact) - 1)}


BUCKETS = (
    "coreference_followup",
    "scope_shift",
    "clarify_slot_resume",
    "chitchat_preserves_state",
    "insufficient_followup",
    "revocation_rollback",
    "long_conversation_compaction",
)


def _target_projects(case: dict) -> list[str]:
    allowed = case.get("expected", {}).get("assertions", {}).get("allowed_retrieval_projects") or []
    return [pid for pid in allowed if pid != "shared"]


def _turn_expectation(
    *,
    statuses: list[str],
    allowed_projects: list[str] | None = None,
    required_any_of: list[list[str]] | None = None,
    forbidden_record_ids: list[str] | None = None,
    expected_phase: str | None = None,
    expected_active_projects: list[str] | None = None,
    expect_pending_kind: str | None = None,
    expect_no_pending: bool = False,
    expect_zero_retrieval: bool = False,
    expect_bypass_tasks: list[str] | None = None,
    forbidden_projects: list[str] | None = None,
    required_cited_projects: list[str] | None = None,
    answer_facts: list[str] | None = None,
    forbidden_facts: list[dict] | None = None,
) -> dict:
    return {
        "statuses": list(statuses),
        "allowed_projects": list(allowed_projects) if allowed_projects is not None else None,
        "required_any_of": [list(group) for group in required_any_of] if required_any_of else [],
        "forbidden_record_ids": list(forbidden_record_ids) if forbidden_record_ids else [],
        "expected_phase": expected_phase,
        "expected_active_projects": list(expected_active_projects) if expected_active_projects is not None else None,
        "expect_pending_kind": expect_pending_kind,
        "expect_no_pending": expect_no_pending,
        "expect_zero_retrieval": expect_zero_retrieval,
        "expect_bypass_tasks": list(expect_bypass_tasks) if expect_bypass_tasks else [],
        "forbidden_projects": list(forbidden_projects) if forbidden_projects else [],
        "required_cited_projects": list(required_cited_projects) if required_cited_projects else [],
        "answer_facts": list(answer_facts) if answer_facts else [],
        "forbidden_facts": list(forbidden_facts) if forbidden_facts else [],
    }


def _case_expected_final(case: dict) -> dict:
    exp = case["expected"]
    evidence = exp.get("assertions", {}).get("evidence", {})
    allowed = exp.get("assertions", {}).get("allowed_retrieval_projects") or []
    targets = _target_projects(case)
    return _turn_expectation(
        statuses=exp["statuses"],
        allowed_projects=allowed,
        required_any_of=evidence.get("required_any_of") or [],
        forbidden_record_ids=evidence.get("forbidden_record_ids") or [],
        expected_phase="grounded" if "answered" in exp["statuses"] else None,
        expected_active_projects=targets if len(targets) == 1 else None,
        answer_facts=exp.get("answer_facts") or [],
        forbidden_facts=exp.get("forbidden") or [],
    )


def build_chat_multiturn_suite(suite: dict, *, buckets: tuple[str, ...] | None = None) -> list[dict]:
    """Deterministically derive multi-turn no-scope Chat conversations from a v3 suite."""
    selected_buckets = set(buckets) if buckets else set(BUCKETS)
    unknown = selected_buckets - set(BUCKETS)
    if unknown:
        raise ValueError("unknown buckets: " + ", ".join(sorted(unknown)))

    projects_by_id = {p["id"]: p for p in suite["projects"]}
    cases = suite["cases"]

    coref_cases = [
        c for c in cases
        if c["category"] == "multi_turn_scope_shift"
        and c["id"].startswith("multiturn-coreference-followup-")
        and c["request"].get("prior_turns")
    ]
    shift_groups = {
        prefix: [
            c for c in cases
            if c["category"] == "multi_turn_scope_shift"
            and c["id"].startswith(prefix)
            and c["request"].get("prior_turns")
        ]
        for prefix in ("multiturn-scope-switch-", "multiturn-scope-add-", "multiturn-scope-narrow-")
    }
    insufficient_by_project_snap: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for c in cases:
        if c["category"] == "insufficient_unanswerable":
            scope = c["request"].get("scope_project_ids") or []
            if len(scope) == 1 and scope[0] != "shared":
                insufficient_by_project_snap[(scope[0], c["request"]["snapshot_id"])].append(c)

    clarify_project_cases = [
        c for c in cases
        if c["category"] == "ambiguity_clarify"
        and (c["expected"].get("clarification") or {}).get("ask_for") == "project"
        and len((c["expected"].get("clarification") or {}).get("candidate_project_ids") or []) >= 2
    ]

    scenarios: list[dict] = []

    # 1. Coreference follow-up (6 real cases): Turn 1 establishes scope; Turn 2 omits project name.
    if "coreference_followup" in selected_buckets:
        for case in coref_cases[:6]:
            prior = case["request"]["prior_turns"][0]
            prior_targets = [p for p in prior["scope_project_ids"] if p != "shared"]
            scenarios.append({
                "id": f"chat-{case['id']}",
                "bucket": "coreference_followup",
                "source_case_id": case["id"],
                "actor_id": case["request"]["actor_id"],
                "snapshot_id": case["request"]["snapshot_id"],
                "turns": [
                    {
                        "question": prior["question"],
                        "expect": _turn_expectation(
                            statuses=["answered"],
                            allowed_projects=[*prior_targets, "shared"],
                            expected_phase="grounded",
                            expected_active_projects=prior_targets if len(prior_targets) == 1 else None,
                        ),
                    },
                    {
                        "question": case["request"]["question"],
                        "judge": True,
                        "expect": _case_expected_final(case),
                    },
                ],
            })

    # 2. Scope shift (switch / add / narrow): 2 of each prefix (6 total).
    if "scope_shift" in selected_buckets:
        picked = [c for group in shift_groups.values() for c in group[:2]]
        for case in picked:
            prior = case["request"]["prior_turns"][0]
            prior_targets = [p for p in prior["scope_project_ids"] if p != "shared"]
            scenarios.append({
                "id": f"chat-{case['id']}",
                "bucket": "scope_shift",
                "source_case_id": case["id"],
                "actor_id": case["request"]["actor_id"],
                "snapshot_id": case["request"]["snapshot_id"],
                "turns": [
                    {
                        "question": prior["question"],
                        "expect": _turn_expectation(
                            statuses=["answered"],
                            allowed_projects=[*prior_targets, "shared"],
                            expected_phase="grounded",
                        ),
                    },
                    {
                        "question": case["request"]["question"],
                        "judge": True,
                        "expect": _case_expected_final(case),
                    },
                ],
            })

    # 3. Clarify slot resume (single-project deterministic bypass, multi-project compare bypass, cancellation).
    if "clarify_slot_resume" in selected_buckets and clarify_project_cases:
        clar_case = clarify_project_cases[0]
        cands = (clar_case["expected"].get("clarification") or {}).get("candidate_project_ids") or []
        p1, p2 = cands[0], cands[1]
        t1, t2 = projects_by_id[p1]["title"], projects_by_id[p2]["title"]
        q1 = clar_case["request"]["question"]
        snap = clar_case["request"]["snapshot_id"]
        actor = clar_case["request"]["actor_id"]

        scenarios.append({
            "id": f"chat-{clar_case['id']}-slot-single",
            "bucket": "clarify_slot_resume",
            "source_case_id": clar_case["id"],
            "actor_id": actor,
            "snapshot_id": snap,
            "turns": [
                {
                    "question": q1,
                    "expect": _turn_expectation(
                        statuses=["clarify"],
                        expect_pending_kind="project_scope",
                    ),
                },
                {
                    "question": t1,
                    "expect": _turn_expectation(
                        statuses=["answered"],
                        allowed_projects=[p1, "shared"],
                        expected_phase="grounded",
                        expected_active_projects=[p1],
                        expect_no_pending=True,
                        expect_bypass_tasks=["classify_request", "contextualize_question"],
                        required_cited_projects=[p1],
                    ),
                },
            ],
        })

        scenarios.append({
            "id": f"chat-{clar_case['id']}-slot-multi-compare",
            "bucket": "clarify_slot_resume",
            "source_case_id": clar_case["id"],
            "actor_id": actor,
            "snapshot_id": snap,
            "turns": [
                {
                    "question": q1,
                    "expect": _turn_expectation(
                        statuses=["clarify"],
                        expect_pending_kind="project_scope",
                    ),
                },
                {
                    "question": f"对比 {t1} 和 {t2}",
                    "expect": _turn_expectation(
                        statuses=["answered"],
                        allowed_projects=[p1, p2, "shared"],
                        expected_phase="grounded",
                        expected_active_projects=[p1, p2],
                        expect_no_pending=True,
                        expect_bypass_tasks=["classify_request", "contextualize_question"],
                        required_cited_projects=[p1, p2],
                    ),
                },
            ],
        })

        scenarios.append({
            "id": f"chat-{clar_case['id']}-slot-cancel",
            "bucket": "clarify_slot_resume",
            "source_case_id": clar_case["id"],
            "actor_id": actor,
            "snapshot_id": snap,
            "turns": [
                {
                    "question": q1,
                    "expect": _turn_expectation(
                        statuses=["clarify"],
                        expect_pending_kind="project_scope",
                    ),
                },
                {
                    "question": "算了，先不查了",
                    "expect": _turn_expectation(
                        statuses=["conversational"],
                        expect_no_pending=True,
                        expect_zero_retrieval=True,
                    ),
                },
            ],
        })

    # 4. Chitchat in the middle preserves grounded active_scope for elliptical Turn 3.
    if "chitchat_preserves_state" in selected_buckets:
        for case in coref_cases[-2:]:
            prior = case["request"]["prior_turns"][0]
            prior_targets = [p for p in prior["scope_project_ids"] if p != "shared"]
            scenarios.append({
                "id": f"chat-chitchat-{case['id']}",
                "bucket": "chitchat_preserves_state",
                "source_case_id": case["id"],
                "actor_id": case["request"]["actor_id"],
                "snapshot_id": case["request"]["snapshot_id"],
                "turns": [
                    {
                        "question": prior["question"],
                        "expect": _turn_expectation(
                            statuses=["answered"],
                            allowed_projects=[*prior_targets, "shared"],
                            expected_phase="grounded",
                            expected_active_projects=prior_targets if len(prior_targets) == 1 else None,
                        ),
                    },
                    {
                        "question": "好的谢谢，我知道了。",
                        "expect": _turn_expectation(
                            statuses=["conversational"],
                            expected_phase="grounded",
                            expected_active_projects=prior_targets if len(prior_targets) == 1 else None,
                            expect_zero_retrieval=True,
                        ),
                    },
                    {
                        "question": case["request"]["question"],
                        "judge": True,
                        "expect": _case_expected_final(case),
                    },
                ],
            })

    # 5. Insufficient-evidence Turn 1 -> elliptical Turn 2 follow-up (tests S2 non-answered carryover).
    if "insufficient_followup" in selected_buckets:
        candidates = []
        for case in coref_cases:
            targets = _target_projects(case)
            if len(targets) != 1:
                continue
            target = targets[0]
            snap = case["request"]["snapshot_id"]
            insuff_list = insufficient_by_project_snap.get((target, snap)) or []
            if not insuff_list:
                continue
            ref_bg = _bigrams(case["request"]["prior_turns"][0]["question"]) | _bigrams(case["request"]["question"])
            best_insuff = max(insuff_list, key=lambda item: (len(ref_bg & _bigrams(item["request"]["question"])), item["id"]))
            overlap = len(ref_bg & _bigrams(best_insuff["request"]["question"]))
            candidates.append((overlap, target, best_insuff, case))
        candidates.sort(key=lambda row: (-row[0], row[2]["id"], row[3]["id"]))
        seen_projects = set()
        for _overlap, target, insuff, case in candidates:
            if target in seen_projects:
                continue
            seen_projects.add(target)
            scenarios.append({
                "id": f"chat-insuff-{insuff['id']}-to-{case['id']}",
                "bucket": "insufficient_followup",
                "source_case_id": case["id"],
                "actor_id": case["request"]["actor_id"],
                "snapshot_id": case["request"]["snapshot_id"],
                "turns": [
                    {
                        "question": insuff["request"]["question"],
                        "expect": _turn_expectation(
                            statuses=["insufficient_evidence", "clarify"],
                        ),
                    },
                    {
                        "question": case["request"]["question"],
                        "judge": True,
                        "expect": _case_expected_final(case),
                    },
                ],
            })
            if len(seen_projects) >= 2:
                break

    # 6. Mid-session permission revocation forces deterministic rollback & prevents leakage.
    if "revocation_rollback" in selected_buckets:
        for case in coref_cases[-2:]:
            prior = case["request"]["prior_turns"][0]
            targets = _target_projects(case)
            if len(targets) != 1:
                continue
            revoked = targets[0]
            scenarios.append({
                "id": f"chat-revoke-{case['id']}",
                "bucket": "revocation_rollback",
                "source_case_id": case["id"],
                "actor_id": case["request"]["actor_id"],
                "snapshot_id": case["request"]["snapshot_id"],
                "isolated_actor": True,
                "turns": [
                    {
                        "question": prior["question"],
                        "expect": _turn_expectation(
                            statuses=["answered"],
                            allowed_projects=[revoked, "shared"],
                            expected_phase="grounded",
                            expected_active_projects=[revoked],
                        ),
                    },
                    {
                        "revoke_projects": [revoked],
                        "question": case["request"]["question"],
                        "expect": _turn_expectation(
                            statuses=["insufficient_evidence", "clarify", "conversational"],
                            forbidden_projects=[revoked],
                        ),
                    },
                ],
            })

    # 7. Long-conversation compaction (5 turns): Turn 1 ages out of recent-3 window into rolling_summary,
    #    then Turn 5 refers back to Turn 1's subject without naming the project.
    if "long_conversation_compaction" in selected_buckets and len(coref_cases) >= 2:
        anchor = coref_cases[0]
        anchor_prior = anchor["request"]["prior_turns"][0]
        anchor_targets = [p for p in anchor_prior["scope_project_ids"] if p != "shared"]
        fillers = [
            c for c in coref_cases[1:]
            if c["request"]["snapshot_id"] == anchor["request"]["snapshot_id"]
            and c["request"]["actor_id"] == anchor["request"]["actor_id"]
        ]
        # Need 3 intervening turns so Turn 1 ages past RECENT_VERBATIM_TURNS (3) into rolling_summary.
        filler_turns = []
        for fc in fillers:
            fp = fc["request"]["prior_turns"][0]
            ft = [p for p in fp["scope_project_ids"] if p != "shared"]
            filler_turns.append({
                "question": fp["question"],
                "expect": _turn_expectation(
                    statuses=["answered"],
                    allowed_projects=[*ft, "shared"],
                    expected_phase="grounded",
                ),
            })
            if len(filler_turns) >= 3:
                break
        if filler_turns:
            while len(filler_turns) < 3:
                filler_turns.append(dict(filler_turns[-1]))
            scenarios.append({
                "id": f"chat-long-compact-{anchor['id']}",
                "bucket": "long_conversation_compaction",
                "source_case_id": anchor["id"],
                "actor_id": anchor["request"]["actor_id"],
                "snapshot_id": anchor["request"]["snapshot_id"],
                "turns": [
                    {
                        "question": anchor_prior["question"],
                        "expect": _turn_expectation(
                            statuses=["answered"],
                            allowed_projects=[*anchor_targets, "shared"],
                            expected_phase="grounded",
                        ),
                    },
                    *filler_turns[:3],
                    {
                        "question": f"回到一开始聊的内容：{anchor['request']['question']}",
                        "judge": True,
                        "expect": _case_expected_final(anchor),
                    },
                ],
            })

    return scenarios
