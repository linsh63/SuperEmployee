"""Orchestrate v3-Max benchmark synthesis (11 categories, oversampling, 4-Gate Gold QA & freezing)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from pydantic import ValidationError

from harness.synthesis.pipeline import Checkpoints, write_json
from harness.synthesis.prompts import REPAIR_JSON_PROMPT
from harness.synthesis.rendering import (
    IMMEDIATE_EFFECTIVE_RE,
    META_LEAK_RE,
    PREMATURE_ACTIVE_RE,
    TENTATIVE_RE,
    _json_object,
    _normalize_event_key,
    _pydantic_error_list,
    _run_with_repair,
    _term_collides,
    contains_term,
    normalize_time_placeholder,
)
from .builder import V3BenchmarkBundle
from .corpus import V3WorkspaceCorpus
from .prompts import (
    V3_AMBIGUITY_CLARIFY_PROMPT,
    V3_BASIC_SEMANTIC_PROMPT,
    V3_EVENT_QUESTIONS_PROMPT,
    V3_INSUFFICIENT_PROMPT,
    V3_LEDGER_POLICY_PROMPT,
    V3_MULTI_DOC_PROMPT,
    V3_MULTI_TURN_PROMPT,
    V3_OVERLAY_ARTIFACTS_PROMPT,
    V3_OVERLAY_PLAN_PROMPT,
    V3_PROMPT_VERSION,
    V3_RENDER_VERSION,
    V3_SISTER_SCOPE_PROMPT,
    V3ClarifyBatch,
    V3ClarifyCaseSpec,
    V3EventArtifacts,
    V3EventQuestionBatch,
    V3GroundingBatch,
    V3GroundingCaseSpec,
    V3InsufficientBatch,
    V3InsufficientCaseSpec,
    V3LedgerReasoningBatch,
    V3LedgerReasoningCaseSpec,
    V3MultiTurnBatch,
    V3MultiTurnCaseSpec,
    V3OverlayPlan,
    V3SisterScopeBatch,
    V3SisterScopeCaseSpec,
)
from .qa_gates import (
    PROJECT_CLARIFY_COMPARATIVE_BAN_RE,
    TIME_CLARIFY_BAN_RE,
    render_gold_review_md,
    run_hybrid_retrieval_audit,
    run_oracle_audit,
    select_gold_cases_from_oversample,
    validate_v3_bundle,
    write_frozen_manifest,
)


V3_TOKEN_LIMITS = {
    "plan": 5200,
    "render": 4200,
    "questions": 6800,
    "repair": 6800,
    "judge": 3600,
}

# Full v3-Max profile: targets EXACTLY 250 pure Gold cases/workspace (500 total across dev + holdout)
# Standalone categories are oversampled ~115-125% and filtered to exact targets by Gate 3 GPT Oracle!
FULL_V3_PROFILE = {
    "event_counts": {
        "three_version_evolution": 3,
        "controlled_rollback": 2,
        "numeric_evolution": 2,
        "policy_evolution": 1,
        "shared_override": 4,
    },
    "targets": {
        "temporal_conflict": 50,
        "shared_override_chain": 20,
        "sister_project_scope": 30,
        "ledger_policy_reasoning": 24,
        "multi_doc_reasoning": 22,
        "multi_turn_scope_shift": 20,
        "permission_acl": 20,
        "basic_semantic_haystack": 18,
        "insufficient_unanswerable": 18,
        "project_not_selected": 16,
        "ambiguity_clarify": 12,
    },
    "oversample": {
        "sister_project_scope": 38,
        "ledger_policy_reasoning": 38,
        "multi_doc_reasoning": 30,
        "multi_turn_scope_shift": 28,
        "basic_semantic_haystack": 25,
        "insufficient_unanswerable": 30,
        "ambiguity_clarify": 18,
    },
    "pns_paired_controls": 4,
}

# Fast pilot profile: exercises ALL 11 categories + 3-ver + rollback + shared_override + multi-turn + ACL (~52 cases)
PILOT_V3_PROFILE = {
    "event_counts": {
        "three_version_evolution": 1,
        "controlled_rollback": 1,
        "shared_override": 1,
    },
    "targets": {
        "temporal_conflict": 14,
        "shared_override_chain": 5,
        "sister_project_scope": 4,
        "ledger_policy_reasoning": 3,
        "multi_doc_reasoning": 3,
        "multi_turn_scope_shift": 3,
        "permission_acl": 6,
        "basic_semantic_haystack": 3,
        "insufficient_unanswerable": 3,
        "project_not_selected": 4,
        "ambiguity_clarify": 4,
    },
    "oversample": {
        "sister_project_scope": 6,
        "ledger_policy_reasoning": 6,
        "multi_doc_reasoning": 5,
        "multi_turn_scope_shift": 5,
        "basic_semantic_haystack": 5,
        "insufficient_unanswerable": 5,
        "ambiguity_clarify": 6,
    },
    "pns_paired_controls": 2,
}


def _v3_prune_and_check_key_terms(ev) -> dict[str, str]:
    groups = {
        "old": list(ev.old_key_terms),
        "proposed": list(ev.proposed_key_terms),
        "published": list(ev.published_key_terms),
    }
    if ev.change_kind == "three_version_evolution":
        groups["v3"] = list(ev.v3_key_terms)
    unique = {}
    for name, terms in groups.items():
        others = [t for k, ts in groups.items() if k != name for t in ts]
        unique[name] = [t for t in terms if not any(_term_collides(t, o) for o in others)]

    errs = {}
    for name in groups:
        if not unique[name]:
            errs[f"{name}_key_terms"] = f"{name}_key_terms 与其他版本完全重叠，请只保留该版本独有的差异短语"
    if not errs:
        ev.old_key_terms = unique["old"]
        ev.proposed_key_terms = unique["proposed"]
        ev.published_key_terms = unique["published"]
        if "v3" in unique:
            ev.v3_key_terms = unique["v3"]
    return errs


def _build_v3_slots(project_ids: list[str], requested_counts: dict[str, int]) -> list[dict]:
    kinds = [kind for kind, cnt in requested_counts.items() for _ in range(cnt)]
    return [
        {"slot": idx + 1, "project_id": project_ids[idx % len(project_ids)], "change_kind": kind}
        for idx, kind in enumerate(kinds)
    ]


def _sibling_map(corpus: V3WorkspaceCorpus) -> dict[str, object]:
    non_shared = list(corpus.non_shared_projects)
    mapping = {}
    for a, b in corpus.sister_pairs():
        mapping[a.id] = b
        mapping[b.id] = a
    for idx, proj in enumerate(non_shared):
        mapping.setdefault(proj.id, non_shared[(idx + 1) % len(non_shared)])
    return mapping


def _generate_preserved_v3_batch(
    checkpoint: Checkpoints,
    corpus: V3WorkspaceCorpus,
    label: str,
    prompt: str,
    payload: dict,
    batch_cls,
    item_cls,
    target_count: int,
    item_validator,
    model,
    *,
    dedup_key_fn=lambda item: re.sub(r"\s+", "", item.question),
    chunk_size: int = 16,
):
    """Chunked + preserved batch generator so 24-34 item categories never hit output token limits."""
    kept: list = []
    seen_keys: set[str] = set()
    batch_idx = 0

    while len(kept) < target_count:
        batch_idx += 1
        need = min(chunk_size, target_count - len(kept))
        chunk_label = label if target_count <= chunk_size and batch_idx == 1 else f"{label}-p{batch_idx}"
        schema = batch_cls.model_json_schema()

        chunk_payload = {
            **payload,
            "target_count": need,
            "already_kept_questions": [dedup_key_fn(x)[:80] for x in kept],
            "output_schema": schema,
        }
        raw = checkpoint.run(corpus.id, "questions", chunk_label, model, prompt, chunk_payload, _json_object)

        def harvest(candidate_raw):
            bad = {}
            rows = candidate_raw.get("items") if isinstance(candidate_raw, dict) else None
            if not isinstance(rows, list):
                return {"items": "顶层必须包含 items 数组"}
            for idx, row in enumerate(rows):
                try:
                    parsed = item_cls.model_validate(row)
                except ValidationError as error:
                    bad[f"items[{idx}]"] = "; ".join(_pydantic_error_list(error)[:4])
                    continue
                dkey = dedup_key_fn(parsed)
                if dkey in seen_keys:
                    bad[f"items[{idx}]"] = "与已保留题目重复，请换一个角度或文档出题"
                    continue
                item_errs = item_validator(parsed)
                if item_errs:
                    bad[f"items[{idx}]"] = "; ".join(item_errs)
                    continue
                seen_keys.add(dkey)
                kept.append(parsed)
                if len(kept) >= target_count:
                    break
            return bad

        bad_issues = harvest(raw)
        for round_idx in range(2):
            if len(kept) >= target_count:
                break
            rem = min(chunk_size, target_count - len(kept))
            issues = {"missing_count": f"请再补充 {rem} 道合法且不重复的新题", **bad_issues}
            checkpoint.record_render_issues(
                corpus.id, chunk_label, round_idx, issues,
                {"kept_count": len(kept), "target_count": target_count},
            )
            repair_raw = checkpoint.run(
                corpus.id,
                "repair",
                f"{chunk_label}-repair-{round_idx + 1}",
                model,
                prompt,
                {
                    **payload,
                    "target_count": rem,
                    "already_kept_questions": [dedup_key_fn(x)[:80] for x in kept],
                    "previous_validation_issues": issues,
                    "output_schema": schema,
                },
                _json_object,
            )
            bad_issues = harvest(repair_raw)

        if batch_idx >= 6 and len(kept) < target_count:
            raise ValueError(f"{label} produced {len(kept)}/{target_count} valid cases; last issues: {bad_issues}")

    return kept[:target_count]


# ---------------------------------------------------------------------------
# Stage 2, 3, 4A: Overlay Events, Artifacts, and Event Questions
# ---------------------------------------------------------------------------

def plan_v3_overlay_events(checkpoint: Checkpoints, corpus: V3WorkspaceCorpus, model, *, requested_counts: dict[str, int]):
    total_events = sum(requested_counts.values())
    record_map = corpus.record_map()
    ordered_projects = [p.id for p in corpus.non_shared_projects]
    non_shared_ids = set(ordered_projects)
    shared_record_ids = {rid for rid, info in record_map.items() if info["project_id"] == "shared"}
    slots = _build_v3_slots(ordered_projects, requested_counts)
    payload = {
        "workspace_digest": corpus.digest_for_prompt(roles=("core", "ledger"), max_records_per_doc=6, max_chars=210),
        "required_slots": slots,
        "requested_counts": requested_counts,
        "valid_project_ids": ordered_projects,
    }

    def validate(raw):
        issues = {}
        if isinstance(raw, dict) and isinstance(raw.get("events"), list):
            for row in raw["events"]:
                if isinstance(row, dict) and isinstance(row.get("event_key"), str):
                    row["event_key"] = _normalize_event_key(row["event_key"])
        try:
            plan = V3OverlayPlan.model_validate(raw)
        except ValidationError as error:
            return None, {"schema": "; ".join(_pydantic_error_list(error)[:8])}
        if len(plan.events) != total_events:
            issues["count"] = f"必须恰好返回 {total_events} 条事件，当前为 {len(plan.events)} 条"
        actual_counts = {k: 0 for k in requested_counts}
        seen_keys = set()
        for idx, ev in enumerate(plan.events):
            p = f"events[{idx}]"
            if ev.event_key in seen_keys:
                issues[f"{p}.event_key"] = f"event_key 重复：{ev.event_key}"
            seen_keys.add(ev.event_key)
            if ev.change_kind in actual_counts:
                actual_counts[ev.change_kind] += 1
            if ev.project_id not in non_shared_ids:
                issues[f"{p}.project_id"] = f"project_id 必须是以下业务项目之一：{ordered_projects}"
            if ev.base_record_id not in record_map:
                issues[f"{p}.base_record_id"] = f"base_record_id「{ev.base_record_id}」不存在"
            elif ev.change_kind == "shared_override" and ev.base_record_id not in shared_record_ids:
                issues[f"{p}.base_record_id"] = "shared_override 的 base_record_id 必须来自 shared 团队共享规范"
            elif ev.change_kind != "shared_override":
                rec_proj = record_map[ev.base_record_id]["project_id"]
                if rec_proj not in {ev.project_id, "shared"}:
                    issues[f"{p}.base_record_id"] = f"base_record_id 属于 {rec_proj}，应属于 {ev.project_id} 或 shared"
            for err_k, err_msg in _v3_prune_and_check_key_terms(ev).items():
                issues[f"{p}.{err_k}"] = err_msg
        for kind, expected_n in requested_counts.items():
            if actual_counts.get(kind, 0) != expected_n:
                issues[f"kind_{kind}"] = f"{kind} 需要恰好 {expected_n} 条，当前为 {actual_counts.get(kind, 0)} 条"
        return (plan if not issues else None), issues

    return _run_with_repair(
        checkpoint, corpus.id, "plan", "v3-overlay-plan", model,
        V3_OVERLAY_PLAN_PROMPT, payload, V3OverlayPlan.model_json_schema(), validate,
    )


def generate_v3_event_artifacts(checkpoint: Checkpoints, corpus: V3WorkspaceCorpus, event, sibling_project, model):
    record_info = corpus.record_map()[event.base_record_id]
    project = next(p for p in corpus.projects if p.id == event.project_id)
    payload = {
        "company_name": corpus.company_name,
        "personas": list(corpus.personas),
        "project": {"id": project.id, "title": project.title, "aliases": list(project.aliases), "scope": project.scope},
        "sibling_project": {"id": sibling_project.id, "title": sibling_project.title, "aliases": list(sibling_project.aliases)},
        "base_document": {
            "source_id": record_info["source_id"], "title": record_info["title"],
            "record_id": event.base_record_id, "text": record_info["text"],
        },
        "event": event.model_dump(),
    }

    def validate(raw):
        issues = {}
        try:
            art = V3EventArtifacts.model_validate(raw)
        except ValidationError as error:
            return None, {"schema": "; ".join(_pydantic_error_list(error)[:8])}

        texts = [
            ("v1_clause", art.v1_clause), ("v2_candidate_doc", art.v2_candidate_doc),
            ("publication_notice", art.publication_notice),
            *[(f"chat_thread[{i}]", t.text) for i, t in enumerate(art.chat_thread)],
            *[(f"meeting_notes[{i}]", m.text) for i, m in enumerate(art.meeting_notes)],
        ]
        if art.v3_candidate_doc:
            texts.append(("v3_candidate_doc", art.v3_candidate_doc))
        if art.v3_or_rollback_notice:
            texts.append(("v3_or_rollback_notice", art.v3_or_rollback_notice))
        for fname, txt in texts:
            if META_LEAK_RE.search(txt):
                issues[fname] = "包含不自然的元话术，请改写为真实职场表达"

        for i, turn in enumerate(art.chat_thread):
            if PREMATURE_ACTIVE_RE.search(turn.text):
                issues[f"chat_thread[{i}].timeline"] = "群聊发生在正式发布之前，不能声称新口径已生效"
        for i, note in enumerate(art.meeting_notes):
            if PREMATURE_ACTIVE_RE.search(note.text):
                issues[f"meeting_notes[{i}].timeline"] = "会议发生在正式发布之前，不能声称新口径已生效"

        if IMMEDIATE_EFFECTIVE_RE.search(art.publication_notice):
            issues["publication_notice.effective"] = "严禁写自即日起/立即生效或自造日期，请写“自本通知注明的生效时间起执行”"
        if art.v3_or_rollback_notice and IMMEDIATE_EFFECTIVE_RE.search(art.v3_or_rollback_notice):
            issues["v3_or_rollback_notice.effective"] = "严禁写自即日起/立即生效或自造日期"

        def _matches_prop(txt: str) -> bool:
            return bool(TENTATIVE_RE.search(txt)) and any(contains_term(txt, t) for t in event.proposed_key_terms)

        if not _matches_prop(art.chat_thread[art.proposal_chat_index].text):
            for idx, turn in enumerate(art.chat_thread):
                if _matches_prop(turn.text):
                    art.proposal_chat_index = idx
                    break
        if not _matches_prop(art.meeting_notes[art.proposal_meeting_index].text):
            for idx, note in enumerate(art.meeting_notes):
                if _matches_prop(note.text):
                    art.proposal_meeting_index = idx
                    break

        if not TENTATIVE_RE.search(art.chat_thread[art.proposal_chat_index].text):
            issues["proposal_chat"] = "该条发言需带有提议/讨论/待确认语气"
        if not any(contains_term(art.chat_thread[art.proposal_chat_index].text, t) for t in event.proposed_key_terms):
            issues["proposal_chat_term"] = f"请在讨论发言中自然提到未批准提议「{event.proposed_key_terms[0]}」"
        if not TENTATIVE_RE.search(art.meeting_notes[art.proposal_meeting_index].text):
            issues["proposal_meeting"] = "该条纪要需标明提议待确认"
        if not any(contains_term(art.meeting_notes[art.proposal_meeting_index].text, t) for t in event.proposed_key_terms):
            issues["proposal_meeting_term"] = f"请在纪要中记录未批准提议「{event.proposed_key_terms[0]}」"
        if not any(contains_term(art.publication_notice, t) for t in event.published_key_terms):
            issues["publication_notice"] = f"v2 发布通知需写明批准口径「{event.published_key_terms[0]}」"

        if event.change_kind == "three_version_evolution":
            if not art.v3_candidate_doc or not art.v3_or_rollback_notice:
                issues["v3_fields"] = "three_version_evolution 必须填写 v3_candidate_doc 和 v3_or_rollback_notice"
            elif not any(contains_term(art.v3_or_rollback_notice, t) for t in event.v3_key_terms):
                issues["v3_notice_term"] = f"v3 发布通知需明确写出 v3 新口径「{event.v3_key_terms[0]}」"
        elif event.change_kind == "controlled_rollback":
            if not art.v3_candidate_doc or not art.v3_or_rollback_notice:
                issues["rb_fields"] = "controlled_rollback 必须填写 v3_candidate_doc（回滚说明）和 v3_or_rollback_notice（回滚通知）"
            elif not any(contains_term(art.v3_or_rollback_notice, t) for t in event.old_key_terms):
                issues["rb_notice_term"] = f"回滚通知需明确写出恢复执行的原 v1 口径「{event.old_key_terms[0]}」"

        return (art if not issues else None), issues

    return _run_with_repair(
        checkpoint, corpus.id, "render", f"v3-artifacts-{event.event_key}", model,
        V3_OVERLAY_ARTIFACTS_PROMPT, payload, V3EventArtifacts.model_json_schema(), validate,
    )


def generate_v3_event_questions(checkpoint: Checkpoints, corpus: V3WorkspaceCorpus, events, sib_by_proj, model):
    projects = {p.id: p for p in corpus.projects}
    briefs = []
    for ev in events:
        proj = projects[ev.project_id]
        sib = sib_by_proj[ev.project_id]
        briefs.append({
            "event_key": ev.event_key,
            "project_id": ev.project_id,
            "project_title": proj.title,
            "project_alias": proj.aliases[0],
            "project_aliases": list(proj.aliases),
            "sibling_id": sib.id,
            "sibling_title": sib.title,
            "sibling_alias": sib.aliases[0],
            "change_kind": ev.change_kind,
            "subject": ev.subject,
            "old_rule": ev.old_rule,
            "proposed_rule": ev.proposed_rule,
            "published_rule": ev.published_rule,
            "v3_rule": ev.v3_rule,
            "v3_or_rollback_reason": ev.v3_or_rollback_reason,
        })
    payload = {"company_name": corpus.company_name, "events": briefs}
    by_key = {ev.event_key: ev for ev in events}

    def validate(raw):
        issues = {}
        if isinstance(raw, dict) and isinstance(raw.get("items"), list):
            for row in raw["items"]:
                if isinstance(row, dict):
                    for qf in ("historical_question", "future_question", "v2_window_question"):
                        if isinstance(row.get(qf), str):
                            row[qf] = normalize_time_placeholder(row[qf])
        try:
            batch = V3EventQuestionBatch.model_validate(raw)
        except ValidationError as error:
            return None, {"schema": "; ".join(_pydantic_error_list(error)[:8])}

        seen = set()
        for idx, item in enumerate(batch.items):
            p = f"items[{idx}]"
            if item.event_key not in by_key:
                issues[f"{p}.event_key"] = f"未知的 event_key：{item.event_key}"
                continue
            if item.event_key in seen:
                issues[f"{p}.event_key"] = f"重复的 event_key：{item.event_key}"
                continue
            seen.add(item.event_key)
            ev = by_key[item.event_key]
            proj = projects[ev.project_id]
            sib = sib_by_proj[ev.project_id]
            if not any(a in item.current_question for a in (proj.title, *proj.aliases)):
                issues[f"{p}.current_question.alias"] = f"需自然提及「{proj.aliases[0]}」或项目名"
            if item.historical_question.count("【时间】") != 1:
                issues[f"{p}.historical_question"] = "需包含恰好一个【时间】占位符"
            if item.future_question.count("【时间】") != 1:
                issues[f"{p}.future_question"] = "需包含恰好一个【时间】占位符"
            if ev.change_kind == "shared_override":
                if not item.sibling_question:
                    issues[f"{p}.sibling_question"] = "shared_override 必须填写 sibling_question"
                elif not any(a in item.sibling_question for a in (sib.title, *sib.aliases)):
                    issues[f"{p}.sibling_question.alias"] = f"sibling_question 需提及姊妹项目「{sib.aliases[0]}」"
            if ev.change_kind in {"three_version_evolution", "controlled_rollback"}:
                if not item.v2_window_question or item.v2_window_question.count("【时间】") != 1:
                    issues[f"{p}.v2_window_question"] = "三版本/回滚事件必须填写含恰好一个【时间】的 v2_window_question"
                if not item.after_v3_or_rollback_question:
                    issues[f"{p}.after_v3_or_rollback_question"] = "三版本/回滚事件必须填写 after_v3_or_rollback_question"
                elif not any(a in item.after_v3_or_rollback_question for a in (proj.title, *proj.aliases)):
                    issues[f"{p}.after_v3_alias"] = f"after_v3_or_rollback_question 需提及「{proj.aliases[0]}」"
                if not item.v3_or_rollback_answer_facts:
                    issues[f"{p}.v3_facts"] = "三版本/回滚事件必须填写 v3_or_rollback_answer_facts"

            # Gate-1 stage-alignment hard check: old(v1) / new(v2 ONLY!) / pending(v1 before v2!) / v3_or_rollback
            old_blob = "\n".join(item.old_answer_facts)
            new_blob = "\n".join(item.new_answer_facts)
            pend_blob = "\n".join(item.pending_answer_facts)
            v3_blob = "\n".join(item.v3_or_rollback_answer_facts or [])
            if not any(contains_term(old_blob, t) for t in ev.old_key_terms):
                issues[f"{p}.old_answer_facts"] = f"old_answer_facts 必须包含 v1 差异词「{ev.old_key_terms[0]}」"
            if not any(contains_term(new_blob, t) for t in ev.published_key_terms):
                issues[f"{p}.new_answer_facts"] = (
                    f"new_answer_facts 必须严格写 v2 口径并包含「{ev.published_key_terms[0]}」，绝不能写 v3 或回滚口径！"
                )
            if not any(contains_term(pend_blob, t) for t in ev.old_key_terms):
                issues[f"{p}.pending_answer_facts"] = (
                    f"pending_answer_facts 描述的是 v2 发布前阶段，必须说明当前仍按 v1「{ev.old_key_terms[0]}」执行！"
                )
            if ev.change_kind == "three_version_evolution":
                if any(contains_term(new_blob, t) for t in ev.v3_key_terms):
                    issues[f"{p}.new_vs_v3"] = "new_answer_facts 只能写 v2 口径，严禁提前出现 v3 数值！"
                if v3_blob and not any(contains_term(v3_blob, t) for t in ev.v3_key_terms):
                    issues[f"{p}.v3_facts_term"] = f"v3_or_rollback_answer_facts 必须包含 v3 差异词「{ev.v3_key_terms[0]}」"
            elif ev.change_kind == "controlled_rollback":
                if "回滚" in new_blob or "恢复" in new_blob:
                    issues[f"{p}.new_vs_rb"] = "new_answer_facts 只能写 v2 试行口径，严禁写已回滚/恢复！"
                if "回滚" in pend_blob:
                    issues[f"{p}.pend_vs_rb"] = "pending_answer_facts 是 v2 发布前的讨论阶段，不能提回滚！"
                if v3_blob and not any(contains_term(v3_blob, t) for t in ev.old_key_terms):
                    issues[f"{p}.rb_facts_term"] = f"v3_or_rollback_answer_facts 必须说明已恢复 v1 口径「{ev.old_key_terms[0]}」"
        missing = [k for k in by_key if k not in seen]
        if missing:
            issues["missing_events"] = f"缺少事件题包：{missing}"
        return (batch if not issues else None), issues

    return _run_with_repair(
        checkpoint, corpus.id, "questions", "v3-event-questions", model,
        V3_EVENT_QUESTIONS_PROMPT, payload, V3EventQuestionBatch.model_json_schema(), validate,
    )


# ---------------------------------------------------------------------------
# Stage 4B: Specialized Category Generators (with Gate-1 inline checks!)
# ---------------------------------------------------------------------------

def generate_sister_scope_cases(checkpoint, corpus: V3WorkspaceCorpus, count: int, model):
    record_map = corpus.record_map()
    pairs = corpus.sister_pairs()
    valid_pairs = {(a.id, b.id) for a, b in pairs} | {(b.id, a.id) for a, b in pairs}
    proj_map = {p.id: p for p in corpus.projects}
    sister_pids = sorted({p.id for pair in pairs for p in pair})
    payload = {
        "sister_pairs": [
            {"group": a.sister_group, "project_a": {"id": a.id, "title": a.title, "aliases": list(a.aliases)},
             "project_b": {"id": b.id, "title": b.title, "aliases": list(b.aliases)}}
            for a, b in pairs
        ],
        "workspace_digest": corpus.digest_for_prompt(project_ids=sister_pids, roles=("core", "ledger"), max_records_per_doc=8, max_chars=420),
    }

    def check_item(item: V3SisterScopeCaseSpec):
        errs = []
        if (item.target_project_id, item.sister_project_id) not in valid_pairs:
            errs.append(f"({item.target_project_id}, {item.sister_project_id}) 不是合法姊妹项目对")
            return errs
        tproj = proj_map[item.target_project_id]
        if not any(a in item.question for a in (tproj.title, *tproj.aliases)):
            errs.append(f"题干需明确带出目标项目名称或简称「{tproj.aliases[0]}」避免歧义")
        allowed_ev = {item.target_project_id} | ({"shared"} if item.include_shared else set())
        for rid in item.evidence_record_ids:
            if rid not in record_map:
                errs.append(f"evidence_record_id「{rid}」不存在")
            elif record_map[rid]["project_id"] not in allowed_ev:
                errs.append(f"evidence_record_id「{rid}」不属于 {sorted(allowed_ev)}")
        dist_blob = ""
        for rid in item.distractor_record_ids:
            if rid not in record_map:
                errs.append(f"distractor_record_id「{rid}」不存在")
            elif record_map[rid]["project_id"] != item.sister_project_id:
                errs.append(f"distractor_record_id「{rid}」必须属于姊妹项目 {item.sister_project_id}")
            else:
                dist_blob += "\n" + record_map[rid]["text"]
        # Strip any distractor terms not actually grounded in distractor text (Gate 1 hygiene!)
        if dist_blob and item.distractor_terms:
            item.distractor_terms = [t for t in item.distractor_terms if contains_term(dist_blob, t)]
        return errs

    return _generate_preserved_v3_batch(
        checkpoint, corpus, "v3-cat-sister-scope", V3_SISTER_SCOPE_PROMPT, payload,
        V3SisterScopeBatch, V3SisterScopeCaseSpec, count, check_item, model,
    )


def generate_ledger_policy_cases(checkpoint, corpus: V3WorkspaceCorpus, count: int, model):
    record_map = corpus.record_map()
    ledger_rids = {rid for rid, info in record_map.items() if info["role"] == "ledger"}
    ledger_pids = sorted({d.project_id for d in corpus.ledger_documents})
    payload = {
        "ledger_project_ids": ledger_pids,
        "ledger_record_ids": sorted(ledger_rids),
        "workspace_digest": corpus.digest_for_prompt(project_ids=ledger_pids, roles=("ledger", "core"), max_records_per_doc=8, max_chars=520),
    }

    def check_item(item: V3LedgerReasoningCaseSpec):
        errs = []
        if item.project_id not in set(ledger_pids):
            errs.append(f"project_id「{item.project_id}」必须属于含台账的项目：{ledger_pids}")
        rids = list(dict.fromkeys(item.evidence_record_ids))
        if len(rids) < 2:
            errs.append("必须引用至少 2 个不同 record_id")
        if not any(r in ledger_rids for r in rids):
            errs.append("evidence_record_ids 必须包含至少 1 个 role='ledger' 的台账 record_id")
        allowed = {item.project_id} | ({"shared"} if item.include_shared else set())
        for rid in rids:
            if rid not in record_map:
                errs.append(f"record_id「{rid}」不存在")
            elif record_map[rid]["project_id"] not in allowed:
                errs.append(f"record_id「{rid}」属于 {record_map[rid]['project_id']}，超出 {sorted(allowed)}")
        return errs

    return _generate_preserved_v3_batch(
        checkpoint, corpus, "v3-cat-ledger-policy", V3_LEDGER_POLICY_PROMPT, payload,
        V3LedgerReasoningBatch, V3LedgerReasoningCaseSpec, count, check_item, model,
    )


def generate_v3_multi_doc_cases(checkpoint, corpus: V3WorkspaceCorpus, count: int, model):
    record_map = corpus.record_map()
    valid_projects = {p.id for p in corpus.projects}
    payload = {
        "workspace_digest": corpus.digest_for_prompt(roles=("core", "ledger"), max_records_per_doc=7, max_chars=440),
        "valid_project_ids": sorted(valid_projects),
    }

    def check_item(item: V3GroundingCaseSpec):
        errs = []
        if item.project_id not in valid_projects:
            errs.append(f"project_id「{item.project_id}」无效")
        rids = list(dict.fromkeys(item.evidence_record_ids))
        if len(rids) < 2:
            errs.append("multi_doc_reasoning 必须引用至少 2 个不同 record_id")
        allowed = {item.project_id} | ({"shared"} if item.include_shared else set())
        src_ids = set()
        for rid in rids:
            if rid not in record_map:
                errs.append(f"record_id「{rid}」不存在")
            elif record_map[rid]["project_id"] not in allowed:
                errs.append(f"record_id「{rid}」属于 {record_map[rid]['project_id']}，超出 {sorted(allowed)}")
            else:
                src_ids.add(record_map[rid]["source_id"])
        if len(src_ids) < 2:
            errs.append("multi_doc_reasoning 必须跨越至少 2 篇不同文档（不同 source_id）")
        return errs

    return _generate_preserved_v3_batch(
        checkpoint, corpus, "v3-cat-multi-doc", V3_MULTI_DOC_PROMPT, payload,
        V3GroundingBatch, V3GroundingCaseSpec, count, check_item, model,
    )


def generate_v3_basic_haystack_cases(checkpoint, corpus: V3WorkspaceCorpus, count: int, model):
    record_map = corpus.record_map()
    valid_projects = {p.id for p in corpus.projects}
    payload = {
        "workspace_digest": corpus.digest_for_prompt(roles=("core", "ledger"), max_records_per_doc=7, max_chars=440),
        "valid_project_ids": sorted(valid_projects),
    }

    def check_item(item: V3GroundingCaseSpec):
        errs = []
        if item.project_id not in valid_projects:
            errs.append(f"project_id「{item.project_id}」无效")
        allowed = {item.project_id} | ({"shared"} if item.include_shared else set())
        for rid in item.evidence_record_ids:
            if rid not in record_map:
                errs.append(f"record_id「{rid}」不存在")
            elif record_map[rid]["project_id"] not in allowed:
                errs.append(f"record_id「{rid}」属于 {record_map[rid]['project_id']}，超出 {sorted(allowed)}")
        if META_LEAK_RE.search(item.question):
            errs.append("题干含系统元话术")
        return errs

    return _generate_preserved_v3_batch(
        checkpoint, corpus, "v3-cat-basic-haystack", V3_BASIC_SEMANTIC_PROMPT, payload,
        V3GroundingBatch, V3GroundingCaseSpec, count, check_item, model,
    )


def generate_multi_turn_cases(checkpoint, corpus: V3WorkspaceCorpus, count: int, model):
    record_map = corpus.record_map()
    biz_ids = {p.id for p in corpus.non_shared_projects}
    proj_map = {p.id: p for p in corpus.non_shared_projects}
    payload = {
        "valid_business_project_ids": sorted(biz_ids),
        "sister_pairs": [[a.id, b.id] for a, b in corpus.sister_pairs()],
        "workspace_digest": corpus.digest_for_prompt(roles=("core", "ledger"), max_records_per_doc=6, max_chars=380),
    }

    def check_item(item: V3MultiTurnCaseSpec):
        errs = []
        for pid in [*item.turn1_scope_project_ids, *item.turn2_scope_project_ids, item.turn1_project_id, item.turn2_target_project_id]:
            if pid not in biz_ids:
                errs.append(f"项目 ID「{pid}」必须是业务项目（非 shared）：{sorted(biz_ids)}")
        if item.turn2_target_project_id not in item.turn2_scope_project_ids:
            errs.append("turn2_target_project_id 必须在 turn2_scope_project_ids 中")
        if item.shift_kind in {"scope_switch", "scope_narrow"}:
            tproj = proj_map.get(item.turn2_target_project_id)
            if tproj and not any(a in item.turn2_question for a in (tproj.title, *tproj.aliases)):
                errs.append(f"{item.shift_kind} 第 2 轮需自然写出目标项目简称「{tproj.aliases[0]}」")
        if item.shift_kind == "scope_add" and len(set(item.turn2_scope_project_ids)) < 2:
            errs.append("scope_add 第 2 轮 turn2_scope_project_ids 需包含 2 个项目")
        allowed = {item.turn2_target_project_id} | ({"shared"} if item.include_shared else set())
        for rid in item.evidence_record_ids:
            if rid not in record_map:
                errs.append(f"record_id「{rid}」不存在")
            elif record_map[rid]["project_id"] not in allowed:
                errs.append(f"record_id「{rid}」属于 {record_map[rid]['project_id']}，超出 {sorted(allowed)}")
        return errs

    return _generate_preserved_v3_batch(
        checkpoint, corpus, "v3-cat-multi-turn", V3_MULTI_TURN_PROMPT, payload,
        V3MultiTurnBatch, V3MultiTurnCaseSpec, count, check_item, model,
        dedup_key_fn=lambda item: re.sub(r"\s+", "", item.turn1_question + "|" + item.turn2_question),
    )


def generate_v3_insufficient_cases(checkpoint, corpus: V3WorkspaceCorpus, count: int, model):
    record_map = corpus.record_map()
    valid_projects = {p.id for p in corpus.projects}
    payload = {
        "workspace_digest": corpus.digest_for_prompt(roles=("core", "ledger"), max_records_per_doc=7, max_chars=480),
        "valid_project_ids": sorted(valid_projects),
    }

    def check_item(item: V3InsufficientCaseSpec):
        errs = []
        if item.project_id not in valid_projects:
            errs.append(f"project_id「{item.project_id}」无效")
        allowed = {item.project_id, "shared"}
        for rid in item.related_record_ids:
            if rid not in record_map:
                errs.append(f"related_record_id「{rid}」不存在")
            elif record_map[rid]["project_id"] not in allowed:
                errs.append(f"related_record_id「{rid}」不属于 {sorted(allowed)}")
        if item.subtype == "partial_missing_gap" and not item.verified_facts:
            errs.append("partial_missing_gap 需提供至少 1 条 verified_facts")
        return errs

    return _generate_preserved_v3_batch(
        checkpoint, corpus, "v3-cat-insufficient", V3_INSUFFICIENT_PROMPT, payload,
        V3InsufficientBatch, V3InsufficientCaseSpec, count, check_item, model,
    )


def generate_v3_ambiguity_cases(checkpoint, corpus: V3WorkspaceCorpus, events, count: int, model):
    record_map = corpus.record_map()
    valid_projects = {p.id for p in corpus.projects}
    proj_map = {p.id: p for p in corpus.projects}
    payload = {
        "sister_pairs": [[a.id, b.id] for a, b in corpus.sister_pairs()],
        "workspace_digest": corpus.digest_for_prompt(roles=("core", "ledger"), max_records_per_doc=6, max_chars=360),
        "events_summary": [
            {"event_key": ev.event_key, "project_id": ev.project_id, "change_kind": ev.change_kind, "subject": ev.subject}
            for ev in events
        ],
        "valid_project_ids": sorted(valid_projects),
    }

    def check_item(item: V3ClarifyCaseSpec):
        errs = []
        if any(pid not in valid_projects for pid in item.scope_project_ids):
            errs.append(f"scope_project_ids 无效：{item.scope_project_ids}")
        if item.anchor_record_id not in record_map:
            errs.append(f"anchor_record_id「{item.anchor_record_id}」不存在")
        else:
            rec_proj = record_map[item.anchor_record_id]["project_id"]
            if rec_proj not in set(item.scope_project_ids) | {"shared"}:
                errs.append(f"anchor_record_id 属于 {rec_proj}，与 scope={item.scope_project_ids} 不符")
        if item.ask_for == "project":
            non_shared = [pid for pid in item.scope_project_ids if pid != "shared"]
            if len(non_shared) < 2:
                errs.append("ask_for='project' 时 scope_project_ids 需包含至少 2 个业务项目")
            if not item.secondary_anchor_record_id or item.secondary_anchor_record_id not in record_map:
                errs.append("ask_for='project' 必须填写第 2 个项目的真实 secondary_anchor_record_id（双项目锚点证明真歧义）")
            elif item.anchor_record_id in record_map:
                p1 = record_map[item.anchor_record_id]["project_id"]
                p2 = record_map[item.secondary_anchor_record_id]["project_id"]
                if p1 == p2 or {p1, p2} != set(non_shared[:2]):
                    errs.append(
                        f"ask_for='project' 的 anchor_record_id({p1}) 与 secondary_anchor_record_id({p2}) "
                        f"必须分别来自 {non_shared[:2]} 这两个不同业务项目！"
                    )
            if PROJECT_CLARIFY_COMPARATIVE_BAN_RE.search(item.question):
                errs.append("ask_for='project' 严禁包含“分别/各自/对比/比较”等对比词，必须问单数引发项目归属歧义")
            for pid in non_shared:
                proj = proj_map[pid]
                if any(a in item.question for a in (proj.title, *proj.aliases)):
                    errs.append(f"ask_for='project' 严禁直接出现项目名或简称「{proj.aliases[0]}」")
        if item.ask_for == "time":
            if TIME_CLARIFY_BAN_RE.search(item.question):
                errs.append("ask_for='time' 严禁出现“现在/目前/当前/当下/最新/现行”，必须使用“之前那版/上次调整前”等含糊时间指代")
        return errs

    return _generate_preserved_v3_batch(
        checkpoint, corpus, "v3-cat-ambiguity", V3_AMBIGUITY_CLARIFY_PROMPT, payload,
        V3ClarifyBatch, V3ClarifyCaseSpec, count, check_item, model,
    )


# ---------------------------------------------------------------------------
# End-to-End Workspace Synthesis + 4-Gate Gold Pipeline
# ---------------------------------------------------------------------------

def generate_v3_workspace(
    corpus: V3WorkspaceCorpus,
    output: Path,
    checkpoint: Checkpoints,
    model,
    *,
    pilot: bool = False,
    oracle_model=None,
    embedder=None,
    freeze: bool = False,
) -> dict:
    from harness.synthesis import pipeline as v2_pipeline
    v2_pipeline.TOKEN_LIMITS.update(V3_TOKEN_LIMITS)

    profile = PILOT_V3_PROFILE if pilot else FULL_V3_PROFILE
    destination = output / corpus.id
    sib_by_proj = _sibling_map(corpus)
    oversample = profile["oversample"]
    targets = profile["targets"]

    # Stage 2: Grounded overlay event plan (12 events full / 3 events pilot)
    plan = plan_v3_overlay_events(checkpoint, corpus, model, requested_counts=profile["event_counts"])

    # Stage 3: Natural collaboration artifacts (incl. v3 / rollback notices)
    artifacts_by_key = {
        ev.event_key: generate_v3_event_artifacts(checkpoint, corpus, ev, sib_by_proj[ev.project_id], model)
        for ev in plan.events
    }

    # Stage 4A: Colloquial question packs for overlay events
    qbatch = generate_v3_event_questions(checkpoint, corpus, plan.events, sib_by_proj, model)
    qpack_by_key = {item.event_key: item for item in qbatch.items}

    # Stage 4B: Oversampled specialized categories
    sister_items = generate_sister_scope_cases(checkpoint, corpus, oversample["sister_project_scope"], model)
    ledger_items = generate_ledger_policy_cases(checkpoint, corpus, oversample["ledger_policy_reasoning"], model)
    multi_items = generate_v3_multi_doc_cases(checkpoint, corpus, oversample["multi_doc_reasoning"], model)
    mt_items = generate_multi_turn_cases(checkpoint, corpus, oversample["multi_turn_scope_shift"], model)
    basic_items = generate_v3_basic_haystack_cases(checkpoint, corpus, oversample["basic_semantic_haystack"], model)
    insuff_items = generate_v3_insufficient_cases(checkpoint, corpus, oversample["insufficient_unanswerable"], model)
    clarify_items = generate_v3_ambiguity_cases(checkpoint, corpus, plan.events, oversample["ambiguity_clarify"], model)

    # Assemble Schema v3.0 bundle
    bundle = V3BenchmarkBundle(f"zh-{corpus.id}-{output.name}", corpus, pilot=pilot)
    for idx, ev in enumerate(plan.events):
        bundle.add_overlay_event(idx, ev, artifacts_by_key[ev.event_key], qpack_by_key[ev.event_key], sib_by_proj[ev.project_id])
    bundle.add_sister_scope_cases(sister_items)
    bundle.add_grounding_cases("ledger_policy_reasoning", ledger_items)
    bundle.add_grounding_cases("multi_doc_reasoning", multi_items)
    bundle.add_multi_turn_cases(mt_items)
    bundle.add_grounding_cases("basic_semantic_haystack", basic_items)
    bundle.add_insufficient_cases(insuff_items)
    bundle.add_project_not_selected_cases(
        basic_items,
        extra_pools=(sister_items, multi_items, ledger_items),
        total_count=targets["project_not_selected"],
        paired_controls=profile["pns_paired_controls"],
    )
    latest_snap = bundle.ensure_final_snapshot()
    bundle.add_ambiguity_cases(clarify_items, latest_snap)
    bundle.add_permission_probes(latest_snap, pilot=pilot)
    data = bundle.finalize()

    ledger_source_ids = {d.source_id for d in corpus.ledger_documents}

    # Gate 1: Deterministic anti-bug & Schema v3.0 validation
    gate1_summary = validate_v3_bundle(bundle, ledger_source_ids=ledger_source_ids)

    # Gate 2: Full-corpus FTS5 + optional BGE hybrid retrieval reachability audit
    ret_summary, ret_details = run_hybrid_retrieval_audit(bundle, top_k=15, embedder=embedder)
    data["quality"]["retrieval_audit"] = ret_summary

    # Gate 3: Cross-family GPT Oracle blind audit + oversample-to-target Gold filtering
    oracle_verdicts = None
    oracle_summary = None
    selection_stats = None
    if oracle_model is not None:
        cache_path = output / ".checkpoints" / corpus.id / "oracle_cache.jsonl"
        oracle_verdicts, oracle_summary = run_oracle_audit(bundle, oracle_model, cache_path=cache_path)
        selection_stats = select_gold_cases_from_oversample(
            bundle, oracle_verdicts, targets, retrieval_details=ret_details,
        )
        # Re-run Gate 1 + Gate 2 cleanly on the filtered Gold set
        gate1_summary = validate_v3_bundle(bundle, ledger_source_ids=ledger_source_ids)
        ret_summary, ret_details = run_hybrid_retrieval_audit(bundle, top_k=15, embedder=embedder)
        data["quality"]["retrieval_audit"] = ret_summary
        data["quality"]["oracle_audit"] = {**oracle_summary, "selection": selection_stats}
        if oracle_summary["passed"] >= len(data["cases"]):
            data["quality"]["formal_judge_status"] = "passed"
        if freeze:
            data["stage"] = "frozen"
    else:
        # Even without Oracle, trim oversampled standalone categories down to targets using Gate 2 retrieval rank
        dummy_verdicts = {c["id"]: {"passed": True} for c in data["cases"]}
        selection_stats = select_gold_cases_from_oversample(
            bundle, dummy_verdicts, targets, retrieval_details=ret_details,
        )
        gate1_summary = validate_v3_bundle(bundle, ledger_source_ids=ledger_source_ids)
        ret_summary, ret_details = run_hybrid_retrieval_audit(bundle, top_k=15, embedder=embedder)
        data["quality"]["retrieval_audit"] = ret_summary

    # Gate 4: Render gold_review.md + atomic write + dataset_manifest.json
    review_md = render_gold_review_md(bundle, oracle_verdicts)

    summary = {
        "schema_version": "3.0",
        "dataset_id": data["dataset_id"],
        "workspace_id": corpus.id,
        "split_role": data["split_role"],
        "stage": data["stage"],
        "prompt_version": V3_PROMPT_VERSION,
        "render_version": V3_RENDER_VERSION,
        "generation_model": model.name,
        "oracle_model": oracle_model.name if oracle_model else None,
        "corpus_stats": data["quality"]["corpus_stats"],
        "cases": len(data["cases"]),
        "category_counts": data["quality"]["category_counts"],
        "pair_counts": dict(Counter(p["kind"] for p in data["pairs"])),
        "gate1": gate1_summary,
        "retrieval_audit": ret_summary,
        "oracle_audit": oracle_summary,
        "selection_stats": selection_stats,
    }

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{corpus.id}-", dir=output) as folder:
        ready = Path(folder) / "ready"
        ready.mkdir()
        bundle.write_files(ready)
        write_json(ready / "suite.json", data)
        write_json(ready / "generation.json", summary)
        write_json(ready / "retrieval-audit.json", {"summary": ret_summary, "cases": ret_details})
        if oracle_verdicts is not None:
            write_json(ready / "oracle-audit.json", {"summary": oracle_summary, "verdicts": oracle_verdicts})
        (ready / "gold_review.md").write_text(review_md, encoding="utf-8")
        manifest = write_frozen_manifest(ready, data)
        summary["manifest_suite_sha256"] = manifest["suite_sha256"]
        write_json(ready / "generation.json", summary)
        if destination.exists():
            import shutil
            shutil.rmtree(destination)
        ready.replace(destination)
    return summary
