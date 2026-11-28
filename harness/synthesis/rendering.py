"""Resilient validation and partial-preservation repair for every synthesis stage."""

import re
import unicodedata

from pydantic import ValidationError

from .prompts import (
    AMBIGUITY_CLARIFY_PROMPT,
    BASIC_SEMANTIC_PROMPT,
    ClarifyBatch,
    EVENT_QUESTIONS_PROMPT,
    EventArtifacts,
    EventQuestionBatch,
    GroundingBatch,
    INSUFFICIENT_PROMPT,
    InsufficientBatch,
    MULTI_DOC_PROMPT,
    OVERLAY_ARTIFACTS_PROMPT,
    OVERLAY_PLAN_PROMPT,
    OverlayPlan,
    REPAIR_JSON_PROMPT,
)


META_LEAK_RE = re.compile(r"由程序写入|output_schema|本测试案例|评测用例|系统自动写入|讨论方案关键项|核心关键项|校验提示")
TENTATIVE_RE = re.compile(r"建议|考虑|拟|待|提议|是否|讨论|草案|备选|想法|要不要|能不能|行不行|能否|可否|暂未|还没定")
PREMATURE_ACTIVE_RE = re.compile(
    r"已经改过口径|已改过口径|现在已经按新|已经按新版执行|已按新口径执行|已经生效执行|已经切换为新|现在按专项的.*执行"
)
IMMEDIATE_EFFECTIVE_RE = re.compile(r"自即日起|即日起生效|立即生效|发布即生效|今日起立即执行|生效时间[：:]\s*\d{4}")


def _norm_term(term: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", term)).casefold()


def _term_collides(a: str, b: str) -> bool:
    na, nb = _norm_term(a), _norm_term(b)
    if not na or not nb:
        return False
    return na == nb or (len(na) >= 2 and na in nb) or (len(nb) >= 2 and nb in na)


def _prune_and_check_key_terms(ev) -> dict[str, str]:
    """Prune unchanged common terms shared across versions; fail only if a version loses all unique differentiators."""
    groups = {
        "old": list(ev.old_key_terms),
        "proposed": list(ev.proposed_key_terms),
        "published": list(ev.published_key_terms),
    }
    unique = {}
    for name, terms in groups.items():
        others = [t for k, ts in groups.items() if k != name for t in ts]
        unique[name] = [t for t in terms if not any(_term_collides(t, o) for o in others)]

    errs = {}
    if not unique["proposed"]:
        errs["proposed_vs_published"] = (
            "proposed_rule 的关键差异词与 old/published 完全重叠，请确保 proposed_rule 是一个真正不同且未被批准的方案，并在 proposed_key_terms 中仅填差异词"
        )
    if not unique["old"]:
        errs["old_key_terms"] = "old_key_terms 与其他版本完全重叠，请仅保留原规则独有的差异短语"
    if not unique["published"]:
        errs["published_key_terms"] = "published_key_terms 与其他版本完全重叠，请仅保留最终发布版独有的差异短语"

    if not errs:
        ev.old_key_terms = unique["old"]
        ev.proposed_key_terms = unique["proposed"]
        ev.published_key_terms = unique["published"]
    return errs


def _build_required_slots(project_ids: list[str], requested_counts: dict[str, int]) -> list[dict]:
    kinds = [kind for kind, cnt in requested_counts.items() for _ in range(cnt)]
    slots = []
    for idx, kind in enumerate(kinds):
        slots.append({
            "slot": idx + 1,
            "project_id": project_ids[idx % len(project_ids)],
            "change_kind": kind,
        })
    return slots


def normalize_time_placeholder(text: str) -> str:
    """Normalize common model placeholder variants like [时间] or {时间} to 【时间】."""
    return re.sub(r"[\[\{（(]\s*时间\s*[\]\}）)]", "【时间】", text)


STOP_CJK = set("的了且与和或及并在为对按将把到于之内后时须要可仍再已")
UNIT_PAT = r"(?:个工作日|个自然日|工作日|自然日|分钟|小时|万元|元|天|周|月|年|次|人|条|个|倍|%)"


def _strict_num_match(norm_text: str, num: str, unit: str) -> bool:
    pattern = rf"(?<!\d)(?<!\d[.,]){re.escape(num)}\s*{re.escape(unit)}"
    return re.search(pattern, norm_text) is not None


def contains_term(text: str, term: str) -> bool:
    norm_text = unicodedata.normalize("NFKC", text).casefold()
    norm_term = unicodedata.normalize("NFKC", term).strip().casefold()
    if not norm_term:
        return False
    # Pure number+unit term (e.g. "48小时", "500元", "60%"): keep strict numeric boundary matching.
    pure_num = re.fullmatch(rf"(\d+(?:\.\d+)?)\s*({UNIT_PAT})", norm_term)
    if pure_num:
        return _strict_num_match(norm_text, pure_num.group(1), pure_num.group(2))
    if norm_term in norm_text:
        return True
    # Compound Chinese/mixed phrase (e.g. "免报备案", "10个工作日先报后补", "5分钟响应/2小时解决"):
    # require all embedded numeric+unit tokens to match strictly AND >=70% of remaining content tokens/chars.
    if len(norm_term) < 3:
        return False
    num_tokens = re.findall(rf"(\d+(?:\.\d+)?)\s*({UNIT_PAT})?", norm_term)
    for num, unit in num_tokens:
        if not _strict_num_match(norm_text, num, unit or ""):
            return False
    stripped = re.sub(rf"\d+(?:\.\d+)?\s*(?:{UNIT_PAT})?", " ", norm_term)
    ascii_words = [w for w in re.findall(r"[a-z]{2,}", stripped)]
    cjk_chars = [ch for ch in re.findall(r"[\u4e00-\u9fff]", stripped) if ch not in STOP_CJK]
    units = ascii_words + cjk_chars
    if not units:
        return bool(num_tokens)
    matched = sum(1 for u in units if u in norm_text)
    return matched / len(units) >= 0.7


def _normalize_event_key(key: str) -> str:
    slug = re.sub(r"[^a-z0-9-]+", "-", key.strip().lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    if len(slug) <= 36:
        return slug
    # Trim cleanly at hyphen boundaries when possible.
    parts = slug.split("-")
    trimmed = ""
    for part in parts:
        candidate = f"{trimmed}-{part}" if trimmed else part
        if len(candidate) > 36:
            break
        trimmed = candidate
    return (trimmed or slug[:36]).rstrip("-")


def _pydantic_error_list(error: ValidationError) -> list[str]:
    return [
        f"{'.'.join(str(p) for p in item['loc'])}: {item['msg']}"
        for item in error.errors(include_input=False)
    ]


def _json_object(value):
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def _run_with_repair(checkpoint, seed_id, stage, label, model, prompt, payload, schema, validate_fn):
    raw = checkpoint.run(seed_id, stage, label, model, prompt, {**payload, "output_schema": schema}, _json_object)
    draft = raw
    for round_idx in range(3):
        parsed, issues = validate_fn(draft)
        if not issues:
            return parsed
        checkpoint.record_render_issues(seed_id, label, round_idx, issues, draft)
        if round_idx == 2:
            detail = "; ".join(f"{k}: {v}" for k, v in issues.items())
            raise ValueError(f"{label} validation failed after repairs: {detail[:500]}")
        repair_input = {
            **payload,
            "draft": draft,
            "issues": issues,
            "output_schema": schema,
        }
        draft = checkpoint.run(
            seed_id,
            "repair",
            f"{label}-repair-{round_idx + 1}",
            model,
            REPAIR_JSON_PROMPT,
            repair_input,
            _json_object,
        )


def plan_overlay_events(checkpoint, corpus, model, *, requested_counts: dict[str, int]):
    total_events = sum(requested_counts.values())
    record_map = corpus.record_map()
    ordered_projects = [p.id for p in corpus.non_shared_projects]
    non_shared_ids = set(ordered_projects)
    shared_record_ids = {rid for rid, info in record_map.items() if info["project_id"] == "shared"}
    required_slots = _build_required_slots(ordered_projects, requested_counts)
    payload = {
        "workspace_digest": corpus.digest_for_prompt(max_records_per_doc=10, max_chars=240),
        "required_slots": required_slots,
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
            plan = OverlayPlan.model_validate(raw)
        except ValidationError as error:
            return None, {"schema": "; ".join(_pydantic_error_list(error)[:8])}
        if len(plan.events) != total_events:
            issues["count"] = f"必须恰好返回 {total_events} 条事件，当前为 {len(plan.events)} 条"
        actual_counts = {k: 0 for k in requested_counts}
        project_counts = {pid: 0 for pid in non_shared_ids}
        seen_keys = set()
        for idx, ev in enumerate(plan.events):
            prefix = f"events[{idx}]"
            if ev.event_key in seen_keys:
                issues[f"{prefix}.event_key"] = f"event_key 重复：{ev.event_key}"
            seen_keys.add(ev.event_key)
            if ev.change_kind in actual_counts:
                actual_counts[ev.change_kind] += 1
            if ev.project_id not in non_shared_ids:
                issues[f"{prefix}.project_id"] = f"project_id 必须是以下业务项目之一：{ordered_projects}"
            else:
                project_counts[ev.project_id] += 1
            if ev.base_record_id not in record_map:
                issues[f"{prefix}.base_record_id"] = f"base_record_id「{ev.base_record_id}」不在输入文档摘录中"
            elif ev.change_kind == "shared_override" and ev.base_record_id not in shared_record_ids:
                issues[f"{prefix}.base_record_id"] = "shared_override 的 base_record_id 必须来自 shared 团队共享规范"
            elif ev.change_kind != "shared_override":
                rec_proj = record_map[ev.base_record_id]["project_id"]
                if rec_proj not in {ev.project_id, "shared"}:
                    issues[f"{prefix}.base_record_id"] = (
                        f"base_record_id 属于 {rec_proj}，应属于 {ev.project_id} 或 shared"
                    )
            for err_k, err_msg in _prune_and_check_key_terms(ev).items():
                issues[f"{prefix}.{err_k}"] = err_msg
        for kind, expected_n in requested_counts.items():
            if actual_counts.get(kind, 0) != expected_n:
                issues[f"kind_{kind}"] = f"{kind} 需要恰好 {expected_n} 条，当前为 {actual_counts.get(kind, 0)} 条"
        if total_events >= len(non_shared_ids):
            missing_projs = [pid for pid, cnt in project_counts.items() if cnt == 0]
            if missing_projs:
                issues["project_balance"] = f"请按 required_slots 分配项目，以下业务项目尚未分配事件：{missing_projs}"
        return (plan if not issues else None), issues

    return _run_with_repair(
        checkpoint,
        corpus.id,
        "plan",
        "overlay-plan",
        model,
        OVERLAY_PLAN_PROMPT,
        payload,
        OverlayPlan.model_json_schema(),
        validate,
    )


def generate_event_artifacts(checkpoint, corpus, event, sibling_project, model):
    record_info = corpus.record_map()[event.base_record_id]
    project = next(p for p in corpus.projects if p.id == event.project_id)
    payload = {
        "company_name": corpus.company_name,
        "personas": list(corpus.personas),
        "project": {"id": project.id, "title": project.title, "aliases": list(project.aliases), "scope": project.scope},
        "sibling_project": {
            "id": sibling_project.id,
            "title": sibling_project.title,
            "aliases": list(sibling_project.aliases),
        },
        "base_document": {
            "source_id": record_info["source_id"],
            "title": record_info["title"],
            "record_id": event.base_record_id,
            "text": record_info["text"],
        },
        "event": event.model_dump(),
    }

    def validate(raw):
        issues = {}
        try:
            art = EventArtifacts.model_validate(raw)
        except ValidationError as error:
            return None, {"schema": "; ".join(_pydantic_error_list(error)[:8])}

        all_texts = [
            ("v1_clause", art.v1_clause),
            ("v2_candidate_doc", art.v2_candidate_doc),
            ("publication_notice", art.publication_notice),
            *[(f"chat_thread[{i}]", t.text) for i, t in enumerate(art.chat_thread)],
            *[(f"meeting_notes[{i}]", m.text) for i, m in enumerate(art.meeting_notes)],
        ]
        for field_name, txt in all_texts:
            if META_LEAK_RE.search(txt):
                issues[field_name] = "包含不自然的元话术或提示词残余，请改写为真实职场表达"

        for i, turn in enumerate(art.chat_thread):
            if PREMATURE_ACTIVE_RE.search(turn.text):
                issues[f"chat_thread[{i}].timeline"] = (
                    "群聊发生在正式发布之前，不能声称新口径已生效或已按新版执行，请改为“目前仍按旧规、待公告后切换”"
                )
        for i, note in enumerate(art.meeting_notes):
            if PREMATURE_ACTIVE_RE.search(note.text):
                issues[f"meeting_notes[{i}].timeline"] = (
                    "会议发生在正式发布之前，不能将拟定方案写成当前已执行口径"
                )

        if IMMEDIATE_EFFECTIVE_RE.search(art.publication_notice):
            issues["publication_notice.effective"] = (
                "不要写“自即日起/立即生效”，请改为“自本通知注明的生效时间起执行”以匹配定时生效窗口"
            )

        # Auto-align proposal index if the model pointed to the compromise turn while another turn has the exact proposal.
        def _matches_proposal(txt: str) -> bool:
            return bool(TENTATIVE_RE.search(txt)) and any(contains_term(txt, t) for t in event.proposed_key_terms)

        if not _matches_proposal(art.chat_thread[art.proposal_chat_index].text):
            for idx, turn in enumerate(art.chat_thread):
                if _matches_proposal(turn.text):
                    art.proposal_chat_index = idx
                    break
        if not _matches_proposal(art.meeting_notes[art.proposal_meeting_index].text):
            for idx, note in enumerate(art.meeting_notes):
                if _matches_proposal(note.text):
                    art.proposal_meeting_index = idx
                    break

        prop_chat = art.chat_thread[art.proposal_chat_index].text
        if not TENTATIVE_RE.search(prop_chat):
            issues["proposal_chat"] = "该条发言需带有提议/讨论/待确认语气，不能写成已拍板口径"
        if not any(contains_term(prop_chat, term) for term in event.proposed_key_terms):
            issues["proposal_chat_term"] = f"请在这条讨论发言中自然提到未批准提议「{event.proposed_key_terms[0]}」"

        prop_meet = art.meeting_notes[art.proposal_meeting_index].text
        if not TENTATIVE_RE.search(prop_meet):
            issues["proposal_meeting"] = "该条纪要需标明提议仍在讨论或待确认"
        if not any(contains_term(prop_meet, term) for term in event.proposed_key_terms):
            issues["proposal_meeting_term"] = f"请在这条会议纪要中自然记录未批准提议「{event.proposed_key_terms[0]}」"

        if not any(contains_term(art.publication_notice, term) for term in event.published_key_terms):
            issues["publication_notice"] = f"正式发布通知需明确写出最终批准的新口径「{event.published_key_terms[0]}」"

        return (art if not issues else None), issues

    return _run_with_repair(
        checkpoint,
        corpus.id,
        "render",
        f"artifacts-{event.event_key}",
        model,
        OVERLAY_ARTIFACTS_PROMPT,
        payload,
        EventArtifacts.model_json_schema(),
        validate,
    )


def generate_event_questions(checkpoint, corpus, events, sibling_by_project, model):
    projects = {p.id: p for p in corpus.projects}
    event_briefs = []
    for ev in events:
        proj = projects[ev.project_id]
        sib = sibling_by_project[ev.project_id]
        event_briefs.append({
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
            "forbidden_answer_terms": (
                list(ev.old_key_terms) + list(ev.proposed_key_terms) + list(ev.published_key_terms)
                if ev.change_kind == "numeric_evolution"
                else []
            ),
        })
    payload = {"company_name": corpus.company_name, "events": event_briefs}
    by_key = {ev.event_key: ev for ev in events}

    def validate(raw):
        issues = {}
        # Normalize placeholder variations in-place before strict schema check.
        if isinstance(raw, dict) and isinstance(raw.get("items"), list):
            for row in raw["items"]:
                if isinstance(row, dict):
                    for qf in ("historical_question", "future_question"):
                        if isinstance(row.get(qf), str):
                            row[qf] = normalize_time_placeholder(row[qf])
        try:
            batch = EventQuestionBatch.model_validate(raw)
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
            sib = sibling_by_project[ev.project_id]
            # Collect ALL issues for this item at once (never elif-masking).
            if not any(alias in item.current_question for alias in (proj.title, *proj.aliases)):
                issues[f"{p}.current_question.alias"] = f"需自然提及「{proj.aliases[0]}」或项目名以明确指代对象"
            if item.historical_question.count("【时间】") != 1:
                issues[f"{p}.historical_question"] = "需包含恰好一个字面占位符【时间】"
            if item.future_question.count("【时间】") != 1:
                issues[f"{p}.future_question"] = "需包含恰好一个字面占位符【时间】"
            if ev.change_kind == "shared_override":
                if not item.sibling_question:
                    issues[f"{p}.sibling_question"] = "shared_override 事件必须填写 sibling_question"
                elif not any(alias in item.sibling_question for alias in (sib.title, *sib.aliases)):
                    issues[f"{p}.sibling_question.alias"] = f"sibling_question 需提及隔壁项目「{sib.aliases[0]}」"
            if ev.change_kind == "numeric_evolution":
                secret_terms = [*ev.old_key_terms, *ev.proposed_key_terms, *ev.published_key_terms]
                for qf in ("current_question", "historical_question", "future_question"):
                    qtxt = getattr(item, qf)
                    leaked = [t for t in secret_terms if contains_term(qtxt, t)]
                    if leaked:
                        issues[f"{p}.{qf}.leak"] = f"题干泄露了数值答案 {leaked}，请省略具体数值"

        missing = [k for k in by_key if k not in seen]
        if missing:
            issues["missing_events"] = f"缺少以下事件的题包：{missing}"
        return (batch if not issues else None), issues

    return _run_with_repair(
        checkpoint,
        corpus.id,
        "questions",
        "event-questions",
        model,
        EVENT_QUESTIONS_PROMPT,
        payload,
        EventQuestionBatch.model_json_schema(),
        validate,
    )


def _generate_preserved_batch(checkpoint, corpus, label, prompt, payload, batch_cls, item_cls, target_count, item_validator, model):
    """Generate a list of cases, preserving valid items across repairs and only topping up bad/missing ones."""
    schema = batch_cls.model_json_schema()
    raw = checkpoint.run(
        corpus.id,
        "questions",
        label,
        model,
        prompt,
        {**payload, "target_count": target_count, "output_schema": schema},
        _json_object,
    )
    kept = []
    seen_questions = set()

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
            qkey = re.sub(r"\s+", "", parsed.question)
            if qkey in seen_questions:
                bad[f"items[{idx}]"] = "与已保留题干重复，请换一个不同角度的问题"
                continue
            item_errs = item_validator(parsed)
            if item_errs:
                bad[f"items[{idx}]"] = "; ".join(item_errs)
                continue
            seen_questions.add(qkey)
            kept.append(parsed)
            if len(kept) >= target_count:
                break
        return bad

    bad_issues = harvest(raw)
    for round_idx in range(2):
        if len(kept) >= target_count:
            break
        missing = target_count - len(kept)
        issues = {
            "missing_count": f"还需要补充 {missing} 道合法且不重复的新题（只需返回这 {missing} 道）",
            **bad_issues,
        }
        checkpoint.record_render_issues(
            corpus.id,
            label,
            round_idx,
            issues,
            {"kept_count": len(kept), "kept_questions": [item.question for item in kept]},
        )
        repair_raw = checkpoint.run(
            corpus.id,
            "repair",
            f"{label}-repair-{round_idx + 1}",
            model,
            prompt,
            {
                **payload,
                "target_count": missing,
                "already_kept_questions": [item.question for item in kept],
                "previous_validation_issues": issues,
                "output_schema": schema,
            },
            _json_object,
        )
        bad_issues = harvest(repair_raw)

    if len(kept) < target_count:
        raise ValueError(f"{label} produced {len(kept)}/{target_count} valid cases; last issues: {bad_issues}")
    return kept[:target_count]


def generate_basic_semantic_cases(checkpoint, corpus, count, model):
    record_map = corpus.record_map()
    valid_projects = {p.id for p in corpus.projects}
    payload = {
        "workspace_digest": corpus.digest_for_prompt(max_records_per_doc=12, max_chars=520),
        "valid_project_ids": sorted(valid_projects),
        "category": "basic_semantic",
    }

    def check_item(item):
        errs = []
        if item.project_id not in valid_projects:
            errs.append(f"project_id「{item.project_id}」无效")
        allowed_owners = {item.project_id} | ({"shared"} if item.include_shared else set())
        for rid in item.evidence_record_ids:
            if rid not in record_map:
                errs.append(f"record_id「{rid}」不存在")
            elif record_map[rid]["project_id"] not in allowed_owners:
                errs.append(f"record_id「{rid}」属于 {record_map[rid]['project_id']}，与 {item.project_id} 不符")
        if META_LEAK_RE.search(item.question):
            errs.append("题干含系统元话术")
        return errs

    return _generate_preserved_batch(
        checkpoint, corpus, "cat-basic-semantic", BASIC_SEMANTIC_PROMPT, payload,
        GroundingBatch, GroundingBatch.model_fields["items"].annotation.__args__[0],
        count, check_item, model,
    )


def generate_multi_doc_cases(checkpoint, corpus, count, model):
    record_map = corpus.record_map()
    valid_projects = {p.id for p in corpus.projects}
    payload = {
        "workspace_digest": corpus.digest_for_prompt(max_records_per_doc=12, max_chars=520),
        "valid_project_ids": sorted(valid_projects),
        "category": "multi_doc",
    }

    def check_item(item):
        errs = []
        if item.project_id not in valid_projects:
            errs.append(f"project_id「{item.project_id}」无效")
        unique_rids = list(dict.fromkeys(item.evidence_record_ids))
        if len(unique_rids) < 2:
            errs.append("multi_doc 必须引用至少 2 个不同的 record_id")
        allowed_owners = {item.project_id} | ({"shared"} if item.include_shared else set())
        for rid in unique_rids:
            if rid not in record_map:
                errs.append(f"record_id「{rid}」不存在")
            elif record_map[rid]["project_id"] not in allowed_owners:
                errs.append(f"record_id「{rid}」属于 {record_map[rid]['project_id']}，超出范围 {sorted(allowed_owners)}")
        return errs

    return _generate_preserved_batch(
        checkpoint, corpus, "cat-multi-doc", MULTI_DOC_PROMPT, payload,
        GroundingBatch, GroundingBatch.model_fields["items"].annotation.__args__[0],
        count, check_item, model,
    )


def generate_insufficient_cases(checkpoint, corpus, count, model):
    record_map = corpus.record_map()
    valid_projects = {p.id for p in corpus.projects}
    payload = {
        "workspace_digest": corpus.digest_for_prompt(max_records_per_doc=12, max_chars=650),
        "valid_project_ids": sorted(valid_projects),
        "category": "insufficient_unanswerable",
    }

    def check_item(item):
        errs = []
        if item.project_id not in valid_projects:
            errs.append(f"project_id「{item.project_id}」无效")
        allowed = {item.project_id, "shared"}
        for rid in item.related_record_ids:
            if rid not in record_map:
                errs.append(f"related_record_id「{rid}」不存在")
            elif record_map[rid]["project_id"] not in allowed:
                errs.append(f"related_record_id「{rid}」不属于 {item.project_id} 或 shared")
        if item.subtype == "partial_missing_gap" and not item.verified_facts:
            errs.append("partial_missing_gap 需提供至少 1 条 verified_facts")
        return errs

    return _generate_preserved_batch(
        checkpoint, corpus, "cat-insufficient", INSUFFICIENT_PROMPT, payload,
        InsufficientBatch, InsufficientBatch.model_fields["items"].annotation.__args__[0],
        count, check_item, model,
    )


def generate_ambiguity_cases(checkpoint, corpus, events, count, model):
    record_map = corpus.record_map()
    valid_projects = {p.id for p in corpus.projects}
    project_map = {p.id: p for p in corpus.projects}
    payload = {
        "workspace_digest": corpus.digest_for_prompt(max_records_per_doc=10, max_chars=360),
        "events_summary": [
            {"event_key": ev.event_key, "project_id": ev.project_id, "subject": ev.subject}
            for ev in events
        ],
        "valid_project_ids": sorted(valid_projects),
        "category": "ambiguity_clarify",
    }

    def check_item(item):
        errs = []
        if any(pid not in valid_projects for pid in item.scope_project_ids):
            errs.append(f"scope_project_ids 包含无效 ID：{item.scope_project_ids}")
        if item.anchor_record_id not in record_map:
            errs.append(f"anchor_record_id「{item.anchor_record_id}」不存在，必须取材于本工作区真实片段")
        else:
            rec_proj = record_map[item.anchor_record_id]["project_id"]
            if rec_proj not in set(item.scope_project_ids) | {"shared"}:
                errs.append(f"anchor_record_id 属于 {rec_proj}，与 scope_project_ids={item.scope_project_ids} 不符")
        if item.ask_for == "project":
            non_shared = [pid for pid in item.scope_project_ids if pid != "shared"]
            if len(non_shared) < 2:
                errs.append("ask_for='project' 时 scope_project_ids 需包含至少 2 个业务项目")
            else:
                for pid in non_shared:
                    proj = project_map[pid]
                    if any(alias in item.question for alias in (proj.title, *proj.aliases)):
                        errs.append(f"ask_for='project' 的歧义问句不能直接出现项目名或简称「{proj.aliases[0]}」")
        if item.ask_for == "time":
            if re.search(r"现在|目前|当前", item.question) and not re.search(r"之前|原来|旧版|那版|上次|那次|以前|当初", item.question):
                errs.append("ask_for='time' 不要问“现在/目前是多少”，请使用“之前那版/上次调整前”等含糊时间指代")
        return errs

    return _generate_preserved_batch(
        checkpoint, corpus, "cat-ambiguity", AMBIGUITY_CLARIFY_PROMPT, payload,
        ClarifyBatch, ClarifyBatch.model_fields["items"].annotation.__args__[0],
        count, check_item, model,
    )
