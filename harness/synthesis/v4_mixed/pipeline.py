"""Generate and audit complete mixed-source event chains with two model families."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from evaluation.m5_mixed.contract import DATASET_ID, SCHEMA_VERSION, freeze_bundle, validate_bundle
from harness.synthesis.pipeline import write_json

from .authoring import (
    ChainPlan, PLAN_PROMPT, PROMPT_VERSION, QuestionBatch, QUESTION_PROMPT, RenderedBatch, RENDER_PROMPT,
    ReviewBatch, REVIEW_PROMPT,
)
from .profiles import FULL_PROFILE, SHARED_PROJECT, profile_counts
from .scenario import (
    ACTOR_NAMES, actors, container_slots, delivery_slot, evaluation_slots, ingestion_events, seed_assignments,
    seed_excerpt, serialize_container,
)


RENDER_BATCH_SIZE = 18
QUESTION_BATCH_SIZE = 4
MAX_REVIEW_ATTEMPTS = 4
CHAT_SPEAKER_PREFIX_RE = re.compile(
    r"^(?:\[[^\]]{1,32}\]\s*)?(?:"
    + "|".join(re.escape(name) for name in (
        *ACTOR_NAMES.values(),
        *ACTOR_NAMES.keys(),
        "发言人", "运营交叉组", "交叉运营组", "项目负责人", "管理员",
    ))
    + r")(?:\s*[（(][^）)]{1,20}[）)])?\s*[：:]"
)
CHAT_TIMESTAMP_PREFIX_RE = re.compile(
    r"^\[(?:\d{4}-\d{2}-\d{2}[T\s])?\d{1,2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:\d{2})?\]"
)
ASSISTANT_CLARIFY_PATTERNS = (
    "你问的是", "您问的是", "请问你", "请问您", "你是指", "您是指",
    "哪条线", "哪块业务", "哪个项目", "还是",
)
FORBIDDEN_META_TOKENS = ("OfficePrism", *ACTOR_NAMES.keys())


class AuditRejected(ValueError):
    """An independent reviewer identified an unsupported annotation or scenario."""


def _batches(items, size):
    return (items[lo:lo + size] for lo in range(0, len(items), size))


def _exact_ids(entries, field, expected):
    if [getattr(entry, field) for entry in entries] != list(expected):
        raise ValueError("stage must return every requested ID in the original order")


def _review(checkpoints, chain_id, label, reviewer, items, context):
    def verify(raw):
        batch = ReviewBatch.model_validate(raw)
        _exact_ids(batch.items, "id", (item["id"] for item in items))
        return batch

    report = checkpoints.run(
        chain_id, "review", label, reviewer, REVIEW_PROMPT, {
            "context": context, "items": items,
        }, verify, max_tokens=4500,
        cache_if=lambda batch: all(item.supported and item.independently_agrees for item in batch.items),
    )
    rejected = [f"{item.id}: {item.reason[:140]}" for item in report.items
                if not (item.supported and item.independently_agrees)]
    if rejected:
        raise AuditRejected(f"Oracle rejected {', '.join(rejected)[:1800]}")
    return [item.model_dump() for item in report.items]


def _reviewed(checkpoints, chain_id, label, model, reviewer, *, stage, prompt, payload,
              validate, items, context, max_tokens):
    approved = checkpoints.approved_path(chain_id, stage, label, model, reviewer, prompt, payload, max_tokens)
    cached = checkpoints.load_approved(approved, validate)
    if cached is not None:
        return cached
    current_payload = payload
    for attempt in range(MAX_REVIEW_ATTEMPTS):
        key = f"{label}-{attempt}"
        draft_path = checkpoints.path_for(chain_id, stage, key, model, prompt, current_payload, max_tokens)
        result = checkpoints.run(chain_id, stage, key, model, prompt, current_payload, validate, max_tokens=max_tokens)
        try:
            verdicts = _review(checkpoints, chain_id, key + "-oracle", reviewer, items(result), context)
        except AuditRejected as error:
            checkpoints.invalidate(draft_path)
            print(f"[{chain_id}] {key} rejected ({attempt + 1}/{MAX_REVIEW_ATTEMPTS}): {str(error)[:240]}", flush=True)
            if attempt + 1 >= MAX_REVIEW_ATTEMPTS:
                raise
            guidance = (
                "请严格对照被拒的 record id 修正分类与时间线一致性："
                "1) classification=fact 只写该项目底稿中已有的静态基础规则或常规字段，绝不在 fact 槽位里宣布或复述任何改期、例会安排调整、取消或 Owner 拍板动作；"
                "2) classification=proposal 或 suspected_rule_change 若出现在先前会议拍板/取消之后，请顺着时间线写成针对落地例外或新情况的补充提议/新口径冲突复议，明确标注仍待 Owner 再次审核，不违背先前决定；"
                "3) classification=ambiguous（project_ids为空）不得出现任何可指向单一项目的名称、主题或词汇（连“费用标准”“接待”“盘点”都不要出现，只用“刚才提到的那条安排/那个流程口径/这份待确认材料”等纯泛指表述）。"
            ) if stage == "render" else (
                "请严格对照审阅意见修正被拒项："
                "1) 可答题（answered / pending_confirmation）的 answer_facts 必须覆盖每个 mandatory_record_id（各1条），"
                "若问题涉及截至 asked_at 已发生的 Owner 拍板或审阅指出遗漏某条 eligible_record_ids（如 owner_decision），"
                "可将对应 record_id 一并加入 answer_facts（总数<=3）和 required_any_of，或将题干收窄至仅询问 mandatory_record_ids 中的静态事实，绝不张冠李戴；"
                "2) 每条 answer_facts 的 quote 必须是所引用 record_id 原文中的逐字连续子串；"
                "3) evidence_gap（insufficient_evidence）题必须提问截至 asked_at 的全部可用原文（含基线文档与 Owner 拍板）中确实缺失的细节，"
                "绝不能提问已被 Owner 拍板或基线文档明确回答过的内容。"
            )
            current_payload = {
                **payload,
                "previous_rejected_draft": result.model_dump(),
                "oracle_repair_reason": str(error),
                "repair_guidance": guidance,
            }
            continue
        checkpoints.save_approved(approved, result.model_dump(), verdicts)
        return result, verdicts


def _make_plan(chain, anchor_sources, projects, checkpoints, model, reviewer):
    anchors = {pid: seed_excerpt(source) for pid, source in anchor_sources.items()}

    def verify(raw):
        plan = ChainPlan.model_validate(raw)
        _exact_ids(plan.storylines, "project_id", chain.projects)
        for story in plan.storylines:
            if story.anchor_id != anchors[story.project_id]["anchor_id"]:
                raise ValueError("storyline referred to a different source anchor")
            if len({story.baseline, story.proposal, story.change}) != 3:
                raise ValueError("baseline, proposal, and proposed change must differ")
        return plan

    def plan_items(plan):
        return [{"id": story.project_id, "kind": "plan", "story": story.model_dump()}
                for story in plan.storylines] + [{
                    "id": SHARED_PROJECT, "kind": "plan", "story": plan.shared_context,
                }]

    return _reviewed(checkpoints, chain.id, "plan", model, reviewer, stage="plan", prompt=PLAN_PROMPT,
                     payload={"projects": projects, "anchors": anchors}, validate=verify,
                     items=plan_items, context={"projects": projects, "anchors": anchors}, max_tokens=3000)


def _render_container(chain, spec, plan, projects, checkpoints, model, reviewer, prior, earlier_changes):
    title = None
    rows = {}
    audits = []
    current_changes = []
    for index, slots in enumerate(_batches(spec["records"], RENDER_BATCH_SIZE)):
        label = f"{spec['id']}-render-{index + 1:02d}"
        context = {"kind": spec["kind"], "projects": projects, "plan": plan,
                   "context_before": (prior + list(rows.values()))[-10:],
                   "earlier_changes": (earlier_changes + current_changes)[-18:]}

        def verify(raw):
            batch = RenderedBatch.model_validate(raw)
            if index == 0 and batch.title is None:
                raise ValueError("first batch requires a natural source title")
            _exact_ids(batch.records, "id", (record["id"] for record in slots))
            substantive = {}
            bad_format = []
            bad_prefixes = []
            duplicates = []
            existing = set(rows.values())
            for slot, result in zip(slots, batch.records, strict=True):
                text = result.text
                if "\n" in text or "\r" in text or any(identifier in text for identifier in (
                    slot["id"], spec["id"], *chain.projects, slot.get("matter_id", "<unused>"), *FORBIDDEN_META_TOKENS,
                )):
                    bad_format.append(slot["id"])
                if spec["kind"] == "chat" and (
                    CHAT_SPEAKER_PREFIX_RE.match(text) or CHAT_TIMESTAMP_PREFIX_RE.match(text)
                ):
                    bad_prefixes.append(slot["id"])
                if slot["classification"] != "noise":
                    if text in existing or text in substantive:
                        duplicates.append(slot["id"])
                    substantive[text] = slot["id"]
            if bad_format:
                raise ValueError(
                    f"raw records ({', '.join(bad_format)}) must be one natural paragraph without internal identifiers"
                )
            if bad_prefixes:
                raise ValueError(
                    f"chat records ({', '.join(bad_prefixes)}) must not start with a speaker prefix; "
                    "remove the leading timestamp or speaker name because the serializer adds timestamp and speaker"
                )
            if duplicates:
                raise ValueError(
                    f"substantive rendered records duplicate earlier text ({', '.join(duplicates)}); "
                    "rewrite each listed id with distinct wording while keeping meaning and classification"
                )
            return batch

        def render_items(batch):
            return [{"kind": "record", **slot, "text": result.text}
                    for slot, result in zip(slots, batch.records, strict=True)]

        prompt_slots = [
            {k: v for k, v in slot.items() if k != "actor_id"} | {"speaker": ACTOR_NAMES.get(slot["actor_id"], slot["actor_id"])}
            for slot in slots
        ]
        batch, verdicts = _reviewed(
            checkpoints, chain.id, label, model, reviewer, stage="render", prompt=RENDER_PROMPT,
            payload={**context, "slots": prompt_slots, "need_title": index == 0}, validate=verify,
            items=render_items, context=context, max_tokens=6000,
        )
        if index == 0:
            title = batch.title
        rows.update((item.id, item.text) for item in batch.records)
        current_changes.extend({**slot, "text": rows[slot["id"]]}
                               for slot in slots if "matter_id" in slot)
        audits.extend(verdicts)
    container, annotations, raw = serialize_container(spec, title, rows.values())
    return container, annotations, raw, rows, audits, current_changes


def _validate_question(question, slot, texts, projects=()):
    evidence = set(slot["eligible_ids"])
    required = set(slot["required_ids"])
    anchored = {fact.record_id for fact in question.answer_facts}
    if not required:
        if question.answer_facts:
            raise ValueError(
                f"{question.id}: unexpected answer_facts for abstention or clarification "
                f"(expected_status={slot['status']}, mandatory_record_ids=[]; set answer_facts=[] and required_any_of=[])"
            )
        if question.required_any_of:
            raise ValueError(
                f"{question.id}: unexpected evidence for abstention or clarification "
                f"(expected_status={slot['status']}; set required_any_of=[])"
            )
    else:
        missing = sorted(required - anchored)
        not_eligible = sorted(anchored - evidence)
        if missing or not_eligible:
            raise ValueError(
                f"{question.id}: facts must cover every mandatory span and use eligible_record_ids "
                f"(missing={missing}, not_eligible={not_eligible})"
            )
        if len({fact.claim for fact in question.answer_facts}) != len(question.answer_facts):
            raise ValueError(f"{question.id}: answer_facts contains duplicate claims")
        if not question.required_any_of:
            raise ValueError(f"{question.id}: answerable checkpoint needs a complete evidence set")
        for group in question.required_any_of:
            gset = set(group)
            if not anchored <= gset <= evidence or len(gset) != len(group):
                raise ValueError(
                    f"{question.id}: evidence set contains forbidden or missing anchors "
                    f"(group={group} must cover answer_facts {sorted(anchored)} within eligible_record_ids; "
                    f"missing={sorted(anchored - gset)}, not_eligible={sorted(gset - evidence)})"
                )
    if set(question.ambiguity_record_ids) != set(slot["ambiguity_ids"]):
        raise ValueError(
            f"{question.id}: clarification anchors do not match "
            f"(expected={slot['ambiguity_ids']}, got={question.ambiguity_record_ids})"
        )
    for fact in question.answer_facts:
        if fact.quote not in texts[fact.record_id]:
            raise ValueError(
                f"{question.id}: evidence quote for {fact.record_id} is not an exact raw span "
                f"(got {fact.quote!r}; copy an exact contiguous substring verbatim from records[{fact.record_id}].text)"
            )
    if slot["forbidden_ids"] and not question.forbidden_facts:
        raise ValueError(f"{question.id}: forbidden_facts must list 1-3 prohibited claims from counterevidence")
    if {fact.claim for fact in question.answer_facts}.intersection(question.forbidden_facts):
        raise ValueError(f"{question.id}: a correct fact is also forbidden")
    if any(token in question.question for token in (*FORBIDDEN_META_TOKENS, *(p for p in slot["project_ids"] if p != "shared"))):
        raise ValueError(f"{question.id}: employee wording contains internal or benchmark identifiers")
    if slot["status"] == "clarify":
        if any(phrase in question.question for phrase in ASSISTANT_CLARIFY_PATTERNS):
            raise ValueError(
                f"{question.id}: clarify question must be an ambiguous employee question, not an assistant clarification prompt"
            )
        project_tokens = [
            token for item in projects if item["id"] in slot["project_ids"] and item["id"] != SHARED_PROJECT
            for token in (item["name"], *item.get("aliases", ())) if token
        ]
        if any(token in question.question for token in project_tokens):
            raise ValueError(f"{question.id}: clarify question must omit explicit project names or aliases")


def _generate_questions(chain, slots, texts, source_records, plan, projects, checkpoints, model, reviewer):
    questions = []
    audits = []
    seen = set()
    for index, group in enumerate(_batches(slots, QUESTION_BATCH_SIZE), 1):
        inputs = []
        for case in group:
            def excerpts(ids):
                return [{"id": rid, "at": source_records[rid]["at"], "text": texts[rid],
                         "project_ids": source_records[rid]["project_ids"],
                         "classification": source_records[rid]["classification"]} for rid in ids]

            counterevidence = case["forbidden_ids"][:4]
            if case["checkpoint"]["category"] == "chat_prefix" and case["forbidden_ids"]:
                future = case["forbidden_ids"][-1]
                if future not in counterevidence:
                    counterevidence.append(future)
            inputs.append({
                "id": case["checkpoint"]["id"], "category": case["checkpoint"]["category"],
                "asked_at": case["checkpoint"]["at"], "project_ids": case["project_ids"],
                "expected_status": case["status"], "mandatory_record_ids": case["required_ids"],
                "ambiguity_record_ids": case["ambiguity_ids"], "eligible_record_ids": case["eligible_ids"],
                "forbidden_record_ids": case["forbidden_ids"],
                "records": excerpts(case["eligible_ids"]), "counterevidence": excerpts(counterevidence),
            })

        def verify(raw):
            batch = QuestionBatch.model_validate(raw)
            _exact_ids(batch.questions, "id", (entry["id"] for entry in inputs))
            wording = {question.question for question in batch.questions}
            if len(wording) != len(batch.questions) or wording.intersection(seen):
                raise ValueError("repeated employee question wording")
            errors = []
            for question, case in zip(batch.questions, group, strict=True):
                try:
                    _validate_question(question, case, texts, projects)
                except ValueError as error:
                    errors.append(str(error))
            if errors:
                raise ValueError("; ".join(errors))
            return batch

        def question_items(batch):
            return [{"kind": "question", "proposal": question.model_dump(), **assumptions}
                    for question, assumptions in zip(batch.questions, inputs, strict=True)]

        context = {"projects": projects, "plan": plan}
        owner_decisions = [
            {"id": rid, "at": row["at"], "project_ids": row["project_ids"], "text": texts[rid]}
            for rid, row in source_records.items()
            if row["classification"] == "owner_decision" and rid in texts
        ]
        review_context = {**context, "owner_decisions": owner_decisions}
        batch, verdicts = _reviewed(
            checkpoints, chain.id, f"questions-{index:02d}", model, reviewer, stage="questions",
            prompt=QUESTION_PROMPT, payload={**context, "slots": inputs}, validate=verify,
            items=question_items, context=review_context, max_tokens=4800,
        )
        questions.extend(batch.questions)
        seen.update(question.question for question in batch.questions)
        audits.extend(verdicts)
    return questions, audits


def _gold_point(checkpoint, project_ids=(), statuses=(), **fields):
    return {
        "id": checkpoint["id"], "allowed_projects": list(project_ids), "required_statuses": list(statuses),
        "required_any_of": [], "forbidden_record_ids": [], "answer_facts": [], "forbidden_facts": [],
        "expected_actions": [], "expected_state": {}, **fields,
    }


def _qa_gold(slot, question):
    checkpoint = {**slot["checkpoint"], "question": question.question}
    gold = _gold_point(
        checkpoint, slot["project_ids"], [slot["status"]], answer_facts=[f.claim for f in question.answer_facts],
        required_any_of=question.required_any_of, forbidden_facts=question.forbidden_facts,
        forbidden_record_ids=slot["forbidden_ids"],
    )
    anchors = [{"fact": item.claim, "record_id": item.record_id, "quote": item.quote}
               for item in question.answer_facts]
    if question.ambiguity_record_ids:
        gold["clarification"] = {"ask_for": "project", "candidate_project_ids": slot["project_ids"],
                                 "ambiguity_record_ids": question.ambiguity_record_ids}
    return checkpoint, gold, anchors


def _chain(index, chain, seed_map, project_map, checkpoints, model, reviewer):
    projects = [project_map[pid] for pid in (*chain.projects, SHARED_PROJECT)]
    plan, plan_audits = _make_plan(chain, seed_map, projects, checkpoints, model, reviewer)
    plan_data = plan.model_dump()
    specs = container_slots(chain, index)
    assets, sources, records, text_map, events, record_audits = {}, [], [], {}, [], []
    earlier_changes = []
    for spec in specs:
        container, labels, raw, texts, audits, changes = _render_container(
            chain, spec, plan_data, projects, checkpoints, model, reviewer, list(text_map.values()), earlier_changes,
        )
        earlier_changes.extend(changes)
        assets[container["path"]] = raw
        sources.append(container)
        records.extend(labels)
        text_map.update(texts)
        events.extend(ingestion_events(container))
        record_audits.extend(audits)
        for label, row in zip(labels, container["records"], strict=True):
            if label["classification"] == "owner_decision":
                events.append({
                    "id": f"{row['id']}-confirmed", "chain_id": chain.id, "kind": "owner_confirmed", "at": row["at"],
                    "actor_id": row["actor_id"], "container_id": container["id"], "record_id": row["id"], "payload": {},
                })
    slots, writes = evaluation_slots(chain, specs)
    source_records = {row["id"]: row for spec in specs for row in spec["records"]}
    questions, question_audits = _generate_questions(
        chain, slots, text_map, source_records, plan_data, projects, checkpoints, model, reviewer,
    )
    delivery_checkpoint, delivery_gold, delivery_events = delivery_slot(chain, specs, slots, index)
    events.extend(delivery_events)
    runtime_points, expected, quotes = [], [], {}
    for slot, question in zip(slots, questions, strict=True):
        checkpoint, gold, anchors = _qa_gold(slot, question)
        runtime_points.append(checkpoint)
        expected.append(gold)
        quotes[checkpoint["id"]] = anchors
    for checkpoint, assertions in (*writes, (delivery_checkpoint, delivery_gold)):
        runtime_points.append(checkpoint)
        expected.append(_gold_point(checkpoint, **assertions))
    if Counter(point["kind"] for point in runtime_points) != {
        "write": chain.write_checkpoints, "qa": chain.qa_checkpoints - 1, "delivery": 1,
    }:
        raise ValueError(f"{chain.id}: result does not meet the locked checkpoint budget")
    return (assets, sources, records, events, runtime_points, expected, {
        "plan": plan_audits, "records": record_audits, "questions": question_audits, "evidence_quotes": quotes,
    })


def generate_dataset(corpus, destination, checkpoints, model, reviewer, *, generator_family, reviewer_family,
                     workers=4, profile=FULL_PROFILE):
    """Stage both splits, check the whole bundle and atomically publish its frozen directory."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"output already exists: {destination}; use a new output path")
    if not generator_family or not reviewer_family or generator_family.casefold() == reviewer_family.casefold():
        raise ValueError("Gate 3 requires an independent reviewer from a different model family")
    project_ids = {SHARED_PROJECT, *(pid for chain in profile for pid in chain.projects)}
    project_map = {row.id: {"id": row.id, "name": row.title, "aliases": list(row.aliases)}
                   for row in corpus.projects if row.id in project_ids}
    seeds = seed_assignments(corpus, profile)

    def build(pair):
        index, chain = pair
        try:
            return _chain(index, chain, seeds[chain.id], project_map, checkpoints, model, reviewer)
        except Exception as error:
            print(f"[{chain.id}] FAILED: {type(error).__name__}: {error}", flush=True)
            raise

    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(build, enumerate(profile)))

    manifest_info = {
        "prompt_version": PROMPT_VERSION, "model": model.name, "model_family": generator_family,
        "oracle": reviewer.name, "oracle_family": reviewer_family, "profile": profile_counts(profile),
        "gates": {
            "structure_timeline": "passed", "exact_evidence": "passed",
            "independent_oracle": "passed", "sha256_freeze": "passed",
        },
        "provider_calls": dict(checkpoints.stages), "cached_calls": checkpoints.hits,
        "token_usage": dict(checkpoints.usage),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temporary:
        ready = Path(temporary) / "ready"
        for split in ("dev", "holdout"):
            metadata = {"dataset_id": DATASET_ID, "schema_version": SCHEMA_VERSION, "split": split}
            runtime = {**metadata, "projects": list(project_map.values()),
                       "actors": [{**actor, "memberships": {key: value for key, value in actor["memberships"].items()
                                                          if key in project_map}} for actor in actors()],
                       "containers": [], "events": [], "checkpoints": []}
            gold = {**metadata, "records": [], "checkpoints": []}
            provenance = {}
            split_dir = ready / split
            for chain, result in zip(profile, results, strict=True):
                if chain.split != split:
                    continue
                assets, sources, records, events, points, expected, audits = result
                provenance[chain.id] = {
                    "seed_anchors": [{**seed_excerpt(source), "source_sha256": list(source.file_hashes)}
                                     for source in seeds[chain.id].values()],
                    **audits,
                }
                for name, body in assets.items():
                    path = split_dir / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(body)
                runtime["containers"].extend(sources)
                runtime["events"].extend(events)
                runtime["checkpoints"].extend(points)
                gold["records"].extend(records)
                gold["checkpoints"].extend(expected)
            for name in ("events", "checkpoints"):
                runtime[name].sort(key=lambda row: (row["at"], row["id"]))
            validate_bundle(runtime, gold, split_dir)
            write_json(split_dir / "runtime.json", runtime)
            write_json(split_dir / "gold.json", gold)
            write_json(split_dir / "quality-audit.json", provenance)
        manifest = freeze_bundle(ready, manifest_info)
        ready.rename(destination)
    return manifest
