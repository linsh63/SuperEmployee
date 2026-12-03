"""Generate, independently review, and assemble the demo without touching seed files."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import re

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from evaluation.m5_mixed.contract import Actor, Container, Event, Project as RuntimeProject
from harness.backend.store import StoreError
from harness.synthesis.pipeline import write_json
from harness.synthesis.v4_mixed.checkpoints import CallBudgetExceeded, Checkpoints
from harness.synthesis.v4_mixed.scenario import ingestion_events

from .catalog import CHAIN, HISTORY, LIVE, PROJECTS, SHARED
from .seeds import CONTACT

VERSION = "ecommerce-demo-v1"
START = datetime(2026, 6, 1, 9, tzinfo=timezone(timedelta(hours=8)))
# Disallow new numerical facts. The reviewer checks semantic fidelity, including Chinese numerals.
NUMBER = re.compile(r"\d+(?:[.,]\d+)*(?:[%％])?")
AUTHOR = """为虚构电商公司的营销演示工作台生成中文资料。按 slots 原顺序返回
{"items":[{"id":"原样复制 slot ID","title":"文档短标题；会议或聊天填空字符串",
"text":"正文","seed_id":"种子 ID","quote":"该种子中连续的精确引文"}]}。
每条正文必须和指定项目、slot 用途相符。文档写成可独立阅读的工作资料，会议写成简明纪要，
聊天用自然的工作口语。引文必须具体且至少 12 字，不能改写或跨段拼接。正文可用原材料中可
核实的业务方法，并以场景化语气展示问题、分工建议和准备动作。任何数字、期限、规则、
角色决策或事实都要有来源支持；过往材料的数值只能以历史参考出现，不得写成当期承诺。
不得新增审批、群主拍板、金额和变更结果，不得引用来源里的人名、联系方式或账号。
文档正文 100–650 字，会议 25–200 字，聊天 12–140 字。仅返回 JSON，避免套话和重复。"""
REVIEW = """逐条交叉复核电商演示材料，返回 JSON {"rejected":[{"id":"slot ID","reason":"简述问题"}]}。
检查种子是否支持正文中的事实、规则和数字，行业/归属是否贴合项目，历史与当期是否混淆，
是否有杜撰的已决定事项、个人信息、重复灌水或脱离上下文的内容。允许不引入新业务事实的
模拟协作表述。通过的条目不填入 rejected。无问题返回空数组。"""


class Shape(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Article(Shape):
    id: str
    title: str = Field(max_length=100)
    text: str = Field(max_length=700)
    seed_id: str
    quote: str = Field(max_length=250)


class Batch(Shape):
    items: list[Article]


class Rejection(Shape):
    id: str
    reason: str = Field(min_length=1, max_length=220)


class Review(Shape):
    rejected: list[Rejection]


def slots_for(project, *, pilot=False):
    docs, meetings, messages = (12, 4, 120) if project.deep else (9, 2, 40)
    if pilot:
        docs, meetings, messages = 1, 1, 6
    slots = []
    for kind, slots_count, records_per_group, purposes in (
        ("document", docs, 1, ("来源索引与背景", "执行说明", "异常处理", "复盘要点", "跨团队依赖")),
        ("meeting", meetings, 4, ("背景事实", "讨论焦点", "执行建议", "待核实问题")),
        ("chat", 1, messages, ("共享已有信息", "执行中的疑问", "基于资料回应", "工作进度", "后续跟进")),
    ):
        for group in range(slots_count):
            for index in range(records_per_group):
                variation = group if kind == "document" else index
                slots.append({"id": f"{project.id}-{kind}-{group + 1:02d}-r{index + 1:03d}",
                              "kind": kind, "group": group, "order": index,
                              "purpose": purposes[variation % len(purposes)]})
    return slots


def selected_projects(pilot):
    return PROJECTS[:2] if pilot else PROJECTS


def plan(pilot):
    projects = selected_projects(pilot)
    slots = [slot for project in projects for slot in slots_for(project, pilot=pilot)]
    count = Counter(slot["kind"] for slot in slots)
    return {"projects": len(projects), "deep_projects": sum(project.deep for project in projects),
            "documents": count["document"] + len(projects) + len(SHARED.sources),
            "meetings": count["meeting"] // 4 + 1, "chat_groups": len(projects),
            "chat_messages": count["chat"], "live_messages": 1}


def _canonical(text):
    return re.sub(r"[\W_]+", "", text).casefold()


def _exact_quote(quote, excerpt):
    quote = quote.strip()
    if len(quote) >= 12 and quote in excerpt:
        return quote
    # Extend a distinctive verbatim fragment from its unique position. Never guess a match.
    if len(_canonical(quote)) < 6:
        return None
    start = excerpt.find(quote)
    if start < 0 or excerpt.find(quote, start + 1) >= 0:
        return None
    end = start + len(quote)
    line_start = excerpt.rfind("\n", 0, start) + 1
    line_end = excerpt.find("\n", end)
    if line_end < 0:
        line_end = len(excerpt)
    extended = excerpt[max(line_start, start - 20):min(line_end, end + 30)].strip()
    return extended if len(extended) >= 12 else None


def validate_batch(output, slots, passages, seen):
    batch = Batch.model_validate(output)
    if [row.id for row in batch.items] != [slot["id"] for slot in slots]:
        raise ValueError("invalid slot IDs, order or count")
    identities = set(seen)
    for row, slot in zip(batch.items, slots, strict=True):
        kind = slot["kind"]
        if kind != "document":
            row.title = ""
        minimum, maximum = {"document": (100, 650), "meeting": (25, 200), "chat": (12, 140)}[kind]
        if not minimum <= len(row.text.strip()) <= maximum or CONTACT.search(row.text + "\n" + row.title):
            raise ValueError(f"{row.id}: invalid body length or contact details")
        if (kind == "document") != bool(row.title.strip()):
            raise ValueError(f"{row.id}: invalid title for kind")
        if row.seed_id not in passages:
            raise ValueError(f"{row.id}: invalid seed ID")
        excerpt = passages[row.seed_id]["text"]
        quote = _exact_quote(row.quote, excerpt)
        if quote is None:
            raise ValueError(f"{row.id}: invalid exact source quote")
        row.quote = quote
        supported = set(NUMBER.findall(excerpt))
        if set(NUMBER.findall(row.text + "\n" + row.title)) - supported:
            raise ValueError(f"{row.id}: ungrounded numerical expression")
        canonical = _canonical(row.text)
        if not canonical or canonical in identities:
            raise ValueError(f"{row.id}: empty or repeated content")
        identities.add(canonical)
    return batch


def _generate_batch(project, label, batch_slots, source_map, seen, jobs, writer, reviewer):
    payload = {"pipeline": VERSION, "project": project.name, "depth": "core" if project.deep else "routine",
               "slots": batch_slots, "seeds": {key: value["text"] for key, value in source_map.items()}}
    expected = {slot["id"] for slot in batch_slots}

    def validate_review(value):
        result = Review.model_validate(value)
        ids = [rejection.id for rejection in result.rejected]
        if len(set(ids)) != len(ids) or set(ids) - expected:
            raise ValueError("invalid review slot IDs")
        return result

    for attempt in range(3):
        suffix = f"{label}-revision-{attempt}"
        batch = jobs.run(project.id, "author", suffix, writer, AUTHOR, payload,
                         lambda value: validate_batch(value, batch_slots, source_map, seen), max_tokens=6500,
                         retry_invalid_cache=True)
        rows = [row.model_dump() for row in batch.items]
        review_payload = {**payload, "items": rows}
        review = jobs.run(project.id, "review", suffix, reviewer, REVIEW, review_payload,
                          validate_review, max_tokens=2000)
        if not review.rejected:
            return batch
        if attempt == 2:
            jobs.invalidate(jobs.path_for(project.id, "author", suffix, writer, AUTHOR, payload, 6500))
            jobs.invalidate(jobs.path_for(project.id, "review", suffix, reviewer, REVIEW, review_payload, 2000))
            raise ValueError(f"{project.id} {label}: independent review rejected three drafts; rerun to retry")
        payload = {**payload, "previous_draft": rows, "review": review.model_dump()}


def _failure_details(error):
    if isinstance(error, ValidationError):
        return {"reason": "invalid_model_shape", "fields": [
            {"path": list(row["loc"]), "type": row["type"]} for row in error.errors(include_input=False)
        ]}
    if isinstance(error, StoreError):
        return {"reason": error.code}
    return {"reason": str(error)}


def generate_project(project, passages, jobs, writer, reviewer, pilot, failures=None):
    seed_ids = [f"{source}-r{ordinal}" for source, ordinals in project.sources for ordinal in ordinals]
    source_map = {key: passages[key] for key in seed_ids}
    slots = slots_for(project, pilot=pilot)
    approved = {}
    seen = set()
    for offset in range(0, len(slots), 12):
        batch_slots = slots[offset:offset + 12]
        label = f"batch-{offset // 12 + 1:02d}"
        try:
            batch = _generate_batch(project, label, batch_slots, source_map, seen, jobs, writer, reviewer)
        except CallBudgetExceeded:
            if failures is None:
                raise
            failures[label] = {"reason": "call_budget_exhausted"}
            break
        except (ValueError, StoreError) as error:
            if failures is None or (isinstance(error, StoreError)
                                    and error.code not in {"model_unavailable", "invalid_model_output"}):
                raise
            details = _failure_details(error)
            failures[label] = details
            print(f"[{project.id}] {label} deferred: {details['reason']}", flush=True)
            continue
        for slot, row in zip(batch_slots, batch.items, strict=True):
            seen.add(_canonical(row.text))
            approved[row.id] = slot, row
    return approved


def _container(root, name, title, kind, project_ids, readers, rows):
    raw = bytearray()
    records = []
    provenance = {}
    for key, text, stamp, actor, anchors in rows:
        if kind == "chat":
            raw.extend(f"[{stamp.isoformat()}] {actor}：".encode("utf-8"))
        begin = len(raw)
        raw.extend(text.encode("utf-8"))
        records.append({"id": key, "at": stamp.isoformat(), "actor_id": actor,
                        "byte_start": begin, "byte_end": len(raw)})
        provenance[key] = anchors
        raw.extend(b"\n\n")
    path = f"containers/{name}.txt"
    spec = Container(id=name, chain_id=CHAIN, kind=kind, title=title, path=path,
                     project_ids=project_ids, reader_ids=readers, records=records, available_at=records[0]["at"])
    (root / path).write_bytes(raw)
    return spec.model_dump(), provenance


def assemble(root, projects, passages, generated):
    (root / "containers").mkdir()
    (root / "live").mkdir()
    containers, provenance = [], {}
    actors = [Actor(id="cross-ops", name="跨项目运营", memberships={
        "shared": "member", **{p.id: "member" for p in projects},
    }), Actor(id="new-joiner", name="新员工", memberships={"shared": "member"})]

    def add(*args):
        container, record_anchors = _container(root, *args)
        containers.append(container)
        provenance.update(record_anchors)

    def archives(project, actor, readers, split):
        for archive, sources in enumerate(split, 1):
            rows = []
            for source_id, ordinals in sources:
                for ordinal in ordinals:
                    key = f"{source_id}-r{ordinal}"
                    rows.append((f"{project.id}-archive-{archive}-r{len(rows) + 1}", passages[key]["text"],
                                 START, actor, [{"seed_id": key}]))
            add(f"{project.id}-archive-{archive}", f"{project.name} · 历史参考 {archive}", "document", [project.id],
                readers, rows)

    everyone = ["cross-ops", "new-joiner", *(f"{p.id}-{role}" for p in projects for role in ("owner", "member"))]
    archives(SHARED, "cross-ops", everyone, [(source,) for source in SHARED.sources])
    for project in projects:
        owner, member = (f"{project.id}-{role}" for role in ("owner", "member"))
        actors.extend([Actor(id=owner, name=f"{project.name}负责人", memberships={"shared": "member", project.id: "owner"}),
                       Actor(id=member, name=f"{project.name}成员", memberships={"shared": "member", project.id: "member"})])
        readers = ["cross-ops", owner, member]
        archives(project, owner, readers, [project.sources])
        groups = {}
        for slot, row in generated[project.id].values():
            groups.setdefault((slot["kind"], slot["group"]), []).append((slot, row))
        for (kind, group), items in groups.items():
            start = START + timedelta(days=1 + group, hours={"document": 0, "meeting": 3, "chat": 6}[kind])
            rows = [(row.id, row.text.strip(), start + timedelta(minutes=slot["order"] if kind == "chat" else 0),
                     owner if slot["order"] % 3 == 0 else member, [{"seed_id": row.seed_id, "quote": row.quote.strip()}])
                    for slot, row in items]
            title = items[0][1].title.strip() if kind == "document" else (
                f"{project.name} · {'跟进会议 ' + str(group + 1) if kind == 'meeting' else '项目群'}"
            )
            add(f"{project.id}-{kind}-{group + 1:02d}", title, kind, [project.id], readers, rows)
    past = START + timedelta(days=13)
    add("marketing-sync", "618与旗舰店 · 营销联席周会", "meeting", ["campaign-618", "campaign-flagship"],
        ["cross-ops"], [(f"marketing-sync-r{index}", passages[key]["text"], past, f"{pid}-member",
                         [{"seed_id": key}]) for index, (key, (pid, _)) in enumerate(HISTORY.items(), 1)])
    write_json(root / "runtime.json", {
        "dataset_id": "ecommerce-618-final-demo", "schema_version": VERSION, "split": "dev",
        "projects": [RuntimeProject(id=p.id, name=p.name, aliases=list(p.aliases)).model_dump()
                     for p in (*projects, SHARED)],
        "actors": [actor.model_dump() for actor in actors], "containers": containers,
        "events": [Event.model_validate(event).model_dump(exclude_none=True)
                   for container in containers for event in ingestion_events(container)],
        "checkpoints": [],
    })
    write_json(root / "provenance.json", {"records": provenance, "seeds": {
        key: {field: val for field, val in value.items() if field != "text"} for key, value in passages.items()
    }})
    write_json(root / "live" / "feishu-update.json", {
        "project_id": "campaign-618", "scenario_actor_id": "campaign-618-owner", "original_record_id": LIVE,
        "text": passages[LIVE]["text"], "question": "618专项目前预算执行率的考核权重是多少？提议和最后的结论有什么区别？",
        "before": "能引用待确认的 10%→20% 提议，无法确认已经调整。",
        "after": "能引用飞书中的拍板消息，指出宣布的权重由 10% 调整为 20%。",
        "contrast_question": "旗舰店这边准备把一部分推广预算挪去做 KOL 吗？提成口径有结论了吗？",
    })
    return containers


def generate(root, cache, passages, digests, writer, reviewer, *, pilot=False, workers=2, max_calls=800):
    projects = selected_projects(pilot)
    jobs = Checkpoints(cache, max_calls)
    failures = {project.id: {} for project in projects}
    planned = {project.id: len(slots_for(project, pilot=pilot)) for project in projects}
    progress = cache.parent / "progress.json"
    generated = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {project.id: pool.submit(generate_project, project, passages, jobs, writer, reviewer, pilot,
                                           failures[project.id]) for project in projects}
        generated = {key: future.result() for key, future in futures.items()}
    gaps = {key: {"approved": len(generated[key]), "planned": planned[key], "deferred_batches": failures[key]}
            for key in planned if len(generated[key]) != planned[key]}
    write_json(progress, {"status": "incomplete" if gaps else "ready_to_assemble",
                          "approved_records": sum(len(rows) for rows in generated.values()),
                          "planned_records": sum(planned.values()), "gaps": gaps,
                          "calls": jobs.calls, "checkpoint_hits": jobs.hits})
    if gaps:
        pending = sum(planned[key] - len(generated[key]) for key in gaps)
        raise ValueError(f"{pending} records still pending; see {progress}; rerun the same command to resume")
    containers = assemble(root, projects, passages, generated)
    inventory = plan(pilot)
    actual = Counter(container["kind"] for container in containers)
    if (actual["document"], actual["meeting"], actual["chat"],
        sum(len(c["records"]) for c in containers if c["kind"] == "chat")) != (
        inventory["documents"], inventory["meetings"], inventory["chat_groups"], inventory["chat_messages"]
    ):
        raise ValueError("incomplete demo inventory")
    write_json(root / "manifest.json", {
        "profile": "pilot" if pilot else "full", "inventory": inventory, "pipeline": VERSION,
        "author_model": writer.name, "review_model": reviewer.name, "seed_sha256": digests,
        "invocation": {"calls": jobs.calls, "checkpoint_hits": jobs.hits, "tokens": dict(jobs.usage)},
        "sha256": {str(path.relative_to(root)): sha256(path.read_bytes()).hexdigest()
                   for path in sorted(root.rglob("*")) if path.is_file()},
    })
