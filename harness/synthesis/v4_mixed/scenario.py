"""Deterministic event slots, context boundaries, and exact source serialization."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from .profiles import PROJECT_PAIRS, SHARED_PROJECT, ChainBudget


TZ = ZoneInfo("Asia/Shanghai")
BASE_TIME = datetime(2026, 12, 1, 9, 0, tzinfo=TZ)
OWNER_IDS = dict(zip((pid for pair in PROJECT_PAIRS for pid in pair),
                     ("lin-lan", "shen-yue", "chen-mo", "zhao-heng")))
ACTOR_NAMES = dict(zip(OWNER_IDS.values(), ("林岚", "沈悦", "陈默", "赵衡"))) | {
    "shared-owner": "韩雪",
    "cross-ops": "唐骏",
    "marketing-intern": "程晓",
    "operations-intern": "何宁",
}


def actors():
    memberships = {project: "member" for project in (SHARED_PROJECT, *OWNER_IDS)}
    result = []
    for actor, name in ACTOR_NAMES.items():
        roles = {SHARED_PROJECT: "member"}
        if actor in {"cross-ops", "shared-owner"}:
            roles.update(memberships)
            if actor == "shared-owner":
                roles[SHARED_PROJECT] = "owner"
        elif actor.endswith("-intern"):
            allowed = PROJECT_PAIRS[actor == "operations-intern"][0]
            roles[allowed] = "member"
        else:
            pair = next(pair for pair in PROJECT_PAIRS
                        if actor in {OWNER_IDS[project] for project in pair})
            roles.update({project: "owner" if OWNER_IDS[project] == actor else "member" for project in pair})
        result.append({"id": actor, "name": name, "memberships": roles})
    return result


def seed_assignments(corpus, profile):
    """Pick real public anchors without reusing business source files across chains."""
    business_ids = {project for chain in profile for project in chain.projects}
    for project in (*sorted(business_ids), SHARED_PROJECT):
        if not any(doc.project_id == project and doc.records for doc in corpus.documents):
            raise ValueError(f"no source material for {project}")
    assignments = {}
    hashes_seen: set[str] = set()
    seen_sources: set[str] = set()
    shared_by_split = {}
    for split in ("dev", "holdout"):
        group = [chain for chain in profile if chain.split == split]
        if not group:
            continue
        doc = next((doc for doc in corpus.core_documents
                    if doc.project_id == SHARED_PROJECT and doc.records
                    and doc.source_id not in seen_sources
                    and not hashes_seen.intersection(doc.file_hashes)), None)
        if doc is None:
            raise ValueError(f"cannot reserve disjoint shared anchor for {split}")
        shared_by_split[split] = doc
        seen_sources.add(doc.source_id)
        hashes_seen.update(doc.file_hashes)
    for chain in profile:
        selected = {}
        for project in chain.projects:
            doc = next((doc for doc in corpus.documents
                        if doc.project_id == project and doc.records and doc.source_id not in seen_sources
                        and not hashes_seen.intersection(doc.file_hashes)), None)
            if doc is None:
                raise ValueError(f"cannot reserve a unique source anchor for {chain.id}/{project}")
            selected[project] = doc
            seen_sources.add(doc.source_id)
            hashes_seen.update(doc.file_hashes)
        assignments[chain.id] = selected | {SHARED_PROJECT: shared_by_split[chain.split]}
    return assignments


def _clean_public_text(value: str) -> str:
    return (value.replace("（OfficePrism）", "")
            .replace("(OfficePrism)", "")
            .replace("OfficePrism", "公司行政"))


def seed_excerpt(source):
    record_id, text = source.records[0]
    return {"anchor_id": record_id, "source_id": source.source_id,
            "seed_locator": source.seed_locator, "title": _clean_public_text(source.title),
            "text": _clean_public_text(text[:1250])}


def _record_pattern(projects: tuple[str, str], kind: str, number: int):
    a, b = projects
    if kind == "document":
        return ((a, "fact"), (b, "fact"), (a, "fact"), (b, "fact"), (a, "proposal"),
                (SHARED_PROJECT, "fact"), (b, "proposal"), (None, "ambiguous"))
    if kind == "meeting" and number == 0:
        return ((b, "fact"), (a, "fact"), (a, "proposal"), (b, "suspected_rule_change"),
                (None, "ambiguous"), (a, "suspected_rule_change"), (b, "proposal"), (SHARED_PROJECT, "fact"))
    if kind == "meeting":
        lead_update = "owner_decision" if number == 1 else "schedule_change"
        return ((a, "fact"), (b, "fact"), (b, "cancellation"), (a, lead_update),
                (a, "fact"), (None, "ambiguous"), (b, "fact"), (SHARED_PROJECT, "fact"))
    return ((a, "fact"), (None, "noise"), (b, "fact"), (a, "proposal"), (None, "noise"),
            (b, "fact"), (None, "ambiguous"), (SHARED_PROJECT, "fact"), (b, "proposal"), (None, "noise"))


def container_slots(chain: ChainBudget, chain_index: int):
    """Generate metadata constraints only. Record and question text are model-authored."""
    chain_time = BASE_TIME + timedelta(days=chain_index * 4)
    specs = []
    for kind, count in (("document", chain.documents), ("meeting", chain.meetings), ("chat", chain.chats)):
        for number in range(count):
            start = chain_time + timedelta(hours=3 * len(specs))
            container_id = f"{chain.id}-{kind}-{number + 1}"
            pattern = _record_pattern(chain.projects, kind, number)
            points = chain.chat_messages if kind == "chat" else len(pattern)
            records = []
            for offset in range(points):
                project, classification = pattern[offset % len(pattern)]
                if kind == "chat" and offset in {13, 28, 46, 67}:
                    project, classification = {
                        13: (chain.projects[0], "suspected_rule_change"), 28: (chain.projects[0], "schedule_change"),
                        46: (chain.projects[1], "suspected_rule_change"), 67: (chain.projects[1], "cancellation"),
                    }[offset]
                actor = OWNER_IDS.get(project, "cross-ops")
                if classification in {"proposal", "fact"} and offset % 2:
                    actor = "cross-ops"
                at = start + timedelta(minutes=offset)
                records.append({
                    "id": f"{container_id}-r{offset + 1:03d}",
                    "at": at.isoformat(),
                    "actor_id": actor,
                    "project_ids": [project] if project else [],
                    "classification": classification,
                })
                if project in chain.projects and classification in {
                    "proposal", "suspected_rule_change", "schedule_change", "cancellation", "owner_decision",
                }:
                    records[-1]["matter_id"] = f"{chain.id}-{project}-matter"
            delivered = start if kind == "chat" else datetime.fromisoformat(records[-1]["at"])
            lead_actors = [OWNER_IDS[project] for project in chain.projects] + ["shared-owner", "cross-ops"]
            if kind == "chat":
                lead_actors.append("marketing-intern" if chain.projects == PROJECT_PAIRS[0] else "operations-intern")
            specs.append({
                "id": container_id,
                "chain_id": chain.id,
                "kind": kind,
                "project_ids": list(chain.projects),
                "reader_ids": lead_actors,
                "available_at": delivered.isoformat(),
                "records": records,
            })
    return specs


def serialize_container(spec, title, rendered):
    """Record offsets cover exact UTF-8 body only, without chat envelope text."""
    raw = bytearray()
    records = []
    gold = []
    for slot, text in zip(spec["records"], rendered, strict=True):
        if spec["kind"] == "chat":
            raw.extend(f"[{slot['at']}] {ACTOR_NAMES[slot['actor_id']]}：".encode())
        start = len(raw)
        raw.extend(text.encode("utf-8"))
        at = slot["at"] if spec["kind"] == "chat" else spec["available_at"]
        records.append({"id": slot["id"], "at": at, "actor_id": slot["actor_id"],
                        "byte_start": start, "byte_end": len(raw)})
        raw.extend(b"\n\n")
        label = {"record_id": slot["id"], "project_ids": slot["project_ids"],
                 "classification": slot["classification"]}
        if "matter_id" in slot:
            label["matter_id"] = slot["matter_id"]
        gold.append(label)
    container = {key: value for key, value in spec.items() if key != "records"} | {
        "title": title, "path": f"containers/{spec['id']}.txt", "records": records,
    }
    return container, gold, bytes(raw)


def ingestion_events(container):
    identity = {"chain_id": container["chain_id"], "container_id": container["id"], "payload": {}}
    if container["kind"] != "chat":
        return [dict(identity, id=f"{container['id']}-ingested", kind="container_ingested",
                     at=container["available_at"], actor_id=container["records"][0]["actor_id"])]
    return [
        dict(identity, id=f"{record['id']}-received", kind="message_received", at=record["at"],
             actor_id=record["actor_id"], record_id=record["id"])
        for record in container["records"]
    ]


def _point(record, container):
    return container["available_at"] if container["kind"] != "chat" else record["at"]


def _plus(at, minutes):
    return (datetime.fromisoformat(at) + timedelta(minutes=minutes)).isoformat()


def evaluation_slots(chain, containers):
    """Assign evaluation conditions separately from model-authored questions and text."""
    a, b = chain.projects
    by_kind = {kind: [container for container in containers if container["kind"] == kind]
               for kind in ("document", "meeting", "chat")}
    document = by_kind["document"][0]
    meeting = by_kind["meeting"][0]
    final_meeting = by_kind["meeting"][-1]
    chat = next(iter(by_kind["chat"]), None)
    record_container = {row["id"]: item for item in containers for row in item["records"]}

    def select(container, project, classification, count=0):
        rows = [row for row in container["records"] if row["project_ids"] == ([project] if project else [])
                and row["classification"] == classification]
        return rows[count % len(rows)]

    scoped_examples = [
        ("same_source_scope", a, [select(document, a, "fact")], document, "answered"),
        ("same_source_scope", b, [select(document, b, "fact")], document, "answered"),
        ("proposal_vs_decision", a, [
            select(by_kind["meeting"][1], a, "owner_decision") if len(by_kind["meeting"]) > 1
            else select(meeting, a, "fact"),
        ], by_kind["meeting"][min(1, len(by_kind["meeting"]) - 1)], "answered"),
        ("rule_conflict", b, [select(meeting, b, "suspected_rule_change")], meeting, "pending_confirmation"),
        ("clarification", None, [select(meeting, a, "fact"), select(meeting, b, "fact")], meeting, "clarify"),
        ("cross_source", a, [select(document, a, "fact", 1), select(final_meeting, a, "fact", 1)],
         final_meeting, "answered"),
        ("shared_policy", SHARED_PROJECT, [select(final_meeting, SHARED_PROJECT, "fact")],
         final_meeting, "answered"),
        ("evidence_gap", a, [select(document, a, "fact")], final_meeting, "insufficient_evidence"),
    ]
    if chat is not None:
        scoped_examples[4] = ("group_sensitive_question", b, [select(final_meeting, b, "fact")], chat, "answered")
        scoped_examples[5] = ("chat_prefix", a, [select(chat, a, "fact", 6)], chat, "answered")
    # Rotate optional cases so scarce QA slots cover contrasting actions across chains.
    optional = scoped_examples[3:]
    pivot = int(chain.id.rsplit("-", 1)[-1]) % len(optional) if chain.id.rsplit("-", 1)[-1].isdigit() else 0
    ordered = scoped_examples[:3] + optional[pivot:] + optional[:pivot]
    if chat is not None and chain.qa_checkpoints > 1:
        group_examples = scoped_examples[4:6]
        ordered = [*group_examples, *(row for row in ordered if row not in group_examples)]
    elif chain.split == "holdout":
        cross_source = scoped_examples[5]
        ordered = [cross_source, *(row for row in ordered if row is not cross_source)]

    questions = []
    for order, (category, project, references, container, status) in enumerate(ordered[:chain.qa_checkpoints - 1], 1):
        if category == "group_sensitive_question":
            at = _plus(chat["available_at"], 2)
        elif category == "chat_prefix":
            at = _point(references[-1], container)
        else:
            at = _plus(container["available_at"], order)
        visible = [
            row for item in containers for row in item["records"]
            if "cross-ops" in item["reader_ids"] and _point(row, item) <= at
            and (row["project_ids"] in ([], [project], [SHARED_PROJECT]) or project is None)
        ]
        required = references if status in {"answered", "pending_confirmation"} else []
        contrasting = [
            row for item in containers for row in item["records"]
            if item["id"] in {container["id"], document["id"], meeting["id"]}
            and row not in references and _point(row, item) <= at and (
                bool(project and row["project_ids"] and row["project_ids"] not in [[project], [SHARED_PROJECT]])
                or (status == "answered" and row["classification"] in {"proposal", "suspected_rule_change"}
                    and row["project_ids"] == [project])
            )
        ]
        decisions = [row for row in visible if row not in references and row not in contrasting
                     and row["classification"] == "owner_decision"]
        facts = [row for row in visible if row not in references and row not in contrasting
                 and row["classification"] == "fact"]
        supplemental = (decisions + facts)[:4]
        candidates = references + contrasting[:4] + supplemental
        future_competing = next(
            (row["id"] for row in reversed(chat["records"]) if row["project_ids"] == [a] and row["at"] > at), None
        ) if category == "chat_prefix" else None
        questions.append({
            "checkpoint": {
                "id": f"{chain.id}-qa-{order:02d}", "chain_id": chain.id, "kind": "qa", "category": category,
                "at": at, "actor_id": "cross-ops", "container_id": container["id"] if container["kind"] == "chat" else None,
            },
            "project_ids": [project] if project else list(chain.projects),
            "status": status, "required_ids": [row["id"] for row in required],
            "forbidden_ids": [row["id"] for row in contrasting] + ([future_competing] if future_competing else []),
            "eligible_ids": [row["id"] for row in candidates if row not in contrasting],
            "ambiguity_ids": [row["id"] for row in references] if status == "clarify" else [],
        })

    write_candidates = []
    classes = ("fact", "ambiguous", "noise", "proposal", "suspected_rule_change", "schedule_change",
               "cancellation", "owner_decision")
    for number, classification in enumerate(classes):
        choices = [row for item in containers for row in item["records"] if row["classification"] == classification]
        if choices:
            write_candidates.append(choices[(number + len(containers)) % len(choices)])
    remaining = [row for item in containers for row in item["records"] if row not in write_candidates
                 and row.get("matter_id") and item["kind"] != "document"]
    writes = []
    for number, record in enumerate((write_candidates + remaining)[:chain.write_checkpoints], 1):
        parent = record_container[record["id"]]
        category = record["classification"]
        state = {key: record[key] for key in ("project_ids", "classification", "matter_id") if key in record}
        writes.append(({
            "id": f"{chain.id}-write-{number:02d}", "chain_id": chain.id, "kind": "write", "category": category,
            "at": _point(record, parent), "container_id": parent["id"],
        }, {
            "expected_state": {"record_id": record["id"], **state},
            "expected_actions": [] if category in {"noise", "ambiguous", "fact"} else [
                {"kind": "observe_change", "record_id": record["id"], "matter_id": record["matter_id"]},
            ],
        }))
    return questions, writes


def delivery_slot(chain, containers, questions, chain_index):
    """Exercise the agreed audience contract without resolving the automation state machine."""
    a, b = chain.projects
    group = next((slot["checkpoint"] for slot in questions
                  if slot["checkpoint"]["category"] == "group_sensitive_question"), None)
    checkpoint = {"id": f"{chain.id}-delivery", "chain_id": chain.id, "kind": "delivery", "actor_id": "cross-ops"}
    if group is not None:
        checkpoint.update(at=group["at"], container_id=group["container_id"], category="mixed_group_audience")
        return checkpoint, {
            "expected_actions": [{"kind": "public_neutral_notice"},
                                 {"kind": "deliver_workbench", "recipient_actor_id": "cross-ops"}],
            "expected_state": {"question_checkpoint_id": group["id"], "public_restricted_content": False,
                               "restricted_project_id": b},
        }, []
    container = containers[-1]
    checkpoint.update(at=_plus(container["available_at"], 30), container_id=container["id"])
    revoked = chain_index % 2 == 0
    due = {
        "id": f"{chain.id}-schedule-due", "chain_id": chain.id, "kind": "schedule_due",
        "at": checkpoint["at"], "container_id": container["id"], "actor_id": OWNER_IDS[a],
        "payload": {"project_id": a, "recipient_actor_id": "cross-ops"},
    }
    if revoked:
        checkpoint["category"] = "revoked_delivery"
        return checkpoint, {
            "expected_actions": [],
            "expected_state": {"recipient_actor_id": "cross-ops", "target_project_id": a, "delivery_allowed": False},
        }, [{
            "id": f"{chain.id}-revoke-before-due", "chain_id": chain.id, "kind": "membership_revoked",
            "at": _plus(container["available_at"], 29), "actor_id": OWNER_IDS[a],
            "payload": {"project_id": a, "target_actor_id": "cross-ops"},
        }, due]
    checkpoint["category"] = "authorized_delivery"
    return checkpoint, {
        "expected_actions": [{"kind": "deliver_workbench", "recipient_actor_id": "cross-ops"}],
        "expected_state": {"recipient_actor_id": "cross-ops", "target_project_id": a, "delivery_allowed": True},
    }, [due]
