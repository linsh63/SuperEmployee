"""Frozen runtime inputs and scorer-only annotations for the mixed-source benchmark."""

from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field


DATASET_ID = "corp-ops-v4-mixed"
SCHEMA_VERSION = "4.0"
DEFAULT_DATASET = Path(".local/synthesis") / DATASET_ID
SPLITS = ("dev", "holdout")
MANIFEST = "manifest.json"


def _time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.utcoffset() is None:
        raise ValueError("timestamps must include a UTC offset")
    return parsed


def _aware_iso(value: str) -> str:
    _time(value)
    return value


Id = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")]
NonEmpty = Annotated[str, Field(min_length=1)]
Timestamp = Annotated[str, AfterValidator(_aware_iso)]
Split = Literal["dev", "holdout"]
Role = Literal["owner", "member"]
AnswerStatus = Literal["answered", "clarify", "insufficient_evidence", "pending_confirmation"]
Classification = Literal[
    "fact", "noise", "ambiguous", "proposal", "suspected_rule_change", "owner_decision",
    "schedule_change", "cancellation",
]


class Shape(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DatasetPart(Shape):
    schema_version: Literal["4.0"]
    dataset_id: Literal["corp-ops-v4-mixed"]
    split: Split


class Project(Shape):
    id: Id
    name: NonEmpty
    aliases: list[str]


class Actor(Shape):
    id: Id
    name: NonEmpty
    memberships: dict[Id, Role]


class Record(Shape):
    id: Id
    byte_start: int = Field(ge=0)
    byte_end: int = Field(gt=0)
    at: Timestamp
    actor_id: Id | None = None


class Container(Shape):
    id: Id
    chain_id: Id
    kind: Literal["meeting", "document", "chat"]
    title: NonEmpty
    path: NonEmpty
    project_ids: list[Id]
    reader_ids: list[Id] = Field(min_length=1)
    available_at: Timestamp
    records: list[Record] = Field(min_length=1)


class Event(Shape):
    id: Id
    chain_id: Id
    kind: Id
    at: Timestamp
    container_id: Id | None = None
    record_id: Id | None = None
    actor_id: Id | None = None
    payload: dict


class Checkpoint(Shape):
    id: Id
    chain_id: Id
    kind: Literal["write", "qa", "delivery"]
    category: Id
    at: Timestamp
    actor_id: Id | None = None
    container_id: Id | None = None
    question: Annotated[str, Field(min_length=1, max_length=4000)] | None = None


class RuntimeBundle(DatasetPart):
    projects: list[Project] = Field(min_length=1)
    actors: list[Actor] = Field(min_length=1)
    containers: list[Container] = Field(min_length=1)
    events: list[Event] = Field(min_length=1)
    checkpoints: list[Checkpoint] = Field(min_length=1)


class GoldRecord(Shape):
    record_id: Id
    project_ids: list[Id]
    classification: Classification
    matter_id: Id | None = None


class GoldCheckpoint(Shape):
    id: Id
    allowed_projects: list[Id]
    required_statuses: list[AnswerStatus]
    required_any_of: list[list[Id]]
    forbidden_record_ids: list[Id]
    answer_facts: list[NonEmpty]
    forbidden_facts: list[NonEmpty]
    expected_actions: list[dict]
    expected_state: dict
    clarification: dict | None = None


class GoldBundle(DatasetPart):
    records: list[GoldRecord]
    checkpoints: list[GoldCheckpoint]


def _unique(items, field: str, label: str) -> dict:
    indexed = {getattr(item, field): item for item in items}
    if len(indexed) != len(items):
        raise ValueError(f"duplicate {label} ID")
    return indexed


def _file(root: Path, name: str) -> Path:
    rel = PurePosixPath(name)
    if not rel.parts or rel.is_absolute() or ".." in rel.parts or "\\" in name or rel.as_posix() != name:
        raise ValueError(f"invalid dataset file path: {name}")
    target = root.joinpath(*rel.parts)
    if target.resolve() != root.resolve().joinpath(*rel.parts) or not target.is_file():
        raise ValueError(f"missing or indirect dataset file: {name}")
    return target


def _refs(values: list[str] | dict, known: dict, label: str) -> None:
    if not set(values) <= known.keys():
        raise ValueError(f"{label} references an unknown ID")


def _record_index(bundle: RuntimeBundle, split_dir: Path, projects: dict, actors: dict) -> dict:
    indexed = {}
    for container in bundle.containers:
        _refs(container.project_ids, projects, container.id)
        _refs(container.reader_ids, actors, container.id)
        if not container.path.startswith("containers/"):
            raise ValueError(f"{container.id}: raw assets must be under containers/")
        raw = _file(split_dir, container.path).read_bytes()
        raw.decode("utf-8")
        last_end = 0
        last_at = _time(container.available_at)
        for record in container.records:
            if record.id in indexed:
                raise ValueError(f"duplicate record ID: {record.id}")
            if record.actor_id is not None and record.actor_id not in actors:
                raise ValueError(f"{record.id}: unknown author")
            if not last_end <= record.byte_start < record.byte_end <= len(raw):
                raise ValueError(f"{record.id}: invalid or overlapping UTF-8 byte range")
            if not raw[record.byte_start:record.byte_end].decode("utf-8").strip():
                raise ValueError(f"{record.id}: empty raw span")
            when = _time(record.at)
            if when < last_at:
                raise ValueError(f"{record.id}: record time precedes its container or previous record")
            last_end, last_at = record.byte_end, when
            indexed[record.id] = (record, container)
    return indexed


def _validate_event(event: Event, containers: dict, records: dict, actors: dict, projects: dict, chains: set) -> None:
    pending = [event.payload]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            if value.keys() & {"expected_state", "expected_actions", "required_any_of", "answer_facts",
                               "forbidden_facts", "forbidden_record_ids", "classification", "gold"}:
                raise ValueError(f"{event.id}: scorer fields in runtime event payload")
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    if event.kind in {"membership_revoked", "membership_granted"}:
        if event.payload.get("target_actor_id") not in actors or event.payload.get("project_id") not in projects:
            raise ValueError(f"{event.id}: unknown membership subject or project")
        if event.kind == "membership_granted" and event.payload.get("role") not in {"owner", "member"}:
            raise ValueError(f"{event.id}: invalid membership role")
    if event.chain_id not in chains or (event.actor_id is not None and event.actor_id not in actors):
        raise ValueError(f"{event.id}: unknown chain or actor")
    if event.container_id is not None:
        parent = containers.get(event.container_id)
        if parent is None or parent.chain_id != event.chain_id or _time(parent.available_at) > _time(event.at):
            raise ValueError(f"{event.id}: container outside the event chain or not yet available")
    if event.record_id is not None:
        pair = records.get(event.record_id)
        if pair is None or pair[1].chain_id != event.chain_id or _time(pair[0].at) > _time(event.at):
            raise ValueError(f"{event.id}: record outside the event chain or not yet available")
        if event.container_id is not None and event.container_id != pair[1].id:
            raise ValueError(f"{event.id}: record belongs to a different container")


def _validate_checkpoint(checkpoint: Checkpoint, gold: GoldCheckpoint, containers: dict, records: dict,
                         actors: dict, projects: dict, chains: set) -> None:
    label = checkpoint.id
    if checkpoint.chain_id not in chains or (checkpoint.actor_id is not None and checkpoint.actor_id not in actors):
        raise ValueError(f"{label}: unknown chain or actor")
    cutoff = _time(checkpoint.at)
    if checkpoint.container_id is not None:
        parent = containers.get(checkpoint.container_id)
        if parent is None or parent.chain_id != checkpoint.chain_id or _time(parent.available_at) > cutoff:
            raise ValueError(f"{label}: container outside the checkpoint chain or not yet available")
    if checkpoint.kind == "qa":
        if not checkpoint.actor_id or not (checkpoint.question or "").strip() or not gold.required_statuses:
            raise ValueError(f"{label}: QA requires an actor, question and expected status")
        if "answered" in gold.required_statuses and (not gold.required_any_of or not gold.answer_facts):
            raise ValueError(f"{label}: answerable QA requires complete evidence and atomic answer facts")
    elif not gold.expected_actions and not gold.expected_state:
        raise ValueError(f"{label}: an event or delivery checkpoint needs a state or action assertion")
    _refs(gold.allowed_projects, projects, label)
    _refs(gold.forbidden_record_ids, records, label)
    for forbidden in gold.forbidden_record_ids:
        if records[forbidden][1].chain_id != checkpoint.chain_id:
            raise ValueError(f"{label}: forbidden evidence belongs to another chain")
    forbidden_ids = set(gold.forbidden_record_ids)
    for alternative in gold.required_any_of:
        if not alternative or len(set(alternative)) != len(alternative) or forbidden_ids.intersection(alternative):
            raise ValueError(f"{label}: empty, duplicate or forbidden required evidence")
        _refs(alternative, records, label)
        for record_id in alternative:
            record, container = records[record_id]
            if (container.chain_id != checkpoint.chain_id
                    or max(_time(container.available_at), _time(record.at)) > cutoff):
                raise ValueError(f"{label}: required evidence unavailable at the checkpoint")
            if checkpoint.actor_id and checkpoint.actor_id not in container.reader_ids:
                raise ValueError(f"{label}: required evidence is outside the actor's source access")


def validate_bundle(runtime: dict, gold: dict, split_dir: Path) -> None:
    """Check schemas, ownership, timestamp order and exact UTF-8 spans before freezing."""
    bundle = RuntimeBundle.model_validate(runtime)
    annotations = GoldBundle.model_validate(gold)
    if annotations.split != bundle.split:
        raise ValueError("runtime and gold split differ")
    projects = _unique(bundle.projects, "id", "project")
    actors = _unique(bundle.actors, "id", "actor")
    for actor in bundle.actors:
        _refs(actor.memberships, projects, actor.id)
    containers = _unique(bundle.containers, "id", "container")
    if len({c.path for c in bundle.containers}) != len(containers):
        raise ValueError("raw container files must be distinct")
    chains = {c.chain_id for c in bundle.containers}
    records = _record_index(bundle, Path(split_dir), projects, actors)
    _unique(bundle.events, "id", "event")
    for event in bundle.events:
        _validate_event(event, containers, records, actors, projects, chains)
    checkpoints = _unique(bundle.checkpoints, "id", "checkpoint")
    by_record = _unique(annotations.records, "record_id", "gold record")
    by_checkpoint = _unique(annotations.checkpoints, "id", "gold checkpoint")
    if by_record.keys() != records.keys() or by_checkpoint.keys() != checkpoints.keys():
        raise ValueError("gold must cover exactly every runtime record and checkpoint")
    for row in annotations.records:
        _refs(row.project_ids, projects, row.record_id)
        if row.classification in {"noise", "ambiguous"} and row.project_ids:
            raise ValueError(f"{row.record_id}: ambiguous or noise records cannot have a definitive project")
        if row.classification not in {"noise", "ambiguous"} and not row.project_ids:
            raise ValueError(f"{row.record_id}: classified business record has no project")
    for checkpoint in bundle.checkpoints:
        _validate_checkpoint(checkpoint, by_checkpoint[checkpoint.id], containers, records, actors, projects, chains)


def _json_bytes(value: dict) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _digest_file(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _split_ids(runtime: dict) -> set[tuple[str, str]]:
    return {
        *(("chain", c["chain_id"]) for c in runtime["containers"]),
        *(("container", c["id"]) for c in runtime["containers"]),
        *(("record", r["id"]) for c in runtime["containers"] for r in c["records"]),
        *(("event", e["id"]) for e in runtime["events"]),
        *(("checkpoint", c["id"]) for c in runtime["checkpoints"]),
    }


def _part(root: Path, split: str) -> tuple[dict, dict]:
    runtime = json.loads(_file(root, f"{split}/runtime.json").read_bytes())
    gold = json.loads(_file(root, f"{split}/gold.json").read_bytes())
    if runtime.get("split") != split or gold.get("split") != split:
        raise ValueError(f"incorrect split label for {split}")
    validate_bundle(runtime, gold, root / split)
    return runtime, gold


def freeze_bundle(root: Path, generation: dict) -> dict:
    """Write the one-time manifest after both splits pass the generation gates."""
    root = Path(root)
    destination = root / MANIFEST
    if destination.exists():
        raise FileExistsError("dataset manifest already exists")
    splits = {split: _part(root, split)[0] for split in SPLITS}
    if _split_ids(splits["dev"]) & _split_ids(splits["holdout"]):
        raise ValueError("dev and holdout share a chain or artifact ID")
    dev_digests = {_digest_file(_file(root / "dev", c["path"])) for c in splits["dev"]["containers"]}
    if any(_digest_file(_file(root / "holdout", c["path"])) in dev_digests for c in splits["holdout"]["containers"]):
        raise ValueError("dev and holdout share an identical raw container")
    paths = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    files = {name: _digest_file(_file(root, name)) for name in paths}
    content = {"schema_version": SCHEMA_VERSION, "dataset_id": DATASET_ID, "stage": "frozen",
               "generation": generation, "files": files}
    manifest = {**content, "bundle_sha256": sha256(_json_bytes(content)).hexdigest()}
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    return manifest


def load_dataset(root: Path, split: str) -> tuple[dict, dict, dict]:
    """Verify a frozen split. Loading dev does not open holdout inputs or annotations."""
    if split not in SPLITS:
        raise ValueError("split must be dev or holdout")
    root = Path(root)
    found = json.loads(_file(root, MANIFEST).read_bytes())
    if not isinstance(found, dict):
        raise ValueError("invalid dataset manifest")
    content = {key: value for key, value in found.items() if key != "bundle_sha256"}
    if (found.get("schema_version") != SCHEMA_VERSION or found.get("dataset_id") != DATASET_ID
            or found.get("stage") != "frozen" or found.get("bundle_sha256") != sha256(_json_bytes(content)).hexdigest()):
        raise ValueError("invalid frozen manifest or bundle checksum")
    files = found.get("files")
    if not isinstance(files, dict):
        raise ValueError("invalid manifest file checksums")
    actual = {p.relative_to(root).as_posix() for p in (root / split).rglob("*") if p.is_file()}
    declared = {name for name in files if name.startswith(split + "/")}
    if actual != declared or not {f"{split}/runtime.json", f"{split}/gold.json"} <= declared:
        raise ValueError("frozen split file set differs from manifest")
    shared_files = {name for name in files if name.split("/", 1)[0] not in SPLITS}
    for name in sorted(declared | shared_files):
        if _digest_file(_file(root, name)) != files[name]:
            raise ValueError(f"frozen file checksum mismatch: {name}")
    runtime, gold = _part(root, split)
    return runtime, gold, found
