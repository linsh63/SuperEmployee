"""Question routing, baselines, and per-turn evidence validation."""

import json
import logging
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from time import perf_counter, time
from typing import Annotated, Literal, TypedDict
from unicodedata import category
from uuid import uuid4

from pydantic import AwareDatetime, BaseModel, BeforeValidator, Field, ValidationError, field_validator

from harness.backend.knowledge import iso_time
from harness.backend.runtime import measure, request_started_at, timings
from harness.backend.store import SHARED_PROJECT, StoreError
from .providers import PROMPT_VERSION, AnswerOutputError, ModelRequestError, RunFailure
from .retrieval import SQLiteRetriever


UTC_PLUS_EIGHT = timezone(timedelta(hours=8))
MAX_MODEL_QUERY_LENGTH = 500
logger = logging.getLogger(__name__)
TIME_ANCHOR = re.compile(
    r"\d{4}[-年/]\d{1,2}|\d{1,2}月(?:\d{1,2}[日号]|底|初)|"
    r"(?:历史上|过去|此前|当时|旧版|原来|某天|去年|前年|上个季度|上个月|上周|昨天|明年|下月|下周|明天)"
    r"[^。？！?]{0,16}(?:生效|适用|执行|现行|口径|版本|按照|按哪)|"
    r"(?:截至|截止到|回到|以).{0,16}(?:为准|当天|那时|那天)|"
    r"\b(?:as of|effective on|back in|at the time)\b", re.IGNORECASE,
)
PROJECT_COMPARISON = re.compile(r"对比|比较|分别|各自|各项目|每个项目|逐个|有何不同|有什么不同|\bcompare\b|\beach\b",
                                re.IGNORECASE)
PUBLISHED_RULE_QUESTION = re.compile(
    r"正式(?:生效|发布|执行|规则|版本|规定)|已生效|现行(?:正式)?(?:规则|版本|规定)|"
    r"\b(?:published|effective|in-force)\s+(?:rule|policy|version)\b", re.IGNORECASE,
)
RULE_AUTHORITY_QUESTION = re.compile(
    r"正式(?:按|发布|版本|规则|规定)|现行|生效|(?:原有|原先|原来的|旧|此前的)(?:规则|规定|版本|口径)|"
    r"(?:现在|目前)(?:正式)?(?:执行|适用|按哪|以什么为准)|"
    r"\b(?:published|official|in-force|effective|publication|takes? effect)\b", re.IGNORECASE,
)
DECISION_QUESTION = re.compile(
    r"拍板|敲定|定案|(?:最终|最后)(?:决定|确定|定了)|(?:群里|群内|会上|会后).{0,12}(?:怎么说|说了什么|怎么定)|"
    r"\b(?:decision|decided|agreed)\b", re.IGNORECASE,
)
EVENT_AUTHORITY_QUESTION = re.compile(
    r"拍板|提议|建议|群聊|群里|群内|决策|口头|会上|会后|纪要|变更|争议|冲突|待确认|"
    r"\b(?:proposal|decided|decision|meeting|discussion|disputed|unpublished|chat)\b", re.IGNORECASE,
)
PENDING_KINDS = {"proposal", "suspected_rule_change"}
RESOLVING_KINDS = {"owner_decision", "cancellation"}


def _cst_time(timestamp):
    return datetime.fromtimestamp(timestamp, UTC_PLUS_EIGHT).isoformat()


def _knowledge_timestamp(when):
    timestamp = when.timestamp()
    iso_time(timestamp)
    _cst_time(timestamp)
    return timestamp


def _normalize_ids(value):
    if value is None:
        return []
    if isinstance(value, list):
        return [item.strip() if isinstance(item, str) else item for item in value]
    return value


QueryText = Annotated[str, BeforeValidator(lambda value: "" if value is None else value)]
IdentifierList = Annotated[list[str], BeforeValidator(_normalize_ids)]


def _query_key(query):
    end = len(query)
    while end and (query[end - 1].isspace() or category(query[end - 1]).startswith("P")):
        end -= 1
    return query[:end].lstrip()


def _warn_validation(stage, schema, error):
    fields = sorted({detail["loc"][0] for detail in error.errors(
        include_input=False, include_context=False, include_url=False)
        if detail["loc"] and detail["loc"][0] in schema.model_fields})
    logger.warning("invalid_model_output stage=%s reason=validation fields=%s", stage, ",".join(fields) or "-")


class RequestedTime(BaseModel):
    knowledge_at: AwareDatetime | None = None
    clarify_reason: Literal["time_unresolved"] | None = None

    @field_validator("clarify_reason", mode="before")
    @classmethod
    def _normalize_reason(cls, value):
        if isinstance(value, str):
            return "time_unresolved" if value.strip() == "time_unresolved" else None
        return value

    @field_validator("knowledge_at", mode="before")
    @classmethod
    def _normalize_knowledge_at(cls, value):
        if isinstance(value, str):
            value = value.strip()
            if not value or value.casefold() == "null":
                return None
            value = datetime.fromisoformat(value)
        if value is None:
            return None
        if not isinstance(value, datetime):
            raise ValueError("knowledge_at must be an ISO date or datetime")
        if value.utcoffset() is None:
            value = value.replace(tzinfo=UTC_PLUS_EIGHT)
        try:
            _knowledge_timestamp(value)
        except (ValueError, OverflowError, OSError):
            raise ValueError("knowledge_at is outside the supported range") from None
        return value


class Route(RequestedTime):
    action: Literal["search", "clarify"]
    project_ids: IdentifierList
    query: QueryText = ""


class Interpretation(RequestedTime):
    intent: Literal["current", "formal_rule", "decision", "decision_and_rule", "conflict", "discussion"] = "current"
    subject_texts: IdentifierList = Field(default_factory=list)


class Resolution(BaseModel):
    pending_id: str
    resolver_id: str


class ProjectDecision(BaseModel):
    action: Literal["select", "compare", "clarify", "insufficient"] | None = None
    project_ids: IdentifierList = Field(default_factory=list)
    direct_evidence: dict[str, IdentifierList] | None = None
    scope_reference: Literal["specific", "underspecified"] | None = None
    plausible_evidence: dict[str, IdentifierList] | None = None
    subject_texts: IdentifierList = Field(default_factory=list)

    @field_validator("action", mode="before")
    @classmethod
    def _known_action(cls, value):
        normalized = value.strip().casefold() if isinstance(value, str) else None
        return normalized if normalized in {"select", "compare", "clarify", "insufficient"} else None

    @field_validator("scope_reference", mode="before")
    @classmethod
    def _known_scope_reference(cls, value):
        normalized = value.strip().casefold() if isinstance(value, str) else None
        return normalized if normalized in {"specific", "underspecified"} else None


class ChangeAssessment(BaseModel):
    relevant_pending_ids: IdentifierList = Field(default_factory=list)
    blocking_pending_ids: IdentifierList | None = None
    resolutions: Annotated[list[Resolution], BeforeValidator(lambda value: [] if value is None else value)] = Field(
        default_factory=list,
    )
    settled_restatements: Annotated[
        list[Resolution], BeforeValidator(lambda value: [] if value is None else value)
    ] = Field(default_factory=list)


class CitationVerification(BaseModel):
    citation_ids: IdentifierList


class AnswerPart(BaseModel):
    text: str = Field(min_length=1)
    citation_ids: IdentifierList = Field(default_factory=list)

    @field_validator("text", mode="before")
    @classmethod
    def _strip_text(cls, value):
        return value.strip() if isinstance(value, str) else value


class ReviewedPart(BaseModel):
    part_index: int = Field(ge=0, strict=True)
    citation_ids: IdentifierList = Field(default_factory=list)
    text: QueryText = ""
    omit: bool = False


class ReviewedRequirement(BaseModel):
    question_span: str = Field(min_length=1, max_length=200)
    verdict: Literal["covered", "missing", "unsupported"]
    citation_ids: IdentifierList = Field(default_factory=list)


class CitationReview(BaseModel):
    parts: list[ReviewedPart]
    requirements: list[ReviewedRequirement] = Field(default_factory=list, max_length=20)


class Draft(BaseModel):
    status: Literal["answered", "clarify", "insufficient_evidence", "pending_confirmation"]
    answer: QueryText = ""
    citation_ids: IdentifierList = Field(default_factory=list)
    answer_parts: Annotated[list[AnswerPart], BeforeValidator(lambda value: [] if value is None else value)] = Field(
        default_factory=list,
    )
    followup_query: QueryText = ""
    core_answer_supported: bool | None = None

    def with_parts(self, parts):
        return self.model_copy(update={
            "answer_parts": parts,
            "answer": "\n\n".join(part.text for part in parts),
            "citation_ids": list(dict.fromkeys(chunk for part in parts for chunk in part.citation_ids)),
        })


class ModelMetrics(TypedDict):
    calls: int
    usage: dict[str, int]


class Turn(TypedDict, total=False):
    actor: dict
    mode: str
    question: str
    catalog: list
    selected: list
    projects: list
    history: list
    query: str
    scope_issue: dict | None
    evidence: list
    retrieval: list
    draft: Draft
    retried: bool
    retry_from_status: str
    snapshot: tuple[int, float]
    requested_time: bool
    now: float
    model_metrics: ModelMetrics
    failure: RunFailure
    search_first: bool
    response_repair: str
    unanswered_question_parts: list[str]
    intent: str
    required_status: str | None
    clarification_refs: list
    pending_ids: list
    subject_texts: list


def public_scope(projects):
    if projects == [SHARED_PROJECT]:
        return {"kind": "team_shared"}
    return {"kind": "projects", "project_ids": [project for project in projects if project != SHARED_PROJECT]}


class AnswerService:
    def __init__(self, store, model, embedder, *, knowledge_clock=None):
        self.store = store
        self.model = model
        self.retriever = SQLiteRetriever(store, embedder)
        self.knowledge_clock = knowledge_clock
        self._graph = None

    def _workflow(self):
        if self._graph is None:
            from langgraph.graph import END, START, StateGraph

            graph = StateGraph(Turn)
            graph.add_node("route", self._route)
            graph.add_node("probe_projects", self._probe_projects)
            graph.add_node("retrieve", self._retrieve)
            graph.add_node("review_changes", self._review_changes)
            graph.add_node("respond", self._respond)
            graph.add_node("verify_citations", self._verify_citations)
            graph.add_node("prepare_retry", self._prepare_retry)
            graph.add_edge(START, "route")
            graph.add_conditional_edges(
                "route", self._after_route,
                {"respond": "respond", "probe_projects": "probe_projects", "retrieve": "retrieve", "end": END},
            )
            graph.add_conditional_edges(
                "probe_projects", self._after_probe, {"end": END, "respond": "respond", "retrieve": "retrieve"},
            )
            graph.add_conditional_edges("retrieve", lambda state: "review_changes" if state["search_first"] else "respond",
                                        {"review_changes": "review_changes", "respond": "respond"})
            graph.add_conditional_edges("review_changes", lambda state: "end" if state.get("failure") else "respond",
                                        {"end": END, "respond": "respond"})
            graph.add_conditional_edges("respond", self._after_response,
                                        {"retry": "prepare_retry", "end": "verify_citations"})
            graph.add_edge("verify_citations", END)
            graph.add_edge("prepare_retry", "retrieve")
            self._graph = graph.compile()
        return self._graph

    def _history(self, actor, conversation, projects, snapshot, *, requested_time, include_change_turns=False):
        with self.store.database.connect() as connection:
            rows = connection.execute("""
                SELECT record FROM qa_runs WHERE conversation_id = ? AND actor_id = ?
                ORDER BY created_at DESC LIMIT 12
            """, (conversation, actor["id"])).fetchall()
            if not rows:
                raise StoreError(404, "not_found")
            history = []
            for row in reversed(rows):
                turn = json.loads(row["record"])
                if turn["status"] != "answered" or not set(turn["projects"]).issubset(projects):
                    continue
                intent = turn.get("intent", "current")
                if not include_change_turns and intent != "current":
                    continue
                revision = turn.get("knowledge_revision")
                if revision is not None and revision > snapshot[0]:
                    continue
                if (requested_time or turn.get("requested_time")) and turn.get("knowledge_at") != iso_time(snapshot[1]):
                    continue
                if not self.retriever.evidence_visible(
                    connection, actor, projects, turn["context_refs"], snapshot=snapshot,
                ):
                    continue
                history.append({
                    "question": turn["question"], "answer": turn["answer"],
                    "projects": turn["projects"], "context_refs": turn["context_refs"],
                    "knowledge_at": turn.get("knowledge_at"), "intent": intent,
                })
        return history[-4:]

    @staticmethod
    def _model_history(history):
        return [{"question": row["question"], "answer": row["answer"], "projects": row["projects"]}
                for row in history]

    def _complete(self, state, task, payload):
        metrics = state["model_metrics"]
        metrics["calls"] += 1
        complete_with_usage = getattr(self.model, "complete_with_usage", None)
        if not callable(complete_with_usage):
            with measure("llm"):
                return self.model.complete(task, payload)

        response, usage = complete_with_usage(task, payload)
        if isinstance(usage, dict):
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                count = usage.get(key)
                if type(count) is int and count >= 0:
                    metrics["usage"][key] = metrics["usage"].get(key, 0) + count
        return response

    def _route(self, state):
        if state["search_first"]:
            return self._interpret(state)
        selected = state["selected"]
        requested_at = state["snapshot"][1] if state["requested_time"] else None
        payload = {
            "question": state["question"], "history": self._model_history(state["history"]),
            "project_catalog": state["catalog"], "selected_project_ids": selected,
            "server_time": iso_time(state["now"]),
            "server_time_cst": _cst_time(state["now"]),
            "knowledge_at": iso_time(requested_at) if requested_at is not None else None,
            "knowledge_at_cst": _cst_time(requested_at) if requested_at is not None else None,
        }
        try:
            route = Route.model_validate(self._complete(state, "route", payload))
        except ModelRequestError as error:
            return {"failure": error, "projects": [], "history": []}
        except ValidationError as error:
            _warn_validation("route", Route, error)
            raise StoreError(502, "invalid_model_output") from None

        catalog = state["catalog"]
        visible = {item["id"] for item in catalog}
        counts = Counter(item["name"] for item in catalog)
        by_name = {item["name"]: item["id"] for item in catalog if counts[item["name"]] == 1}
        projects = list(dict.fromkeys(project if project in visible else by_name.get(project, project)
                                      for project in route.project_ids))
        if selected != [SHARED_PROJECT] and SHARED_PROJECT in projects and len(projects) > 1:
            projects.remove(SHARED_PROJECT)
        if route.action == "clarify" or not projects or any(project not in visible for project in projects):
            reason = route.clarify_reason or "scope_unresolved"
            return {"projects": [], "scope_issue": {"reason": reason, "candidate_project_ids": []}}

        missing = [project for project in projects if project not in selected]
        if missing:
            return {"projects": [], "scope_issue": {"reason": "project_not_selected", "candidate_project_ids": missing}}

        snapshot = state["snapshot"]
        routed_time = route.knowledge_at is not None and not state["requested_time"]
        if routed_time:
            snapshot = (snapshot[0], route.knowledge_at.timestamp())
        history = [entry for entry in state["history"] if set(entry["projects"]).issubset(projects)
                   and (not routed_time or entry["knowledge_at"] == iso_time(snapshot[1]))]
        # Shared evidence that applied to a broader turn is not automatically suitable after narrowing.
        if set(projects) != set(selected):
            with self.store.database.connect() as connection:
                history = [entry for entry in history if self.retriever.evidence_visible(
                    connection, state["actor"], projects, entry["context_refs"], snapshot=snapshot,
                )]
        query = route.query.strip()
        if not query or len(query) > MAX_MODEL_QUERY_LENGTH:
            query = state["question"]
        return {"scope_issue": None, "projects": projects, "query": query,
                "history": history, "snapshot": snapshot, "requested_time": state["requested_time"] or routed_time}

    def _interpret(self, state):
        resolve_time = not state["requested_time"] and TIME_ANCHOR.search(state["question"]) is not None
        try:
            raw = self._complete(state, "interpret", {
                "question": state["question"], "server_time_cst": _cst_time(state["now"]),
                "knowledge_at": iso_time(state["snapshot"][1]) if state["requested_time"] else None,
            })
            if not resolve_time and isinstance(raw, dict):
                raw = {key: value for key, value in raw.items() if key not in {"knowledge_at", "clarify_reason"}}
            intent = Interpretation.model_validate(raw)
        except ModelRequestError as error:
            return {"failure": error, "projects": [], "history": []}
        except ValidationError as error:
            _warn_validation("interpret", Interpretation, error)
            raise StoreError(502, "invalid_model_output") from None
        if intent.clarify_reason and resolve_time and intent.knowledge_at is None:
            return {"projects": [], "scope_issue": {"reason": "time_unresolved", "candidate_project_ids": []}}
        history_intents = {"current": {"current", "formal_rule"}, "formal_rule": {"formal_rule"},
                           "decision": {"decision"}}.get(intent.intent)
        history = [turn for turn in state["history"] if history_intents is None or turn["intent"] in history_intents]
        if intent.knowledge_at is not None and resolve_time:
            snapshot = state["snapshot"][0], intent.knowledge_at.timestamp()
            return {"intent": intent.intent, "subject_texts": intent.subject_texts,
                    "snapshot": snapshot, "requested_time": True,
                    "history": [turn for turn in history if turn["knowledge_at"] == iso_time(snapshot[1])]}
        return {"intent": intent.intent, "subject_texts": intent.subject_texts, "history": history}

    @staticmethod
    def _after_route(state):
        if state.get("failure"):
            return "end"
        if state["scope_issue"]:
            return "respond"
        return "probe_projects" if state["search_first"] else "retrieve"

    @staticmethod
    def _after_probe(state):
        if state.get("failure"):
            return "end"
        return "respond" if state["scope_issue"] or not state["projects"] else "retrieve"

    def _retrieve(self, state):
        if state["search_first"]:
            limits = {"knowledge": 8, "decisions": 5, "pending_changes": 4}
            if state["intent"] == "discussion":
                limits["discussion"] = 4
            prepared = self.retriever.prepare_query(state["query"])
            groups = [([project], {"channel": channel, "limit": limit, "prepared": prepared})
                      for project in state["projects"] for channel, limit in limits.items()]
        else:
            scopes = [[project] for project in state["projects"]] if state["mode"] == "harness" else [state["projects"]]
            groups = [(scope, {}) for scope in scopes]
        found = {item["id"]: item for item in state["evidence"]}
        records = list(state["retrieval"])
        for projects, options in groups:
            evidence, trace = self.retriever.search(
                state["actor"], projects, state["query"], snapshot=state["snapshot"], **options,
            )
            for item in evidence:
                previous = found.get(item["id"])
                if previous:
                    for field in ("applicable_project_ids", "linked_evidence_ids", "resolution_ids"):
                        values = previous.get(field, []) + item.get(field, [])
                        if values:
                            item[field] = list(dict.fromkeys(values))
                found[item["id"]] = item
            records.append({"query": state["query"], **trace,
                            **({"channel": options["channel"], "stage": "retrieve"} if options else {})})
        return {"evidence": list(found.values()), "retrieval": records}

    @staticmethod
    def _scope_catalog(connection, state):
        aliases = {}
        for row in connection.execute("""
            SELECT DISTINCT cp.project_id, cp.aliases FROM container_projects AS cp
            JOIN containers AS c ON c.id = cp.container_id
            WHERE c.actor_id = ? OR EXISTS (SELECT 1 FROM container_readers AS r
                                          WHERE r.container_id = c.id AND r.user_id = ?)
        """, (state["actor"]["id"],) * 2):
            aliases.setdefault(row["project_id"], set()).update(json.loads(row["aliases"]))
        return [{**item, "aliases": sorted(aliases.get(item["id"], ()))}
                for item in state["catalog"] if item["id"] in state["selected"]]

    @staticmethod
    def _named_projects(question, catalog):
        project_names = {}
        for project in catalog:
            for name in [project["name"], *project["aliases"]]:
                name = name.strip().casefold()
                if len(name) >= 2:
                    project_names.setdefault(name, set()).add(project["id"])
        matches = []
        for name, owners in project_names.items():
            if len(owners) != 1:
                continue
            prefix = r"(?<![a-z0-9])" if name[0].isascii() and name[0].isalnum() else ""
            suffix = r"(?![a-z0-9])" if name[-1].isascii() and name[-1].isalnum() else ""
            matches.extend((m.start(), m.end(), next(iter(owners)))
                           for m in re.finditer(prefix + re.escape(name) + suffix, question.casefold()))
        return {project for start, end, project in matches if not any(
            other_start <= start and end <= other_end and (other_end - other_start) > (end - start)
            for other_start, other_end, _ in matches
        )}

    @staticmethod
    def _resolve_changes(selected, evidence, resolutions, *, settled_restatements=()):
        suggested = {}
        for resolution in resolutions:
            suggested.setdefault(resolution.pending_id, set()).add(resolution.resolver_id)
        restatements = {}
        for resolution in settled_restatements:
            restatements.setdefault(resolution.pending_id, set()).add(resolution.resolver_id)
        replacements = {}
        superseded = set()
        authorities = [item for item in evidence.values()
                       if item.get("change_evidence", {}).get("kind") in RESOLVING_KINDS
                       and item["change_evidence"]["owner_verified"]]
        for item in evidence.values():
            pending = item.get("change_evidence", {})
            if pending.get("kind") not in PENDING_KINDS:
                continue
            resolver_ids = suggested.get(item["id"], set()) | set(item.get("resolution_ids", ()))
            resolvers = [candidate for candidate in authorities if candidate["project_id"] == item["project_id"]
                         and candidate["change_evidence"]["occurred_at"] >= pending["occurred_at"]
                         and (candidate["id"] in resolver_ids or item["id"] in candidate.get("linked_evidence_ids", ()))]
            if not resolvers and not pending.get("owner_verified") and item.get("matter_id"):
                restated_ids = restatements.get(item["id"], set())
                if restated_ids:
                    resolvers = [candidate for candidate in authorities if candidate["project_id"] == item["project_id"]
                                 and candidate.get("matter_id") == item["matter_id"]
                                 and candidate["change_evidence"]["occurred_at"] <= pending["occurred_at"]
                                 and candidate["id"] in restated_ids]
            if resolvers:
                superseded.add(item["source_id"])
                replacements[item["id"]] = max(resolvers, key=lambda row: (row["change_evidence"]["occurred_at"],
                                                                          row["change_evidence"]["kind"] == "cancellation"))
        final = {}
        for item in selected:
            item = replacements.get(item["id"], item)
            final[item["id"]] = item
        return list(final.values()), superseded

    def _scope_history(self, state, projects, *, exclude=()):
        if not projects:
            return []
        with measure("auth"), self.store.database.connect() as connection:
            return [turn for turn in state["history"] if set(turn["projects"]).issubset(projects)
                    and not any(ref["source_id"] in exclude for ref in turn["context_refs"])
                    and self.retriever.evidence_visible(connection, state["actor"], projects, turn["context_refs"],
                                                        snapshot=state["snapshot"])]

    @staticmethod
    def _project_anchors(probes, claims):
        anchors = {}
        for project, ids in claims.items():
            for row in probes.get(project, ()):
                if row["project_id"] == project and row["id"] in ids:
                    anchors[project] = row
                    break
        return anchors

    @staticmethod
    def _literal_subject_scope(question, subject_texts, probes):
        normalized = " ".join(question.casefold().split())
        subjects = {" ".join(text.casefold().split()) for text in subject_texts if text.strip()}
        subjects = {subject for subject in subjects if subject in normalized}
        if not subjects:
            return None
        matches = {}
        for project, rows in probes.items():
            for row in rows:
                if row["project_id"] != project:
                    continue
                body = " ".join(row["text"].casefold().split())
                for subject in subjects:
                    if subject not in body:
                        continue
                    source = row.get("origin_container_id") or row["source_id"]
                    matches.setdefault(project, {}).setdefault(subject, set()).add(source)
        if len(matches) != 1:
            return None
        (project, corroboration), = matches.items()
        if project != SHARED_PROJECT and any(len(sources) > 1 for sources in corroboration.values()):
            return project
        return None

    def _probe_projects(self, state):
        projects = state["selected"]
        question = state["question"]
        with measure("auth"), self.store.database.connect() as connection:
            catalog = self._scope_catalog(connection, state)
        named = self._named_projects(question, catalog)
        comparison = bool(PROJECT_COMPARISON.search(question))
        if len(projects) == 1 or (len(named) == 1 and not comparison):
            locked = [project for project in projects if len(projects) == 1 or project in named]
            return {"projects": locked, "history": self._scope_history(state, locked)}

        prepared = self.retriever.prepare_query(state["query"])
        probes = {}
        records = list(state["retrieval"])
        for project in projects:
            for channel in ("knowledge", "changes"):
                evidence, trace = self.retriever.search(state["actor"], [project], state["query"], limit=2,
                                                        snapshot=state["snapshot"], channel=channel,
                                                        prepared=prepared, probe=True)
                if evidence:
                    probes.setdefault(project, []).extend(evidence)
                records.append({"query": state["query"], "channel": channel, **trace})
        if not probes:
            return {"projects": [], "history": [], "retrieval": records}

        with measure("auth"), self.store.database.connect() as connection:
            for project, rows in probes.items():
                if not self.retriever.evidence_visible(connection, state["actor"], [project], rows,
                                                      snapshot=state["snapshot"]):
                    raise StoreError(404, "not_found")
        if not named and not comparison:
            project = self._literal_subject_scope(question, state.get("subject_texts", []), probes)
            if project:
                locked = [project]
                return {"projects": locked, "history": self._scope_history(state, locked), "retrieval": records}
        try:
            decision = ProjectDecision.model_validate(self._complete(state, "select_projects", {
                "question": question, "intent": state["intent"], "project_catalog": catalog,
                "explicit_project_ids": sorted(named),
                "history": self._model_history(self._scope_history(state, projects)),
                "evidence": [{**row, "probe_project_id": project, "text": row["text"][:480]}
                             for project, rows in probes.items() for row in rows],
            }))
        except ModelRequestError as error:
            return {"failure": error, "retrieval": records}
        except ValidationError as error:
            _warn_validation("select_projects", ProjectDecision, error)
            return {"projects": [], "history": [], "retrieval": records}

        is_comparison = decision.action == "compare" and (comparison or len(named) >= 2)
        if not named and not comparison:
            project = self._literal_subject_scope(question, decision.subject_texts, probes)
            if project:
                locked = [project]
                return {"projects": locked, "history": self._scope_history(state, locked), "retrieval": records}
        anchors = {}
        if decision.direct_evidence is not None and not is_comparison:
            anchors = self._project_anchors(probes, decision.direct_evidence)
            targets = [project for project in projects if project in anchors]
        else:
            targets = [project for project in projects if decision.action in {"select", "compare", "clarify"}
                       and project in decision.project_ids and project in probes]
        if (not named and not is_comparison and decision.scope_reference == "underspecified"
                and set(anchors) != {SHARED_PROJECT}):
            alternatives = self._project_anchors(probes, decision.plausible_evidence or {})
            alternatives.update(anchors)
            if len(alternatives.keys() - {SHARED_PROJECT}) > 1:
                anchors = alternatives
                targets = [project for project in projects if project in anchors]
        specific = [project for project in targets if project != SHARED_PROJECT]
        if len(specific) > 1 and not is_comparison:
            refs = [anchors.get(project) or next((row for row in probes[project] if row["project_id"] == project),
                                                probes[project][0]) for project in specific]
            return {"projects": specific, "evidence": [], "history": [], "retrieval": records,
                    "clarification_refs": refs,
                    "scope_issue": {"reason": "evidence_conflict", "candidate_project_ids": specific}}
        locked = specific or targets
        return {"projects": locked, "history": self._scope_history(state, locked), "retrieval": records}

    def _review_changes(self, state):
        evidence = {item["id"]: item for item in state["evidence"]}
        timeline = state["intent"] == "discussion"
        selected, superseded = self._resolve_changes(evidence.values(), evidence, [])
        if timeline:
            selected = list(evidence.values())
        pending = {item["id"] for item in selected if item.get("change_evidence", {}).get("kind") in PENDING_KINDS}
        relevant = set()
        blocking = set()
        excluded = set()
        if pending:
            with measure("auth"), self.store.database.connect() as connection:
                if not self.retriever.evidence_visible(connection, state["actor"], state["projects"], selected,
                                                      snapshot=state["snapshot"]):
                    raise StoreError(404, "not_found")
            try:
                raw = self._complete(state, "assess_changes", {
                    "question": state["question"], "intent": state["intent"], "pending_ids": sorted(pending),
                    "evidence": selected,
                })
                assessed = ChangeAssessment.model_validate(raw)
                resolved_selection, resolved = self._resolve_changes(
                    selected, evidence, assessed.resolutions,
                    settled_restatements=assessed.settled_restatements,
                )
                if not timeline:
                    selected = resolved_selection
                superseded |= resolved
                relevant = pending.intersection(assessed.relevant_pending_ids)
                blocking = (relevant if assessed.blocking_pending_ids is None
                            else relevant.intersection(assessed.blocking_pending_ids))
                if assessed.blocking_pending_ids is not None and state["intent"] not in {"discussion", "conflict"}:
                    excluded = {item["source_id"] for item in selected if item["id"] in relevant - blocking}
                    relevant = blocking
            except (ValidationError, ModelRequestError):
                logger.warning("change_assessment_unavailable")
        selected = [item for item in selected if (timeline or item["source_id"] not in superseded)
                    and (item["id"] not in pending or item["id"] in relevant)]
        if timeline:
            selected = [{**item, "event_state": "superseded"} if item["source_id"] in superseded else item
                        for item in selected]
            selected.sort(key=lambda row: row.get(
                "record_occurred_at", row.get("change_evidence", {}).get("occurred_at", float("inf")),
            ))
        if state["intent"] in {"current", "formal_rule"}:
            selected = [row for row in selected if row.get("change_evidence", {}).get("kind") != "proposal"]
        question = state["question"]
        # Both authority types remain searchable. Use the question to limit only the
        # final context when it asks for one authority and that authority is available.
        if (state["intent"] == "formal_rule" and PUBLISHED_RULE_QUESTION.search(question)
                and not EVENT_AUTHORITY_QUESTION.search(question)
                and any(item["knowledge_version_id"] for item in selected)):
            selected = [item for item in selected if "change_evidence" not in item]
        elif (state["intent"] == "decision" and DECISION_QUESTION.search(question)
                and not RULE_AUTHORITY_QUESTION.search(question)):
            resolved_projects = {item["project_id"] for item in selected
                                 if item.get("change_evidence", {}).get("kind") in RESOLVING_KINDS
                                 and item["change_evidence"]["owner_verified"]}
            if set(state["projects"]) <= resolved_projects:
                selected = [item for item in selected if not item["knowledge_version_id"]]
        conflicts = [item["id"] for item in selected if item["id"] in blocking
                     and item["change_evidence"]["kind"] == "suspected_rule_change"]
        return {"evidence": selected, "pending_ids": conflicts,
                "history": self._scope_history(state, state["projects"], exclude=superseded | excluded),
                "required_status": "pending_confirmation" if conflicts and state["intent"] != "discussion" else None}

    @staticmethod
    def _response_evidence(state, evidence):
        rule_status = ("scheduled_for_requested_time" if state["snapshot"][1] > state["now"]
                       else "effective_at_requested_time")
        excluded = {"linked_evidence_ids", "resolution_ids", "origin_container_id", "origin_start",
                    "origin_kind", "matter_id", "matter_state", "record_occurred_at"}
        rows = []
        for item in evidence:
            row = {key: value for key, value in item.items() if key not in excluded}
            if state["search_first"] and item.get("origin_kind"):
                row["source_kind"] = item["origin_kind"]
            if item.get("record_occurred_at") is not None:
                row["occurred_at_cst"] = _cst_time(item["record_occurred_at"])
            if item["knowledge_version_id"]:
                row["rule_effective_status"] = rule_status
            rows.append(row)
        return rows

    def _respond(self, state):
        mode = state["mode"]
        issue = state["scope_issue"]
        candidates = set(issue["candidate_project_ids"]) if issue else set()
        evidence = state["evidence"]
        required = state.get("required_status")
        history = state["history"]
        if issue:
            required = "clarify"
            history = []
        elif mode != "direct" and not evidence:
            required = "insufficient_evidence"

        history_refs = [item for turn in history for item in turn["context_refs"]]
        refs = evidence + state.get("clarification_refs", []) + history_refs

        payload = {
            "question": state["question"], "history": self._model_history(history),
            "projects": [({"name": item["name"]} if issue else item)
                         for item in state["catalog"] if item["id"] in state["projects"]],
            "server_time": iso_time(state["now"]), "knowledge_at": iso_time(state["snapshot"][1]),
        }
        if mode != "direct":
            payload.update(
                evidence=self._response_evidence(state, evidence), required_status=required,
                server_time_cst=_cst_time(state["now"]), knowledge_at_cst=_cst_time(state["snapshot"][1]),
                scope_issue={"reason": issue["reason"]} if issue else None,
                selected_projects=[{"name": item["name"]} for item in state["catalog"]
                                   if item["id"] in (state["projects"] if state["search_first"] else state["selected"])],
                candidate_projects=[{"name": item["name"]} for item in state["catalog"]
                                    if item["id"] in candidates],
            )
            if state["search_first"]:
                intent = state["intent"]
                primary = []
                if intent == "formal_rule":
                    primary = [item["id"] for item in evidence if item["knowledge_version_id"]]
                elif intent == "decision":
                    primary = [item["id"] for item in evidence
                               if item.get("change_evidence", {}).get("kind") == "owner_decision"
                               and item["change_evidence"]["owner_verified"]]
                payload.update(intent=intent, evidence_first=True, cite_per_part=bool(evidence),
                               primary_evidence_ids=primary,
                               pending_ids=state.get("pending_ids", []))
        task = "direct" if mode == "direct" else "respond"
        known = {item["id"] for item in evidence}
        repair = state.get("response_repair")
        attempts = 2 if state["search_first"] and not state["retried"] and not repair else 1
        for attempt in range(1, attempts + 1):
            with measure("auth"), self.store.database.connect() as connection:
                self._require_projects(connection, state["actor"], (*state["selected"], *candidates))
                if refs and not self.retriever.evidence_visible(
                    connection, state["actor"], state["projects"], refs, snapshot=state["snapshot"],
                ):
                    raise StoreError(404, "not_found")
            try:
                draft = self._response_draft(state, task, payload, required, known)
                return {"draft": draft, "history": history, **({"response_repair": repair} if repair else {})}
            except RunFailure as error:
                if issue and issue["reason"] == "evidence_conflict":
                    names = "、".join(project["name"] for project in payload["candidate_projects"])
                    draft = Draft(status="clarify", answer=f"这个问题涉及多个可能的项目。请确认你问的是哪一个：{names}？",
                                  citation_ids=[])
                    return {"draft": draft, "history": history}
                if isinstance(error, AnswerOutputError):
                    if not state["search_first"]:
                        raise
                    error.attempts = attempt
                    if attempt < attempts:
                        repair = error.detail
                        payload = {**payload, "repair_reason": repair}
                        continue
                return {"failure": error, "history": history, **({"response_repair": repair} if repair else {})}

    def _response_draft(self, state, task, payload, required, known):
        mode = state["mode"]
        try:
            draft = Draft.model_validate(self._complete(state, task, payload))
        except ValidationError as error:
            _warn_validation(task, Draft, error)
            raise AnswerOutputError(task, "validation") from None
        except StoreError as error:
            if error.code != "invalid_model_output":
                raise
            raise AnswerOutputError(task, "json_parse") from None
        if state["search_first"] and draft.answer_parts:
            if not set(draft.citation_ids) <= known:
                raise AnswerOutputError(task, "citation")
            draft = draft.with_parts(draft.answer_parts)
        elif draft.answer_parts:
            draft = draft.model_copy(update={"answer_parts": []})
        if state["search_first"] and required == "insufficient_evidence" and draft.status != required:
            draft = Draft(status=required, answer="现有资料不足以确定答案。", citation_ids=[],
                          followup_query=draft.followup_query)
        if state["search_first"] and draft.status == "clarify" and required is None:
            draft = Draft(status="insufficient_evidence", answer="现有资料不足以确定答案。", citation_ids=[])
        if state["search_first"] and required is None and (
            draft.status == "pending_confirmation" or (draft.status == "answered" and draft.core_answer_supported is False)
        ):
            draft = draft.model_copy(update={"status": "insufficient_evidence"})
        reason = None
        if not draft.answer.strip():
            reason = "empty_answer"
        elif not set(draft.citation_ids) <= known:
            reason = "citation"
        elif required == "clarify" and draft.citation_ids:
            reason = "citation"
        elif required and draft.status != required:
            reason = "status_mismatch"
        elif (mode != "direct" and (draft.status == "answered" or required == "pending_confirmation")
              and (not draft.citation_ids or any(not part.citation_ids for part in draft.answer_parts))):
            reason = "citation"
        if reason:
            logger.warning("invalid_model_output stage=%s reason=%s", task, reason)
            raise AnswerOutputError(task, reason)
        return draft

    def _verify_citations(self, state):
        if state.get("failure") or not state["search_first"]:
            return {}
        draft = state["draft"]
        if draft.answer_parts and draft.status in {"answered", "pending_confirmation"}:
            return self._review_answer_citations(state, draft)
        if draft.status != "answered" or state["intent"] not in {"current", "formal_rule"}:
            return {}
        cited = set(draft.citation_ids)
        evidence = state["evidence"]
        decisions = [row for row in evidence if row["id"] in cited and row.get("origin_container_id")
                     and row.get("change_evidence", {}).get("kind") == "owner_decision"
                     and row["change_evidence"]["owner_verified"]]
        projects = {row["project_id"] for row in decisions}
        uncited_facts = [row for row in evidence if row["id"] not in cited and row.get("origin_container_id")
                         and row["project_id"] in projects and not row.get("change_evidence")]
        documents = [row for row in uncited_facts if row.get("origin_kind") == "document"][:3]
        followups = [row for row in uncited_facts if row.get("origin_kind") != "document" and any(
            row["origin_container_id"] == decision["origin_container_id"]
            and row["project_id"] == decision["project_id"]
            and row["origin_start"] > decision["origin_start"] for decision in decisions
        )][:3]
        candidates = documents + followups
        if not candidates:
            return {}
        with measure("auth"), self.store.database.connect() as connection:
            refs = [*decisions, *candidates]
            if not self.retriever.evidence_visible(connection, state["actor"], state["projects"], refs,
                                                  snapshot=state["snapshot"]):
                raise StoreError(404, "not_found")
        try:
            result = CitationVerification.model_validate(self._complete(state, "verify_implementation_citations", {
                "question": state["question"], "answer": draft.answer,
                "decisions": [{"id": row["id"], "text": row["text"]} for row in decisions],
                "candidates": [{"id": row["id"], "text": row["text"], "source_id": row["source_id"],
                                "source_kind": row["origin_kind"]}
                               for row in candidates],
            }))
        except ValidationError:
            logger.warning("invalid citation verification result")
            return {}
        except StoreError as error:
            if error.code not in {"model_unavailable", "invalid_model_output"}:
                raise
            logger.warning("citation verification unavailable code=%s", error.code)
            return {}
        confirmed = set(result.citation_ids)
        additional = [row["id"] for row in candidates if row["id"] in confirmed]
        return {"draft": draft.model_copy(update={"citation_ids": [*draft.citation_ids, *additional]})}

    def _review_answer_citations(self, state, draft):
        evidence = {row["id"]: row for row in state["evidence"]}
        applicability = {chunk: set(row["applicable_project_ids"]) for chunk, row in evidence.items()}
        part_projects = [set().union(*(applicability[chunk] for chunk in part.citation_ids))
                         for part in draft.answer_parts]
        eligible = [{chunk for chunk, projects in applicability.items() if projects & covered}
                    for covered in part_projects]
        with measure("auth"), self.store.database.connect() as connection:
            if not self.retriever.evidence_visible(connection, state["actor"], state["projects"],
                                                  list(evidence.values()), snapshot=state["snapshot"]):
                raise StoreError(404, "not_found")
        try:
            result = CitationReview.model_validate(self._complete(state, "review_answer_citations", {
                "question": state["question"], "intent": state["intent"], "status": draft.status,
                "knowledge_at_cst": _cst_time(state["snapshot"][1]),
                "parts": [part.model_dump() for part in draft.answer_parts],
                "evidence": self._response_evidence(state, evidence.values()),
            }))
        except ValidationError:
            logger.warning("invalid answer citation review result")
            return {}
        except StoreError as error:
            if error.code not in {"model_unavailable", "invalid_model_output"}:
                raise
            logger.warning("answer citation review unavailable code=%s", error.code)
            return {}

        protected = set(state.get("pending_ids", []))
        for chunk, row in evidence.items():
            change = row.get("change_evidence", {})
            if row["knowledge_version_id"] or (change.get("kind") in RESOLVING_KINDS and change.get("owner_verified")):
                protected.add(chunk)
        parts = list(draft.answer_parts)
        index_counts = Counter(row.part_index for row in result.parts)
        omitted = set()
        for review in result.parts:
            index = review.part_index
            if index >= len(parts) or index_counts[index] != 1:
                continue
            original = set(parts[index].citation_ids)
            if review.omit:
                if not review.text.strip() and not review.citation_ids and not original & protected:
                    omitted.add(index)
                continue
            proposed = set(review.citation_ids)
            if not proposed or not proposed <= eligible[index]:
                continue
            covered = set().union(*(applicability[chunk] for chunk in proposed))
            if covered != part_projects[index] or not (original & protected) <= proposed:
                continue
            parts[index] = parts[index].model_copy(update={
                "text": review.text.strip() or parts[index].text,
                "citation_ids": list(dict.fromkeys(review.citation_ids)),
            })
        remaining = [part for index, part in enumerate(parts) if index not in omitted]
        remaining_projects = {project for i, projects in enumerate(part_projects) if i not in omitted
                              for project in projects}
        if remaining and remaining_projects == set().union(*part_projects):
            parts = remaining
        verified = draft.with_parts(parts)
        question = " ".join(state["question"].split())
        missing = list(dict.fromkeys(
            " ".join(item.question_span.split()) for item in result.requirements
            if item.verdict == "missing" and not item.citation_ids
            and " ".join(item.question_span.split()) in question and item.question_span.strip()
        ))
        if missing and draft.status == "answered" and not state.get("required_status"):
            label = "、".join(f"「{span.rstrip('？?')}」" for span in missing)
            verified = verified.with_parts([*verified.answer_parts, AnswerPart(text=f"现有资料不足以确认{label}。")])
            verified = verified.model_copy(update={
                "status": "insufficient_evidence",
            })
        return {"draft": verified, "unanswered_question_parts": missing}

    @staticmethod
    def _after_response(state):
        if state.get("failure"):
            return "end"
        draft = state["draft"]
        query = draft.followup_query.strip()
        key = _query_key(query[:MAX_MODEL_QUERY_LENGTH])
        previous = _query_key(state["query"])
        if (not state["retried"] and not state.get("response_repair") and not state["scope_issue"]
                and draft.status in {"insufficient_evidence", "answered"}
                and (not state["search_first"] or state["projects"])
                and key and previous not in (key, _query_key(query))):
            return "retry"
        return "end"

    @staticmethod
    def _prepare_retry(state):
        draft = state["draft"]
        return {"query": draft.followup_query.strip()[:MAX_MODEL_QUERY_LENGTH],
                "retried": True, "retry_from_status": draft.status}

    def answer(self, actor, question, scope, *, conversation_id=None, mode="harness", request_id=None,
               knowledge_at=None, snapshot_revision=None, search_first=False):
        started = request_started_at.get()
        if started is None:
            started = perf_counter()
        token = timings.set({}) if timings.get() is None else None
        try:
            return self._answer(actor, question, scope, conversation_id, mode, request_id,
                                knowledge_at, snapshot_revision, started, search_first)
        finally:
            if token is not None:
                timings.reset(token)

    def _answer(self, actor, question, scope, conversation_id, mode, request_id,
                knowledge_at, snapshot_revision, started, search_first):
        question = question.strip()
        if not question or len(question) > 4000:
            raise StoreError(422, "invalid_question")
        if mode not in {"direct", "rag", "harness"}:
            raise StoreError(422, "invalid_answer_mode")
        catalog = self.store.list_projects(actor)
        visible = {item["id"] for item in catalog}
        if scope is None:
            if not search_first:
                raise StoreError(422, "scope_required")
            selected = [item["id"] for item in catalog]
        else:
            selected = [SHARED_PROJECT] if scope["kind"] == "team_shared" else list(dict.fromkeys(scope["project_ids"]))
        if not search_first and scope["kind"] == "projects" and SHARED_PROJECT in selected:
            raise StoreError(422, "invalid_scope")
        if not selected or any(project not in visible for project in selected):
            raise StoreError(404, "not_found")
        if self.model is None:
            raise StoreError(503, "model_not_configured")
        now = self.knowledge_clock().timestamp() if self.knowledge_clock else time()
        try:
            applies_at = now if knowledge_at is None else _knowledge_timestamp(knowledge_at)
        except (ValueError, OverflowError, OSError):
            raise StoreError(422, "invalid_knowledge_at") from None
        with self.store.database.connect() as connection:
            revision = self.store.database.revision(connection) if snapshot_revision is None else snapshot_revision
        snapshot = (revision, applies_at)
        history = self._history(actor, conversation_id, selected, snapshot, requested_time=knowledge_at is not None,
                                include_change_turns=search_first) if conversation_id else []
        conversation = conversation_id or uuid4().hex
        state: Turn = {
            "actor": actor, "mode": mode, "question": question, "catalog": catalog, "selected": selected,
            "projects": selected, "history": history, "query": question, "scope_issue": None,
            "evidence": [], "retrieval": [], "retried": False, "now": now,
            "snapshot": snapshot, "requested_time": knowledge_at is not None,
            "model_metrics": {"calls": 0, "usage": {}},
            "search_first": search_first, "intent": "current", "required_status": None,
        }

        if mode == "harness":
            from langsmith import tracing_context

            with tracing_context(enabled=False):
                state = self._workflow().invoke(state)
        else:
            if mode == "rag":
                state.update(self._retrieve(state))
            state.update(self._respond(state))

        failure = state.get("failure")
        draft = None if failure else state["draft"]
        evidence = {item["id"]: item for item in state["evidence"]}
        fields = ("source_id", "project_id", "locator", "applicable_project_ids", "knowledge_version_id")
        citations = [{"id": chunk, **{key: evidence[chunk][key] for key in fields},
                      **({"change_evidence": evidence[chunk]["change_evidence"]}
                         if "change_evidence" in evidence[chunk] else {})}
                     for chunk in dict.fromkeys(draft.citation_ids)] if draft else []
        refs = {item["id"]: {key: item[key] for key in ("id", "source_id", "applicable_project_ids")}
                for item in [*evidence.values(), *state.get("clarification_refs", [])]}
        for turn in state["history"]:
            refs.update({item["id"]: item for item in turn["context_refs"]})
        run_id = uuid4().hex
        response = {
            "status": draft.status if draft else "failed", "answer": draft.answer if draft else None,
            "scope": public_scope(state["projects"] or selected),
            "scope_issue": state["scope_issue"], "citations": citations,
            "conversation_id": conversation, "run_id": run_id,
            "knowledge_at": iso_time(state["snapshot"][1]),
        }
        record = {
            **response, "question": question, "selected_projects": selected, "projects": state["projects"],
            "context_refs": list(refs.values()), "retrieval": state["retrieval"],
            "mode": mode, "model": self.model.name, "request_id": request_id,
            "knowledge_revision": state["snapshot"][0], "requested_time": state["requested_time"],
            "prompt_version": PROMPT_VERSION, "llm_calls": state["model_metrics"]["calls"],
            "usage": state["model_metrics"]["usage"],
        }
        if state["retried"]:
            record["retry_from_status"] = state["retry_from_status"]
        if state.get("response_repair"):
            record["response_repair"] = state["response_repair"]
        if state.get("unanswered_question_parts"):
            record["unanswered_question_parts"] = state["unanswered_question_parts"]
        if search_first:
            record.update(search_first=True, intent=state["intent"])
            if draft and draft.answer_parts:
                record["answer_parts"] = [part.model_dump() for part in draft.answer_parts]
        if failure:
            record["failure"] = {"code": failure.code, "stage": failure.task, "attempts": failure.attempts,
                                 "retry_count": max(0, failure.attempts - 1)}
            if isinstance(failure, AnswerOutputError):
                record["failure"]["reason"] = failure.detail
        db_started = perf_counter()
        with self.store.database.connect(write=True) as connection:
            with measure("auth"):
                self._validate_record(connection, actor, record)
            collected = timings.get()
            finished = perf_counter()
            collected["total"] = (finished - started) * 1_000
            record["timings_ms"] = {key: round(collected.get(key, 0.0), 3)
                                    for key in ("auth", "db", "fts", "embed", "vector", "rerank", "llm", "total")}
            record["timings_ms"]["db"] = round(collected.get("db", 0.0) + (finished - db_started) * 1_000, 3)
            connection.execute(
                "INSERT INTO qa_runs VALUES (?, ?, ?, ?, ?)",
                (run_id, conversation, actor["id"], time(), json.dumps(record, ensure_ascii=False)),
            )
        if failure:
            failure.run_id = run_id
            failure.evidence = [{key: item[key] for key in fields} for item in evidence.values()]
            raise failure
        return response

    def _require_projects(self, connection, actor, projects):
        roles = self.store._project_roles(connection, actor)
        if any(project not in roles for project in projects):
            raise StoreError(404, "not_found")

    def _validate_record(self, connection, actor, record):
        issue = record["scope_issue"]
        candidates = issue["candidate_project_ids"] if issue else []
        self._require_projects(connection, actor, record["selected_projects"] + candidates)
        if record["context_refs"] and not self.retriever.evidence_visible(
            connection, actor, record["projects"], record["context_refs"]
        ):
            raise StoreError(404, "not_found")
        for trace in record["retrieval"]:
            sources = {chunk.rsplit(":", 1)[0] for key in ("lexical_ids", "vector_ids", "evidence_ids")
                       for chunk in trace[key]}
            if sources and not self.retriever.evidence_visible(
                connection, actor, trace["project_ids"], [{"source_id": source} for source in sources],
            ):
                raise StoreError(404, "not_found")

    def run(self, actor, run_id):
        with self.store.database.connect() as connection:
            return self._run(connection, actor, run_id)

    def _run(self, connection, actor, run_id):
        row = connection.execute("SELECT record FROM qa_runs WHERE id = ? AND actor_id = ?",
                                 (run_id, actor["id"])).fetchone()
        if row is None:
            raise StoreError(404, "not_found")
        record = json.loads(row["record"])
        self._validate_record(connection, actor, record)
        return record
