"""Question routing, baselines, and per-turn evidence validation."""

import json
import logging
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
from .providers import PROMPT_VERSION, ModelRequestError
from .retrieval import SQLiteRetriever


UTC_PLUS_EIGHT = timezone(timedelta(hours=8))
MAX_MODEL_QUERY_LENGTH = 500
logger = logging.getLogger(__name__)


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


class Route(BaseModel):
    action: Literal["search", "clarify"]
    project_ids: IdentifierList
    query: QueryText = ""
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


class Draft(BaseModel):
    status: Literal["answered", "clarify", "insufficient_evidence", "pending_confirmation"]
    answer: str = Field(min_length=1)
    citation_ids: IdentifierList
    followup_query: QueryText = ""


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
    failure: ModelRequestError


def public_scope(projects):
    if projects == [SHARED_PROJECT]:
        return {"kind": "team_shared"}
    return {"kind": "projects", "project_ids": projects}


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
            graph.add_node("retrieve", self._retrieve)
            graph.add_node("respond", self._respond)
            graph.add_node("prepare_retry", self._prepare_retry)
            graph.add_edge(START, "route")
            graph.add_conditional_edges(
                "route", self._after_route, {"respond": "respond", "retrieve": "retrieve", "end": END},
            )
            graph.add_edge("retrieve", "respond")
            graph.add_conditional_edges("respond", self._after_response, {"retry": "prepare_retry", "end": END})
            graph.add_edge("prepare_retry", "retrieve")
            self._graph = graph.compile()
        return self._graph

    def _history(self, actor, conversation, projects, snapshot, *, requested_time):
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
                    "knowledge_at": turn.get("knowledge_at"),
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

    @staticmethod
    def _after_route(state):
        if state.get("failure"):
            return "end"
        return "respond" if state["scope_issue"] else "retrieve"

    def _retrieve(self, state):
        groups = [[project] for project in state["projects"]] if state["mode"] == "harness" else [state["projects"]]
        found = {item["id"]: item for item in state["evidence"]}
        records = list(state["retrieval"])
        for projects in groups:
            evidence, trace = self.retriever.search(
                state["actor"], projects, state["query"], snapshot=state["snapshot"],
            )
            for item in evidence:
                previous = found.get(item["id"])
                if previous:
                    item["applicable_project_ids"] = sorted(set(
                        item["applicable_project_ids"] + previous["applicable_project_ids"]
                    ))
                found[item["id"]] = item
            records.append({"query": state["query"], **trace})
        return {"evidence": list(found.values()), "retrieval": records}

    def _respond(self, state):
        mode = state["mode"]
        issue = state["scope_issue"]
        candidates = set(issue["candidate_project_ids"]) if issue else set()
        evidence = state["evidence"]
        required = None
        history = state["history"]
        if issue:
            required = "clarify"
            history = []
        elif mode != "direct" and not evidence:
            required = "insufficient_evidence"

        history_refs = [item for turn in history for item in turn["context_refs"]]
        refs = evidence + history_refs
        with measure("auth"), self.store.database.connect() as connection:
            self._require_projects(connection, state["actor"], (*state["selected"], *candidates))
            if refs and not self.retriever.evidence_visible(
                connection, state["actor"], state["projects"], refs, snapshot=state["snapshot"],
            ):
                raise StoreError(404, "not_found")

        payload = {
            "question": state["question"], "history": self._model_history(history),
            "projects": [item for item in state["catalog"] if item["id"] in state["projects"]],
            "server_time": iso_time(state["now"]), "knowledge_at": iso_time(state["snapshot"][1]),
        }
        if mode != "direct":
            rule_status = ("scheduled_for_requested_time" if state["snapshot"][1] > state["now"]
                           else "effective_at_requested_time")
            model_evidence = [
                {**item, "rule_effective_status": rule_status} if item["knowledge_version_id"] else item.copy()
                for item in evidence
            ]
            payload.update(
                evidence=model_evidence, required_status=required,
                server_time_cst=_cst_time(state["now"]), knowledge_at_cst=_cst_time(state["snapshot"][1]),
                scope_issue={"reason": issue["reason"]} if issue else None,
                selected_projects=[{"name": item["name"]} for item in state["catalog"]
                                   if item["id"] in state["selected"]],
                candidate_projects=[{"name": item["name"]} for item in state["catalog"]
                                    if item["id"] in candidates],
            )
        task = "direct" if mode == "direct" else "respond"
        try:
            draft = Draft.model_validate(self._complete(state, task, payload))
        except ModelRequestError as error:
            return {"failure": error, "history": history}
        except ValidationError as error:
            _warn_validation(task, Draft, error)
            raise StoreError(502, "invalid_model_output") from None
        known = {item["id"] for item in evidence}
        reason = None
        if not draft.answer.strip():
            reason = "empty_answer"
        elif not set(draft.citation_ids) <= known:
            reason = "citation"
        elif required and draft.status != required:
            reason = "status_mismatch"
        elif mode != "direct" and draft.status == "answered" and not draft.citation_ids:
            reason = "citation"
        if reason:
            logger.warning("invalid_model_output stage=%s reason=%s", task, reason)
            raise StoreError(502, "invalid_model_output")
        return {"draft": draft, "history": history}

    @staticmethod
    def _after_response(state):
        if state.get("failure"):
            return "end"
        draft = state["draft"]
        query = draft.followup_query.strip()
        key = _query_key(query[:MAX_MODEL_QUERY_LENGTH])
        previous = _query_key(state["query"])
        if (not state["retried"] and not state["scope_issue"] and draft.status in {"insufficient_evidence", "answered"}
                and key and previous not in (key, _query_key(query))):
            return "retry"
        return "end"

    @staticmethod
    def _prepare_retry(state):
        draft = state["draft"]
        return {"query": draft.followup_query.strip()[:MAX_MODEL_QUERY_LENGTH],
                "retried": True, "retry_from_status": draft.status}

    def answer(self, actor, question, scope, *, conversation_id=None, mode="harness", request_id=None,
               knowledge_at=None, snapshot_revision=None):
        started = request_started_at.get()
        if started is None:
            started = perf_counter()
        token = timings.set({}) if timings.get() is None else None
        try:
            return self._answer(actor, question, scope, conversation_id, mode, request_id,
                                knowledge_at, snapshot_revision, started)
        finally:
            if token is not None:
                timings.reset(token)

    def _answer(self, actor, question, scope, conversation_id, mode, request_id,
                knowledge_at, snapshot_revision, started):
        question = question.strip()
        if not question or len(question) > 4000:
            raise StoreError(422, "invalid_question")
        if mode not in {"direct", "rag", "harness"}:
            raise StoreError(422, "invalid_answer_mode")
        catalog = self.store.list_projects(actor)
        visible = {item["id"] for item in catalog}
        selected = [SHARED_PROJECT] if scope["kind"] == "team_shared" else list(dict.fromkeys(scope["project_ids"]))
        if scope["kind"] == "projects" and SHARED_PROJECT in selected:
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
        history = self._history(actor, conversation_id, selected, snapshot, requested_time=knowledge_at is not None
                                ) if conversation_id else []
        conversation = conversation_id or uuid4().hex
        state: Turn = {
            "actor": actor, "mode": mode, "question": question, "catalog": catalog, "selected": selected,
            "projects": selected, "history": history, "query": question, "scope_issue": None,
            "evidence": [], "retrieval": [], "retried": False, "now": now,
            "snapshot": snapshot, "requested_time": knowledge_at is not None,
            "model_metrics": {"calls": 0, "usage": {}},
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
        citations = [{"id": chunk, **{key: evidence[chunk][key] for key in fields}}
                     for chunk in dict.fromkeys(draft.citation_ids)] if draft else []
        refs = {item["id"]: {key: item[key] for key in ("id", "source_id", "applicable_project_ids")}
                for item in evidence.values()}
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
        if failure:
            record["failure"] = {"code": failure.code, "stage": failure.task, "attempts": failure.attempts,
                                 "retry_count": max(0, failure.attempts - 1)}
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
            row = connection.execute("SELECT record FROM qa_runs WHERE id = ? AND actor_id = ?",
                                     (run_id, actor["id"])).fetchone()
            if row is None:
                raise StoreError(404, "not_found")
            record = json.loads(row["record"])
            self._validate_record(connection, actor, record)
            return record
