"""Question routing, baselines, and per-turn evidence validation."""

import json
import logging
import os
import re
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from time import perf_counter, time
from typing import Annotated, Literal, TypedDict
from unicodedata import category, normalize
from uuid import uuid4

from pydantic import AwareDatetime, BaseModel, BeforeValidator, Field, ValidationError, field_validator

from harness.agent.cancellation import TurnCancelledError
from harness.agent.loop import AGENT_PROMPT_VERSION, BoundedAgentLoop, agent_loop_enabled, agent_write_tools_enabled
from harness.agent.skills import agent_skills_enabled, build_default_skill_registry
from harness.agent.tools import ToolContext, build_default_tool_registry
from harness.backend.knowledge import iso_time
from harness.backend.runtime import measure, request_started_at, timings
from harness.backend.store import SHARED_PROJECT, StoreError
from .memory_slot import filter_memory_items, memory_context_enabled
from .providers import PROMPT_VERSION, AnswerOutputError, ChatModel, ModelRequestError, RunFailure
from .retrieval import RETRIEVAL_STAGE_ID_FIELDS, SQLiteRetriever
from .session_state import (
    MAX_HISTORY_ANSWER_CHARS,
    RECENT_VERBATIM_TURNS,
    build_rolling_summary,
    compact_text,
    extract_named_projects,
    format_resumed_question,
    match_project_selection,
    next_session_state,
    parse_session_state,
    serialize_session_state,
    validate_session_state,
)
from .timeline import build_timeline


UTC_PLUS_EIGHT = timezone(timedelta(hours=8))
MAX_MODEL_QUERY_LENGTH = 500
MAX_INTAKE_TURNS = 4
MAX_INTAKE_MESSAGE_CHARS = 512
logger = logging.getLogger(__name__)
TIME_ANCHOR = re.compile(
    r"\d{4}[-年/]\d{1,2}|\d{1,2}月(?:\d{1,2}[日号]|底|初)|"
    r"(?:历史上|过去|此前|之前|早先|当时|那时|那会儿|那段时间|旧版|原来|某天|去年|前年|上个季度|上个月|上周|昨天|明年|下月|下周|明天)"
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
PROJECT_CLARIFICATION_REASONS = {"evidence_conflict", "scope_unresolved"}
PENDING_CLARIFICATION_REASONS = PROJECT_CLARIFICATION_REASONS | {"work_scope_unresolved"}


def _evidence_reuse_enabled():
    return os.environ.get("HARNESS_CHAT_EVIDENCE_REUSE", "").strip().lower() in {"1", "true", "yes", "on"}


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


def _project_selection_key(text):
    key = _query_key(" ".join(normalize("NFKC", text).casefold().split()))
    return re.sub(r"(?<=[\u3400-\u9fff]) (?=\w)|(?<=\w) (?=[\u3400-\u9fff])", "", key)


def _exact_project_selection(question, catalog):
    key = _project_selection_key(question)
    if not key:
        return None
    matches = [item for item in catalog if any(
        _project_selection_key(name) == key for name in [item["name"], *item["aliases"]]
    )]
    return matches[0] if len(matches) == 1 else None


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


def _normalize_text_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        cleaned = value.strip()
        return [cleaned] if cleaned else []
    if isinstance(value, list):
        items = []
        for item in value:
            if isinstance(item, str) and item.strip():
                items.append(item.strip())
            elif isinstance(item, dict):
                text = item.get("text") or item.get("span") or item.get("question_span")
                if isinstance(text, str) and text.strip():
                    items.append(text.strip())
        return items
    return []


class Interpretation(RequestedTime):
    intent: Literal["current", "formal_rule", "decision", "decision_and_rule", "conflict", "discussion"] = "current"
    subject_texts: Annotated[list[str], BeforeValidator(_normalize_text_list)] = Field(default_factory=list)
    question_parts: Annotated[list[str], BeforeValidator(_normalize_text_list)] = Field(default_factory=list)
    time_focus: Literal["current", "record", "as_of", "comparison"] | None = None
    time_text: QueryText = ""

    @field_validator("intent", mode="before")
    @classmethod
    def _known_intent(cls, value):
        normalized = value.strip().casefold() if isinstance(value, str) else ""
        return normalized if normalized in {
            "current", "formal_rule", "decision", "decision_and_rule", "conflict", "discussion",
        } else "current"

    @field_validator("time_focus", mode="before")
    @classmethod
    def _known_time_focus(cls, value):
        normalized = value.strip().casefold() if isinstance(value, str) else ""
        return normalized if normalized in {"current", "record", "as_of", "comparison"} else None


class ContextualQuestion(BaseModel):
    action: Literal["new", "continue", "clarify"]
    query: QueryText = ""
    project_id: str | None = None
    project_ids: IdentifierList = Field(default_factory=list)


class Resolution(BaseModel):
    pending_id: str
    resolver_id: str


class ProjectDecision(BaseModel):
    action: Literal["select", "compare", "clarify", "insufficient"] | None = None
    project_ids: IdentifierList = Field(default_factory=list)
    direct_evidence: dict[str, IdentifierList] | None = None
    scope_reference: Literal["specific", "underspecified", "team_shared", "outside_catalog"] | None = None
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
        return normalized if normalized in {"specific", "underspecified", "team_shared", "outside_catalog"} else None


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


def _normalize_time_quote(value):
    if not isinstance(value, str):
        return None
    quote = value.strip()
    return quote if 0 < len(quote) <= 48 else None


TimeQuote = Annotated[str | None, BeforeValidator(_normalize_time_quote)]


class AnswerPart(BaseModel):
    text: str = Field(min_length=1)
    citation_ids: IdentifierList = Field(default_factory=list)
    time_quote: TimeQuote = None
    presentation_role: Literal["conclusion", "point", "analysis"] | None = None

    @field_validator("presentation_role", mode="before")
    @classmethod
    def _known_presentation_role(cls, value):
        return value if value in ("conclusion", "point", "analysis") else None

    @field_validator("text", mode="before")
    @classmethod
    def _strip_text(cls, value):
        return value.strip() if isinstance(value, str) else value


class ReviewedPart(BaseModel):
    part_index: int = Field(ge=0, strict=True)
    citation_ids: IdentifierList = Field(default_factory=list)
    text: QueryText = ""
    omit: bool = False
    time_quote: TimeQuote = None


class ReviewedAddition(AnswerPart):
    question_span: str = Field(min_length=1, max_length=200)


class ReviewedRequirement(BaseModel):
    question_span: str = Field(min_length=1, max_length=200)
    verdict: Literal["covered", "missing", "unsupported"]
    citation_ids: IdentifierList = Field(default_factory=list)


class CitationReview(BaseModel):
    parts: list[ReviewedPart]
    requirements: list[ReviewedRequirement] = Field(default_factory=list, max_length=20)
    additions: list[ReviewedAddition] = Field(default_factory=list, max_length=8)


class RequestClassification(BaseModel):
    action: Literal["work", "reply", "clarify"]
    work_reason: Literal["team_evidence", "team_action", "work_followup"] | None = None
    reply: QueryText = Field(default="", max_length=240)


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


def _progress_source_ids(evidence):
    return list(dict.fromkeys(row["source_id"] for row in evidence))[:4]


class Turn(TypedDict, total=False):
    on_event: Callable[[str, dict], None]
    cancel_token: object
    allowed_projects: frozenset[str]
    actor: dict
    mode: str
    question: str
    latest_question: str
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
    retry_trigger: Literal["answer", "citation_verification"]
    retry_context: tuple[dict, list, str | None, frozenset[str]]
    supplemental_outcome: Literal["unchanged_context", "context_updated"]
    snapshot: tuple[int, float]
    requested_time: bool
    now: float
    model_metrics: ModelMetrics
    failure: RunFailure
    search_first: bool
    evidence_mode: Literal["governed", "records"]
    processing_steps: list[dict]
    intake_message_count: int
    role_ceiling: dict[str, str]
    project_first: bool
    pending_project: dict | None
    confirmed_project: str
    confirmed_projects: list[str]
    matched_pending_projects: list[dict]
    session_state: dict | None
    session_state_reset: str
    contextual_turns: list
    continued_from_run_id: str
    request_type: str
    work_reason: str
    intake_reply: str
    include_timeline: bool
    verification_unavailable: bool
    response_repair: str
    unanswered_question_parts: list[str]
    intent: str
    required_status: str | None
    clarification_refs: list
    pending_ids: list
    subject_texts: list
    question_parts: list[str]
    time_focus: str
    working_set_reused: bool
    evidence_reused: bool
    rolling_summary: dict | None
    summary_refs: dict
    memory_context: list[dict]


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
        self.project_memory = None
        self.memory_provider = None
        self._graph = None

    def _workflow(self):
        if self._graph is None:
            from langgraph.graph import END, START, StateGraph

            graph = StateGraph(Turn)
            graph.add_node("route", self._processing_step("intent_recognition", self._route))
            graph.add_node("probe_projects", self._processing_step("context_selection", self._probe_projects))
            graph.add_node("retrieve", self._processing_step("evidence_retrieval", self._retrieve))
            graph.add_node("review_changes", self._processing_step("change_assessment", self._review_changes))
            graph.add_node("respond", self._processing_step("answer_generation", self._respond))
            graph.add_node("verify_citations",
                           self._processing_step("citation_verification", self._verify_citations))
            graph.add_node("prepare_retry", self._prepare_retry)
            graph.add_conditional_edges(START, self._start_workflow,
                                        {"route": "route", "probe_projects": "probe_projects",
                                         "respond": "respond", "end": END})
            graph.add_conditional_edges(
                "route", self._after_route,
                {"respond": "respond", "probe_projects": "probe_projects", "retrieve": "retrieve", "end": END},
            )
            graph.add_conditional_edges(
                "probe_projects", self._after_probe,
                {"end": END, "respond": "respond", "route": "route", "retrieve": "retrieve"},
            )
            graph.add_conditional_edges(
                "retrieve", self._after_retrieval,
                {"review_changes": "review_changes", "respond": "respond"},
            )
            graph.add_conditional_edges("review_changes", lambda state: "end" if state.get("failure") else "respond",
                                        {"end": END, "respond": "respond"})
            graph.add_conditional_edges("respond", self._after_response,
                                        {"retry": "prepare_retry", "end": "verify_citations"})
            graph.add_conditional_edges("verify_citations", self._after_verification,
                                        {"retry": "prepare_retry", "end": END})
            graph.add_edge("prepare_retry", "retrieve")
            self._graph = graph.compile()
        return self._graph

    @staticmethod
    def _start_workflow(state):
        if state.get("failure"):
            return "end"
        if state["scope_issue"]:
            return "respond"
        return "probe_projects" if state.get("project_first") else "route"

    @staticmethod
    def _processing_step(stage, node):
        def run(state):
            if "processing_steps" not in state:
                return node(state)

            emit = state.get("on_event")
            active_stage = "supplemental_retrieval" if stage == "evidence_retrieval" and state["retried"] else stage
            if emit:
                emit("progress", {"stage": active_stage, "status": "running"})
            calls_before = state["model_metrics"]["calls"]
            update = node(state)
            step = {"stage": stage, "status": "completed"}
            if update.get("failure"):
                step["status"] = "failed"
            elif update.get("verification_unavailable"):
                step["status"] = "unavailable"
            elif stage == "citation_verification" and state["model_metrics"]["calls"] == calls_before:
                step["status"] = "skipped"
            elif stage == "answer_generation" and update.get("supplemental_outcome") == "unchanged_context":
                step["status"] = "skipped"
            elif stage == "request_classification":
                step["request_type"] = update["request_type"]
                if "work_reason" in update:
                    step["work_reason"] = update["work_reason"]
            elif stage == "intent_recognition" and "intent" in update:
                step["intent"] = update["intent"]
                if "time_focus" in update:
                    step["time_focus"] = update["time_focus"]
                    step["question_part_count"] = len(update["question_parts"])
            elif stage in {"authorization_scope", "context_selection"}:
                step["project_count"] = len(update.get("projects", state["projects"]))
            elif stage == "query_contextualization":
                step["query_rewritten"] = "query" in update and update["query"] != state["query"]
                if update.get("continued_from_run_id"):
                    step["resumed_clarification"] = True
            elif stage == "evidence_retrieval":
                step["evidence_count"] = len(update["evidence"])
                if state["retried"]:
                    step["stage"] = "supplemental_retrieval"
                    if state.get("retry_trigger"):
                        step["retry_trigger"] = state["retry_trigger"]
            if update.get("scope_issue"):
                step["needs_clarification"] = True
            if stage == "request_classification" and state.get("intake_message_count"):
                step["history_message_count"] = state["intake_message_count"]
            if emit:
                emit("progress", step)
            steps = state["processing_steps"]
            if emit and stage == "answer_generation" and step["status"] == "completed" and state["evidence"]:
                steps = [*steps, {"stage": "reading_sources", "status": "completed",
                                  "source_ids": _progress_source_ids(state["evidence"])}]
            return {**update, "processing_steps": [*steps, step]}

        return run

    def _history(self, actor, conversation, projects, snapshot, *, requested_time, include_change_turns=False,
                 role_ceiling=None):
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
                    connection, actor, projects, turn["context_refs"], snapshot=snapshot, role_ceiling=role_ceiling,
                ):
                    continue
                history.append({
                    "question": turn.get("resolved_question") or turn["question"], "answer": turn["answer"],
                    "projects": turn["projects"], "context_refs": turn["context_refs"],
                    "knowledge_at": turn.get("knowledge_at"), "intent": intent,
                })
        return history[-4:]

    def _contextual_window(self, actor, conversation, projects, snapshot, *, role_ceiling=None, connection=None,
                           include_answers=False, include_refs=False):
        def _load(conn):
            rows = conn.execute("""
                SELECT record FROM qa_runs WHERE conversation_id = ? AND actor_id = ?
                ORDER BY created_at DESC LIMIT 12
            """, (conversation, actor["id"])).fetchall()
            if not rows:
                return [], None
            turns = []
            for row in reversed(rows):
                turn = json.loads(row["record"])
                status = turn.get("status")
                turn_projects = turn.get("projects") or []
                if (status not in {"answered", "insufficient_evidence", "pending_confirmation"}
                        or not turn_projects or not set(turn_projects).issubset(projects)):
                    continue
                revision = turn.get("knowledge_revision")
                if revision is not None and revision > snapshot[0]:
                    continue
                refs = turn.get("context_refs") or []
                if refs and not self.retriever.evidence_visible(
                    conn, actor, projects, refs, snapshot=snapshot, role_ceiling=role_ceiling,
                ):
                    continue
                item = {
                    "question": turn.get("resolved_question") or turn["question"],
                    "project_ids": turn_projects,
                    "answer": turn.get("answer") or "",
                    "summary": turn.get("summary") or "",
                    "context_refs": refs,
                    "stale_by_revision": revision is not None and revision != snapshot[0],
                }
                if status != "answered":
                    item["status"] = status
                turns.append(item)
            overflow = turns[:-RECENT_VERBATIM_TURNS] if len(turns) > RECENT_VERBATIM_TURNS else []
            recent = [
                {
                    "question": item["question"],
                    "project_ids": item["project_ids"],
                    **(
                        {"stale_by_revision": True}
                        if include_answers and item["stale_by_revision"]
                        else (
                            {"answer": compact_text(item["answer"], MAX_HISTORY_ANSWER_CHARS)}
                            if include_answers and item["answer"]
                            else {}
                        )
                    ),
                    **({"status": item["status"]} if "status" in item else {}),
                    **({"_context_refs": item["context_refs"]} if include_refs else {}),
                }
                for item in turns[-RECENT_VERBATIM_TURNS:]
            ]
            summary = build_rolling_summary(overflow, revision=snapshot[0]) if overflow else None
            return recent, summary

        if connection is not None:
            return _load(connection)
        with self.store.database.connect() as conn:
            return _load(conn)

    def _contextual_turns(self, actor, conversation, projects, snapshot, *, role_ceiling=None):
        recent, _summary = self._contextual_window(
            actor, conversation, projects, snapshot, role_ceiling=role_ceiling,
        )
        return recent

    @staticmethod
    def _model_history(history):
        return [
            {
                "question": row["question"],
                "answer": compact_text(row["answer"], MAX_HISTORY_ANSWER_CHARS),
                "projects": row["projects"],
            }
            for row in history[-RECENT_VERBATIM_TURNS:]
        ]

    def _complete(self, state, task, payload, *, on_delta=None, on_part=None):
        cancel_token = state.get("cancel_token")
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        metrics = state["model_metrics"]
        metrics["calls"] += 1
        complete_with_usage = getattr(self.model, "complete_with_usage", None)
        stream = getattr(self.model, "stream_answer_with_usage", None)
        stream_parts = getattr(self.model, "stream_answer_parts_with_usage", None)
        extra = {"cancel_token": cancel_token} if cancel_token is not None and isinstance(self.model, ChatModel) else {}
        if on_part is not None and callable(stream_parts):
            response, usage = stream_parts(task, payload, on_part, **extra)
        elif on_delta is not None and callable(stream):
            response, usage = stream(task, payload, on_delta, **extra)
        elif callable(complete_with_usage):
            response, usage = complete_with_usage(task, payload, **extra)
        else:
            with measure("llm"):
                return self.model.complete(task, payload)
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        if isinstance(usage, dict):
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                count = usage.get(key)
                if type(count) is int and count >= 0:
                    metrics["usage"][key] = metrics["usage"].get(key, 0) + count
        return response

    def _conversation_intake(self, actor, conversation_id):
        if conversation_id is None:
            return None, [], None, None
        with self.store.database.connect() as connection:
            rows = connection.execute("""
                SELECT id, json_extract(record, '$.question') AS question,
                       json_extract(record, '$.status') AS status,
                       json_extract(record, '$.scope_issue.reason') AS reason,
                       json_extract(record, '$.scope_issue.candidate_project_ids') AS candidates,
                       json_extract(record, '$.pending_project_question') AS pending_question,
                       CASE WHEN json_extract(record, '$.requested_time')
                            THEN json_extract(record, '$.knowledge_at') END AS requested_at,
                       CASE WHEN json_extract(record, '$.request_type') IN ('reply', 'clarify')
                              AND json_array_length(record, '$.selected_projects') = 0
                              AND json_array_length(record, '$.context_refs') = 0
                            THEN json_extract(record, '$.answer') END AS light_reply
                FROM qa_runs WHERE conversation_id = ? AND actor_id = ?
                ORDER BY created_at DESC, rowid DESC LIMIT ?
            """, (conversation_id, actor["id"], MAX_INTAKE_TURNS)).fetchall()
            session_row = connection.execute(
                "SELECT session_state FROM chat_sessions WHERE conversation_id = ? AND actor_id = ?",
                (conversation_id, actor["id"]),
            ).fetchone()
        if not rows:
            raise StoreError(404, "not_found")
        raw_session_state = parse_session_state(session_row["session_state"]) if session_row else None
        latest = next((row for row in rows if row["status"] != "failed"), rows[0])
        followup = None
        pending = None
        if latest["status"] == "clarify":
            followup = "work_scope_clarification" if latest["reason"] == "work_scope_unresolved" else "clarification"
            if latest["reason"] in PENDING_CLARIFICATION_REASONS:
                pending = {
                    "kind": "work_scope" if latest["reason"] == "work_scope_unresolved" else "project_scope",
                    "run_id": latest["id"],
                    "question": latest["pending_question"] or latest["question"],
                    "candidate_project_ids": json.loads(latest["candidates"] or "[]"),
                    "knowledge_at": latest["requested_at"],
                }
        elif latest["status"] in {"answered", "insufficient_evidence", "pending_confirmation"}:
            followup = "work"

        recent_messages = []
        for row in reversed(rows):
            for role, field in (("user", "question"), ("assistant", "light_reply")):
                content = row[field]
                if not isinstance(content, str) or not content.strip():
                    continue
                if len(content) > MAX_INTAKE_MESSAGE_CHARS:
                    half = MAX_INTAKE_MESSAGE_CHARS // 2
                    content = content[:half] + "…" + content[-(half - 1):]
                recent_messages.append({"role": role, "content": content})
        return followup, recent_messages, pending, raw_session_state

    def _classify_request(self, state, followup, recent_messages, *, pending=None):
        if pending and (matched := self._matched_pending_projects(state, pending)):
            return {"request_type": "work", "work_reason": "work_followup", "matched_pending_projects": matched}
        task = "classify_request"
        try:
            decision = RequestClassification.model_validate(self._complete(state, task, {
                "question": state["question"], "followup": followup, "recent_messages": recent_messages,
            }))
        except RunFailure as error:
            return {"failure": error}
        except ValidationError as error:
            _warn_validation(task, RequestClassification, error)
            return {"failure": AnswerOutputError(task, "validation")}
        except StoreError as error:
            if error.code != "invalid_model_output":
                raise
            return {"failure": AnswerOutputError(task, "json_parse")}
        if decision.action == "work":
            reason = decision.work_reason
            if reason is None or (reason == "work_followup"
                                  and followup not in {"work", "clarification", "work_scope_clarification"}):
                logger.warning("invalid_model_output stage=%s reason=work_reason", task)
                return {"failure": AnswerOutputError(task, "work_reason")}
            return {"request_type": "work", "work_reason": reason}
        reply = decision.reply.strip()
        if not reply:
            logger.warning("invalid_model_output stage=%s reason=empty_answer", task)
            return {"failure": AnswerOutputError(task, "empty_answer")}
        result = {"request_type": decision.action, "intake_reply": reply}
        if decision.action == "clarify":
            result["scope_issue"] = {"reason": "work_scope_unresolved", "candidate_project_ids": []}
        return result

    def _matched_pending_projects(self, state, pending):
        try:
            scope = self._fix_work_scope(state)
        except StoreError as error:
            if error.status != 404:
                raise
            return []
        with measure("auth"), self.store.database.connect() as connection:
            catalog = self._scope_catalog(connection, {**state, **scope})
        candidates = pending.get("candidate_project_ids") or None
        return match_project_selection(state["question"], catalog, candidate_project_ids=candidates)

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
        question = state["question"]
        structured = "role_ceiling" in state
        resolve_time = not state["requested_time"] and TIME_ANCHOR.search(question) is not None
        payload = {"question": question, "server_time_cst": _cst_time(state["now"]),
                   "knowledge_at": iso_time(state["snapshot"][1]) if state["requested_time"] else None}
        if structured:
            payload["structured_intent"] = True
            if state["history"]:
                payload["prior_questions"] = [turn["question"]
                                              for turn in self._scope_history(state, state["projects"])]
        try:
            raw = self._complete(state, "interpret", payload)
            if isinstance(raw, dict):
                as_of = raw.get("time_focus") == "as_of"
                if structured and (raw.get("intent"), raw.get("time_focus")) in (
                    ("knowledge_at", "as_of"), ("comparison", "comparison"),
                ):
                    raw = {**raw, "intent": "formal_rule"}
                if not resolve_time or (structured and not as_of):
                    raw = {key: value for key, value in raw.items() if key not in {"knowledge_at", "clarify_reason"}}
                elif structured and raw.get("clarify_reason") == "time_unresolved":
                    raw = {**raw, "knowledge_at": None}
            intent = Interpretation.model_validate(raw)
        except ModelRequestError as error:
            return {"failure": error, "projects": [], "history": []}
        except ValidationError as error:
            _warn_validation("interpret", Interpretation, error)
            intent = Interpretation(intent="current")
        except StoreError as error:
            if error.code != "invalid_model_output":
                raise
            logger.warning("invalid_model_output stage=interpret reason=fallback")
            intent = Interpretation(intent="current")
        update = {"intent": intent.intent, "subject_texts": intent.subject_texts}
        if structured:
            focus = intent.time_focus or ("as_of" if state["requested_time"] else "current")
            if focus == "as_of" and not (resolve_time or state["requested_time"]):
                focus = "current"
            update.update(time_focus=focus, question_parts=self._question_spans(question, intent.question_parts),
                          subject_texts=self._question_spans(question, intent.subject_texts))
        unresolved = intent.clarify_reason and intent.knowledge_at is None
        if structured and resolve_time and intent.time_focus == "as_of":
            time_text = intent.time_text.strip()
            unresolved = intent.knowledge_at is None or not time_text or time_text not in question
        if resolve_time and unresolved:
            return {**update, "projects": [], "scope_issue": {"reason": "time_unresolved", "candidate_project_ids": []}}
        history_intents = {"current": {"current", "formal_rule"}, "formal_rule": {"formal_rule"},
                           "decision": {"decision"}}.get(intent.intent)
        history = [turn for turn in state["history"] if history_intents is None or turn["intent"] in history_intents]
        if intent.knowledge_at is not None and resolve_time:
            snapshot = state["snapshot"][0], intent.knowledge_at.timestamp()
            return {**update,
                    "snapshot": snapshot, "requested_time": True,
                    "history": [turn for turn in history if turn["knowledge_at"] == iso_time(snapshot[1])]}
        return {**update, "history": history}

    @staticmethod
    def _question_spans(question, spans):
        return list(dict.fromkeys(span for text in spans if (span := text.strip()) and span in question))[:8]

    @staticmethod
    def _after_route(state):
        if state.get("failure"):
            return "end"
        if state["scope_issue"]:
            return "respond"
        return "probe_projects" if state["search_first"] and not state.get("project_first") else "retrieve"

    @staticmethod
    def _after_probe(state):
        if state.get("failure"):
            return "end"
        if state["scope_issue"] or not state["projects"]:
            return "respond"
        return "route" if state.get("project_first") else "retrieve"

    def _eligible_working_sources(self, state):
        if (not _evidence_reuse_enabled() or state["retried"] or not state["search_first"]
                or state["evidence_mode"] != "records" or state["requested_time"]
                or state.get("intent") != "current" or not state["projects"]):
            return []
        refs = (state.get("session_state") or {}).get("working_refs")
        if not isinstance(refs, dict):
            return []
        if refs.get("knowledge_revision") != state["snapshot"][0]:
            return []
        if set(refs.get("project_ids") or ()) != set(state["projects"]):
            return []
        sources = [sid for sid in dict.fromkeys(refs.get("source_ids") or ()) if isinstance(sid, str) and sid]
        if not sources or len(sources) > 20:
            return []
        with measure("auth"), self.store.database.connect() as connection:
            visible = self.retriever.evidence_visible(
                connection, state["actor"], state["projects"],
                [{"source_id": sid} for sid in sources],
                snapshot=state["snapshot"], role_ceiling=state.get("role_ceiling"),
            )
        return sources if visible else []

    def _fetch_memory_context(self, state):
        if (not memory_context_enabled() or self.memory_provider is None
                or state["mode"] != "harness" or not state["projects"]):
            return [], None
        role_ceiling = state.get("role_ceiling")
        try:
            raw = self.memory_provider.fetch_context(
                state["actor"], list(state["projects"]), state["query"],
                snapshot=state["snapshot"], role_ceiling=role_ceiling,
            )
        except StoreError as error:
            if error.status in {401, 403, 404}:
                raise
            return [], {"stage": "memory_context", "project_ids": list(state["projects"]),
                        "memory_status": "unavailable", "error": error.code}
        except Exception as error:
            logger.warning("memory_context provider error: %s", type(error).__name__)
            return [], {"stage": "memory_context", "project_ids": list(state["projects"]),
                        "memory_status": "unavailable", "error": type(error).__name__}
        if not raw:
            return [], None
        with measure("auth"), self.store.database.connect() as connection:
            def _visible(project_id, source_ids):
                return self.retriever.evidence_visible(
                    connection, state["actor"], [project_id],
                    [{"source_id": sid} for sid in source_ids],
                    snapshot=state["snapshot"], role_ceiling=role_ceiling,
                )

            try:
                accepted = filter_memory_items(
                    raw, locked_project_ids=list(state["projects"]), check_sources_visible=_visible,
                    snapshot_at=state['snapshot'][1],
                )
            except ValidationError:
                logger.warning("memory_context validation failed")
                return [], {"stage": "memory_context", "project_ids": list(state["projects"]),
                            "memory_status": "unavailable", "error": "invalid_memory_item"}
        return accepted, ({"stage": "memory_context", "project_ids": list(state["projects"]),
                           "item_count": len(accepted),
                           "memory_sources": list(dict.fromkeys(
                               sid for item in accepted for sid in item.get("source_ids", ())
                           ))} if accepted else None)

    def _retrieve(self, state):
        role_ceiling = state.get("role_ceiling")
        authorization = {}
        if role_ceiling is not None:
            with measure("auth"), self.store.database.connect() as connection:
                self._require_projects(connection, state["actor"], state["projects"], role_ceiling=role_ceiling)
            authorization["role_ceiling"] = role_ceiling
        working_sources = self._eligible_working_sources(state)
        if state["search_first"]:
            records_only = state["evidence_mode"] == "records"
            limits = {"all": 12} if records_only else {"knowledge": 8, "decisions": 5, "pending_changes": 4}
            if not records_only and state["intent"] == "discussion":
                limits["discussion"] = 4
            prepared = self.retriever.prepare_query(state["query"])
            groups = [([project], {"channel": channel, "limit": limit, "prepared": prepared})
                      for project in state["projects"] for channel, limit in limits.items()]
        else:
            scopes = [[project] for project in state["projects"]] if state["mode"] == "harness" else [state["projects"]]
            groups = [(scope, {}) for scope in scopes]
        found = {item["id"]: item for item in state["evidence"]}
        records = list(state["retrieval"])
        if working_sources:
            reused_found = {}
            reused_records = []
            for projects, options in groups:
                evidence, trace = self.retriever.search(
                    state["actor"], projects, state["query"], snapshot=state["snapshot"],
                    source_ids=working_sources, **authorization, **options,
                )
                for item in evidence:
                    reused_found[item["id"]] = item
                reused_records.append({
                    "query": state["query"], **trace, "working_set_reuse": True,
                    **({"channel": options["channel"], "stage": "retrieve"} if options else {}),
                })
            if reused_found:
                found.update(reused_found)
                records.extend(reused_records)
                memory_items, mem_trace = self._fetch_memory_context(state)
                if mem_trace:
                    records.append({"query": state["query"], **mem_trace})
                return {
                    "evidence": list(found.values()), "retrieval": records,
                    "working_set_reused": True, "evidence_reused": True,
                    "memory_context": memory_items,
                }
        for projects, options in groups:
            evidence, trace = self.retriever.search(
                state["actor"], projects, state["query"], snapshot=state["snapshot"], **authorization, **options,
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
        if (self.project_memory is not None and state['mode'] == 'harness' and len(state['projects']) == 1
                and self.project_memory.supports_project(state['projects'][0])):
            # Called only after project selection; never use memory to widen the chosen scope.
            project = state['projects'][0]
            channel = 'all' if state.get('evidence_mode') == 'records' else 'knowledge'
            try:
                extra, trace = self.project_memory.retrieve(state['actor'], project, state['query'], self.retriever,
                    snapshot=state['snapshot'], channel=channel, role_ceiling=role_ceiling)
            except StoreError as error:
                if error.status in {401,403,404}:
                    raise
                # Explicit degraded operation; failure is not counted as successful memory use.
                extra, trace = [], {'stage':'project_memory','project_ids':[project],
                                   'memory_status':'unavailable','error':error.code}
            for item in extra:
                found.setdefault(item['id'], item)
            records.append({'query':state['query'], **trace})
        memory_items, mem_trace = self._fetch_memory_context(state)
        if mem_trace:
            records.append({"query": state["query"], **mem_trace})
        return {
            "evidence": list(found.values()), "retrieval": records,
            "working_set_reused": False, "memory_context": memory_items,
        }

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
        return extract_named_projects(question, catalog)

    def _contextualize_question(self, state):
        pending = state.get("pending_project")
        projects = state["selected"]
        question = state["question"]
        ceiling = state["role_ceiling"]
        with measure("auth"), self.store.database.connect() as connection:
            self._require_projects(connection, state["actor"], projects, role_ceiling=ceiling)
            catalog = self._scope_catalog(connection, state)

        candidates = [project for project in pending["candidate_project_ids"] if project in projects] if pending else []
        if pending:
            matched = state.get("matched_pending_projects") or match_project_selection(
                question, catalog, candidate_project_ids=candidates or None,
            )
            if matched and all(
                item["id"] in projects and (not candidates or item["id"] in candidates) for item in matched
            ):
                compare = len(matched) > 1 and bool(PROJECT_COMPARISON.search(question))
                resolved = format_resumed_question(matched, pending["question"], compare=compare)
                return self._resume_project_question(state, pending, [item["id"] for item in matched], resolved)

        task = "contextualize_question"
        contextual_history = state.get("contextual_turns")
        if contextual_history is None:
            contextual_history = [
                {"question": turn["question"], "project_ids": turn["projects"]}
                for turn in self._scope_history(state, projects)
            ]
        payload = {
            "question": question, "project_catalog": catalog,
            "pending": {"question": pending["question"], "candidate_project_ids": candidates} if pending else None,
            "history": contextual_history,
        }
        summary = state.get("rolling_summary")
        if isinstance(summary, dict) and summary.get("text"):
            self._consume_summary(state)
            payload["conversation_summary"] = summary["text"]
        active_ids = []
        active_scope = (state.get("session_state") or {}).get("active_scope")
        if isinstance(active_scope, dict):
            active_ids = [pid for pid in active_scope.get("project_ids") or [] if pid in projects]
            if active_ids:
                payload["active_project_ids"] = active_ids
        try:
            decision = ContextualQuestion.model_validate(self._complete(state, task, payload))
        except RunFailure as error:
            return {"failure": error}
        except ValidationError as error:
            _warn_validation(task, ContextualQuestion, error)
            return {"failure": AnswerOutputError(task, "validation")}
        except StoreError as error:
            if error.code != "invalid_model_output":
                raise
            return {"failure": AnswerOutputError(task, "json_parse")}

        if decision.action == "new":
            return {"pending_project": None}
        query = decision.query.strip()
        named = self._named_projects(question, catalog)
        if decision.action == "continue" and 0 < len(query) <= MAX_MODEL_QUERY_LENGTH:
            chosen = list(dict.fromkeys([
                *decision.project_ids,
                *([decision.project_id] if decision.project_id else []),
            ]))
            if pending and chosen and named == set(chosen) and all(
                pid in projects and (not candidates or pid in candidates) for pid in chosen
            ):
                return self._resume_project_question(state, pending, chosen, query)
            if not pending:
                history_project_ids = {
                    pid for turn in contextual_history for pid in turn.get("project_ids", []) if pid in projects
                }
                if isinstance(summary, dict):
                    history_project_ids.update(
                        pid for pid in summary.get("project_ids") or () if pid in projects
                    )
                grounded_pool = named | set(active_ids) | history_project_ids
                newly_named = named - set(active_ids)
                if (chosen and all(pid in projects and pid in grounded_pool for pid in chosen)
                        and (not named or bool(set(chosen) & named))
                        and (not newly_named or bool(set(chosen) & newly_named))):
                    return {
                        "question": query, "query": query, "latest_question": question,
                        "confirmed_projects": chosen,
                    }
                if not named or named == self._named_projects(query, catalog):
                    return {"question": query, "query": query, "latest_question": question}
                if named:
                    return {}
        return {"projects": [], "scope_issue": {"reason": "scope_unresolved", "candidate_project_ids": candidates}}

    @staticmethod
    def _resume_project_question(state, pending, project_ids, query):
        locked = [project_ids] if isinstance(project_ids, str) else list(dict.fromkeys(project_ids))
        update = {
            "question": query, "query": query,
            "confirmed_projects": locked,
            "continued_from_run_id": pending["run_id"],
        }
        if len(locked) == 1:
            update["confirmed_project"] = locked[0]
        if pending["knowledge_at"] and not state["requested_time"] and not TIME_ANCHOR.search(state["question"]):
            applies_at = datetime.fromisoformat(pending["knowledge_at"]).timestamp()
            update.update(snapshot=(state["snapshot"][0], applies_at), requested_time=True)
        return update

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
                                                        snapshot=state["snapshot"],
                                                        role_ceiling=state.get("role_ceiling"))]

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
        role_ceiling = state.get("role_ceiling")
        scope_only = role_ceiling is not None
        authorization = {"role_ceiling": role_ceiling} if role_ceiling is not None else {}
        with measure("auth"), self.store.database.connect() as connection:
            if role_ceiling is not None:
                self._require_projects(connection, state["actor"], projects, role_ceiling=role_ceiling)
            catalog = self._scope_catalog(connection, state)
        confirmed = state.get("confirmed_projects")
        if confirmed and all(project in projects for project in confirmed):
            locked = list(dict.fromkeys(confirmed))
            return {"projects": locked, "history": self._scope_history(state, locked)}
        if state.get("confirmed_project") in projects:
            locked = [state["confirmed_project"]]
            return {"projects": locked, "history": self._scope_history(state, locked)}
        named = self._named_projects(question, catalog)
        comparison = bool(PROJECT_COMPARISON.search(question))
        single_project = len(projects) == 1 and (not scope_only or projects != [SHARED_PROJECT])
        if single_project or (len(named) == 1 and not comparison) or (scope_only and len(named) >= 2 and comparison):
            locked = [project for project in projects if len(projects) == 1 or project in named]
            return {"projects": locked, "history": self._scope_history(state, locked)}

        prepared = self.retriever.prepare_query(state["query"])
        probes = {}
        records = list(state["retrieval"])
        for project in projects:
            for channel in ("knowledge", "changes"):
                evidence, trace = self.retriever.search(state["actor"], [project], state["query"], limit=2,
                                                        snapshot=state["snapshot"], channel=channel,
                                                        prepared=prepared, probe=True, **authorization)
                if evidence:
                    probes.setdefault(project, []).extend(evidence)
                records.append({"query": state["query"], "channel": channel, **trace})
        unresolved = {"projects": [], "history": [], "retrieval": records}
        if scope_only:
            unresolved["scope_issue"] = {"reason": "scope_unresolved", "candidate_project_ids": []}
        if not probes and not scope_only:
            return unresolved

        with measure("auth"), self.store.database.connect() as connection:
            if role_ceiling is not None:
                self._require_projects(connection, state["actor"], projects, role_ceiling=role_ceiling)
            for project, rows in probes.items():
                if not self.retriever.evidence_visible(connection, state["actor"], [project], rows,
                                                      snapshot=state["snapshot"], role_ceiling=role_ceiling):
                    raise StoreError(404, "not_found")
        if not named and not comparison:
            project = self._literal_subject_scope(question, state.get("subject_texts", []), probes)
            if project:
                locked = [project]
                return {"projects": locked, "history": self._scope_history(state, locked), "retrieval": records}
        payload = {
            "question": question, "project_catalog": catalog, "explicit_project_ids": sorted(named),
            "history": self._model_history(self._scope_history(state, projects)),
            "evidence": [{**row, "probe_project_id": project, "text": row["text"][:480]}
                         for project, rows in probes.items() for row in rows],
        }
        if scope_only:
            payload["scope_only"] = True
        if not state.get("project_first"):
            payload["intent"] = state["intent"]
        try:
            decision = ProjectDecision.model_validate(self._complete(state, "select_projects", payload))
        except ModelRequestError as error:
            return {"failure": error, "retrieval": records}
        except ValidationError as error:
            _warn_validation("select_projects", ProjectDecision, error)
            return unresolved

        if scope_only and decision.scope_reference == "outside_catalog":
            return unresolved
        if (scope_only and decision.scope_reference == "team_shared" and decision.action == "select"
                and decision.project_ids == [SHARED_PROJECT] and SHARED_PROJECT in projects and not named and not comparison):
            return {"projects": [SHARED_PROJECT], "history": self._scope_history(state, [SHARED_PROJECT]),
                    "retrieval": records}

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
        if not locked:
            return unresolved
        return {"projects": locked, "history": self._scope_history(state, locked), "retrieval": records}

    @staticmethod
    def _after_retrieval(state):
        if not state["search_first"]:
            return "respond"
        if state["evidence_mode"] == "governed" or (
            state.get("role_ceiling") is not None
            and any(row.get("change_evidence", {}).get("kind") in PENDING_KINDS for row in state["evidence"])
        ):
            return "review_changes"
        return "respond"

    @staticmethod
    def _asks_for_record_history(state):
        return state["intent"] == "discussion" or state.get("time_focus") in {"record", "comparison"}

    def _review_record_evidence(self, state):
        evidence = state["evidence"]
        if self._asks_for_record_history(state):
            _, superseded = self._resolve_changes(evidence, {row["id"]: row for row in evidence}, [])
            selected = [{**row, "event_state": "superseded"} if row["source_id"] in superseded else row
                        for row in evidence]
            selected.sort(key=lambda row: row.get(
                "record_occurred_at", row.get("change_evidence", {}).get("occurred_at", float("inf")),
            ))
            return {"evidence": selected, "pending_ids": [], "required_status": None}

        selected = [row for row in evidence if row.get("change_evidence", {}).get("kind") not in PENDING_KINDS]
        excluded = {row["source_id"] for row in evidence} - {row["source_id"] for row in selected}
        history = self._scope_history(state, state["projects"], exclude=excluded) if state["history"] else []
        return {"evidence": selected, "history": history, "pending_ids": [], "required_status": None}

    def _review_changes(self, state):
        records_only = state["evidence_mode"] == "records"
        if records_only and (state["intent"] != "conflict" or self._asks_for_record_history(state)):
            return self._review_record_evidence(state)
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
                                                      snapshot=state["snapshot"],
                                                      role_ceiling=state.get("role_ceiling")):
                    raise StoreError(404, "not_found")
            try:
                raw = self._complete(state, "assess_changes", {
                    "question": state["question"], "intent": state["intent"], "pending_ids": sorted(pending),
                    "evidence": selected, **({"records_only": True} if records_only else {}),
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
                if records_only:
                    return {"evidence": selected, "pending_ids": [], "required_status": None}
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
                    "origin_kind", "matter_id", "matter_state", "record_occurred_at", "source_recorded_at"}
        present_ids = {item["id"] for item in evidence}
        rows = []
        for item in evidence:
            row = {key: value for key, value in item.items() if key not in excluded}
            if isinstance(row.get("governance"), dict):
                gov = dict(row["governance"])
                if "replacement_chunk_ids" in gov:
                    kept_reps = [cid for cid in gov["replacement_chunk_ids"] if cid in present_ids]
                    if kept_reps:
                        gov["replacement_chunk_ids"] = kept_reps
                    else:
                        gov.pop("replacement_chunk_ids", None)
                if "upstream_chunk_ids" in gov:
                    kept_ups = [cid for cid in gov["upstream_chunk_ids"] if cid in present_ids]
                    if kept_ups:
                        gov["upstream_chunk_ids"] = kept_ups
                    else:
                        gov.pop("upstream_chunk_ids", None)
                if "superseded_clauses" in gov:
                    gov["superseded_clauses"] = [
                        {
                            **{k: v for k, v in c.items() if k != "replacement_chunk_ids"},
                            **(
                                {"replacement_chunk_ids": kept}
                                if (kept := [cid for cid in c.get("replacement_chunk_ids", ()) if cid in present_ids])
                                else {}
                            ),
                        }
                        for c in gov["superseded_clauses"]
                    ]
                if "stale_clauses" in gov:
                    gov["stale_clauses"] = [
                        {
                            **{k: v for k, v in c.items() if k != "upstream_chunk_ids"},
                            **(
                                {"upstream_chunk_ids": kept}
                                if (kept := [cid for cid in c.get("upstream_chunk_ids", ()) if cid in present_ids])
                                else {}
                            ),
                        }
                        for c in gov["stale_clauses"]
                    ]
                row["governance"] = gov
            if state["search_first"] and item.get("origin_kind"):
                row["source_kind"] = item["origin_kind"]
            if state.get("include_timeline"):
                timestamp = item.get("source_recorded_at")
                if timestamp is None and "change_evidence" in row:
                    row["change_evidence"] = {key: value for key, value in row["change_evidence"].items()
                                              if key != "occurred_at"}
            else:
                timestamp = item.get("record_occurred_at")
            if timestamp is not None:
                row["occurred_at_cst"] = _cst_time(timestamp)
            if item["knowledge_version_id"]:
                row["rule_effective_status"] = rule_status
                if publication := item.get('rule_publication'):
                    row['rule_publication'] = {
                        'rule_key': publication['rule_key'],
                        'published_at_cst': _cst_time(publication['published_at']),
                        'effective_at_cst': _cst_time(publication['effective_at']),
                    }
                    if publication.get('authority') == 'member_vote':
                        row['rule_publication'].update(authority='member_vote',review_id=publication['review_id'])
            rows.append(row)
        return rows

    @staticmethod
    def _retry_context(state):
        return ({row["id"]: row for row in state["evidence"]}, state["history"],
                state.get("required_status"), frozenset(state.get("pending_ids", ())))

    def _respond(self, state):
        update = self._respond_impl(state)
        if state.get('summary_refs'):
            update['summary_refs'] = state['summary_refs']
        return update

    def _respond_impl(self, state):
        retry_context = state.get("retry_context")
        supplemental = {}
        if retry_context is not None:
            if retry_context == self._retry_context(state):
                return {"supplemental_outcome": "unchanged_context"}
            supplemental = {"supplemental_outcome": "context_updated", "unanswered_question_parts": []}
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

        question = state.get("latest_question", state["question"])
        payload = {
            "question": question, "history": self._model_history(history),
            "projects": [({"name": item["name"]} if issue else item)
                         for item in state["catalog"] if item["id"] in state["projects"]],
            "server_time": iso_time(state["now"]), "knowledge_at": iso_time(state["snapshot"][1]),
        }
        if not issue:
            summary = state.get("rolling_summary")
            if (isinstance(summary, dict) and summary.get("text")
                    and set(summary.get("project_ids") or ()).issubset(state["projects"])):
                payload["conversation_summary"] = summary["text"]
            if mem_ctx := state.get("memory_context"):
                payload["memory_context"] = mem_ctx
        if any(item.get('team_reviews') or item.get('rule_publication',{}).get('authority') == 'member_vote'
               for item in evidence):
            payload['team_review_policy'] = {'method':'member_net_votes','required_net_votes':2}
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
                records_only = state["evidence_mode"] == "records"
                intent = state["intent"]
                primary = []
                if not records_only and intent == "formal_rule":
                    primary = [item["id"] for item in evidence if item["knowledge_version_id"]]
                elif not records_only and intent == "decision":
                    primary = [item["id"] for item in evidence
                               if item.get("change_evidence", {}).get("kind") == "owner_decision"
                               and item["change_evidence"]["owner_verified"]]
                payload.update(intent=intent, evidence_first=True, cite_per_part=bool(evidence),
                               primary_evidence_ids=primary,
                               pending_ids=state.get("pending_ids", []))
                if records_only:
                    payload["records_only"] = True
                    if state["retried"]:
                        payload["supplemental_search_used"] = True
                if state.get("time_focus"):
                    payload["time_focus"] = state["time_focus"]
                if question_parts := self._question_spans(question, state.get("question_parts", [])):
                    payload["question_parts"] = question_parts
                if state.get("include_timeline"):
                    payload["include_timeline"] = True
        task = "direct" if mode == "direct" else "respond"
        evidence_by_id = {item["id"]: item for item in evidence}
        known = set(evidence_by_id)
        repair = state.get("response_repair")
        attempts = 2 if state["search_first"] and not state["retried"] and not repair else 1
        role_ceiling = state.get("role_ceiling")
        emit = state.get("on_event")

        def verify_context():
            with measure("auth"), self.store.database.connect() as connection:
                self._validate_summary_refs(connection, state['actor'], state.get('summary_refs'), role_ceiling=role_ceiling)
                summary = state.get('rolling_summary')
                if 'conversation_summary' in payload and isinstance(summary, dict):
                    self._validate_summary_refs(connection, state['actor'],
                        {'project_ids':summary.get('project_ids',[]),'source_ids':summary.get('source_ids',[])},
                        role_ceiling=role_ceiling)
                    self._consume_summary(state)
                self._require_projects(connection, state["actor"], (*state["selected"], *candidates),
                                       role_ceiling=role_ceiling)
                for memory in state.get('memory_context') or ():
                    if not self.retriever.evidence_visible(connection,state['actor'],[memory['project_id']],
                            [{'source_id':sid} for sid in memory.get('source_ids',[])],
                            role_ceiling=role_ceiling):
                        raise StoreError(404,'not_found')
                for trace in state.get("retrieval") or ():
                    trace_sources = list(dict.fromkeys(trace.get("memory_sources") or ()))
                    if trace_sources and not self.retriever.evidence_visible(
                        connection, state["actor"], trace["project_ids"],
                        trace.get('governance_refs') or [{"source_id": sid} for sid in trace_sources],
                        snapshot=state["snapshot"], role_ceiling=role_ceiling,
                    ):
                        raise StoreError(404, "not_found")
                if refs and not self.retriever.evidence_visible(
                    connection, state["actor"], state["projects"], refs, snapshot=state["snapshot"],
                    role_ceiling=role_ceiling,
                ):
                    raise StoreError(404, "not_found")

        for attempt in range(1, attempts + 1):
            verify_context()
            if emit and evidence:
                emit("reading", {"source_ids": _progress_source_ids(evidence)})
            buffered = ""
            sent_at = None
            sent_part = False

            def send_delta(text, *, flush=False):
                nonlocal buffered, sent_at
                buffered += text
                now = perf_counter()
                if buffered and (flush or sent_at is None or now - sent_at >= 0.12):
                    verify_context()
                    emit("delta", {"text": buffered})
                    sent_at = now
                    buffered = ""

            def send_part(value):
                nonlocal sent_part
                try:
                    if not isinstance(value.get("citation_ids"), list):
                        raise ValueError("expected citation_ids")
                    part = AnswerPart.model_validate(value)
                    part.text.encode("utf-8")
                except ValueError:
                    raise AnswerOutputError(task, "stream_part_validation") from None
                if not set(part.citation_ids) <= known:
                    raise AnswerOutputError(task, "citation")
                verify_context()
                citation_ids = list(dict.fromkeys(part.citation_ids))
                emit("part", {"text": part.text, "citation_ids": citation_ids, "question": question,
                              **({"presentation_role": part.presentation_role} if part.presentation_role else {}),
                              "citations": [{"id": key, "source_id": evidence_by_id[key]["source_id"]}
                                            for key in citation_ids]})
                sent_part = True

            try:
                draft = self._response_draft(state, task, payload, required, known,
                                             on_delta=send_delta if emit else None,
                                             on_part=send_part if emit and evidence else None)
                if emit:
                    send_delta("", flush=True)
                return {**supplemental, "draft": draft, "history": history,
                        **({"response_repair": repair} if repair else {})}
            except RunFailure as error:
                if emit and (sent_at is not None or sent_part):
                    emit("reset", {})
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
                return {**supplemental, "failure": error, "history": history,
                        **({"response_repair": repair} if repair else {})}

    def _response_draft(self, state, task, payload, required, known, *, on_delta=None, on_part=None):
        mode = state["mode"]
        try:
            draft = Draft.model_validate(self._complete(state, task, payload, on_delta=on_delta, on_part=on_part))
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
        if (state.get("supplemental_outcome") == "unchanged_context"
                and state.get("retry_trigger") == "citation_verification"):
            return {}
        draft = state["draft"]
        records_only = state.get("evidence_mode") == "records"
        if draft.answer_parts and (draft.status in {"answered", "pending_confirmation"}
                                   or (records_only and draft.status == "insufficient_evidence" and draft.citation_ids)):
            return self._review_answer_citations(state, draft)
        if (state.get("evidence_mode") == "records" or draft.status != "answered"
                or state["intent"] not in {"current", "formal_rule"}):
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
                                                  snapshot=state["snapshot"], role_ceiling=state.get("role_ceiling")):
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
            return {"verification_unavailable": True}
        except StoreError as error:
            if error.code not in {"model_unavailable", "invalid_model_output"}:
                raise
            logger.warning("citation verification unavailable code=%s", error.code)
            return {"verification_unavailable": True}
        confirmed = set(result.citation_ids)
        additional = [row["id"] for row in candidates if row["id"] in confirmed]
        return {"draft": draft.model_copy(update={"citation_ids": [*draft.citation_ids, *additional]})}

    def _review_answer_citations(self, state, draft):
        evidence = {row["id"]: row for row in state["evidence"]}
        records_only = state.get("evidence_mode") == "records"
        include_timeline = state.get("include_timeline", False)
        latest_question = state.get("latest_question", state["question"])
        applicability = {chunk: set(row["applicable_project_ids"]) for chunk, row in evidence.items()}
        part_projects = [set().union(*(applicability[chunk] for chunk in part.citation_ids))
                         for part in draft.answer_parts]
        eligible = [{chunk for chunk, projects in applicability.items() if projects & covered}
                    for covered in part_projects]
        with measure("auth"), self.store.database.connect() as connection:
            if not self.retriever.evidence_visible(connection, state["actor"], state["projects"],
                                                  list(evidence.values()), snapshot=state["snapshot"],
                                                  role_ceiling=state.get("role_ceiling")):
                raise StoreError(404, "not_found")
        try:
            result = CitationReview.model_validate(self._complete(state, "review_answer_citations", {
                "question": latest_question, "intent": state["intent"], "status": draft.status,
                "knowledge_at_cst": _cst_time(state["snapshot"][1]),
                "parts": [part.model_dump(exclude={"time_quote"}, exclude_none=True) for part in draft.answer_parts],
                "evidence": self._response_evidence(state, evidence.values()),
                **({"question_parts": spans} if (spans := self._question_spans(
                    latest_question, state.get("question_parts", []),
                )) else {}),
                **({"records_only": True} if records_only else {}),
                **({"include_timeline": True} if include_timeline else {}),
            }))
        except ValidationError:
            logger.warning("invalid answer citation review result")
            return {"verification_unavailable": True}
        except StoreError as error:
            if error.code not in {"model_unavailable", "invalid_model_output"}:
                raise
            logger.warning("answer citation review unavailable code=%s", error.code)
            return {"verification_unavailable": True}

        protected = set(state.get("pending_ids", []))
        if not records_only:
            for chunk, row in evidence.items():
                change = row.get("change_evidence", {})
                if (row["knowledge_version_id"] or
                        (change.get("kind") in RESOLVING_KINDS and change.get("owner_verified"))):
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
            text = review.text.strip() or parts[index].text
            time_quote = parts[index].time_quote if text == parts[index].text else None
            if include_timeline and review.time_quote:
                time_quote = review.time_quote
            parts[index] = parts[index].model_copy(update={
                "text": text, "time_quote": time_quote,
                "citation_ids": list(dict.fromkeys(review.citation_ids)),
            })
        remaining = [part for index, part in enumerate(parts) if index not in omitted]
        remaining_projects = {project for i, projects in enumerate(part_projects) if i not in omitted
                              for project in projects}
        if remaining and remaining_projects == set().union(*part_projects):
            parts = remaining
        question = " ".join(latest_question.split())
        if records_only and result.additions:
            parts = self._add_reviewed_facts(parts, result.additions, question, applicability, state["projects"])
        verified = draft.with_parts(parts)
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
    def _add_reviewed_facts(parts, additions, question, applicability, projects):
        seen = {" ".join(part.text.split()) for part in parts}
        cited = {chunk for part in parts for chunk in part.citation_ids}
        projects = set(projects)
        parts = list(parts)
        for addition in additions:
            span = " ".join(addition.question_span.split())
            text = " ".join(addition.text.split())
            ids = list(dict.fromkeys(addition.citation_ids))
            if (not _query_key(span) or span not in question or text in seen or not (set(ids) - cited)
                    or any(not applicability.get(chunk, set()) & projects for chunk in ids)):
                continue
            parts.append(AnswerPart(text=addition.text, citation_ids=ids, time_quote=addition.time_quote))
            seen.add(text)
            cited.update(ids)
        return parts

    @staticmethod
    def _retry_query(state, candidates):
        def key(text):
            return _query_key(" ".join(text.casefold().split()))

        previous = {key(state["query"])}
        if state["search_first"] and state["evidence_mode"] == "records":
            previous.add(key(state["question"]))
        for candidate in candidates:
            query = candidate.strip()[:MAX_MODEL_QUERY_LENGTH].rstrip()
            if (normalized := key(query)) and normalized not in previous and key(candidate) not in previous:
                return query
        return ""

    @staticmethod
    def _can_retry(state):
        return (not state.get("failure") and not state["retried"] and not state.get("response_repair")
                and not state["scope_issue"] and state["draft"].status in {"insufficient_evidence", "answered"}
                and (not state["search_first"] or state["projects"]))

    def _after_response(self, state):
        if self._can_retry(state):
            if self._retry_query(state, [state["draft"].followup_query]):
                return "retry"
            if state.get("working_set_reused") and state["draft"].status == "insufficient_evidence":
                return "retry"
        return "end"

    def _after_verification(self, state):
        if state["search_first"] and state["evidence_mode"] == "records" and self._can_retry(state):
            if self._retry_query(state, state.get("unanswered_question_parts", [])):
                return "retry"
            if state.get("working_set_reused") and state["draft"].status == "insufficient_evidence":
                return "retry"
        return "end"

    def _prepare_retry(self, state):
        if emit := state.get("on_event"):
            emit("reset", {})
        missing = self._retry_query(state, state.get("unanswered_question_parts", []))
        fallback_query = (
            missing
            or self._retry_query(state, [state["draft"].followup_query])
            or (state["query"] if state.get("working_set_reused") else "")
        )
        update = {"query": fallback_query, "retried": True, "retry_from_status": state["draft"].status,
                  "working_set_reused": False}
        if state["search_first"] and state["evidence_mode"] == "records":
            update.update(retry_trigger="citation_verification" if missing else "answer",
                          retry_context=self._retry_context(state))
        return update

    def answer(self, actor, question, scope, *, conversation_id=None, mode="harness", request_id=None,
               knowledge_at=None, snapshot_revision=None, search_first=False,
               evidence_mode: Literal["governed", "records"] = "governed", include_steps=False,
               include_timeline=False, allowed_projects=None, initial_turn=False, on_event=None, lease_token=None,
               cancel_token=None, team_id=None, use_agent_loop=None):
        if conversation_id and conversation_id.startswith("chat:") and allowed_projects is None:
            raise StoreError(404, "not_found")
        started = request_started_at.get()
        if started is None:
            started = perf_counter()
        token = timings.set({}) if timings.get() is None else None
        try:
            return self._answer(actor, question, scope, conversation_id, mode, request_id,
                                knowledge_at, snapshot_revision, started, search_first, evidence_mode, include_steps,
                                include_timeline, allowed_projects, initial_turn, on_event, lease_token,
                                cancel_token=cancel_token, team_id=team_id, use_agent_loop=use_agent_loop)
        finally:
            if token is not None:
                timings.reset(token)

    def _authorized_scope(self, actor, scope, search_first, *, allowed_projects=None):
        catalog = self.store.list_projects(actor)
        if allowed_projects is not None:
            catalog = [item for item in catalog if item["id"] in allowed_projects]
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
        return catalog, selected

    def _fix_work_scope(self, state):
        with measure("auth"):
            catalog, selected = self._authorized_scope(state["actor"], None, search_first=True,
                                                       allowed_projects=state.get("allowed_projects"))
        return {"catalog": [{"id": item["id"], "name": item["name"]} for item in catalog],
                "selected": selected, "projects": selected,
                "role_ceiling": {item["id"]: item["role"] for item in catalog}}

    def _persist_cancelled_run(
        self,
        *,
        actor,
        question,
        conversation,
        selected,
        mode,
        request_id,
        snapshot,
        requested_time,
        metrics,
        started,
        reason,
        tool_trace=(),
        processing_steps=(),
    ):
        """Record an audit trail for cancelled turns without modifying session_state."""
        run_id = uuid4().hex
        collected = timings.get() or {}
        collected["total"] = (perf_counter() - started) * 1_000
        record = {
            "status": "cancelled",
            "cancel_reason": reason,
            "answer": "",
            "scope": public_scope(selected),
            "scope_issue": None,
            "citations": [],
            "conversation_id": conversation,
            "run_id": run_id,
            "knowledge_at": iso_time(snapshot[1]),
            "question": question,
            "selected_projects": list(selected),
            "projects": [],
            "context_refs": [],
            "retrieval": [],
            "mode": mode,
            "model": self.model.name,
            "request_id": request_id,
            "knowledge_revision": snapshot[0],
            "requested_time": requested_time,
            "prompt_version": PROMPT_VERSION,
            "llm_calls": metrics["calls"],
            "usage": metrics["usage"],
            "timings_ms": {key: round(collected.get(key, 0.0), 3)
                           for key in ("auth", "db", "fts", "embed", "vector", "rerank", "llm", "total")},
        }
        if tool_trace:
            record["tool_trace"] = list(tool_trace)
        if processing_steps:
            record["processing_steps"] = list(processing_steps)
        with self.store.database.connect(write=True) as connection:
            connection.execute(
                "INSERT INTO qa_runs VALUES (?, ?, ?, ?, ?)",
                (run_id, conversation, actor["id"], time(), json.dumps(record, ensure_ascii=False)),
            )

    def _run_agent_loop_turn(
        self,
        *,
        actor,
        question,
        scope,
        conversation,
        has_existing_conversation=False,
        request_id,
        snapshot,
        now,
        requested_time,
        started,
        evidence_mode,
        include_steps,
        include_timeline,
        allowed_projects,
        initial_turn,
        on_event,
        lease_token,
        cancel_token,
        team_id,
    ):
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        with measure("auth"):
            raw_catalog, selected = self._authorized_scope(
                actor, scope, search_first=True, allowed_projects=allowed_projects
            )
            with self.store.database.connect() as conn:
                catalog = self._scope_catalog(conn, {"actor": actor, "catalog": raw_catalog, "selected": selected})
        role_ceiling = {item["id"]: item["role"] for item in raw_catalog if item["id"] in selected}
        catalog_by_id = {item["id"]: item for item in catalog}
        recent_turns: list[dict] = []
        rolling_summary = None
        summary_refs = None
        history_refs = None
        validated_state = None
        scope_reset_reason = None
        active_projects_ctx: list[dict] = []
        confirmed_projects_ctx: list[dict] = []
        pending_question: str | None = None
        pending_clarify_turns: list[dict] = []
        pending_obj: dict | None = None
        effective_question = question
        continued_from_run_id: str | None = None

        if has_existing_conversation and not initial_turn:
            if conversation.startswith("chat:"):
                _followup, _recent_messages, pending_intake, raw_session_state = self._conversation_intake(actor, conversation)
                if raw_session_state is not None:
                    validated_state, scope_reset_reason = validate_session_state(
                        raw_session_state, set(selected), current_revision=snapshot[0]
                    )
            else:
                pending_intake = None
            # Load ACL-validated recent turns WITH revision-aware answer pruning + rolling summary
            # for BOTH chat: sessions and API conversation_id multi-turn calls (P1 #5), and collect
            # exact recent history_refs for live step-by-step ACL re-verification (R3).
            raw_recent_turns, live_summary = self._contextual_window(
                actor, conversation, selected, snapshot, role_ceiling=role_ceiling,
                include_answers=True, include_refs=True,
            )
            hist_projects: list[str] = []
            hist_ref_map: dict[tuple, dict] = {}
            recent_turns = []
            for rturn in raw_recent_turns:
                turn_refs = rturn.pop("_context_refs", None) or []
                for pid in rturn.get("project_ids") or ():
                    if pid not in hist_projects:
                        hist_projects.append(pid)
                for ref in turn_refs:
                    if not isinstance(ref, dict) or not ref.get("source_id"):
                        continue
                    key = (
                        ref.get("source_id"),
                        ref.get("source_digest"),
                        tuple(ref.get("applicable_project_ids") or ()),
                    )
                    hist_ref_map.setdefault(key, {
                        "source_id": ref["source_id"],
                        **({"source_digest": ref["source_digest"]} if ref.get("source_digest") else {}),
                        **({"applicable_project_ids": list(ref["applicable_project_ids"])} if ref.get("applicable_project_ids") else {}),
                    })
                recent_turns.append(rturn)
            if hist_projects or hist_ref_map:
                history_refs = {
                    "project_ids": hist_projects,
                    "refs": list(hist_ref_map.values()),
                }
            if live_summary is not None:
                rolling_summary = live_summary
                summary_refs = {
                    "project_ids": list(live_summary.get("project_ids") or ()),
                    "source_ids": list(live_summary.get("source_ids") or ()),
                }
            if isinstance(validated_state, dict):
                active_scope = validated_state.get("active_scope") or {}
                for pid in active_scope.get("project_ids") or ():
                    if pid in catalog_by_id:
                        active_projects_ctx.append(catalog_by_id[pid])
                v_pending = validated_state.get("pending")
                if isinstance(v_pending, dict) and (v_pending.get("original_question") or v_pending.get("question")):
                    pending_obj = v_pending
                    pending_question = str(v_pending.get("original_question") or v_pending.get("question"))
            if pending_obj is None and isinstance(pending_intake, dict) and (
                pending_intake.get("original_question") or pending_intake.get("question")
            ):
                pending_obj = pending_intake
                pending_question = str(pending_intake.get("original_question") or pending_intake.get("question"))

            # Deterministic Clarify Fast-Path: when the user replies with exact/ordinal/unique-short-name
            # single or multi project selection matching a pending clarification, merge original_question,
            # lock target projects, and restore any pending historical knowledge_at timestamp without extra LLM routing.
            if pending_obj is not None and pending_question:
                candidates = [pid for pid in (pending_obj.get("candidate_project_ids") or ()) if pid in selected]
                matched = match_project_selection(question, catalog, candidate_project_ids=candidates or None)
                if not matched and candidates and pending_obj.get("reason") != "evidence_conflict":
                    # When scope_unresolved only showed 2-4 illustrative examples, allow matching any other
                    # authorized project the user explicitly typed by exact name or unique short name.
                    matched = match_project_selection(question, catalog, candidate_project_ids=None)
                if matched and all(item["id"] in selected for item in matched):
                    compare = len(matched) > 1 and bool(PROJECT_COMPARISON.search(question))
                    effective_question = format_resumed_question(matched, pending_question, compare=compare)
                    confirmed_projects_ctx = [catalog_by_id[item["id"]] for item in matched if item["id"] in catalog_by_id]
                    continued_from_run_id = pending_obj.get("run_id")
                    if pending_obj.get("knowledge_at") and not requested_time and not TIME_ANCHOR.search(question):
                        try:
                            applies_at = datetime.fromisoformat(pending_obj["knowledge_at"]).timestamp()
                            snapshot = (snapshot[0], applies_at)
                            requested_time = True
                        except ValueError:
                            pass
                    # Original question is already merged into effective_question.
                    pending_question = None
                else:
                    raw_cturns = pending_obj.get("clarify_turns")
                    if isinstance(raw_cturns, list):
                        pending_clarify_turns = [t for t in raw_cturns if isinstance(t, dict)]
                    elif pending_obj.get("last_prompt"):
                        pending_clarify_turns = [{
                            "user": pending_question,
                            "assistant": str(pending_obj["last_prompt"]),
                            "candidate_project_ids": candidates,
                        }]

        # P0 #2: Auto-lock explicit caller scope or single-project authorization (e.g. Feishu dedicated group,
        # regression harness, /api/v1/answers) so the Agent never asks redundant scope clarification.
        if not confirmed_projects_ctx and (
            scope is not None
            or (len(selected) == 1 and selected != [SHARED_PROJECT])
        ):
            confirmed_projects_ctx = [catalog_by_id[pid] for pid in selected if pid in catalog_by_id]

        named_ids = self._named_projects(effective_question, catalog)
        named_projects_ctx = [catalog_by_id[pid] for pid in selected if pid in named_ids and pid in catalog_by_id]

        initial_steps: list[dict] = []
        if include_steps or on_event is not None:
            auth_step = {
                "stage": "authorization_scope",
                "status": "completed",
                "project_count": len(selected),
            }
            initial_steps.append(auth_step)
            if on_event is not None:
                on_event("progress", auth_step)
            initial_target = confirmed_projects_ctx or named_projects_ctx or active_projects_ctx
            if initial_target:
                scope_step = {
                    "stage": "context_selection",
                    "status": "completed",
                    "project_count": len(initial_target),
                }
                initial_steps.append(scope_step)
                if on_event is not None:
                    on_event("progress", scope_step)

        skill_registry = (
            build_default_skill_registry(data_dir=self.store.database.path.parent)
            if agent_skills_enabled()
            else None
        )
        ctx = ToolContext(
            store=self.store,
            retriever=self.retriever,
            actor=actor,
            snapshot=snapshot,
            qa=self,
            team_id=team_id,
            allowed_projects=frozenset(selected),
            role_ceiling=role_ceiling,
            cancel_token=cancel_token,
            conversation_id=conversation,
            lease_token=lease_token,
            allow_write_tools=agent_write_tools_enabled(),
            now=now,
            requested_time=requested_time,
            evidence_mode=evidence_mode,
            skill_registry=skill_registry,
        )
        loop = BoundedAgentLoop(self.model, build_default_tool_registry())
        partial_stats = {"calls": 0, "usage": {}, "tool_trace": [], "processing_steps": initial_steps}
        try:
            turn_client_cm = (
                self.model.turn_client(cancel_token)
                if hasattr(self.model, "turn_client")
                else None
            )
            loop_kwargs = dict(
                catalog=catalog,
                server_time_cst=_cst_time(now),
                knowledge_at_cst=_cst_time(snapshot[1]) if requested_time else None,
                recent_turns=recent_turns,
                rolling_summary=rolling_summary,
                active_projects=active_projects_ctx,
                named_projects=named_projects_ctx,
                confirmed_projects=confirmed_projects_ctx,
                pending_question=pending_question,
                pending_clarify_turns=pending_clarify_turns,
                scope_reset_reason=scope_reset_reason,
                summary_refs=summary_refs,
                history_refs=history_refs,
                evidence_mode=evidence_mode,
                on_event=on_event,
                partial_stats=partial_stats,
            )
            if turn_client_cm is not None:
                with turn_client_cm as http_client:
                    loop_result = loop.run(
                        ctx,
                        effective_question,
                        http_client=http_client,
                        **loop_kwargs,
                    )
            else:
                loop_result = loop.run(
                    ctx,
                    effective_question,
                    **loop_kwargs,
                )
        except TurnCancelledError as error:
            self._persist_cancelled_run(
                actor=actor,
                question=question,
                conversation=conversation,
                selected=selected,
                mode="harness",
                request_id=request_id,
                snapshot=snapshot,
                requested_time=requested_time,
                metrics={"calls": partial_stats["calls"], "usage": partial_stats["usage"]},
                started=started,
                reason=error.reason,
                tool_trace=partial_stats["tool_trace"],
                processing_steps=partial_stats["processing_steps"],
            )
            raise

        effective_snapshot = (
            (snapshot[0], ctx.requested_as_of)
            if ctx.requested_as_of is not None and not requested_time
            else snapshot
        )
        effective_requested_time = requested_time or (ctx.requested_as_of is not None)

        evidence_by_id = {item["id"]: item for item in loop_result.evidence}
        fields = ("source_id", "project_id", "locator", "applicable_project_ids", "knowledge_version_id")
        citations = [
            {
                "id": cid,
                **{key: evidence_by_id[cid][key] for key in fields},
                **({"source_review_state": evidence_by_id[cid]["source_review_state"]}
                   if "source_review_state" in evidence_by_id[cid] else {}),
                **({"change_evidence": evidence_by_id[cid]["change_evidence"]}
                   if "change_evidence" in evidence_by_id[cid] else {}),
            }
            for cid in dict.fromkeys(loop_result.citation_ids)
            if cid in evidence_by_id
        ]
        refs = {
            item["id"]: {key: item[key] for key in ("id", "source_id", "applicable_project_ids")}
            for item in evidence_by_id.values()
        }
        projects_used = list(loop_result.projects_touched)
        if not projects_used:
            projects_used = list(dict.fromkeys(
                item["project_id"] for item in evidence_by_id.values()
                if item.get("project_id") and item["project_id"] != SHARED_PROJECT
            ))
        # Resolve exact real source project_ids for memory/read/governance provenance so multi-project
        # validation never tags a Project-A source as requiring Project-B applicability.
        provenance_sids = list(dict.fromkeys([
            *loop_result.memory_sources,
            *loop_result.governance_refs.keys(),
        ]))
        if provenance_sids:
            with self.store.database.connect() as conn:
                ph = ", ".join("?" for _ in provenance_sids)
                src_rows = conn.execute(
                    f"SELECT id, project_id FROM sources WHERE id IN ({ph})",
                    tuple(provenance_sids),
                ).fetchall()
                app_rows = conn.execute(
                    f"SELECT source_id, project_id FROM source_applicability WHERE source_id IN ({ph})",
                    tuple(provenance_sids),
                ).fetchall()
            src_proj = {row["id"]: row["project_id"] for row in src_rows}
            src_app: dict[str, list[str]] = {}
            for arow in app_rows:
                src_app.setdefault(arow["source_id"], []).append(arow["project_id"])
            selected_set = set(selected)
            for sid in provenance_sids:
                pid = src_proj.get(sid)
                if pid and pid != SHARED_PROJECT:
                    if pid not in projects_used:
                        projects_used.append(pid)
                    applicable_for_ref = [pid]
                elif pid == SHARED_PROJECT:
                    app_authorized = [p for p in src_app.get(sid, ()) if p in selected_set]
                    for apid in app_authorized:
                        if apid != SHARED_PROJECT and apid not in projects_used:
                            projects_used.append(apid)
                    applicable_for_ref = [p for p in app_authorized if p != SHARED_PROJECT]
                else:
                    applicable_for_ref = []
                ref_id = f"memory_tool:{sid}"
                gov_ref = loop_result.governance_refs.get(sid)
                entry: dict = {
                    "id": ref_id,
                    "source_id": sid,
                    "applicable_project_ids": applicable_for_ref,
                }
                if isinstance(gov_ref, dict) and gov_ref.get("source_digest"):
                    entry["source_digest"] = gov_ref["source_digest"]
                refs.setdefault(ref_id, entry)
        if not projects_used and refs:
            # Shared-only evidence fallback when no non-shared project was touched.
            for item in evidence_by_id.values():
                if item.get("project_id") and item["project_id"] not in projects_used:
                    projects_used.append(item["project_id"])
            if not projects_used and SHARED_PROJECT in role_ceiling:
                projects_used = [SHARED_PROJECT]
        if len(projects_used) > 1 and SHARED_PROJECT in projects_used:
            projects_used = [pid for pid in projects_used if pid != SHARED_PROJECT]

        run_id = uuid4().hex
        scope_issue = (
            {"reason": loop_result.clarify_reason, "candidate_project_ids": list(loop_result.clarify_candidates)}
            if loop_result.status == "clarify"
            else None
        )
        response = {
            "status": loop_result.status,
            "answer": loop_result.answer,
            "scope": public_scope(projects_used or selected),
            "scope_issue": scope_issue,
            "citations": citations,
            "conversation_id": conversation,
            "run_id": run_id,
            "knowledge_at": iso_time(effective_snapshot[1]),
        }
        if include_steps or on_event is not None:
            response["processing_steps"] = loop_result.processing_steps

        # P0 #3: Align request_type with feishu._answer_delivery and governance views.
        if loop_result.status == "conversational":
            request_type = "reply"
        elif loop_result.status == "clarify" and not refs:
            request_type = "clarify"
        else:
            request_type = "work"

        record = {
            **response,
            "request_type": request_type,
            "question": question,
            "selected_projects": selected,
            "projects": projects_used,
            "context_refs": list(refs.values()),
            "retrieval": loop_result.retrieval,
            "mode": "harness",
            "agent_loop": True,
            "evidence_mode": evidence_mode,
            "tool_trace": loop_result.tool_trace,
            "stop_reason": loop_result.stop_reason,
            "loop_steps": loop_result.steps,
            "model": self.model.name,
            "request_id": request_id,
            "knowledge_revision": effective_snapshot[0],
            "requested_time": effective_requested_time,
            "prompt_version": AGENT_PROMPT_VERSION,
            "llm_calls": loop_result.llm_calls,
            "usage": loop_result.usage,
            "search_first": True,
            "intent": "current",
        }
        if effective_question != question:
            record["resolved_question"] = effective_question
        if continued_from_run_id:
            record["continued_from_run_id"] = continued_from_run_id
        if scope_reset_reason:
            record["session_state_reset"] = scope_reset_reason
        if loop_result.answer_parts:
            record["answer_parts"] = loop_result.answer_parts
        if loop_result.loaded_skills:
            record["loaded_skills"] = loop_result.loaded_skills
        if summary_refs:
            record["summary_refs"] = summary_refs
        if history_refs:
            record["history_refs"] = history_refs
        if loop_result.status == "clarify":
            record["pending_project_question"] = pending_question or question

        db_started = perf_counter()
        with self.store.database.connect(write=True) as connection:
            if conversation.startswith("chat:") and lease_token is not None:
                owned = connection.execute(
                    """SELECT 1 FROM chat_sessions WHERE conversation_id=? AND actor_id=?
                    AND deleted_at IS NULL AND lease_token=? AND lease_until>?""",
                    (conversation, actor["id"], lease_token, time()),
                ).fetchone()
                if owned is None:
                    raise StoreError(409, "chat_lease_lost")
            with measure("auth"):
                self._validate_record(connection, actor, record, role_ceiling=role_ceiling)
            collected = timings.get() or {}
            finished = perf_counter()
            collected["total"] = (finished - started) * 1_000
            record["timings_ms"] = {key: round(collected.get(key, 0.0), 3)
                                    for key in ("auth", "db", "fts", "embed", "vector", "rerank", "llm", "total")}
            record["timings_ms"]["db"] = round(collected.get("db", 0.0) + (finished - db_started) * 1_000, 3)
            connection.execute(
                "INSERT INTO qa_runs VALUES (?, ?, ?, ?, ?)",
                (run_id, conversation, actor["id"], time(), json.dumps(record, ensure_ascii=False)),
            )
            if conversation.startswith("chat:"):
                _recent_after, computed_summary = self._contextual_window(
                    actor, conversation, selected, effective_snapshot,
                    role_ceiling=role_ceiling, connection=connection,
                )
                session_active_projects = projects_used
                if loop_result.status == "insufficient_evidence":
                    if named_projects_ctx:
                        session_active_projects = [p["id"] for p in named_projects_ctx]
                    elif loop_result.insufficient_project_ids:
                        focused = [pid for pid in loop_result.insufficient_project_ids if pid in selected]
                        if focused:
                            session_active_projects = focused
                updated_state = next_session_state(
                    validated_state if isinstance(validated_state, dict) else None,
                    status=loop_result.status,
                    request_type="reply" if loop_result.status == "conversational" else "work",
                    scope_issue=scope_issue,
                    projects=session_active_projects,
                    selected=selected,
                    pending_question=record.get("pending_project_question") or question,
                    run_id=run_id,
                    knowledge_at=iso_time(effective_snapshot[1]) if effective_requested_time else None,
                    citations=citations,
                    revision=effective_snapshot[0],
                    rolling_summary=computed_summary or rolling_summary,
                    clarify_message=loop_result.answer if loop_result.status == "clarify" else None,
                    user_message=question,
                )
                connection.execute(
                    "UPDATE chat_sessions SET session_state = ? WHERE conversation_id = ? AND actor_id = ?",
                    (serialize_session_state(updated_state), conversation, actor["id"]),
                )
        return response

    def _answer(self, actor, question, scope, conversation_id, mode, request_id,
                knowledge_at, snapshot_revision, started, search_first, evidence_mode, include_steps, include_timeline,
                allowed_projects, initial_turn, on_event, lease_token=None,
                *, cancel_token=None, team_id=None, use_agent_loop=None):
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        question = question.strip()
        if not question or len(question) > 4000:
            raise StoreError(422, "invalid_question")
        if mode not in {"direct", "rag", "harness"}:
            raise StoreError(422, "invalid_answer_mode")
        if self.model is None:
            raise StoreError(503, "model_not_configured")
        now = self.knowledge_clock().timestamp() if self.knowledge_clock else time()
        try:
            applies_at = now if knowledge_at is None else _knowledge_timestamp(knowledge_at)
        except (ValueError, OverflowError, OSError):
            raise StoreError(422, "invalid_knowledge_at") from None
        conversation = conversation_id or uuid4().hex

        loop_requested = agent_loop_enabled() if use_agent_loop is None else bool(use_agent_loop)
        if (
            loop_requested
            and mode == "harness"
            and callable(getattr(self.model, "complete_with_tools", None))
        ):
            with self.store.database.connect() as connection:
                revision = self.store.database.revision(connection) if snapshot_revision is None else snapshot_revision
            return self._run_agent_loop_turn(
                actor=actor,
                question=question,
                scope=scope,
                conversation=conversation,
                has_existing_conversation=bool(conversation_id),
                request_id=request_id,
                snapshot=(revision, applies_at),
                now=now,
                requested_time=knowledge_at is not None,
                started=started,
                evidence_mode=evidence_mode,
                include_steps=include_steps,
                include_timeline=include_timeline,
                allowed_projects=allowed_projects,
                initial_turn=initial_turn,
                on_event=on_event,
                lease_token=lease_token,
                cancel_token=cancel_token,
                team_id=team_id,
            )

        classify = mode == "harness" and search_first and evidence_mode == "records" and scope is None
        catalog, selected = ([], []) if classify else self._authorized_scope(
            actor, scope, search_first, allowed_projects=allowed_projects,
        )
        state: Turn = {
            "actor": actor, "mode": mode, "question": question, "catalog": catalog, "selected": selected,
            "projects": selected, "history": [], "query": question, "scope_issue": None,
            "evidence": [], "retrieval": [], "retried": False, "now": now,
            "requested_time": knowledge_at is not None,
            "model_metrics": {"calls": 0, "usage": {}},
            "search_first": search_first, "evidence_mode": evidence_mode, "intent": "current", "required_status": None,
        }
        if cancel_token is not None:
            state["cancel_token"] = cancel_token
        if allowed_projects is not None:
            state["allowed_projects"] = allowed_projects
        if mode == "harness" and include_timeline:
            state["include_timeline"] = True
        if on_event is not None:
            state["on_event"] = on_event
        if mode == "harness" and (include_steps or on_event is not None):
            state["processing_steps"] = []
        raw_session_state = None
        if classify:
            intake_id = None if initial_turn else conversation_id
            followup, recent_messages, pending, raw_session_state = self._conversation_intake(actor, intake_id)
            state["intake_message_count"] = len(recent_messages)
            classify_step = self._processing_step(
                "request_classification",
                lambda turn: self._classify_request(turn, followup, recent_messages, pending=pending),
            )
            state.update(classify_step(state))
            if state.get("request_type") == "work":
                authorize_step = self._processing_step("authorization_scope", self._fix_work_scope)
                state.update(authorize_step(state))
                pending_for_turn = (
                    None
                    if pending and pending.get("kind") == "work_scope" and state.get("work_reason") != "work_followup"
                    else pending
                )
                state["pending_project"] = pending_for_turn
                selected = state["selected"]
        with self.store.database.connect() as connection:
            revision = self.store.database.revision(connection) if snapshot_revision is None else snapshot_revision
        snapshot = (revision, applies_at)
        state["snapshot"] = snapshot
        if raw_session_state is not None:
            if selected:
                validated_state, reset_reason = validate_session_state(
                    raw_session_state, set(selected), current_revision=revision,
                )
                state["session_state"] = validated_state
                if reset_reason:
                    state["session_state_reset"] = reset_reason
            else:
                state["session_state"] = raw_session_state
        intake_reply = state.get("intake_reply")
        work = not state.get("failure") and intake_reply is None
        if work and conversation_id and not initial_turn:
            state["history"] = self._history(actor, conversation_id, selected, snapshot,
                                             requested_time=state["requested_time"], include_change_turns=search_first,
                                             role_ceiling=state.get("role_ceiling"))
            if classify:
                recent_turns, live_summary = self._contextual_window(
                    actor, conversation_id, selected, snapshot, role_ceiling=state.get("role_ceiling"),
                )
                state["contextual_turns"] = recent_turns
                if live_summary is not None:
                    state["rolling_summary"] = live_summary
                elif isinstance(state.get("session_state"), dict):
                    cached_summary = state["session_state"].get("rolling_summary")
                    if isinstance(cached_summary, dict) and cached_summary.get("text"):
                        summary_sources = cached_summary.get("source_ids") or []
                        with measure("auth"), self.store.database.connect() as connection:
                            ok = not summary_sources or self.retriever.evidence_visible(
                                connection, actor, selected,
                                [{"source_id": sid} for sid in summary_sources],
                                snapshot=snapshot, role_ceiling=state.get("role_ceiling"),
                            )
                        if ok:
                            state["rolling_summary"] = cached_summary
                        else:
                            state["session_state"] = {**state["session_state"], "rolling_summary": None}
        if classify and work and (
            state.get("pending_project") or state["history"]
            or state.get("contextual_turns") or state.get("rolling_summary")
        ):
            contextualize = self._processing_step("query_contextualization", self._contextualize_question)
            state.update(contextualize(state))
        if classify and work:
            state["project_first"] = state["requested_time"] or TIME_ANCHOR.search(state["question"]) is None
        try:
            if work and mode == "harness":
                from langsmith import tracing_context

                with tracing_context(enabled=False):
                    state = self._workflow().invoke(state)
            elif work:
                if mode == "rag":
                    state.update(self._retrieve(state))
                state.update(self._respond(state))
        except TurnCancelledError as error:
            self._persist_cancelled_run(
                actor=actor,
                question=question,
                conversation=conversation,
                selected=selected,
                mode=mode,
                request_id=request_id,
                snapshot=state["snapshot"],
                requested_time=state["requested_time"],
                metrics=state["model_metrics"],
                started=started,
                reason=error.reason,
                processing_steps=state.get("processing_steps") or (),
            )
            raise

        failure = state.get("failure")
        draft = None if failure else state.get("draft")
        evidence = {item["id"]: item for item in state["evidence"]}
        fields = ("source_id", "project_id", "locator", "applicable_project_ids", "knowledge_version_id")
        citations = [{"id": chunk, **{key: evidence[chunk][key] for key in fields},
                      **({'source_review_state':evidence[chunk]['source_review_state']}
                         if 'source_review_state' in evidence[chunk] else {}),
                      **({"change_evidence": evidence[chunk]["change_evidence"]}
                         if "change_evidence" in evidence[chunk] else {})}
                     for chunk in dict.fromkeys(draft.citation_ids)] if draft else []
        refs = {item["id"]: {key: item[key] for key in ("id", "source_id", "applicable_project_ids")}
                for item in [*evidence.values(), *state.get("clarification_refs", [])]}
        for turn in state["history"]:
            refs.update({item["id"]: item for item in turn["context_refs"]})
        for mem_item in state.get("memory_context") or ():
            for sid in mem_item.get("source_ids") or ():
                ref_id = f"memory:{mem_item['id']}:{sid}"
                refs.setdefault(ref_id, {
                    "id": ref_id,
                    "source_id": sid,
                    "applicable_project_ids": [mem_item["project_id"]],
                })
        run_id = uuid4().hex
        status = draft.status if draft else "failed"
        if intake_reply is not None:
            status = "clarify" if state["scope_issue"] else "conversational"
        response = {
            "status": status,
            "answer": draft.answer if draft else intake_reply,
            "scope": public_scope(state["projects"] or selected),
            "scope_issue": state["scope_issue"], "citations": citations,
            "conversation_id": conversation, "run_id": run_id,
            "knowledge_at": iso_time(state["snapshot"][1]),
        }
        if "processing_steps" in state:
            response["processing_steps"] = state["processing_steps"]
        if include_timeline:
            response["timeline"] = build_timeline(draft, evidence)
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
        for field in ("retry_trigger", "supplemental_outcome"):
            if field in state:
                record[field] = state[field]
        if state.get("response_repair"):
            record["response_repair"] = state["response_repair"]
        if state.get("unanswered_question_parts"):
            record["unanswered_question_parts"] = state["unanswered_question_parts"]
        if state.get("request_type"):
            record["request_type"] = state["request_type"]
        if state.get("work_reason"):
            record["work_reason"] = state["work_reason"]
        if state.get("time_focus"):
            record["time_focus"] = state["time_focus"]
        if state.get("question_parts"):
            record["question_parts"] = state["question_parts"]
        if state["question"] != question:
            record["resolved_question"] = state["question"]
        if state.get("continued_from_run_id"):
            record["continued_from_run_id"] = state["continued_from_run_id"]
        if state.get("session_state_reset"):
            record["session_state_reset"] = state["session_state_reset"]
        if state.get("evidence_reused"):
            record["evidence_reused"] = True
        if state.get("memory_context"):
            record["memory_context_ids"] = [item["id"] for item in state["memory_context"]]
        if state.get('summary_refs'):
            record['summary_refs'] = state['summary_refs']
        if (classify and status == "clarify" and state["scope_issue"]
                and state["scope_issue"]["reason"] in PENDING_CLARIFICATION_REASONS):
            pending = state.get("pending_project")
            record["pending_project_question"] = pending["question"] if pending else question
        if search_first:
            record.update(search_first=True, intent=state["intent"])
            if evidence_mode == "records":
                record["evidence_mode"] = evidence_mode
            if draft and draft.answer_parts:
                record["answer_parts"] = [part.model_dump(exclude={"time_quote"}, exclude_none=True)
                                          for part in draft.answer_parts]
        if failure:
            record["failure"] = {"code": failure.code, "stage": failure.task, "attempts": failure.attempts,
                                 "retry_count": max(0, failure.attempts - 1)}
            if isinstance(failure, AnswerOutputError):
                record["failure"]["reason"] = failure.detail
        db_started = perf_counter()
        with self.store.database.connect(write=True) as connection:
            if conversation.startswith('chat:') and lease_token is not None:
                owned = connection.execute('''SELECT 1 FROM chat_sessions WHERE conversation_id=? AND actor_id=?
                    AND deleted_at IS NULL AND lease_token=? AND lease_until>?''',
                    (conversation,actor['id'],lease_token,time())).fetchone()
                if owned is None:
                    raise StoreError(409,'chat_lease_lost')
            with measure("auth"):
                self._validate_record(connection, actor, record, role_ceiling=state.get("role_ceiling"))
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
            if conversation.startswith("chat:") and not failure:
                persisted_summary = state.get("rolling_summary")
                if classify and work and selected:
                    _recent_after, computed_summary = self._contextual_window(
                        actor, conversation, selected, state["snapshot"],
                        role_ceiling=state.get("role_ceiling"), connection=connection,
                    )
                    persisted_summary = computed_summary
                updated_state = next_session_state(
                    state.get("session_state"),
                    status=status,
                    request_type=state.get("request_type"),
                    scope_issue=state["scope_issue"],
                    projects=state["projects"],
                    selected=selected,
                    pending_question=record.get("pending_project_question") or question,
                    run_id=run_id,
                    knowledge_at=iso_time(state["snapshot"][1]) if state["requested_time"] else None,
                    citations=citations,
                    revision=state["snapshot"][0],
                    rolling_summary=persisted_summary,
                )
                connection.execute(
                    "UPDATE chat_sessions SET session_state = ? WHERE conversation_id = ? AND actor_id = ?",
                    (serialize_session_state(updated_state), conversation, actor["id"]),
                )
        if failure:
            failure.run_id = run_id
            failure.evidence = [{key: item[key] for key in fields} for item in evidence.values()]
            raise failure
        return response

    def _require_projects(self, connection, actor, projects, *, role_ceiling=None):
        roles = self.store._effective_project_roles(connection, actor, role_ceiling=role_ceiling)
        if any(project not in roles for project in projects):
            raise StoreError(404, "not_found")

    def _validate_record(self, connection, actor, record, *, role_ceiling=None):
        self._validate_summary_refs(connection,actor,record.get('summary_refs'),role_ceiling=role_ceiling)
        self._validate_history_refs(connection, actor, record.get("history_refs"), role_ceiling=role_ceiling)
        issue = record["scope_issue"]
        candidates = issue["candidate_project_ids"] if issue else []
        selected = record["selected_projects"] + candidates
        if selected:
            self._require_projects(connection, actor, selected, role_ceiling=role_ceiling)
        if record["context_refs"] and not self.retriever.evidence_visible(
            connection, actor, record["projects"], record["context_refs"], role_ceiling=role_ceiling,
        ):
            raise StoreError(404, "not_found")
        for trace in record["retrieval"]:
            sources = {chunk.rsplit(":", 1)[0] for key in RETRIEVAL_STAGE_ID_FIELDS for chunk in trace.get(key, ())}
            sources.update(trace.get('memory_sources', ()))
            if sources and not self.retriever.evidence_visible(
                connection, actor, trace["project_ids"], [{"source_id": source} for source in sources],
                role_ceiling=role_ceiling,
            ):
                raise StoreError(404, "not_found")
            if trace.get('governance_refs') and not self.retriever.evidence_visible(connection,actor,trace['project_ids'],
                    trace['governance_refs'],role_ceiling=role_ceiling):
                raise StoreError(404,'not_found')

    def _validate_summary_refs(self, connection, actor, refs, *, role_ceiling=None):
        if not refs:
            return
        projects=refs.get('project_ids') or []
        sources=refs.get('source_ids') or []
        if not projects:
            raise StoreError(404,'not_found')
        self._require_projects(connection,actor,projects,role_ceiling=role_ceiling)
        if sources and not self.retriever.evidence_visible(connection,actor,projects,
                [{'source_id':sid} for sid in sources],role_ceiling=role_ceiling):
            raise StoreError(404,'not_found')

    def _validate_history_refs(self, connection, actor, history_refs, *, role_ceiling=None):
        if not history_refs:
            return
        projects = list(history_refs.get("project_ids") or ())
        items = list(history_refs.get("refs") or ())
        if projects:
            self._require_projects(connection, actor, projects, role_ceiling=role_ceiling)
        if items:
            roles = self.store._effective_project_roles(connection, actor, role_ceiling=role_ceiling)
            vis_projects = list(dict.fromkeys([
                *(projects or list(roles.keys())),
                *([SHARED_PROJECT] if SHARED_PROJECT in roles else []),
            ]))
            if not vis_projects or not self.retriever.evidence_visible(
                connection, actor, vis_projects, items, role_ceiling=role_ceiling,
            ):
                raise StoreError(404, "not_found")

    def _consume_summary(self,state):
        summary=state.get('rolling_summary') or {}
        previous=state.get('summary_refs') or {}
        refs={key:list(dict.fromkeys([*previous.get(key,[]),*summary.get(key,[])]))
              for key in ('project_ids','source_ids')}
        with measure('auth'),self.store.database.connect() as connection:
            self._validate_summary_refs(connection,state['actor'],refs,role_ceiling=state.get('role_ceiling'))
        state['summary_refs']=refs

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
