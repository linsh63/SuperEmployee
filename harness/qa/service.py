"""Question routing, baselines, and per-turn evidence validation."""

import json
from time import time
from typing import Literal, TypedDict
from uuid import uuid4

from pydantic import BaseModel, Field, ValidationError

from harness.backend.runtime import timings
from harness.backend.store import SHARED_PROJECT, StoreError
from .retrieval import SQLiteRetriever


class Route(BaseModel):
    action: Literal["search", "clarify"]
    project_ids: list[str]
    query: str = ""


class Draft(BaseModel):
    status: Literal["answered", "clarify", "insufficient_evidence", "pending_confirmation"]
    answer: str = Field(min_length=1)
    citation_ids: list[str]
    followup_query: str = ""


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


def public_scope(projects):
    if projects == [SHARED_PROJECT]:
        return {"kind": "team_shared"}
    return {"kind": "projects", "project_ids": projects}


class AnswerService:
    def __init__(self, store, model, embedder):
        self.store = store
        self.model = model
        self.retriever = SQLiteRetriever(store, embedder)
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
                "route", lambda state: "respond" if state["scope_issue"] else "retrieve",
                ["respond", "retrieve"],
            )
            graph.add_edge("retrieve", "respond")
            graph.add_conditional_edges("respond", self._after_response, {"retry": "prepare_retry", "end": END})
            graph.add_edge("prepare_retry", "retrieve")
            self._graph = graph.compile()
        return self._graph

    def _history(self, actor, conversation, projects):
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
                if not self.retriever.evidence_visible(connection, actor, projects, turn["context_refs"]):
                    continue
                history.append({
                    "question": turn["question"], "answer": turn["answer"],
                    "projects": turn["projects"], "context_refs": turn["context_refs"],
                })
        return history[-4:]

    @staticmethod
    def _model_history(history):
        return [{"question": row["question"], "answer": row["answer"], "projects": row["projects"]}
                for row in history]

    def _route(self, state):
        selected = state["selected"]
        raw = self.model.complete("route", {
            "question": state["question"], "history": self._model_history(state["history"]),
            "project_catalog": state["catalog"], "selected_project_ids": selected,
        })
        try:
            route = Route.model_validate(raw)
        except ValidationError as error:
            raise StoreError(502, "invalid_model_output") from error

        visible = {item["id"] for item in state["catalog"]}
        projects = list(dict.fromkeys(route.project_ids))
        if route.action == "clarify" or not projects or any(project not in visible for project in projects):
            return {"projects": [], "scope_issue": {"reason": "scope_unresolved", "candidate_project_ids": []}}

        missing = [project for project in projects if project not in selected]
        if missing:
            return {"projects": [], "scope_issue": {"reason": "project_not_selected", "candidate_project_ids": missing}}

        history = [entry for entry in state["history"] if set(entry["projects"]).issubset(projects)]
        # Shared evidence that applied to a broader turn is not automatically suitable after narrowing.
        if set(projects) != set(selected):
            with self.store.database.connect() as connection:
                history = [entry for entry in history if self.retriever.evidence_visible(
                    connection, state["actor"], projects, entry["context_refs"]
                )]
        return {"scope_issue": None, "projects": projects, "query": route.query.strip()[:500] or state["question"],
                "history": history}

    def _retrieve(self, state):
        groups = [[project] for project in state["projects"]] if state["mode"] == "harness" else [state["projects"]]
        found = {item["id"]: item for item in state["evidence"]}
        records = list(state["retrieval"])
        for projects in groups:
            evidence, trace = self.retriever.search(state["actor"], projects, state["query"])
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
        if refs:
            with self.store.database.connect() as connection:
                if not self.retriever.evidence_visible(connection, state["actor"], state["projects"], refs):
                    raise StoreError(404, "not_found")

        payload = {
            "question": state["question"], "history": self._model_history(history),
            "projects": [item for item in state["catalog"] if item["id"] in state["projects"]],
        }
        if mode != "direct":
            candidates = set(issue["candidate_project_ids"]) if issue else set()
            payload.update(
                evidence=evidence, required_status=required, scope_issue=issue,
                candidate_projects=[item for item in state["catalog"] if item["id"] in candidates],
            )
        raw = self.model.complete("direct" if mode == "direct" else "respond", payload)
        try:
            draft = Draft.model_validate(raw)
        except ValidationError as error:
            raise StoreError(502, "invalid_model_output") from error
        known = {item["id"] for item in evidence}
        if not draft.answer.strip() or not set(draft.citation_ids) <= known:
            raise StoreError(502, "invalid_model_output")
        if required and draft.status != required:
            raise StoreError(502, "invalid_model_output")
        if mode != "direct" and draft.status == "answered" and not draft.citation_ids:
            raise StoreError(502, "invalid_model_output")
        return {"draft": draft, "history": history}

    @staticmethod
    def _after_response(state):
        draft = state["draft"]
        query = draft.followup_query.strip()
        if (not state["retried"] and not state["scope_issue"] and draft.status == "insufficient_evidence"
                and query and query != state["query"]):
            return "retry"
        return "end"

    @staticmethod
    def _prepare_retry(state):
        return {"query": state["draft"].followup_query.strip()[:500], "retried": True}

    def answer(self, actor, question, scope, *, conversation_id=None, mode="harness", request_id=None):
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
        history = self._history(actor, conversation_id, selected) if conversation_id else []
        conversation = conversation_id or uuid4().hex
        state: Turn = {
            "actor": actor, "mode": mode, "question": question, "catalog": catalog, "selected": selected,
            "projects": selected, "history": history, "query": question, "scope_issue": None,
            "evidence": [], "retrieval": [], "retried": False,
        }

        if mode == "harness":
            from langsmith import tracing_context

            with tracing_context(enabled=False):
                state = self._workflow().invoke(state)
        else:
            if mode == "rag":
                state.update(self._retrieve(state))
            state.update(self._respond(state))

        draft = state["draft"]
        evidence = {item["id"]: item for item in state["evidence"]}
        citations = [
            {key: evidence[chunk][key] for key in ("id", "source_id", "project_id", "locator", "applicable_project_ids")}
            for chunk in dict.fromkeys(draft.citation_ids)
        ]
        refs = {item["id"]: {"id": item["id"], "source_id": item["source_id"]} for item in evidence.values()}
        for turn in state["history"]:
            refs.update({item["id"]: item for item in turn["context_refs"]})
        run_id = uuid4().hex
        response = {
            "status": draft.status, "answer": draft.answer, "scope": public_scope(state["projects"] or selected),
            "scope_issue": state["scope_issue"], "citations": citations,
            "conversation_id": conversation, "run_id": run_id,
        }
        record = {
            **response, "question": question, "selected_projects": selected, "projects": state["projects"],
            "context_refs": list(refs.values()), "retrieval": state["retrieval"],
            "mode": mode, "model": self.model.name, "request_id": request_id,
            "timings_ms": {key: round(value, 3) for key, value in (timings.get() or {}).items()},
        }
        with self.store.database.connect(write=True) as connection:
            self._validate_record(connection, actor, record)
            connection.execute(
                "INSERT INTO qa_runs VALUES (?, ?, ?, ?, ?)",
                (run_id, conversation, actor["id"], time(), json.dumps(record, ensure_ascii=False)),
            )
        return response

    def _validate_record(self, connection, actor, record):
        roles = self.store._project_roles(connection, actor)
        issue = record["scope_issue"]
        candidates = issue["candidate_project_ids"] if issue else []
        if any(project not in roles for project in record["selected_projects"] + candidates):
            raise StoreError(404, "not_found")
        if record["context_refs"] and not self.retriever.evidence_visible(
            connection, actor, record["projects"], record["context_refs"]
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
