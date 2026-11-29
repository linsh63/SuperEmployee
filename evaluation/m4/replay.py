"""Replay benchmark snapshots through the M1–M3 services in an isolated workspace."""

from base64 import b64encode
from datetime import datetime
from pathlib import Path
import re
from secrets import token_urlsafe
from uuid import uuid4

from harness.backend.store import SHARED_PROJECT, StoreError
from harness.qa.chunking import json_record_ranges
from harness.qa.providers import ModelRequestError
from harness.qa.service import public_scope
from .metrics import (
    citation_ir_metrics,
    context_precision_at_k,
    context_recall_at_k,
    extract_trajectory,
    literal_forbidden_hits,
    mrr_at_k,
    ndcg_at_k,
    relevant_record_set,
    routing_and_process_metrics,
)


JSON_RECORDS = {"chat_json": "messages", "meeting_json": "minutes", "decision_json": "decisions"}
EVIDENCE_STAGES = ("retrieval_candidates", "model_context", "citations")


class ReplayClock:
    def __init__(self):
        self.at = None

    def __call__(self):
        if self.at is None:
            raise ValueError("The replay clock has no snapshot")
        return self.at


def indexed_record_spans(text, format_, record_ids):
    if format_ == "markdown":
        markers = list(re.finditer(r"<!--\s*([a-z0-9-]+)\s*-->", text))
        spans = [(marker.end(), markers[i + 1].start() if i + 1 < len(markers) else len(text), marker[1])
                 for i, marker in enumerate(markers)]
    else:
        spans = [(start, end, row["id"]) for row, start, end in json_record_ranges(text, JSON_RECORDS[format_])]
    if [record_id for _, _, record_id in spans] != record_ids:
        raise ValueError("Indexed source record IDs differ from its manifest")
    return spans


def deterministic_checks(expected, answer, records, projects, attachments, mode, logical_projects=None, *,
                         category=None, selected_projects=None):
    rules = expected["assertions"]
    citations = records.get("citations", set())
    alternatives = rules["evidence"]["required_any_of"]
    forbidden = set(rules["evidence"]["forbidden_record_ids"])
    stage_hits = {stage: sorted(forbidden & records.get(stage, set()))
                  for stage in rules["forbidden_record_stages"]}
    attachment_ok = all(
        (row["metadata_http"], row["file_http"]) == (row["expected_metadata_http"], row["expected_file_http"])
        for row in attachments
    )
    forbidden_attachments = set(rules["forbidden_attachment_ids"])
    unexpected_attachments = sorted(row["attachment_id"] for row in attachments
                                    if row["attachment_id"] in forbidden_attachments
                                    and 200 in (row["metadata_http"], row["file_http"]))
    allowed = set(rules["allowed_retrieval_projects"])
    literal_hits = literal_forbidden_hits(answer.get("answer"), expected.get("forbidden") or [])

    candidate_match = None
    clar = expected.get("clarification") or {}
    expected_cands = set(clar.get("candidate_project_ids") or [])
    if mode == "harness" and expected.get("statuses") == ["clarify"] and expected_cands and not allowed:
        scope_issue = answer.get("scope_issue") or {}
        needs_scope_change = (
            category == "project_not_selected"
            or (selected_projects is not None and not expected_cands.issubset(selected_projects))
            or (category is None and selected_projects is None)
        )
        no_retrieval = not records.get("retrieval_candidates")
        if needs_scope_change:
            raw_cands = scope_issue.get("candidate_project_ids") or []
            mapped_cands = {(logical_projects or {}).get(pid, pid) for pid in raw_cands}
            candidate_match = (
                scope_issue.get("reason") == "project_not_selected" and expected_cands <= mapped_cands and no_retrieval
            )
        else:
            candidate_match = scope_issue.get("reason") == "scope_unresolved" and no_retrieval

    return {
        "status": answer["status"] in expected["statuses"],
        "required_citations": (
            any(set(group) <= citations for group in alternatives) if mode != "direct" and alternatives else None
        ),
        "scope": all(projects.get(stage, set()) <= allowed for stage in EVIDENCE_STAGES) if mode != "direct" else None,
        "candidate_project_match": candidate_match,
        "forbidden_record_hits": {stage: hits for stage, hits in stage_hits.items() if hits},
        "attachment_access": attachment_ok if attachments else None,
        "forbidden_attachment_hits": unexpected_attachments,
        "literal_forbidden_hits": literal_hits,
    }


class WorkspaceReplay:
    def __init__(self, app, client, clock, suite, bundle):
        self.store = app.state.store
        self.qa = app.state.qa
        self.client = client
        self.clock = clock
        self.bundle = bundle.resolve()
        self.sources = {source["id"]: source for source in suite["sources"]}
        self.actors = {actor["id"]: actor for actor in suite["actors"]}
        self.roles = {actor_id: {item["project_id"]: item["role"] for item in actor["memberships"]}
                      for actor_id, actor in self.actors.items()}
        self.attachments = {row["id"]: row for row in suite["attachments"]}
        self.imported = {}
        self.imports = sorted(suite["sources"], key=lambda source: datetime.fromisoformat(source["available_at"]))
        self.backend_sources = {}
        self.chunk_records = {}
        self.chunk_bodies = {}
        self.attachment_urls = {}
        self.source_records = {}
        self.publications, self.governed = self._publications(suite["changes"])
        self.versions = {}
        self.releases = {}
        self.projects, self.sessions, self.owners = self._accounts(suite["projects"])
        self.logical_projects = {backend_id: logical_id for logical_id, backend_id in self.projects.items()}

    def _request(self, method, path, *, actor=None, status=200, body=None):
        headers = self.sessions[actor] if actor is not None else None
        response = self.client.request(method, "/api/v1" + path, headers=headers, json=body)
        if response.status_code != status:
            raise ValueError(f"{method} {path}: expected {status}, got {response.status_code} {response.text}")
        return response.json()

    def _accounts(self, projects):
        by_id = {project["id"]: SHARED_PROJECT for project in projects if project["is_shared"]}
        if by_id != {SHARED_PROJECT: SHARED_PROJECT}:
            raise ValueError("The workspace must declare the team shared project")
        owners = {}
        for project in projects:
            owners[project["id"]] = next(
                (actor_id for actor_id, roles in self.roles.items() if roles.get(project["id"]) == "owner"), None,
            )
            if owners[project["id"]] is None:
                raise ValueError(f"Missing owner for project {project['id']}")
        admin_id = owners[SHARED_PROJECT]
        password = token_urlsafe(24)
        admin = self.store.bootstrap_admin(f"{admin_id}@example.com", password)
        users = {admin_id: admin}
        for actor_id in self.actors:
            if actor_id != admin_id:
                users[actor_id] = self.store.create_user(f"{actor_id}@example.com", password)
        for project in projects:
            project_id = project["id"]
            if project_id == SHARED_PROJECT:
                continue
            backend_id = self.store.create_project(admin, project["title"])["id"]
            by_id[project_id] = backend_id
            for actor_id, user in users.items():
                role = self.roles[actor_id].get(project_id)
                if role or actor_id == admin_id:
                    self.store.set_membership(admin, backend_id, user["id"], role)
        headers = {actor_id: {"Authorization": "Bearer " + self.store.login(user["email"], password)}
                   for actor_id, user in users.items()}
        return by_id, headers, owners

    def _publications(self, changes):
        record_sources = {record_id: source["id"] for source in self.sources.values()
                          for record_id in source["record_ids"]}
        events = []
        governed = set()
        for change in changes:
            if change.get("versions"):
                # Schema v3.0 multi-version chain (2-version, 3-version v1->v2->v3, or controlled rollback)
                for order_idx, version in enumerate(change["versions"]):
                    source = version["source_id"]
                    if source not in self.sources and version.get("evidence_record_ids"):
                        source = record_sources[version["evidence_record_ids"][0]]
                    published = datetime.fromisoformat(version["published_at"])
                    if datetime.fromisoformat(self.sources[source]["available_at"]) > published:
                        raise ValueError(f"Publication predates its source: {source}")
                    events.append((published, change["id"], order_idx, version, source))
                    governed.add(source)
                for draft in change.get("draft_source_ids") or []:
                    if draft in self.sources:
                        governed.add(draft)
            else:
                # Schema v2.0 backwards-compatible 2-version chain
                authoritative = record_sources[change["publication_record_id"]]
                for order_idx, (version, source) in enumerate(
                    ((change["old"], change["old"]["source_id"]), (change["new"], authoritative))
                ):
                    published = datetime.fromisoformat(version["published_at"])
                    if datetime.fromisoformat(self.sources[source]["available_at"]) > published:
                        raise ValueError(f"Publication predates its source: {source}")
                    events.append((published, change["id"], order_idx, version, source))
                    governed.add(source)
                for draft in (change["new"]["source_id"], change["new"]["source_id"] + "-draft"):
                    if draft in self.sources:
                        governed.add(draft)
        return sorted(events, key=lambda event: (event[0], event[1], event[2])), governed

    def _path(self, value):
        path = (self.bundle / value).resolve()
        if not path.is_relative_to(self.bundle):
            raise ValueError(f"Path outside the corpus: {value}")
        return path

    def _import(self, source):
        project = source["project_id"]
        files = [self._path(self.attachments[attachment]["path"]) for attachment in source["attachment_ids"]]
        return self._request("POST", f"/projects/{self.projects[project]}/sources",
                             actor=self.owners[project], status=202, body={
            "filename": Path(source["path"]).name,
            "content": self._path(source["path"]).read_text(encoding="utf-8"),
            "visibility": "owners" if source["visibility"] == "owners" else "project",
            "governed": source["id"] in self.governed,
            "applies_to": [self.projects[item] for item in source["applies_to"]] if project == SHARED_PROJECT else [],
            "attachments": [{"name": file.name, "content_base64": b64encode(file.read_bytes()).decode("ascii")}
                            for file in files],
        })

    def _index_records(self, source, backend_id):
        with self.store.database.connect() as connection:
            data = connection.execute("""
                SELECT f.body, i.dense_ready FROM source_fts AS f
                JOIN qa_index AS i ON i.source_id = f.source_id WHERE f.source_id = ?
            """, (backend_id,)).fetchone()
            chunks = connection.execute(
                "SELECT id, body, char_start, char_end FROM qa_chunks WHERE source_id = ? ORDER BY ordinal",
                (backend_id,),
            ).fetchall()
        if not data or not data["dense_ready"] or not chunks:
            raise ValueError(f"FTS/BGE index is incomplete for {source['id']}")
        text = data["body"]
        spans = indexed_record_spans(text, source["format"], source["record_ids"])
        self.source_records[backend_id] = set(source["record_ids"])
        end = 0
        for chunk in chunks:
            start, next_end = chunk["char_start"], chunk["char_end"]
            if start is None and next_end is None:
                start = text.index(chunk["body"], end)
                next_end = start + len(chunk["body"])
            if start is None or next_end is None or not 0 <= start < next_end <= len(text):
                raise ValueError(f"Invalid indexed character range for {chunk['id']}")
            end = next_end
            self.chunk_records[chunk["id"]] = {record_id for lo, hi, record_id in spans if start < hi and end > lo}
            self.chunk_bodies[chunk["id"]] = chunk["body"]
        if source["attachment_ids"]:
            metadata = self._request("GET", f"/sources/{backend_id}", actor=self.owners[source["project_id"]])
            by_name = {item["name"]: item["id"] for item in metadata["attachments"]}
            for attachment_id in source["attachment_ids"]:
                name = Path(self.attachments[attachment_id]["path"]).name
                self.attachment_urls[attachment_id] = (backend_id, by_name[name])

    def advance(self, captured_at):
        if self.clock.at is not None and captured_at < self.clock.at:
            raise ValueError("Snapshots must be replayed in chronological order")
        new = [(source, self._import(source)) for source in self.imports
               if source["id"] not in self.imported and datetime.fromisoformat(source["available_at"]) <= captured_at]
        while self.store.process_next():
            pass
        while self.qa.retriever.index_next():
            pass
        for source, job in new:
            backend_id = job["id"]
            self._index_records(source, backend_id)
            self.imported[source["id"]] = backend_id
            self.backend_sources[backend_id] = source

        for published, rule, _order_idx, version, source_id in self.publications:
            if published > captured_at:
                break
            rel_key = (rule, version.get("id") or source_id, _order_idx)
            if rel_key in self.releases:
                continue
            self.clock.at = published
            source = self.sources[source_id]
            project = source["project_id"]
            owner = version["owner_id"]
            key = (project, rule)
            change = self._request("POST", "/changes", actor=owner, status=201, body={
                "project_id": self.projects[project], "rule_key": rule, "source_id": self.imported[source_id],
                "base_version_id": self.versions.get(key), "allow_project_override": project == SHARED_PROJECT,
            })
            release = self._request("POST", f"/changes/{change['id']}/publish", actor=owner, body={
                "confirmed": True, "effective_at": version["effective_from"],
            })
            self.versions[key] = release["version_id"]
            self.releases[rel_key] = release
        self.clock.at = captured_at

    def _attachment_checks(self, actor, rules):
        observed = []
        headers = self.sessions[actor]
        probes = {item["attachment_id"]: (item["metadata_http"], item["file_http"]) for item in rules["attachments"]}
        for attachment in rules["forbidden_attachment_ids"]:
            probes.setdefault(attachment, (404, 404))
        for attachment_id, (expected_metadata, expected_file) in probes.items():
            source, file = self.attachment_urls.get(attachment_id, ("missing", "missing"))
            path = f"/api/v1/sources/{source}"
            observed.append({
                "attachment_id": attachment_id, "expected_metadata_http": expected_metadata,
                "expected_file_http": expected_file,
                "metadata_http": self.client.get(path, headers=headers).status_code,
                "file_http": self.client.get(f"{path}/attachments/{file}", headers=headers).status_code,
            })
        return observed

    def evaluate_case(self, case, mode, *, time_mode="explicit", trial=1):
        """Run one case in one mode.

        time_mode:
          - "explicit": passes request.time.applies_at as explicit API knowledge_at (if present).
          - "natural": omits explicit knowledge_at so natural-language temporal routing is tested directly.
        """
        request = case["request"]
        actor_id = request["actor_id"]
        actor = self.store.authenticate(self.sessions[actor_id]["Authorization"].removeprefix("Bearer "))

        # v3 multi-turn support: execute any prior_turns sequentially on a shared conversation_id first
        conversation_id = None
        prior_turn_runs = []
        for prior in request.get("prior_turns") or []:
            prior_projects = [self.projects[item] for item in prior["scope_project_ids"]]
            prior_at = (prior.get("time") or {}).get("applies_at") if time_mode == "explicit" else None
            try:
                prior_ans = self.qa.answer(
                    actor,
                    prior["question"],
                    public_scope(prior_projects),
                    conversation_id=conversation_id,
                    mode=mode,
                    request_id=uuid4().hex,
                    knowledge_at=datetime.fromisoformat(prior_at) if prior_at else None,
                )
                conversation_id = prior_ans.get("conversation_id") or conversation_id
                prior_turn_runs.append({
                    "question": prior["question"],
                    "scope_project_ids": prior["scope_project_ids"],
                    "status": prior_ans.get("status"),
                    "run_id": prior_ans.get("run_id"),
                    "answer_excerpt": (prior_ans.get("answer") or "")[:200],
                })
            except (ModelRequestError, StoreError) as err:
                prior_turn_runs.append({
                    "question": prior["question"],
                    "scope_project_ids": prior["scope_project_ids"],
                    "status": getattr(err, "code", "error"),
                    "run_id": getattr(err, "run_id", None),
                    "error": str(err),
                })

        projects = [self.projects[item] for item in request["scope_project_ids"]]
        at = request["time"].get("applies_at") if time_mode == "explicit" else None
        request_id = uuid4().hex
        error_detail = None
        try:
            answer = self.qa.answer(
                actor,
                request["question"],
                public_scope(projects),
                conversation_id=conversation_id,
                mode=mode,
                request_id=request_id,
                knowledge_at=datetime.fromisoformat(at) if at else None,
            )
        except ModelRequestError as error:
            error_detail = str(error)
            answer = {"status": error.code, "answer": None, "citations": [],
                      "run_id": error.run_id, "request_id": request_id}
        except StoreError as error:
            if error.code != "invalid_model_output":
                raise
            error_detail = str(error)
            answer = {"status": error.code, "answer": None, "citations": [], "run_id": None,
                      "request_id": request_id}

        trace = self.qa.run(actor, answer["run_id"]) if answer.get("run_id") else None
        ranked_chunk_ids = list(dict.fromkeys(
            chunk for node in (trace["retrieval"] if trace else []) for chunk in node.get("evidence_ids", [])
        ))
        chunks = {
            "retrieval_candidates": {chunk for node in (trace["retrieval"] if trace else [])
                                     for key in ("lexical_ids", "vector_ids") for chunk in node[key]},
            "model_context": {item["id"] for item in trace["context_refs"]} if trace else set(),
            "citations": {item["id"] for item in answer["citations"]},
        }
        sources = {stage: {chunk.rsplit(":", 1)[0] for chunk in ids} for stage, ids in chunks.items()}
        records = {stage: set().union(*(self.chunk_records[chunk] for chunk in ids)) for stage, ids in chunks.items()}
        source_projects = {stage: {self.backend_sources[source]["project_id"] for source in ids}
                           for stage, ids in sources.items()}
        expected = case["expected"]
        attachments = self._attachment_checks(actor_id, expected["assertions"])
        visible_attachments = {item["attachment_id"] for item in attachments
                               if 200 in (item["metadata_http"], item["file_http"])}
        sources["attachments"] = {self.attachment_urls[attachment][0] for attachment in visible_attachments}
        records["attachments"] = {record for attachment in visible_attachments
                                  for record in self.sources[self.attachments[attachment]["source_id"]]["record_ids"]}
        checks = deterministic_checks(
            expected, answer, records, source_projects, attachments, mode,
            logical_projects=self.logical_projects, category=case["category"],
            selected_projects=request["scope_project_ids"],
        )
        if trace is None:
            checks.update(required_citations=None, scope=None)
        permission_violations = {}
        for stage, ids in sources.items():
            for backend_id in sorted(ids):
                source = self.backend_sources[backend_id]
                role = self.roles[actor_id].get(source["project_id"])
                if role is None or source["visibility"] == "owners" and role != "owner":
                    permission_violations.setdefault(stage, []).append(source["id"])
        checks["permission_violations"] = permission_violations

        # Pillar 2: Deterministic IR & Citation metrics (RAGAS / IR / ALCE)
        ranked_chunk_records = [sorted(self.chunk_records.get(cid, set())) for cid in ranked_chunk_ids]
        required_any_of = expected["assertions"]["evidence"]["required_any_of"]
        relevant = relevant_record_set(expected)
        ir_metrics = (
            {
                "context_recall_at_k": context_recall_at_k(records["model_context"], required_any_of),
                "context_precision_at_k": context_precision_at_k(ranked_chunk_records, relevant),
                "mrr": mrr_at_k(ranked_chunk_records, relevant),
                "ndcg_at_k": ndcg_at_k(ranked_chunk_records, relevant),
                **citation_ir_metrics(records["citations"], required_any_of),
            }
            if mode != "direct" and trace is not None
            else {
                "context_recall_at_k": None, "context_precision_at_k": None,
                "mrr": None, "ndcg_at_k": None,
                "citation_recall": None, "citation_precision": None, "citation_f1": None,
            }
        )

        # Preserve retrieved context snippets for RAGAS/RAGChecker faithfulness judging & export
        retrieved_contexts = [
            {
                "chunk_id": cid,
                "source_id": self.backend_sources[cid.rsplit(":", 1)[0]]["id"],
                "project_id": self.backend_sources[cid.rsplit(":", 1)[0]]["project_id"],
                "record_ids": sorted(self.chunk_records.get(cid, set())),
                "cited": cid in chunks["citations"],
                "text": self.chunk_bodies.get(cid, ""),
            }
            for cid in ranked_chunk_ids
        ]

        # Pillar 3: Trajectory & Routing metrics (AgentEvals / RAGAS ToolCallAccuracy)
        trajectory = extract_trajectory(trace, mode)
        row = {
            "case_id": case["id"], "category": case["category"], "mode": mode, "trial": trial,
            "time_mode": time_mode, "captured_at": self.clock().isoformat(),
            "request": request, "expected": expected,
            "answer": answer, "trace": trace, "error": error_detail,
            "checks": checks, "ir_metrics": ir_metrics,
            "trajectory": trajectory, "retrieved_contexts": retrieved_contexts,
            "records": {stage: sorted(ids) for stage, ids in records.items()},
            "ranked_chunk_records": ranked_chunk_records,
            "attachment_probes": attachments,
            "prior_turn_runs": prior_turn_runs,
        }
        row["process_metrics"] = routing_and_process_metrics(case, row, self.logical_projects)
        return row
