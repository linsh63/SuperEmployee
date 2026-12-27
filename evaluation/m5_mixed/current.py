"""Replay the current API in isolated, chronological mixed-source workspaces."""

from contextlib import ExitStack
from datetime import datetime, timedelta
import json
from pathlib import Path
from secrets import token_urlsafe
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

from fastapi.testclient import TestClient

from harness.backend import create_app
from harness.backend.group_answers import GROUP_PRIVATE_NOTICE

from .contract import Container
from .replay import SHARED, _anchors, _render_raw, _source_title
from .write_acceptance import Sample, _http
from .write_scoring import _positions, _span


CURRENT = "current_harness"
TERMINAL = {"ready", "no_projections"}
RETRIEVAL_STAGES = {
    "initial_recall": ("lexical_ids", "vector_ids"),
    "shortlist": ("shortlist_ids",),
    "pre_rerank_top": ("pre_rerank_top_ids",),
    "post_rerank_top": ("post_rerank_top_ids",),
    "selected_evidence": ("evidence_ids",),
}


def retrieval_stage_records(searches, anchors):
    return {stage: _anchors(anchors, (chunk for search in searches for key in fields for chunk in search[key]))
            for stage, fields in RETRIEVAL_STAGES.items()
            if searches and all(all(key in search for key in fields) for search in searches)}


def _dt(row, field="at"):
    return datetime.fromisoformat(row[field])


class ObservedProvider:
    """Separate evidence used to decide scope from evidence used to write an answer."""

    def __init__(self, model):
        self.model = model
        self.name = model.name
        self.reset()

    def reset(self):
        self.tasks = []
        self.context = {}
        self.focus = {}

    def complete_with_usage(self, task, payload):
        self.tasks.append(task)
        if task in {"select_projects", "respond"}:
            stage = self.focus if task == "select_projects" else self.context
            stage.update({item["id"]: item for item in payload.get("evidence", ())})
        complete = getattr(self.model, "complete_with_usage", None)
        return complete(task, payload) if complete else (self.model.complete(task, payload), {})

    def complete_json(self, *args, **kwargs):
        return self.model.complete_json(*args, **kwargs)

    def complete_with_tools(self, task, messages, tools=None, **kwargs):
        self.tasks.append(task)
        for msg in messages:
            if msg.get("role") == "tool" and isinstance(msg.get("content"), str):
                try:
                    obs = json.loads(msg["content"])
                except ValueError:
                    continue
                if isinstance(obs, dict):
                    for ev in obs.get("evidence") or ():
                        if isinstance(ev, dict) and ev.get("chunk_id"):
                            self.context[ev["chunk_id"]] = {
                                "id": ev["chunk_id"],
                                "source_id": ev.get("source_id"),
                                "project_id": ev.get("project_id"),
                                "text": ev.get("text", ""),
                            }
        return self.model.complete_with_tools(task, messages, tools=tools, **kwargs)

    def turn_client(self, cancel_token=None):
        return self.model.turn_client(cancel_token)


class CurrentReplay:
    """Each chain has its own SQLite state. Cached checkpoint results live in the outer runner."""

    def __init__(self, stack: ExitStack, runtime, split_root, provider, embedder, *, group_runs=None,
                 evidence_mode="governed"):
        self.stack = stack
        self.runtime = runtime
        self.split_root = split_root
        self.provider = provider
        self.embedder = embedder
        self.evidence_mode = evidence_mode
        self.chains = {}
        self.group_runs = {} if group_runs is None else group_runs

    def evaluate(self, checkpoint):
        if checkpoint["kind"] == "qa" and checkpoint["id"] in self.group_runs:
            return self.group_runs[checkpoint["id"]]
        key = checkpoint["chain_id"]
        if key not in self.chains:
            root = Path(self.stack.enter_context(TemporaryDirectory(prefix="team-pulse-m5-current-")))
            chain = ChainReplay(self.stack, root, self.runtime, key, self.split_root,
                                self.provider, self.embedder, self.group_runs, self.evidence_mode)
            if self.chains:
                # Share model weights across isolated SQLite workspaces.
                first = next(iter(self.chains.values()))
                chain.qa.retriever.reranker = first.qa.retriever.reranker
            self.chains[key] = chain
        return self.chains[key].evaluate(checkpoint)


class ChainReplay:
    def __init__(self, stack, root, runtime, key, split_root, provider, embedder, group_runs, evidence_mode):
        self.split_root = split_root
        self.evidence_mode = evidence_mode
        self.events = sorted((row for row in runtime["events"] if row["chain_id"] == key),
                             key=lambda row: (_dt(row), row["id"]))
        self.containers = {row["id"]: row for row in runtime["containers"] if row["chain_id"] == key}
        self.checkpoints = {row["id"]: row for row in runtime["checkpoints"] if row["chain_id"] == key}
        self.now = min(_dt(row, "available_at") for row in self.containers.values()) - timedelta(seconds=1)
        self.observed = ObservedProvider(provider)
        self.app = create_app(root, qa_model=self.observed, embedder=embedder, knowledge_clock=lambda: self.now)
        self.client = stack.enter_context(TestClient(self.app))
        self.store, self.qa = self.app.state.store, self.app.state.qa
        self.mixed, self.matters = self.app.state.mixed, self.app.state.matters
        self.password = token_urlsafe(24)
        self.admin = self.store.bootstrap_admin("importer@example.com", self.password)
        self.admin_headers = self._login(self.admin)
        self.projects = {row["id"]: SHARED if row["id"] == SHARED else self.store.create_project(
            self.admin, row["name"]
        )["id"] for row in runtime["projects"]}
        self.project_keys = {value: key for key, value in self.projects.items()}
        self.aliases = {row["id"]: row["aliases"] for row in runtime["projects"]}
        self.actors = {}
        self.headers = {}
        for row in runtime["actors"]:
            actor = self.store.create_user(f"user-{len(self.actors)}@example.com", self.password)
            self.actors[row["id"]] = actor
            for project, role in row["memberships"].items():
                if project != SHARED:
                    self.store.set_membership(self.admin, self.projects[project], actor["id"], role)
            if SHARED in row["memberships"]:
                self._seed_shared(actor, row["memberships"][SHARED])
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE membership_history SET observed_at = ?", (self.now.timestamp(),))
        self.event_cursor = 0
        self.uploads = {}
        self.chunk_anchors = {}
        self.source_containers = {}
        self.source_records = {}
        self.searches = []
        self.group_runs = group_runs
        original_search = self.qa.retriever.search

        def observed_search(*args, **kwargs):
            evidence, trace = original_search(*args, **kwargs)
            self.searches.append(trace)
            return evidence, trace

        self.qa.retriever.search = observed_search

    def _seed_shared(self, actor, role):
        # The product assigns team ownership to admins. Seed fixture principals separately
        # from the importer so raw access still follows the dataset reader lists.
        with self.store.database.connect(write=True) as conn:
            if role == "owner":
                actor["is_admin"] = True
                conn.execute("UPDATE users SET is_admin = 1 WHERE id = ?", (actor["id"],))
            conn.execute("INSERT INTO memberships VALUES (?, ?, ?)", (actor["id"], SHARED, role))

    def _login(self, actor):
        session = _http(self.client.post("/api/v1/auth/login",
                                        json={"email": actor["email"], "password": self.password}), 200)
        return {"Authorization": "Bearer " + session["access_token"]}

    def _headers(self, key):
        if key not in self.headers:
            self.headers[key] = self._login(self.actors[key])
        return self.headers[key]

    def _apply_event(self, event):
        if event["kind"] not in {"membership_granted", "membership_revoked"}:
            return
        payload = event["payload"]
        actor = self.actors[payload["target_actor_id"]]
        project = self.projects[payload["project_id"]]
        with self.store.database.connect() as conn:
            previous = conn.execute("SELECT COALESCE(MAX(id), 0) FROM membership_history").fetchone()[0]
        self.store.set_membership(self.admin, project, actor["id"], payload.get("role"))
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE membership_history SET observed_at = ? WHERE id > ?",
                         (_dt(event).timestamp(), previous))

    def _advance(self, checkpoint):
        until = _dt(checkpoint)
        if until < self.now:
            raise ValueError("current Harness checkpoints must advance chronologically within a chain")
        self.now = until
        while self.event_cursor < len(self.events) and _dt(self.events[self.event_cursor]) <= until:
            self._apply_event(self.events[self.event_cursor])
            self.event_cursor += 1
        for container in self.containers.values():
            if _dt(container, "available_at") > until:
                continue
            active = [row for row in container["records"] if _dt(row) <= until]
            if not active or (container["kind"] != "chat" and len(active) != len(container["records"])):
                continue
            key = container["id"]
            prior = self.uploads.get(key)
            if prior is not None and len(active) == len(prior[0].ranges):
                continue
            sample, result, stats = self._upload(container, active)
            if prior is not None:
                self._replace_chat_prefix(prior[1]["id"], result["id"])
            self.uploads[key] = sample, result, stats
            self._map_chunks(sample, result)
        while self.matters.process_next():
            pass

    def _replace_chat_prefix(self, old, new):
        with self.store.database.connect(write=True) as conn:
            rows = conn.execute("""
                SELECT n.source_id AS new_id, event.matter_id, event.status, event.attempts, event.error
                FROM segments AS previous JOIN source_projections AS o ON o.segment_id = previous.id
                JOIN segments AS next ON next.container_id = ? AND json(next.origin) = json(previous.origin)
                JOIN source_projections AS n ON n.segment_id = next.id
                JOIN sources AS src ON src.id = o.source_id
                JOIN sources AS dst ON dst.id = n.source_id AND dst.project_id = src.project_id AND dst.digest = src.digest
                JOIN segment_change_evidence AS oe ON oe.source_id = o.source_id
                JOIN segment_change_evidence AS ne ON ne.source_id = n.source_id AND ne.kind = oe.kind
                    AND ne.owner_verified = oe.owner_verified AND ne.occurred_at = oe.occurred_at
                JOIN matter_events AS event ON event.source_id = o.source_id
                WHERE previous.container_id = ? AND event.status IN ('linked', 'needs_review', 'failed')
            """, (new, old)).fetchall()
            # Replay re-uploads the visible prefix only to supply attribution context. An unchanged
            # event retains its durable outcome, while reclassified records go through the Worker again.
            conn.executemany("""
                UPDATE matter_events SET matter_id = :matter_id, status = :status, attempts = :attempts, error = :error
                WHERE source_id = :new_id AND status = 'queued'
            """, (dict(row) for row in rows))
            affected = [row[0] for row in conn.execute("""
                SELECT DISTINCT m.matter_id FROM matter_events AS m JOIN source_projections AS p ON p.source_id = m.source_id
                JOIN segments AS s ON s.id = p.segment_id WHERE s.container_id = ? AND m.matter_id IS NOT NULL
            """, (old,))]
            conn.execute("""
                UPDATE matter_events SET matter_id = NULL, status = 'needs_review', error = 'projection_replaced'
                WHERE source_id IN (SELECT x.source_id FROM source_projections AS x JOIN segments AS s ON s.id = x.segment_id
                                    WHERE s.container_id = ?)
            """, (old,))
            conn.execute("""
                UPDATE source_projections SET retired = 1 WHERE segment_id IN (SELECT id FROM segments WHERE container_id = ?)
            """, (old,))
            conn.executemany("""
                UPDATE matters SET state = COALESCE((
                    SELECT CASE e.kind WHEN 'owner_decision' THEN 'decided' ELSE 'cancelled' END
                    FROM matter_events AS m JOIN segment_change_evidence AS e ON e.source_id = m.source_id
                    WHERE m.matter_id = matters.id AND e.owner_verified = 1 AND e.kind IN ('owner_decision', 'cancellation')
                    ORDER BY e.occurred_at DESC, e.kind = 'cancellation' DESC LIMIT 1
                ), 'open'), updated_at = COALESCE((
                    SELECT MAX(e.occurred_at) FROM matter_events AS m
                    JOIN segment_change_evidence AS e ON e.source_id = m.source_id WHERE m.matter_id = matters.id
                ), opened_at) WHERE id = ?
            """, ((key,) for key in affected))
            self.store.database.bump_revision(conn)

    def _upload(self, container, records):
        raw, anchors = _render_raw(container, self.split_root, self.now)
        ranges = {key: (lo, hi) for key, lo, hi in anchors}
        kind = container["kind"]
        content = raw
        ext = "txt"
        provenance = {}
        if kind != "document":
            field = "minutes" if kind == "meeting" else "messages"
            content = json.dumps({field: [{"id": key, "text": raw[lo:hi]} for key, lo, hi in anchors]},
                                 ensure_ascii=False)
            provenance = {row["id"]: {"author_id": self.actors[row["actor_id"]]["id"], "occurred_at": row["at"]}
                          for row in records if row.get("actor_id")}
            ext = "json"
        spec = Container.model_validate({**container, "records": records})
        sample = Sample(spec, raw, ranges, content, f"{_source_title(container)}.{ext}")
        # Team-wide clauses can be attributed to shared. This extends the candidate catalog
        # uniformly and leaves the original reader list authoritative.
        bindings = list(dict.fromkeys([*container["project_ids"], *([SHARED] if SHARED in self.projects else [])]))
        started = perf_counter()
        submitted = _http(self.client.post("/api/v1/containers", headers=self.admin_headers, json={
            "filename": sample.filename, "kind": kind, "content": content,
            "project_ids": [self.projects[key] for key in bindings],
            "aliases": {self.projects[key]: self.aliases[key] for key in bindings},
            "reader_ids": [self.actors[key]["id"] for key in container["reader_ids"]],
            "record_provenance": provenance,
        }), 202)
        first_failure = None
        provider_retries = 0
        url = f'/api/v1/containers/{submitted["id"]}'
        for _ in range(2):
            self.mixed.process_next()
            result = _http(self.client.get(url, headers=self.admin_headers), 200)
            if result["status"] == "queued" and result["error"] == "model_unavailable":
                if first_failure is None:
                    first_failure = result["error"]
                provider_retries += 1
                sleep(4)
                continue
            break
        while self.store.process_next():
            pass
        while self.qa.retriever.index_next():
            pass
        result = _http(self.client.get(url, headers=self.admin_headers), 200)
        if result["status"] != "classified" or any(result[key] not in TERMINAL
                                                   for key in ("index_status", "change_index_status")):
            raise RuntimeError(f'{container["id"]}: ingest failed ({result["error"] or result["index_status"]})')
        if kind == "chat":
            _http(self.client.put(url + "/audience", headers=self.admin_headers, json={
                "member_ids": [self.actors[key]["id"] for key in container["reader_ids"]], "complete": True,
            }), 200)
        stats = {"container_id": container["id"], "visible_records": len(records), "model_calls": result["model_calls"],
                 "classification_ms": result["duration_ms"], "ingest_ms": round((perf_counter() - started) * 1000, 2)}
        if first_failure is not None:
            stats.update(first_failure=first_failure, provider_retry_count=provider_retries, provider_recovered=True)
        print(f'  [ingest] {container["id"]} · {len(records)} records · {result["model_calls"]} model calls', flush=True)
        return sample, result, stats

    def _map_chunks(self, sample, result):
        with self.store.database.connect() as conn:
            for segment in result["segments"]:
                source = segment["source_id"] or segment["change_source_id"]
                if not source:
                    continue
                start, end = _span(sample, segment["origin"])
                self.source_containers[source] = sample.spec.id
                self.source_records[source] = self._overlaps(sample, start, end)
                for chunk in conn.execute("SELECT id, char_start, char_end FROM qa_chunks WHERE source_id=?", (source,)):
                    self.chunk_anchors[chunk["id"]] = self._overlaps(
                        sample, start + (chunk["char_start"] or 0),
                        start + chunk["char_end"] if chunk["char_end"] is not None else end,
                    )

    @staticmethod
    def _overlaps(sample, start, end):
        return [key for key, (lo, hi) in sample.ranges.items()
                if max(lo, start) < min(hi, end) and _positions(sample.raw, max(lo, start), min(hi, end))]

    def _write(self, checkpoint):
        item = self.uploads.get(checkpoint["container_id"])
        if not item:
            return {"status": "not_observed", "records": {}}
        sample, result, stats = item
        observed = {key: [] for key in sample.ranges}
        with self.store.database.connect() as conn:
            events = {row["source_id"]: dict(row) for row in conn.execute("""
                SELECT e.source_id, e.matter_id, e.status, e.error, m.project_id, m.state
                FROM matter_events AS e LEFT JOIN matters AS m ON m.id = e.matter_id
                JOIN source_projections AS x ON x.source_id = e.source_id AND x.retired = 0
            """)}
        matters = {}
        for source, event in events.items():
            matter_id = event["matter_id"]
            if event["status"] == "linked" and matter_id:
                matter = matters.setdefault(matter_id, {"project_id": self.project_keys[event["project_id"]],
                                                         "state": event["state"], "record_ids": []})
                matter["record_ids"].extend(self.source_records.get(source, []))
        for matter in matters.values():
            matter["record_ids"] = sorted(set(matter["record_ids"]))
        for segment in result["segments"]:
            start, end = _span(sample, segment["origin"])
            event = events.get(segment["change_source_id"], {})
            for key in self._overlaps(sample, start, end):
                observed[key].append({
                    "classification": segment["evidence_kind"] or segment["kind"],
                    "project_ids": [self.project_keys[project] for project in segment["project_ids"]],
                    "span": [start, end], "fact_indexed": bool(segment["source_id"]),
                    "change_indexed": bool(segment["change_source_id"]),
                    **({"matter_id": event["matter_id"], "matter_event_status": event["status"],
                        "matter_event_error": event["error"]} if event else {}),
                })
        return {"status": "observed", "records": observed, "ingest": stats, "matters": matters}

    def _ask(self, checkpoint, *, group=False):
        actor_key = checkpoint["actor_id"]
        request = {"question": checkpoint["question"], "evidence_mode": self.evidence_mode}
        if group:
            request["container_id"] = self.uploads[checkpoint["container_id"]][1]["id"]
        first_failure = None
        provider_retries = 0
        max_attempts = 2
        started = perf_counter()
        for attempt in range(max_attempts):
            self.observed.reset()
            self.searches.clear()
            response = self.client.post("/api/v1/qa/ask", headers=self._headers(actor_key), json=request)
            body = response.json()
            if response.status_code == 503 and body.get("code") == "model_unavailable":
                if first_failure is None:
                    first_failure = {
                        "http_status": response.status_code,
                        "code": body.get("code", "model_unavailable"),
                        "model_tasks": list(self.observed.tasks),
                    }
                if attempt + 1 < max_attempts:
                    provider_retries += 1
                    sleep(4)
                    continue
            break
        latency = round((perf_counter() - started) * 1000, 2)
        public = body if group and response.status_code == 200 else None
        failure = None
        answer_parts = []
        diagnostics = {}
        run_id = body.get("run_id")
        if group and response.status_code == 200:
            # The group response deliberately omits the private run ID.
            with self.store.database.connect() as conn:
                row = conn.execute("""SELECT id FROM qa_runs WHERE actor_id = ?
                    AND json_extract(record, '$.request_id') = ?""",
                    (self.actors[actor_key]["id"], response.headers["x-request-id"])).fetchone()
            run_id = row["id"] if row else None
        if response.status_code != 200:
            failure = {"http_status": response.status_code, "code": body.get("code", "request_failed")}
            if first_failure is not None:
                failure["first_failure"] = first_failure
            answer = {"status": failure["code"], "answer": None, "citations": []}
        elif run_id:
            record = _http(self.client.get(f"/api/v1/runs/{run_id}", headers=self._headers(actor_key)), 200)
            answer = {key: record[key] for key in ("status", "answer", "citations", "scope_issue")}
            answer_parts = record.get("answer_parts", [])
            diagnostics = {key: record[key] for key in ("response_repair", "unanswered_question_parts", "timings_ms",
                                                         "retry_trigger", "supplemental_outcome") if key in record}
        else:
            answer = body
        searches = [trace for trace in self.searches if trace.get("stage") != "probe"]
        candidates = {chunk for trace in searches for field in ("lexical_ids", "vector_ids", "evidence_ids")
                      for chunk in trace[field]}
        probes = {chunk for trace in self.searches if trace.get("stage") == "probe"
                  for chunk in trace["evidence_ids"]}
        cited = {item["id"] for item in answer.get("citations", [])}
        contexts = [{
            "chunk_id": key, "project_id": self.project_keys[item["project_id"]], "cited": key in cited,
            "text": item["text"], "container_id": self.source_containers.get(item["source_id"]),
            "record_ids": self.chunk_anchors.get(key, []),
        } for key, item in self.observed.context.items()]
        result = {
            "answer": answer, "failure": failure, "native_no_scope": None, "run_id": run_id,
            "model_tasks": list(self.observed.tasks), "retrieved_contexts": contexts,
            "retrieval_candidate_record_ids": _anchors(self.chunk_anchors, candidates),
            "project_probe_record_ids": _anchors(self.chunk_anchors, probes),
            "focus_context_record_ids": _anchors(self.chunk_anchors, self.observed.focus),
            "model_context_record_ids": _anchors(self.chunk_anchors, self.observed.context),
            "cited_record_ids": _anchors(self.chunk_anchors, cited),
            "routed_projects": sorted({self.project_keys[key] for trace in searches for key in trace["project_ids"]}),
            "retrieval_degraded": any(trace["degraded"] for trace in self.searches) if self.searches else None,
            "reranked": any(trace["reranked"] for trace in self.searches) if self.searches else None,
            "latency_ms": latency,
            **diagnostics,
        }
        if result["reranked"] and (device := getattr(self.qa.retriever.reranker, "device", None)):
            result["reranker_device"] = device
        if answer_parts:
            result["answer_parts"] = [
                {**part, "record_ids": _anchors(self.chunk_anchors, part["citation_ids"])} for part in answer_parts
            ]
        if searches:
            result["retrieval_stages"] = {**retrieval_stage_records(searches, self.chunk_anchors),
                                          "answer_context": result["model_context_record_ids"]}
        if first_failure is not None:
            result.update(first_failure=first_failure, provider_retry_count=provider_retries,
                          provider_recovered=failure is None)
        if group:
            while self.app.state.inbox.process_next():
                pass
            matches = _http(self.client.get("/api/v1/inbox?limit=100", headers=self._headers(actor_key)), 200)
            delivered = any(msg["kind"] == "answer" and msg["resource_path"] == f"/api/v1/runs/{run_id}"
                            for msg in matches)
            result.update(public_reply=public, workbench_delivery=delivered)
            self.group_runs[checkpoint["id"]] = result
        return result

    def _delivery(self, checkpoint):
        room = checkpoint.get("container_id")
        if room not in self.containers or self.containers[room]["kind"] != "chat":
            return {"status": "not_supported", "reason": "schedule_automation_unavailable"}
        matching = [row for row in self.checkpoints.values()
                    if row["kind"] == "qa" and row["container_id"] == room and row["actor_id"] == checkpoint["actor_id"]
                    and _dt(row) == _dt(checkpoint)]
        if len(matching) != 1 or room not in self.uploads:
            return {"status": "not_observed", "reason": "no_matching_group_question"}
        question, = matching
        run = self.group_runs.get(question["id"]) or self._ask(question, group=True)
        public = run["public_reply"]
        neutral = public == {"status": "private_delivery", "answer": GROUP_PRIVATE_NOTICE, "citations": []}
        return {"status": "observed", "question_checkpoint_id": question["id"],
                "public_reply": public, "neutral_notice": neutral,
                "workbench_recipient": checkpoint["actor_id"] if run["workbench_delivery"] else None,
                "group_run": run}

    def evaluate(self, checkpoint):
        self._advance(checkpoint)
        if checkpoint["kind"] == "write":
            return self._write(checkpoint)
        if checkpoint["kind"] == "delivery":
            return self._delivery(checkpoint)
        group = (checkpoint.get("category") == "group_sensitive_question"
                 and checkpoint.get("container_id") in self.uploads)
        return self.group_runs.get(checkpoint["id"]) or self._ask(checkpoint, group=group)
