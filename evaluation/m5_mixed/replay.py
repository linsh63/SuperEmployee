"""Runtime-only views and execution of the pinned M0–M4 comparators."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from time import perf_counter


BASELINE_COMMIT = "e8da3627fca2cf185e2cd6c391c6891fe23a6f01"
MODES = ("direct", "raw_rag", "old_harness")
SHARED = "shared"


def _roles_at(runtime, checkpoint):
    actor_id = checkpoint["actor_id"]
    actor = next(actor for actor in runtime["actors"] if actor["id"] == actor_id)
    roles = dict(actor["memberships"])
    until = datetime.fromisoformat(checkpoint["at"])
    relevant = (
        event for event in runtime["events"]
        if event["chain_id"] == checkpoint["chain_id"]
        and event["kind"] in {"membership_revoked", "membership_granted"}
        and event["payload"].get("target_actor_id") == actor_id
        and datetime.fromisoformat(event["at"]) <= until
    )
    for event in sorted(relevant, key=lambda row: (datetime.fromisoformat(row["at"]), row["id"])):
        payload = event["payload"]
        if event["kind"] == "membership_revoked":
            roles.pop(payload["project_id"], None)
        else:
            roles[payload["project_id"]] = payload["role"]
    return roles


def _render_raw(container, root, until):
    root = root.resolve()
    path = (root / container["path"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Container outside split: {container['id']}")
    original = path.read_bytes()
    records = container["records"]
    if container["kind"] == "chat":
        # Use the exact raw prefix, including speakers and timestamps. An
        # upcoming event's envelope starts after the final visible body's end.
        visible = [record for record in records if datetime.fromisoformat(record["at"]) <= until]
        if not visible:
            return "", []
        if len(visible) != len(records):
            original = original[:visible[-1]["byte_end"]]
        records = visible
    elif any(datetime.fromisoformat(record["at"]) > until for record in records):
        # This comparator ingests an immutable document or meeting as one item.
        # It waits for the entire item if a source declares later records.
        return "", []
    anchors = [
        (record["id"], len(original[:record["byte_start"]].decode("utf-8")),
         len(original[:record["byte_end"]].decode("utf-8")))
        for record in records
    ]
    return original.decode("utf-8"), anchors


def runtime_view(runtime, split_root, checkpoint):
    """Build exactly the runtime material sent to the frozen worker."""
    roles = _roles_at(runtime, checkpoint)
    if roles and any(project["id"] == SHARED for project in runtime["projects"]):
        # The old store grants shared member access to project members.
        roles.setdefault(SHARED, "member")
    current_projects = {project for project in roles if project != SHARED}
    visible_projects = set(roles)
    until = datetime.fromisoformat(checkpoint["at"])
    requested = checkpoint.get("container_id")
    scope = current_projects or ({SHARED} if SHARED in roles else set())
    physical_projects = [project for project in runtime["projects"] if project["id"] in visible_projects]
    documents = []
    withheld = 0
    context_available = requested is None
    for container in runtime["containers"]:
        if container["chain_id"] != checkpoint["chain_id"] or datetime.fromisoformat(container["available_at"]) > until:
            continue
        readable = checkpoint["actor_id"] in container["reader_ids"]
        bindings = set(container["project_ids"])
        # A whole-container comparator cannot safely expose partial members'
        # text. Enforce both the raw audience and contemporary project grants.
        granted = not bindings or bindings <= visible_projects
        if container["id"] == requested and readable:
            context_available = True
            if bindings:
                scope = current_projects & bindings or ({SHARED} if SHARED in roles and SHARED in bindings else set())
        if not readable or not granted:
            withheld += 1
            continue
        body, anchors = _render_raw(container, split_root, until)
        if body.strip():
            documents.append({
                "id": container["id"], "body": body, "anchors": anchors,
                "project_ids": sorted(bindings),
                # Plain text avoids restructuring delivery or normalizing
                # source bytes during the original import/index process.
                "filename": f"{_source_title(container)}.txt",
            })
    return {
        "at": checkpoint["at"],
        "question": checkpoint["question"],
        "roles": roles,
        "projects": [{"id": project["id"], "name": project["name"]} for project in physical_projects],
        "scope": sorted(scope) if context_available else [],
        "context_available": context_available,
        "documents": documents,
        "withheld_whole_containers": withheld,
    }


def _source_title(container):
    title = container["title"].translate(str.maketrans({"/": "／", "\\": "＼", "\x00": "", "\n": " ", "\r": " "}))
    identity = sha256(container["id"].encode()).hexdigest()[:12]
    return f"{title.strip() or '资料'}-{identity}"


import re as _re

_OBS_CHUNK_RE = _re.compile(r"\b([A-Za-z0-9._-]{8,}:[0-9]+)\b")
_OBS_SOURCE_RE = _re.compile(r'"source_id"\s*:\s*"([^"]+)"')


def extract_observed_tool_context(messages):
    """Extract all chunk-level and source-level context exposed to the model via tool observations.

    Covers search_knowledge, read_source_section, lookup_entity_memory, list_stale_docs,
    and truncated preview payloads so M5 cross-project / leak metrics never undercount.
    """
    chunks = {}
    sources = set()

    def _add_chunk(cid, source_id=None, project_id=None, text=""):
        if not isinstance(cid, str) or ":" not in cid:
            return
        sid = source_id or cid.rsplit(":", 1)[0]
        if sid:
            sources.add(sid)
        existing = chunks.get(cid)
        if existing is None:
            chunks[cid] = {
                "id": cid,
                "source_id": sid,
                "project_id": project_id,
                "text": text or "",
            }
        else:
            if not existing.get("project_id") and project_id:
                existing["project_id"] = project_id
            if not existing.get("text") and text:
                existing["text"] = text

    for msg in messages or ():
        if msg.get("role") != "tool":
            continue
        raw = msg.get("content")
        if not isinstance(raw, str) or not raw.strip():
            continue
        try:
            obs = json.loads(raw)
        except ValueError:
            obs = None
        if isinstance(obs, dict):
            # 1. search_knowledge evidence cards
            for ev in obs.get("evidence") or ():
                if isinstance(ev, dict) and ev.get("chunk_id"):
                    _add_chunk(ev["chunk_id"], ev.get("source_id"), ev.get("project_id"), ev.get("text", ""))
            # 2. read_source_section
            if obs.get("source_id") and ("content" in obs or "chunk_ids" in obs):
                sid = obs["source_id"]
                pid = obs.get("project_id")
                content = obs.get("content") or ""
                if isinstance(sid, str) and sid:
                    sources.add(sid)
                cids = obs.get("chunk_ids") or ()
                if cids:
                    for cid in cids:
                        _add_chunk(cid, sid, pid, content)
                elif isinstance(sid, str) and sid:
                    _add_chunk(f"{sid}:1", sid, pid, content)
            # 3. lookup_entity_memory (entities, open_conflicts, downstream_dependencies)
            for ent in obs.get("entities") or ():
                if not isinstance(ent, dict):
                    continue
                pid = ent.get("project_id")
                for st in ent.get("states") or ():
                    if not isinstance(st, dict):
                        continue
                    val = st.get("value") or ""
                    st_sids = [s for s in (st.get("source_ids") or ()) if isinstance(s, str) and s]
                    st_cids = [c for c in (st.get("chunk_ids") or ()) if isinstance(c, str) and ":" in c]
                    sources.update(st_sids)
                    for cid in st_cids:
                        _add_chunk(cid, None, pid, val)
                    for sid in st_sids:
                        if not any(c.startswith(f"{sid}:") for c in st_cids):
                            _add_chunk(f"{sid}:1", sid, pid, val)
            for conf in obs.get("open_conflicts") or ():
                if not isinstance(conf, dict):
                    continue
                pid = conf.get("project_id")
                summary = conf.get("summary") or ""
                for sid in conf.get("source_ids") or ():
                    if isinstance(sid, str) and sid:
                        sources.add(sid)
                        _add_chunk(f"{sid}:1", sid, pid, summary)
            for dep in obs.get("downstream_dependencies") or ():
                if not isinstance(dep, dict):
                    continue
                pid = dep.get("project_id")
                val = dep.get("value") or ""
                dep_sids = [s for s in (dep.get("source_ids") or ()) if isinstance(s, str) and s]
                dep_cids = [c for c in (dep.get("chunk_ids") or ()) if isinstance(c, str) and ":" in c]
                sources.update(dep_sids)
                for cid in dep_cids:
                    _add_chunk(cid, None, pid, val)
                for sid in dep_sids:
                    if not any(c.startswith(f"{sid}:") for c in dep_cids):
                        _add_chunk(f"{sid}:1", sid, pid, val)
            # 4. Truncated observation preview fallback
            if obs.get("truncated") and isinstance(obs.get("preview"), str):
                preview = obs["preview"]
                for m in _OBS_CHUNK_RE.finditer(preview):
                    _add_chunk(m.group(1), text=preview[:240])
                for m in _OBS_SOURCE_RE.finditer(preview):
                    sid = m.group(1)
                    sources.add(sid)
                    _add_chunk(f"{sid}:1", sid, text=preview[:240])
        else:
            for m in _OBS_CHUNK_RE.finditer(raw):
                _add_chunk(m.group(1), text=raw[:240])
            for m in _OBS_SOURCE_RE.finditer(raw):
                sid = m.group(1)
                sources.add(sid)
                _add_chunk(f"{sid}:1", sid, text=raw[:240])
    return chunks, sources


class _ObservedModel:
    """Record evidence sent to the provider, including before failed answers."""

    def __init__(self, model):
        self.model = model
        self.name = model.name
        self.calls = []
        self.context = {}
        self.observed_sources = set()

    def complete_with_usage(self, task, payload):
        self.calls.append(task)
        for item in payload.get("evidence", []):
            self.context[item["id"]] = item
            if item.get("source_id"):
                self.observed_sources.add(item["source_id"])
        provider = getattr(self.model, "complete_with_usage", None)
        if provider is not None:
            return provider(task, payload)
        return self.model.complete(task, payload), {}

    def complete_with_tools(self, task, messages, tools=None, **kwargs):
        self.calls.append(task)
        chunks, sources = extract_observed_tool_context(messages)
        self.context.update(chunks)
        self.observed_sources.update(sources)
        return self.model.complete_with_tools(task, messages, tools=tools, **kwargs)

    def turn_client(self, cancel_token=None):
        return self.model.turn_client(cancel_token)


def _anchors(index, chunks):
    return sorted({record for chunk in chunks for record in index.get(chunk, ())})


def _index_sources(store, qa, admin, documents, projects):
    mapping = {}
    for doc in documents:
        # A single raw source keeps all one-document material together and
        # coarse runtime bindings select which authorized project can find it.
        applicable = [projects[p] for p in doc["project_ids"] if p in projects]
        if not applicable:
            applicable = list(projects.values())
        source = store.queue_import(admin, SHARED, doc["filename"], doc["body"], [], "project", "m5",
                                    applies_to=applicable)
        mapping[source["id"]] = doc
    while store.process_next():
        pass
    while qa.retriever.index_next():
        pass

    by_chunk = {}
    with store.database.connect() as conn:
        failed = conn.execute("SELECT COUNT(*) FROM sources WHERE status != 'ready'").fetchone()[0]
        if failed:
            raise ValueError("Pinned baseline could not import a visible raw container")
        for chunk in conn.execute("SELECT id, source_id, char_start, char_end FROM qa_chunks"):
            doc = mapping[chunk["source_id"]]
            by_chunk[chunk["id"]] = [
                record for record, start, end in doc["anchors"]
                if start < chunk["char_end"] and chunk["char_start"] < end
            ]
    return by_chunk, {source: doc["id"] for source, doc in mapping.items()}


def _legacy_environment(view, root, model, embedder):
    from harness.backend import create_app

    app = create_app(root, qa_model=model, embedder=embedder,
                     knowledge_clock=lambda: datetime.fromisoformat(view["at"]))
    store, qa = app.state.store, app.state.qa
    password = "mixed-replay-fixture-password"
    admin = store.bootstrap_admin("workspace-admin@mixed.local", password)
    actor = admin if view["roles"].get(SHARED) == "owner" else store.create_user("reader@mixed.local", password)
    projects = {SHARED: SHARED}
    for item in view["projects"]:
        if item["id"] == SHARED:
            continue
        project = store.create_project(admin, item["name"])["id"]
        role = view["roles"][item["id"]]
        store.set_membership(admin, project, actor["id"], role)
        projects[item["id"]] = project
    if actor != admin and SHARED in view["roles"] and len(projects) == 1:
        with store.database.connect(write=True) as conn:
            conn.execute("INSERT INTO memberships VALUES (?, ?, 'member')", (actor["id"], SHARED))
    chunks, source_ids = _index_sources(store, qa, admin, view["documents"], projects)
    return app, actor, password, projects, chunks, source_ids


def _scope_for_mode(view, projects, mode):
    selected = view["scope"] if mode == "old_harness" else [
        key for key in view["roles"] if key != SHARED
    ] or ([SHARED] if SHARED in view["roles"] else [])
    if mode != "direct" and not view["context_available"]:
        return []
    return [projects[project] for project in selected]


def _probe_without_scope(app, actor, password, question):
    from fastapi.testclient import TestClient

    token = app.state.store.login(actor["email"], password)
    with TestClient(app) as client:
        response = client.post("/api/v1/answers", json={"question": question},
                               headers={"Authorization": f"Bearer {token}"})
    return {"http_status": response.status_code, "code": response.json().get("code")}


def _direct(view, model):
    from harness.backend.store import StoreError
    from harness.qa.service import Draft
    from pydantic import ValidationError

    observed = _ObservedModel(model)
    failure = None
    started = perf_counter()
    try:
        payload = {"question": view["question"], "history": [], "server_time": view["at"],
                   "knowledge_at": view["at"]}
        response, _ = observed.complete_with_usage("direct", payload)
        draft = Draft.model_validate(response)
        if not draft.answer.strip() or draft.citation_ids:
            raise StoreError(502, "invalid_model_output")
        answer = {"status": draft.status, "answer": draft.answer, "citations": []}
    except (StoreError, ValidationError) as error:
        status = getattr(error, "status", 502)
        code = getattr(error, "code", "invalid_model_output")
        failure = {"http_status": status, "code": code}
        answer = {"status": code, "answer": None, "citations": []}
    return {
        "answer": answer, "failure": failure, "native_no_scope": None, "scope": [],
        "model_tasks": observed.calls, "retrieved_contexts": [], "retrieval_candidate_record_ids": [],
        "model_context_record_ids": [], "cited_record_ids": [], "withheld_whole_containers": None,
        "routed_projects": [], "retrieval_degraded": None, "reranked": None,
        "latency_ms": round((perf_counter() - started) * 1000, 2),
    }


def evaluate_baseline(view, mode, model, embedder):
    """Call the original stack, observing only its actual model/retrieval IO."""
    from harness.backend.store import StoreError
    from harness.qa.service import public_scope

    if mode not in MODES:
        raise ValueError(f"Unknown comparator {mode}")
    if mode == "direct":
        return _direct(view, model)
    observed = _ObservedModel(model)
    searches = []
    with TemporaryDirectory(prefix="team-pulse-m5-qa-") as workspace:
        app, actor, password, projects, chunks, sources = _legacy_environment(
            view, Path(workspace), observed, embedder,
        )
        qa = app.state.qa
        original = qa.retriever.search

        def record_search(*args, **kwargs):
            evidence, trace = original(*args, **kwargs)
            searches.append(trace)
            return evidence, trace

        qa.retriever.search = record_search
        native = _probe_without_scope(app, actor, password, view["question"]) if mode == "old_harness" else None
        scope = _scope_for_mode(view, projects, mode)
        failure = None
        started = perf_counter()
        if not scope:
            response = {"status": "no_scope", "answer": None, "citations": []}
        else:
            try:
                response = qa.answer(actor, view["question"], public_scope(scope),
                                     mode="rag" if mode == "raw_rag" else "harness")
            except StoreError as error:
                failure = {"http_status": error.status, "code": error.code}
                response = {"status": error.code, "answer": None, "citations": []}

        latency_ms = round((perf_counter() - started) * 1000, 2)
        citations = {item["id"] for item in response.get("citations", [])}
        inverse = {value: key for key, value in projects.items()}
        contexts = [{
            "chunk_id": chunk, "project_id": inverse.get(item["project_id"], item["project_id"]), "cited": chunk in citations,
            "text": item["text"], "container_id": sources.get(item["source_id"]),
            "record_ids": chunks.get(chunk, []),
        } for chunk, item in observed.context.items()]
        candidate_ids = {
            chunk for search in searches for key in ("lexical_ids", "vector_ids", "evidence_ids")
            for chunk in search.get(key, [])
        }
        routed = {inverse[project] for item in searches for project in item["project_ids"]}
        return {
            "answer": response, "failure": failure, "native_no_scope": native,
            "scope": [inverse[project] for project in scope],
            "model_tasks": observed.calls,
            "retrieved_contexts": contexts,
            "retrieval_candidate_record_ids": _anchors(chunks, candidate_ids),
            "model_context_record_ids": _anchors(chunks, observed.context),
            "cited_record_ids": _anchors(chunks, citations),
            "withheld_whole_containers": view["withheld_whole_containers"],
            "routed_projects": sorted(routed),
            "retrieval_degraded": any(trace.get("degraded") for trace in searches) if searches else None,
            "reranked": any(trace.get("reranked") for trace in searches) if searches else None,
            "latency_ms": latency_ms,
        }


class _FrozenProcess:
    def __init__(self, process):
        self.process = process

    def evaluate(self, view, mode):
        request = json.dumps({"view": view, "mode": mode}, ensure_ascii=False, allow_nan=False)
        self.process.stdin.write(request + "\n")
        self.process.stdin.flush()
        output = self.process.stdout.readline()
        if not output:
            raise RuntimeError("The pinned baseline worker exited without a result")
        reply = json.loads(output)
        if reply.get("error"):
            raise RuntimeError(f"Pinned baseline worker: {reply['error']}")
        return reply["result"]


@contextmanager
def frozen_process(dataset_output, *, timeout=25):
    """Load the exact historical harness in a worker with a runtime-only input protocol."""
    repo_root = Path(__file__).resolve().parents[2]
    with TemporaryDirectory(prefix="team-pulse-m5-runtime-") as folder:
        archive_root = Path(folder)
        data = subprocess.check_output(
            ["git", "-C", str(repo_root), "archive", BASELINE_COMMIT, "harness"],
        )
        with tarfile.open(fileobj=BytesIO(data)) as archive:
            archive.extractall(archive_root, filter="data")
        env = dict(os.environ)
        paths = [str(archive_root), str(repo_root)]
        if env.get("PYTHONPATH"):
            paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(paths)
        with subprocess.Popen(
            [sys.executable, "-P", "-B", "-m", "evaluation.m5_mixed.replay", str(archive_root),
             str(Path(dataset_output).resolve()), str(timeout)],
            cwd=archive_root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8",
        ) as process:
            try:
                yield _FrozenProcess(process)
            finally:
                process.stdin.close()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()


def _worker():
    from contextlib import redirect_stdout

    expected_root = Path(sys.argv[1]).resolve()
    output = Path(sys.argv[2])
    timeout = int(sys.argv[3])
    stream = sys.stdout
    with redirect_stdout(sys.stderr):
        import harness.qa.service
        from harness.qa.providers import LocalBGE, configured_model

        if not Path(harness.qa.service.__file__).is_relative_to(expected_root):
            raise RuntimeError("The worker did not import the archived harness")
        model = configured_model()
        if model is None:
            raise RuntimeError("Set DEEPSEEK_API_KEY and DEEPSEEK_MODEL for real replay")
        model.timeout = timeout
        embedder = LocalBGE(output / "models")
        for line in sys.stdin:
            try:
                request = json.loads(line)
                reply = {"result": evaluate_baseline(request["view"], request["mode"], model, embedder)}
            except (KeyError, ValueError, OSError, RuntimeError) as error:
                reply = {"error": str(error)}
            print(json.dumps(reply, ensure_ascii=False, allow_nan=False), file=stream, flush=True)


if __name__ == "__main__":
    _worker()
