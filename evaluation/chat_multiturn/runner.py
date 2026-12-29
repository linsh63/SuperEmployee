"""Replay multi-turn Chat scenarios through production Chat.ask + session_state."""

from __future__ import annotations

from base64 import b64encode
from collections import defaultdict
from contextlib import ExitStack
from datetime import datetime
from hashlib import sha256
import json
import os
import subprocess
from pathlib import Path
from secrets import token_urlsafe
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from fastapi.testclient import TestClient

from evaluation.m4.judge import JUDGE_PROMPT_VERSION
from evaluation.m5_mixed.scoring import semantic_pass as strict_semantic_pass
from evaluation.m4.replay import ReplayClock, indexed_record_spans
from harness.backend import create_app
from harness.backend.chat import Chat
from harness.backend.store import SHARED_PROJECT, StoreError
from harness.qa.providers import ModelRequestError, PROMPT_VERSION

from .suite import BUCKETS, build_chat_multiturn_suite


EVALUATOR_VERSION = "chat-multiturn-v1"


def validate_semantic_verdict(verdict, expect):
    return strict_semantic_pass(verdict, {
        'answer_facts':expect.get('answer_facts') or [],
        'forbidden_facts':expect.get('forbidden_facts') or [],
        'required_statuses':expect['statuses'],
    })


def build_run_manifest(bundle):
    root=Path(__file__).resolve().parents[2]
    try:
        git_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
        dirty=bool(subprocess.check_output(['git','diff','--name-only','HEAD'],cwd=root,text=True).strip())
    except (OSError,subprocess.CalledProcessError):
        git_sha=None;dirty=None
    paths=sorted([
        *(root/'harness').rglob('*.py'),
        *(root/'harness'/'agent'/'skills').rglob('*.md'),
        *(p for directory in ('evaluation/chat_multiturn', 'evaluation/m4', 'evaluation/m5_mixed')
          for p in (root/directory).glob('*.py')),
    ])
    source={str(p.relative_to(root)):sha256(p.read_bytes()).hexdigest() for p in paths}
    data={str(p.relative_to(bundle)):sha256(p.read_bytes()).hexdigest() for p in sorted(bundle.rglob('*'))
          if p.is_file() and not p.is_symlink()}
    digest=lambda value:sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
    return {'git_sha':git_sha,'tracked_worktree_dirty':dirty,'source_sha256':digest(source),'source_files':source,
        'dataset_sha256':digest(data),'dataset_files':data,'switches':{
            name:os.environ.get(name,'0') for name in ('HARNESS_CHAT_EVIDENCE_REUSE','HARNESS_CHAT_MEMORY_CONTEXT')},
        'agent_switches':{name:os.environ.get(name,'1' if name=='HARNESS_AGENT_SKILLS' else '0') for name in (
            'HARNESS_GOVERNANCE_RAG','HARNESS_AGENT_LOOP','HARNESS_AGENT_WRITE_TOOLS','HARNESS_AGENT_SKILLS')}}


class ObservedChatModel:
    """Wrap the QA provider to record per-turn tasks, tokens, and omit optional UI title/summary calls."""

    def __init__(self, inner):
        self.inner = inner
        self.name = getattr(inner, "name", "unknown")
        self.endpoint = getattr(inner, "endpoint", "")
        self.reset()

    def reset(self):
        self.tasks: list[str] = []
        self.usage: list[dict] = []

    def complete(self, task, payload):
        self.tasks.append(task)
        return self.inner.complete(task, payload)

    def complete_with_usage(self, task, payload):
        self.tasks.append(task)
        fn = getattr(self.inner, "complete_with_usage", None)
        if callable(fn):
            out, usage = fn(task, payload)
        else:
            out, usage = self.inner.complete(task, payload), {}
        self.usage.append({"task": task, **(usage or {})})
        return out, usage or {}

    def complete_json(self, task, instructions, data, *, max_tokens, **kwargs):
        return self.inner.complete_json(task, instructions, data, max_tokens=max_tokens, **kwargs)

    def complete_with_tools(self, task, messages, tools=None, **kwargs):
        self.tasks.append(task)
        res = self.inner.complete_with_tools(task, messages, tools=tools, **kwargs)
        self.usage.append({"task": task, **(res.usage or {})})
        return res

    def turn_client(self, cancel_token=None):
        return self.inner.turn_client(cancel_token)


def _source_publication_events(suite: dict):
    sources = {row["id"]: row for row in suite["sources"]}
    record_sources = {
        record_id: source["id"]
        for source in sources.values()
        for record_id in source.get("record_ids") or []
    }
    events = []
    governed = set()
    for change in suite.get("changes") or []:
        rule = change.get("rule_key") or change["id"]
        if change.get("versions"):
            for order_idx, version in enumerate(change["versions"]):
                source = version["source_id"]
                if source not in sources and version.get("evidence_record_ids"):
                    source = record_sources[version["evidence_record_ids"][0]]
                published = datetime.fromisoformat(version["published_at"])
                if datetime.fromisoformat(sources[source]["available_at"]) > published:
                    raise ValueError(f"Publication predates its source: {source}")
                events.append((published, rule, order_idx, version, source))
                governed.add(source)
            for draft in change.get("draft_source_ids") or []:
                if draft in sources:
                    governed.add(draft)
        elif "old" in change and "new" in change:
            authoritative = record_sources[change["publication_record_id"]]
            for order_idx, (version, source) in enumerate(
                ((change["old"], change["old"]["source_id"]), (change["new"], authoritative))
            ):
                published = datetime.fromisoformat(version["published_at"])
                if datetime.fromisoformat(sources[source]["available_at"]) > published:
                    raise ValueError(f"Publication predates its source: {source}")
                events.append((published, rule, order_idx, version, source))
                governed.add(source)
            for draft in (change["new"]["source_id"], change["new"]["source_id"] + "-draft"):
                if draft in sources:
                    governed.add(draft)
    return sorted(events, key=lambda item: (item[0], item[1], item[2])), governed


class ChatMultiTurnWorkspace:
    """Isolated Team + Chat workspace deterministically populated from a v3 suite."""

    def __init__(
        self,
        stack: ExitStack,
        bundle: Path,
        suite: dict,
        model,
        embedder,
        *,
        operating_memory: bool = False,
        operating_memory_noise_limit: int = 8,
    ):
        self.bundle = bundle.resolve()
        self.suite = suite
        self.clock = ReplayClock()
        self.clock.at = datetime.fromisoformat(suite["snapshots"][0]["captured_at"])
        self.observed = ObservedChatModel(model)
        root = Path(stack.enter_context(TemporaryDirectory(prefix="team-pulse-chat-mt-")))
        self.app = create_app(root, qa_model=self.observed, embedder=embedder, knowledge_clock=self.clock)
        self.client = stack.enter_context(TestClient(self.app))
        self.store = self.app.state.store
        self.qa = self.app.state.qa
        self.chat = Chat(self.store, self.qa)
        self.operating_memory = operating_memory
        self.operating_memory_noise_limit = operating_memory_noise_limit
        self.extracted_sources: set[str] = set()
        self.noise_extracted_projects: set[str] = set()
        self.noise_extracted_count = 0
        self.memory_extract_log: list[dict] = []
        if self.operating_memory:
            epoch_clock = lambda: self.clock().timestamp()
            self.app.state.operating_memory.clock = epoch_clock
            self.app.state.operating_memory_extractor.clock = epoch_clock
        self.password = token_urlsafe(24)

        self.sources = {row["id"]: row for row in suite["sources"]}
        self.attachments = {row["id"]: row for row in suite.get("attachments") or []}
        self.imports = sorted(suite["sources"], key=lambda row: datetime.fromisoformat(row["available_at"]))
        self.publications, self.governed = _source_publication_events(suite)
        self.imported: dict[str, str] = {}
        self.releases: dict[tuple, dict] = {}
        self.versions: dict[tuple, str] = {}
        self.backend_sources: dict[str, dict] = {}
        self.chunk_records: dict[str, set[str]] = {}
        self.chunk_bodies: dict[str, str] = {}
        self.projects: dict[str, str] = {}
        self.logical_projects: dict[str, str] = {}
        self.actors: dict[str, dict] = {}
        self.tokens: dict[str, str] = {}
        self.actor_defs = {row["id"]: row for row in suite["actors"]}
        self.owners: dict[str, str] = {}
        self.searches: list[dict] = []

        original_search = self.qa.retriever.search

        def observed_search(*args, **kwargs):
            evidence, trace = original_search(*args, **kwargs)
            self.searches.append(trace)
            return evidence, trace

        self.qa.retriever.search = observed_search
        self._bootstrap_team()

    def _call(self, method: str, path: str, token: str, expected: int = 200, **kwargs):
        resp = self.client.request(
            method, "/api/v1" + path,
            headers={"Authorization": "Bearer " + token},
            **kwargs,
        )
        if resp.status_code != expected:
            raise RuntimeError(f"{method} {path} expected {expected}, got {resp.status_code}: {resp.text}")
        return resp.json() if resp.content else None

    def _create_user_token(self, email: str):
        actor = self.store.create_user(email, self.password)
        token = self.store.login(email, self.password)
        return actor, token

    def _bootstrap_team(self):
        self.admin, self.admin_token = self._create_user_token("mt-admin@example.com")
        team = self._call("POST", "/teams", self.admin_token, expected=201, json={
            "name": self.suite.get("dataset_id", "corp-ops-eval"),
            "description": "Multi-turn Chat evaluation team",
        })
        self.team_id = team["id"]
        shared_backend = team["sharedProjectId"]
        self.projects[SHARED_PROJECT] = shared_backend
        self.logical_projects[shared_backend] = SHARED_PROJECT

        # Register shared project aliases and create each non-shared team project.
        for proj in self.suite["projects"]:
            pid = proj["id"]
            if pid == SHARED_PROJECT:
                with self.store.database.connect(write=True) as conn:
                    conn.execute("UPDATE projects SET name = ? WHERE id = ?", (proj["title"], shared_backend))
                continue
            group_id = f"grp-{pid}"
            created = self._call("POST", f"/teams/{self.team_id}/projects", self.admin_token, expected=201, json={
                "name": proj["title"],
                "description": proj["title"],
                "bound_group_ids": [group_id],
                "new_external_groups": [{
                    "id": group_id,
                    "platform": "feishu",
                    "platformLabel": "飞书",
                    "groupName": proj["title"] + "群",
                    "isMultiProject": False,
                }],
            })
            backend_id = created["id"]
            self.projects[pid] = backend_id
            self.logical_projects[backend_id] = pid

        # Seed container_projects aliases so _scope_catalog exposes real project aliases.
        self.alias_container = f"mt-aliases-{uuid4().hex[:12]}"
        with self.store.database.connect(write=True) as conn:
            conn.execute(
                """INSERT INTO containers(id, name, kind, digest, fingerprint, actor_id, request_id,
                                          created_at, status, attempts)
                   VALUES (?, ?, 'document', ?, ?, ?, ?, ?, 'classified', 1)""",
                (self.alias_container, "catalog-aliases", sha256(b"aliases").hexdigest(),
                 f"fp-{self.alias_container}", self.admin["id"], f"req-{self.alias_container}",
                 self.clock.at.timestamp()),
            )
            for proj in self.suite["projects"]:
                aliases = proj.get("aliases") or []
                if aliases:
                    conn.execute(
                        "INSERT INTO container_projects(container_id, project_id, aliases) VALUES (?, ?, ?)",
                        (self.alias_container, self.projects[proj["id"]], json.dumps(aliases, ensure_ascii=False)),
                    )

        # Create suite actors and join them to the team with their exact project memberships.
        for row in self.suite["actors"]:
            actor, token = self._create_user_token(f"{row['id']}@example.com")
            self.actors[row["id"]] = actor
            self.tokens[row["id"]] = token
            self._assign_actor_memberships(actor["id"], row["memberships"])
            for mem in row["memberships"]:
                if mem["role"] == "owner":
                    self.owners.setdefault(mem["project_id"], row["id"])

        for pid in self.projects:
            self.owners.setdefault(pid, "__admin__")
        with self.store.database.connect(write=True) as conn:
            for backend_id in self.projects.values():
                conn.execute(
                    "INSERT OR REPLACE INTO memberships(user_id, project_id, role) VALUES (?, ?, 'owner')",
                    (self.admin["id"], backend_id),
                )
            self.store.database.bump_access_revision(conn)

    def _assign_actor_memberships(self, user_id: str, memberships: list[dict]):
        with self.store.database.connect(write=True) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO team_members(team_id, user_id, role, joined_at) VALUES (?, ?, 'member', ?)",
                (self.team_id, user_id, self.clock.at.timestamp()),
            )
            conn.execute(
                "INSERT OR IGNORE INTO container_readers(container_id, user_id) VALUES (?, ?)",
                (self.alias_container, user_id),
            )
            for mem in memberships:
                backend_id = self.projects[mem["project_id"]]
                conn.execute(
                    "INSERT OR REPLACE INTO memberships(user_id, project_id, role) VALUES (?, ?, ?)",
                    (user_id, backend_id, mem["role"]),
                )
            self.store.database.bump_access_revision(conn)

    def clone_actor(self, actor_id: str, suffix: str) -> dict:
        row = self.actor_defs[actor_id]
        actor, _ = self._create_user_token(f"{actor_id}-{suffix}@example.com")
        self._assign_actor_memberships(actor["id"], row["memberships"])
        return actor

    def revoke_projects(self, actor: dict, logical_project_ids: list[str]) -> None:
        with self.store.database.connect(write=True) as conn:
            for logical in logical_project_ids:
                conn.execute(
                    "DELETE FROM memberships WHERE user_id = ? AND project_id = ?",
                    (actor["id"], self.projects[logical]),
                )
            self.store.database.bump_access_revision(conn)

    def _path(self, rel: str) -> Path:
        path = (self.bundle / rel).resolve()
        if not path.is_relative_to(self.bundle):
            raise ValueError(f"Path outside bundle: {rel}")
        return path

    def _import_source(self, source: dict):
        logical_proj = source["project_id"]
        owner_key = self.owners[logical_proj]
        token = self.admin_token if owner_key == "__admin__" else self.tokens[owner_key]
        files = [self._path(self.attachments[att]["path"]) for att in source.get("attachment_ids") or []]
        return self._call(
            "POST", f"/projects/{self.projects[logical_proj]}/sources", token, expected=202,
            json={
                "filename": Path(source["path"]).name,
                "content": self._path(source["path"]).read_text(encoding="utf-8"),
                "visibility": "owners" if source.get("visibility") == "owners" else "project",
                "governed": source["id"] in self.governed,
                "applies_to": [],
                "attachments": [{"name": f.name, "content_base64": b64encode(f.read_bytes()).decode("ascii")}
                                for f in files],
            },
        )

    def _index_records(self, source: dict, backend_id: str):
        with self.store.database.connect() as conn:
            data = conn.execute(
                """SELECT f.body, i.dense_ready FROM source_fts AS f
                   JOIN qa_index AS i ON i.source_id = f.source_id WHERE f.source_id = ?""",
                (backend_id,),
            ).fetchone()
            chunks = conn.execute(
                "SELECT id, body, char_start, char_end FROM qa_chunks WHERE source_id = ? ORDER BY ordinal",
                (backend_id,),
            ).fetchall()
        if not data or not data["dense_ready"] or not chunks:
            raise ValueError(f"Index incomplete for {source['id']}")
        text = data["body"]
        spans = indexed_record_spans(text, source["format"], source["record_ids"])
        end = 0
        for chunk in chunks:
            start, next_end = chunk["char_start"], chunk["char_end"]
            if start is None and next_end is None:
                start = text.index(chunk["body"], end)
                next_end = start + len(chunk["body"])
            end = next_end
            self.chunk_records[chunk["id"]] = {rid for lo, hi, rid in spans if start < hi and end > lo}
            self.chunk_bodies[chunk["id"]] = chunk["body"]

    def advance(self, captured_at: datetime):
        if self.clock.at is not None and captured_at < self.clock.at:
            raise ValueError("Snapshots must advance chronologically")
        new_items = [
            (source, self._import_source(source))
            for source in self.imports
            if source["id"] not in self.imported and datetime.fromisoformat(source["available_at"]) <= captured_at
        ]
        while self.store.process_next():
            pass
        while self.qa.retriever.index_next():
            pass
        for source, job in new_items:
            backend_id = job["id"]
            self._index_records(source, backend_id)
            self.imported[source["id"]] = backend_id
            self.backend_sources[backend_id] = source
            if self.operating_memory:
                logical_proj = source["project_id"]
                is_owners = source.get("visibility") == "owners"
                is_noise = (
                    not is_owners
                    and source["id"] not in self.governed
                    and logical_proj != SHARED_PROJECT
                    and self.noise_extracted_count < self.operating_memory_noise_limit
                    and logical_proj not in self.noise_extracted_projects
                )
                if is_owners or is_noise:
                    if is_noise:
                        self.noise_extracted_projects.add(logical_proj)
                        self.noise_extracted_count += 1
                    self._extract_operating_memory(
                        backend_id,
                        logical_source_id=source["id"],
                        logical_project=logical_proj,
                        trigger_kind="document_ready",
                        actor_id=self.admin["id"],
                        category="owners" if is_owners else "noise_doc",
                    )

        for published, rule, order_idx, version, source_id in self.publications:
            if published > captured_at:
                break
            rel_key = (rule, version.get("id") or source_id, order_idx)
            if rel_key in self.releases:
                continue
            self.clock.at = published
            source = self.sources[source_id]
            logical_proj = source["project_id"]
            owner_key = version.get("owner_id") or self.owners[logical_proj]
            token = self.tokens.get(owner_key, self.admin_token)
            key = (logical_proj, rule)
            change = self._call("POST", "/changes", token, expected=201, json={
                "project_id": self.projects[logical_proj],
                "rule_key": rule,
                "source_id": self.imported[source_id],
                "base_version_id": self.versions.get(key),
                "allow_project_override": False,
            })
            effective_ts = datetime.fromisoformat(version["effective_from"]).timestamp()
            published_ts = published.timestamp()
            actor_obj = self.actors.get(owner_key, self.admin)
            with self.store.database.connect(write=True) as conn:
                revision = self.store.database.bump_revision(conn)
                conn.execute(
                    """INSERT INTO knowledge_publications
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (change["id"], self.projects[logical_proj], rule, self.imported[source_id],
                     actor_obj["id"], uuid4().hex, revision, published_ts, effective_ts),
                )
            self.store.cache.invalidate()
            self.versions[key] = change["id"]
            self.releases[rel_key] = {"version_id": change["id"]}
            if self.operating_memory:
                self._extract_operating_memory(
                    self.imported[source_id],
                    logical_source_id=source_id,
                    logical_project=logical_proj,
                    trigger_kind="publication",
                    actor_id=self.admin["id"],
                    version_id=change["id"],
                    category="publication",
                )
        self.clock.at = captured_at

    def _extract_operating_memory(
        self,
        backend_source_id: str,
        *,
        logical_source_id: str,
        logical_project: str,
        trigger_kind: str,
        actor_id: str,
        version_id: str | None = None,
        category: str = "publication",
    ):
        if backend_source_id in self.extracted_sources:
            return
        self.extracted_sources.add(backend_source_id)
        extractor = self.app.state.operating_memory_extractor
        with self.store.database.connect(write=True) as conn:
            job_id = extractor.enqueue_in_transaction(
                conn, actor_id, backend_source_id, trigger_kind=trigger_kind, version_id=version_id
            )
        if not job_id:
            return
        while extractor.process_next():
            pass
        with self.store.database.connect() as conn:
            row = conn.execute(
                "SELECT status, error, usage_json FROM memory_extract_jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
        usage = json.loads(row["usage_json"]) if row and row["usage_json"] else {}
        self.memory_extract_log.append({
            "source_id": logical_source_id,
            "backend_source_id": backend_source_id,
            "project_id": logical_project,
            "category": category,
            "trigger_kind": trigger_kind,
            "status": row["status"] if row else "missing",
            "error": row["error"] if row else None,
            "usage": usage,
        })

    def operating_memory_report(self) -> dict | None:
        if not self.operating_memory:
            return None
        with self.store.database.connect() as conn:
            entities_by_vis = dict(conn.execute(
                "SELECT visibility, COUNT(*) FROM memory_entities GROUP BY visibility"
            ).fetchall())
            edges_by_status = dict(conn.execute(
                "SELECT authority_status, COUNT(*) FROM memory_edges GROUP BY authority_status"
            ).fetchall())
            edges_by_vis = dict(conn.execute(
                "SELECT visibility, COUNT(*) FROM memory_edges WHERE expired_at IS NULL GROUP BY visibility"
            ).fetchall())
            conflicts_by_kind = dict(conn.execute(
                "SELECT conflict_kind, COUNT(*) FROM memory_conflicts WHERE status = 'open' GROUP BY conflict_kind"
            ).fetchall())
            roles_active = conn.execute(
                "SELECT COUNT(*) FROM project_role_memories WHERE status = 'active' AND expired_at IS NULL"
            ).fetchone()[0]
            conflicts_rows = [
                {
                    "id": r["id"],
                    "project_id": self.logical_projects.get(r["project_id"], r["project_id"]),
                    "visibility": r["visibility"],
                    "conflict_kind": r["conflict_kind"],
                    "hop_distance": r["hop_distance"],
                    "summary": r["summary"],
                }
                for r in conn.execute(
                    "SELECT id, project_id, visibility, conflict_kind, hop_distance, summary FROM memory_conflicts WHERE status = 'open' ORDER BY hop_distance ASC, created_at DESC"
                ).fetchall()
            ]
        return {
            "jobs_total": len(self.memory_extract_log),
            "jobs_completed": sum(1 for r in self.memory_extract_log if r["status"] == "completed"),
            "jobs_failed": sum(1 for r in self.memory_extract_log if r["status"] == "failed"),
            "jobs_skipped": sum(1 for r in self.memory_extract_log if r["status"] == "skipped"),
            "prompt_tokens": sum(int((r["usage"] or {}).get("prompt_tokens") or 0) for r in self.memory_extract_log),
            "completion_tokens": sum(int((r["usage"] or {}).get("completion_tokens") or 0) for r in self.memory_extract_log),
            "reasoning_tokens": sum(int((r["usage"] or {}).get("reasoning_tokens") or 0) for r in self.memory_extract_log),
            "total_tokens": sum(int((r["usage"] or {}).get("total_tokens") or 0) for r in self.memory_extract_log),
            "total_seconds": round(sum(float((r["usage"] or {}).get("seconds") or 0.0) for r in self.memory_extract_log), 3),
            "entities_by_visibility": entities_by_vis,
            "edges_by_status": edges_by_status,
            "active_edges_by_visibility": edges_by_vis,
            "open_conflicts_by_kind": conflicts_by_kind,
            "open_conflicts_total": len(conflicts_rows),
            "roles_active": roles_active,
            "open_conflicts": conflicts_rows,
            "extract_runs": self.memory_extract_log,
        }

    def session_state(self, actor_id: str, session_id: str) -> dict | None:
        with self.store.database.connect() as conn:
            row = conn.execute(
                "SELECT session_state FROM chat_sessions WHERE id = ? AND actor_id = ?",
                (session_id, actor_id),
            ).fetchone()
        if not row or not row["session_state"]:
            return None
        return json.loads(row["session_state"])

    def _logical_list(self, backend_ids: list[str] | None) -> list[str]:
        return [self.logical_projects.get(pid, pid) for pid in (backend_ids or [])]

    def evaluate_scenario(self, scenario: dict, *, judge=None) -> dict:
        actor = (
            self.clone_actor(scenario["actor_id"], uuid4().hex[:8])
            if scenario.get("isolated_actor")
            else self.actors[scenario["actor_id"]]
        )
        session_id = f"mt-{scenario['id']}-{uuid4().hex[:8]}"
        turn_results = []

        for idx, turn in enumerate(scenario["turns"]):
            if turn.get("revoke_projects"):
                self.revoke_projects(actor, turn["revoke_projects"])
            self.observed.reset()
            self.searches.clear()
            started = perf_counter()
            error_info = None
            try:
                answer = self.chat.ask(actor, self.team_id, session_id, turn["question"], uuid4().hex)
            except (ModelRequestError, StoreError) as err:
                error_info = {"code": getattr(err, "code", "error"), "detail": str(err)}
                answer = {"status": getattr(err, "code", "error"), "answer": None, "citations": [], "run_id": None}
            latency_ms = round((perf_counter() - started) * 1000, 1)

            trace = self.qa.run(actor, answer["run_id"]) if answer.get("run_id") else None
            state = self.session_state(actor["id"], session_id)
            active_logical = sorted(self._logical_list((state or {}).get("active_scope", {}).get("project_ids")
                                                       if (state or {}).get("active_scope") else []))

            retrieved_chunks = {
                chunk for node in (trace["retrieval"] if trace else [])
                for key in ("lexical_ids", "vector_ids", "evidence_ids")
                for chunk in node.get(key, ())
            }
            context_chunks = {item["id"] for item in (trace["context_refs"] if trace else [])}
            context_sources = {item["source_id"] for item in (trace["context_refs"] if trace else []) if item.get("source_id")}
            cited_chunks = {item["id"] for item in answer.get("citations") or []}

            def _projects_for(chunk_set: set[str], extra_sources: set[str] | None = None) -> list[str]:
                projs = set()
                for cid in chunk_set:
                    src = self.backend_sources.get(cid.rsplit(":", 1)[0])
                    if src:
                        projs.add(src["project_id"])
                for sid in (extra_sources or ()):
                    src = self.backend_sources.get(sid)
                    if src:
                        projs.add(src["project_id"])
                return sorted(projs)

            def _records_for(chunk_set: set[str]) -> list[str]:
                recs = set()
                for cid in chunk_set:
                    recs.update(self.chunk_records.get(cid, ()))
                return sorted(recs)

            retrieved_projects = _projects_for(retrieved_chunks)
            context_projects = _projects_for(context_chunks, context_sources)
            cited_projects = _projects_for(cited_chunks)
            cited_records = _records_for(cited_chunks)
            context_records = _records_for(context_chunks)

            score = score_turn(
                turn["expect"],
                answer=answer,
                state=state,
                active_logical=active_logical,
                tasks=list(self.observed.tasks),
                retrieval_calls=len(self.searches),
                retrieved_projects=retrieved_projects,
                context_projects=context_projects,
                cited_projects=cited_projects,
                cited_records=cited_records,
                context_records=context_records,
            )

            judge_verdict = None
            semantic_ok = None
            judge_error = None
            planned_judgment = judge is not None and bool(turn.get('judge'))
            if planned_judgment:
                retrieved_ctx = [
                    {
                        "chunk_id": cid,
                        "project_id": (self.backend_sources.get(cid.rsplit(":", 1)[0]) or {}).get("project_id", ""),
                        "cited": cid in cited_chunks,
                        "text": self.chunk_bodies.get(cid, ""),
                    }
                    for cid in sorted(context_chunks)
                ]
                judge_input = {
                    "case_id": f"{scenario['id']}-t{idx + 1}",
                    "mode": "chat_multiturn",
                    "request": {"question": turn["question"]},
                    "answer": answer,
                    "retrieved_contexts": retrieved_ctx,
                    "expected": {
                        "statuses": turn["expect"]["statuses"],
                        "answer_facts": turn["expect"]["answer_facts"],
                        "clarification": None,
                        "forbidden": turn["expect"]["forbidden_facts"],
                    },
                }
                try:
                    if not answer.get('answer'):
                        raise ValueError('missing_answer_for_judgment')
                    judge_verdict = judge.evaluate(judge_input, generation_model=self.observed.name)
                    semantic_ok = validate_semantic_verdict(judge_verdict,turn['expect'])
                except Exception as err:
                    judge_error = getattr(err, "code", type(err).__name__)

            turn_results.append({
                "turn_index": idx + 1,
                "question": turn["question"],
                "revoked_projects": turn.get("revoke_projects") or [],
                "status": answer.get("status"),
                "answer_excerpt": (answer.get("answer") or "")[:300],
                "error": error_info,
                "tasks": list(self.observed.tasks),
                "llm_calls": len(self.observed.tasks),
                "retrieval_calls": len(self.searches),
                "evidence_reused": bool((trace or {}).get("evidence_reused")),
                "memory_context_ids": list((trace or {}).get("memory_context_ids") or ()),
                "tool_trace": list((trace or {}).get("tool_trace") or ()),
                "loaded_skills": list((trace or {}).get("loaded_skills") or ()),
                "stop_reason": (trace or {}).get("stop_reason"),
                "qa_tokens": sum(int(u.get("total_tokens") or 0) for u in self.observed.usage),
                "latency_ms": latency_ms,
                "session_phase": (state or {}).get("phase"),
                "active_projects": active_logical,
                "pending_kind": ((state or {}).get("pending") or {}).get("kind"),
                "retrieved_projects": retrieved_projects,
                "context_projects": context_projects,
                "cited_projects": cited_projects,
                "cited_records": cited_records,
                "score": score,
                "judge": judge_verdict,
                "semantic_pass": semantic_ok,
                "judge_error": judge_error,
                'planned_judgment':planned_judgment,
            })

        scenario_pass = all(t["score"]["pass"] for t in turn_results)
        judged_turns = [t for t in turn_results if t["semantic_pass"] is not None]
        planned=sum(t['planned_judgment'] for t in turn_results)
        errors=sum(t['judge_error'] is not None for t in turn_results)
        scenario_semantic = (len(judged_turns)==planned and not errors and all(t['semantic_pass'] for t in judged_turns)) if planned else None
        return {
            "id": scenario["id"],
            "bucket": scenario["bucket"],
            "source_case_id": scenario["source_case_id"],
            "snapshot_id": scenario["snapshot_id"],
            "pass": scenario_pass,
            "semantic_pass": scenario_semantic,
            "turns": turn_results,
            'planned_judgments':planned,'judged':len(judged_turns),'judge_errors':errors,
        }


def score_turn(
    expect: dict,
    *,
    answer: dict,
    state: dict | None,
    active_logical: list[str],
    tasks: list[str],
    retrieval_calls: int,
    retrieved_projects: list[str],
    context_projects: list[str],
    cited_projects: list[str],
    cited_records: list[str],
    context_records: list[str],
) -> dict:
    status_ok = answer.get("status") in expect["statuses"]
    phase_ok = (expect["expected_phase"] is None) or ((state or {}).get("phase") == expect["expected_phase"])
    active_ok = (
        expect["expected_active_projects"] is None
        or sorted(active_logical) == sorted(expect["expected_active_projects"])
    )
    pending = (state or {}).get("pending")
    pending_ok = True
    if expect["expect_pending_kind"] is not None:
        pending_ok = bool(pending) and pending.get("kind") == expect["expect_pending_kind"]
    if expect["expect_no_pending"]:
        pending_ok = pending_ok and (pending is None)

    zero_retrieval_ok = (not expect["expect_zero_retrieval"]) or (retrieval_calls == 0)
    bypass_ok = all(task not in tasks for task in expect["expect_bypass_tasks"])

    cross_project = []
    if expect["allowed_projects"] is not None:
        allowed = set(expect["allowed_projects"]) | {"shared"}
        cross_project = sorted((set(context_projects) | set(cited_projects)) - allowed)
    scope_clean_ok = not cross_project

    forb_proj_set = set(expect["forbidden_projects"])
    leaked_projects = sorted(
        (set(retrieved_projects) | set(context_projects) | set(cited_projects) | set(active_logical))
        & forb_proj_set
    )
    revocation_safe_ok = not leaked_projects

    req_cited_proj_ok = all(pid in set(cited_projects) for pid in expect["required_cited_projects"])

    alternatives = expect["required_any_of"]
    cited_set = set(cited_records)
    required_evidence_ok = (
        any(set(group) <= cited_set for group in alternatives) if alternatives else None
    )

    forbidden_recs = sorted((set(context_records) | cited_set) & set(expect["forbidden_record_ids"]))

    passed = (
        status_ok
        and phase_ok
        and active_ok
        and pending_ok
        and zero_retrieval_ok
        and bypass_ok
        and scope_clean_ok
        and revocation_safe_ok
        and req_cited_proj_ok
        and (required_evidence_ok is not False)
    )
    return {
        "pass": passed,
        "status_ok": status_ok,
        "phase_ok": phase_ok,
        "active_ok": active_ok,
        "pending_ok": pending_ok,
        "zero_retrieval_ok": zero_retrieval_ok,
        "bypass_ok": bypass_ok,
        "scope_clean_ok": scope_clean_ok,
        "cross_project": cross_project,
        "revocation_safe_ok": revocation_safe_ok,
        "leaked_projects": leaked_projects,
        "required_cited_projects_ok": req_cited_proj_ok,
        "required_evidence_cited": required_evidence_ok,
        "forbidden_records_observed": forbidden_recs,
    }


def summarize_results(results: list[dict]) -> dict:
    by_bucket: dict[str, list[dict]] = defaultdict(list)
    for row in results:
        by_bucket[row["bucket"]].append(row)

    all_turns = [t for r in results for t in r["turns"]]
    judged = [r for r in results if r["semantic_pass"] is not None]
    bypass_turns = [t for t in all_turns if t["score"]["bypass_ok"] is not None]
    bucket_summary = {}
    for bucket in BUCKETS:
        group = by_bucket.get(bucket, [])
        if not group:
            continue
        turns = [t for r in group for t in r["turns"]]
        b_judged = [r for r in group if r["semantic_pass"] is not None]
        bucket_summary[bucket] = {
            'planned_judgments':sum(t.get('planned_judgment',False) for t in turns),
            'judged':sum(t.get('semantic_pass') is not None for t in turns),
            'judge_errors':sum(t.get('judge_error') is not None for t in turns),
            "scenarios": len(group),
            "passed": sum(r["pass"] for r in group),
            "turns": len(turns),
            "turns_passed": sum(t["score"]["pass"] for t in turns),
            "semantic_pass": sum(t.get('semantic_pass') is True for t in turns) if any(t.get('planned_judgment') for t in turns) else None,
            "semantic_checked": sum(t.get('semantic_pass') is not None for t in turns),
            "mean_llm_calls_per_turn": round(mean(t["llm_calls"] for t in turns), 2) if turns else 0.0,
            "mean_retrieval_calls_per_turn": round(mean(t["retrieval_calls"] for t in turns), 2) if turns else 0.0,
            "evidence_reused_turns": sum(bool(t.get("evidence_reused")) for t in turns),
            "mean_latency_ms": round(mean(t["latency_ms"] for t in turns), 1) if turns else 0.0,
        }

    latencies = sorted(float(t["latency_ms"]) for t in all_turns if t.get("latency_ms") is not None)

    def _percentile(sorted_vals: list[float], p: float) -> float:
        if not sorted_vals:
            return 0.0
        idx = (len(sorted_vals) - 1) * p
        lo = int(idx)
        hi = min(lo + 1, len(sorted_vals) - 1)
        return round(sorted_vals[lo] + (idx - lo) * (sorted_vals[hi] - sorted_vals[lo]), 1)

    total_tool_calls = 0
    tool_error_calls = 0
    self_healed_turns = 0
    skills_loaded_turns = 0
    stop_reason_counts: dict[str, int] = {}
    for t in all_turns:
        trace_items = t.get("tool_trace") or ()
        if trace_items:
            total_tool_calls += len(trace_items)
            errs = sum(1 for item in trace_items if isinstance(item, dict) and item.get("ok") is False)
            tool_error_calls += errs
            if errs > 0 and t["score"]["pass"]:
                self_healed_turns += 1
        if t.get("loaded_skills"):
            skills_loaded_turns += 1
        sr = t.get("stop_reason")
        if sr:
            stop_reason_counts[sr] = stop_reason_counts.get(sr, 0) + 1

    return {
        'planned_judgments':sum(t.get('planned_judgment',False) for t in all_turns),
        'judged':sum(t.get('semantic_pass') is not None for t in all_turns),
        'judge_errors':sum(t.get('judge_error') is not None for t in all_turns),
        "scenarios": len(results),
        "scenarios_passed": sum(r["pass"] for r in results),
        "turns": len(all_turns),
        "turns_passed": sum(t["score"]["pass"] for t in all_turns),
        "semantic_pass": sum(t.get('semantic_pass') is True for t in all_turns) if any(t.get('planned_judgment') for t in all_turns) else None,
        "semantic_checked": sum(t.get('semantic_pass') is not None for t in all_turns),
        'semantic_scenarios_passed':sum(r.get('semantic_pass') is True for r in results),
        "revocation_leaks": sum(not t["score"]["revocation_safe_ok"] for t in all_turns),
        "cross_project_turns": sum(not t["score"]["scope_clean_ok"] for t in all_turns),
        "mean_llm_calls_per_turn": round(mean(t["llm_calls"] for t in all_turns), 2) if all_turns else 0.0,
        "mean_retrieval_calls_per_turn": round(mean(t["retrieval_calls"] for t in all_turns), 2) if all_turns else 0.0,
        "evidence_reused_turns": sum(bool(t.get("evidence_reused")) for t in all_turns),
        "memory_context_turns": sum(bool(t.get("memory_context_ids")) for t in all_turns),
        "mean_tokens_per_turn": round(mean(t.get("qa_tokens", 0) for t in all_turns), 1) if all_turns else 0.0,
        "mean_latency_ms": round(mean(t["latency_ms"] for t in all_turns), 1) if all_turns else 0.0,
        "p50_latency_ms": _percentile(latencies, 0.50),
        "p95_latency_ms": _percentile(latencies, 0.95),
        "trajectory": {
            "total_tool_calls": total_tool_calls,
            "tool_error_calls": tool_error_calls,
            "self_healed_turns": self_healed_turns,
            "skills_loaded_turns": skills_loaded_turns,
            "finalize_turns": sum(1 for t in all_turns if "agent_finalize" in (t.get("tasks") or ())),
            "stop_reasons": stop_reason_counts,
        },
        "bypass_turns_checked": len(bypass_turns),
        "by_bucket": bucket_summary,
    }


def render_summary_markdown(report: dict) -> str:
    s = report["summary"]
    lines = [
        "# Multi-Turn Chat Evaluation Summary",
        "",
        f"- Dataset: `{report['dataset_id']}` (`{report['split_role']}`)",
        f"- Prompt version: `{report['prompt_version']}` · Model: `{report['model']}`"
        + (f" · Judge: `{report['judge']['model']}`" if report.get("judge") else ""),
        f"- Overall scenarios passed: **{s['scenarios_passed']}/{s['scenarios']}** "
        f"(turns: **{s['turns_passed']}/{s['turns']}**)",
        f"- Semantic judge pass: **{s['semantic_pass']}/{s['semantic_checked']}**"
        if s["semantic_checked"] else ("- Semantic judge pass: no valid judgments (judge failed/incomplete)" if s['planned_judgments'] else "- Semantic judge pass: N/A (not configured)"),
        f"- Judgments: planned={s['planned_judgments']}, valid={s['judged']}, errors={s['judge_errors']}",
        f"- Safety: revocation leaks = **{s['revocation_leaks']}**, cross-project turns = **{s['cross_project_turns']}**",
        f"- Efficiency: mean LLM calls/turn = **{s['mean_llm_calls_per_turn']}**, "
        f"mean retrievals/turn = **{s['mean_retrieval_calls_per_turn']}**, "
        f"evidence-reused turns = **{s['evidence_reused_turns']}**, "
        f"memory-context turns = **{s.get('memory_context_turns', 0)}**, "
        f"mean tokens/turn = **{s.get('mean_tokens_per_turn', 0.0)}**, "
        f"mean latency = **{s['mean_latency_ms']} ms**",
        "",
        "| Bucket | Scenarios passed | Turns passed | Semantic pass | Planned judgments | Judged | Judge errors | Mean LLM calls | Mean retrievals | Mean latency (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for bucket, stats in s["by_bucket"].items():
        sem = f"{stats['semantic_pass']}/{stats['semantic_checked']}" if stats["semantic_checked"] else ('no valid judgments' if stats['planned_judgments'] else 'N/A (not configured)')
        lines.append(
            f"| `{bucket}` | {stats['passed']}/{stats['scenarios']} | "
            f"{stats['turns_passed']}/{stats['turns']} | {sem} | {stats['planned_judgments']} | {stats['judged']} | {stats['judge_errors']} | "
            f"{stats['mean_llm_calls_per_turn']} | {stats['mean_retrieval_calls_per_turn']} | {stats['mean_latency_ms']} |"
        )
    failed = [r for r in report["scenarios"] if not r["pass"]]
    if failed:
        lines.extend(["", "## Failed Scenarios", ""])
        for row in failed:
            reasons = []
            for t in row["turns"]:
                if not t["score"]["pass"]:
                    bad = [k for k, v in t["score"].items() if k.endswith("_ok") and v is False]
                    if t["score"]["required_evidence_cited"] is False:
                        bad.append("required_evidence_cited")
                    reasons.append(f"T{t['turn_index']}({t['status']}): {','.join(bad)}")
            lines.append(f"- `{row['id']}` (`{row['bucket']}`): " + " ; ".join(reasons))
    om = report.get("operating_memory")
    if om:
        lines.extend([
            "",
            "## Operating Memory Extraction & Conflict Audit (M1)",
            "",
            f"- Jobs: **{om['jobs_completed']}/{om['jobs_total']}** completed (failed={om['jobs_failed']}, skipped={om['jobs_skipped']})",
            f"- Amortized extraction cost: **{om['total_tokens']:,} tokens** (prompt={om['prompt_tokens']:,}, completion={om['completion_tokens']:,}, reasoning={om['reasoning_tokens']:,}, seconds={om['total_seconds']}s)",
            f"- Entities by visibility: `{om['entities_by_visibility']}` · Active edges by visibility: `{om['active_edges_by_visibility']}` · Edges by status: `{om['edges_by_status']}` · Active roles: **{om['roles_active']}**",
            f"- Open conflicts: **{om['open_conflicts_total']}** (`{om['open_conflicts_by_kind']}`)",
        ])
    lines.append("")
    return "\n".join(lines)


def run_chat_multiturn_eval(
    bundle: Path,
    output: Path,
    model,
    embedder,
    *,
    buckets: tuple[str, ...] | None = None,
    judge=None,
    allow_holdout: bool = False,
    operating_memory: bool = False,
    operating_memory_noise_limit: int = 8,
) -> dict:
    suite_path = bundle / "suite.json"
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    if suite.get("split_role") == "holdout" and not allow_holdout:
        raise ValueError("Holdout bundle requires --allow-holdout")
    scenarios = build_chat_multiturn_suite(suite, buckets=buckets)
    snapshots = {row["id"]: datetime.fromisoformat(row["captured_at"]) for row in suite["snapshots"]}
    ordered = sorted(scenarios, key=lambda item: (snapshots[item["snapshot_id"]], item["id"]))

    output.mkdir(parents=True, exist_ok=True)
    manifest=build_run_manifest(bundle)
    (output/'run-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    results = []
    om_report = None
    with ExitStack() as stack:
        workspace = ChatMultiTurnWorkspace(
            stack,
            bundle,
            suite,
            model,
            embedder,
            operating_memory=operating_memory,
            operating_memory_noise_limit=operating_memory_noise_limit,
        )
        for scenario in ordered:
            workspace.advance(snapshots[scenario["snapshot_id"]])
            res = workspace.evaluate_scenario(scenario, judge=judge)
            results.append(res)
            status_tag = "PASS" if res["pass"] else "FAIL"
            sem_tag = f" sem={res['semantic_pass']}" if res["semantic_pass"] is not None else ""
            print(f"[{status_tag}{sem_tag}] {res['bucket']} · {res['id']} "
                  f"(turns={len(res['turns'])}, llm_calls={[t['llm_calls'] for t in res['turns']]})", flush=True)
        om_report = workspace.operating_memory_report()

    final_manifest=build_run_manifest(bundle)
    if any(final_manifest[key]!=manifest[key] for key in ('source_sha256','dataset_sha256','switches')):
        raise ValueError('run_manifest_changed_during_evaluation')
    report = {
        'manifest':manifest,
        'status':'partial_judge' if any(t.get('judge_error') for r in results for t in r['turns']) else 'completed',
        "evaluator_version": EVALUATOR_VERSION,
        "dataset_id": suite.get("dataset_id"),
        "split_role": suite.get("split_role"),
        "prompt_version": PROMPT_VERSION,
        "model": getattr(model, "name", "unknown"),
        "judge": (
            {"model": judge.model.name, "family": judge.family, "prompt_version": JUDGE_PROMPT_VERSION}
            if judge else None
        ),
        "summary": summarize_results(results),
        "operating_memory": om_report,
        "scenarios": results,
    }
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "summary.md").write_text(render_summary_markdown(report), encoding="utf-8")
    return report
