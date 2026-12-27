"""Chat session lifecycle and team boundary for the existing answer service."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import cache, partial
import json
import re
from time import perf_counter, time

from harness.agent.cancellation import ActiveRunRegistry, CancellationToken, TurnCancelledError
from harness.qa.providers import RunFailure

from .space import Space
from .store import StoreError, identifier
from .teams import team_role


_title_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="chat-title")


def _summary_numbers(text):
    return {value.replace(" ", "").replace("％", "%")
            for value in re.findall(r"\d+(?:\.\d+)?(?: *[%％])?", text)}


def _check_team(conn, actor, team_id):
    if team_role(conn, team_id, actor["id"]) is None:
        raise StoreError(404, "not_found")


def _team_projects(conn, team_id):
    return frozenset(row[0] for row in conn.execute("""
        SELECT shared_project_id FROM teams WHERE id = ?
        UNION ALL SELECT project_id FROM team_projects WHERE team_id = ? AND archived_at IS NULL
    """, (team_id, team_id)))


def _terms(text):
    chinese = re.findall(r"[\u4e00-\u9fff]+", text)
    return {word[i:i+2] for word in chinese for i in range(len(word)-1)} | set(re.findall(
        r"[a-z]+|\d+(?:\.\d+)?", text.casefold(),
    ))


def _evidence_line(span, question, answer):
    lines = [line.strip() for line in span.splitlines() if len(line.strip()) >= 10]
    assertions = [line for line in lines if re.search(r"\b(?:andExpect|assert\w*)\s*\(", line)]
    if assertions:
        return next((line for line in assertions if line.strip(".(); ") in answer), assertions[0])
    asked, answered = _terms(question), _terms(answer)
    # BC-16 fix: align table/multiline snippet scoring with the lead conclusion's numbers
    # so a summary/total line beats a verbose detail row.
    lead_sentence = re.split(r"[\n。！？]", (answer or "").strip(), maxsplit=1)[0]
    lead_nums = _summary_numbers(lead_sentence)

    def score(line):
        terms = _terms(line)
        base = 2 * len(terms & asked) + len(terms & answered)
        if lead_nums:
            line_nums = _summary_numbers(line)
            if line_nums & lead_nums:
                base += 4 * len(line_nums & lead_nums)
        return base

    return max(lines, key=score) if lines and max(map(score, lines)) > 0 else span


def _public_answer(record, conn, blobs, *, source_names=None):
    fields = ("status", "answer", "run_id", "citations", "timeline", "processing_steps")
    answer = {key: record[key] for key in fields if key in record}
    if source_names and "processing_steps" in answer:
        allowed = {ref["source_id"] for ref in record["context_refs"]}
        steps = []
        for step in answer["processing_steps"]:
            if step["stage"] == "reading_sources":
                keys = [key for key in step["source_ids"] if key in allowed]
                if names := source_names(keys):
                    steps.append({"stage": "reading_sources", "status": "completed", "source_names": names})
            else:
                steps.append(step)
        answer["processing_steps"] = steps
    answer["elapsed_ms"] = record.get("timings_ms", {}).get("total")
    if record.get("summary"):
        answer["summary"] = record["summary"]
    if answer["elapsed_ms"] is not None:
        answer["elapsed_ms"] += record.get("summary_elapsed_ms", 0)
    parts = record.get("answer_parts") or []
    if parts and "\n\n".join(part["text"] for part in parts) == record["answer"]:
        citation_ids = {citation["id"] for citation in record["citations"]}
        answer["answer_parts"] = [
            {"text": part["text"], "citation_ids": [key for key in part["citation_ids"] if key in citation_ids],
             **({"presentation_role": part["presentation_role"]} if part.get("presentation_role") else {})}
            for part in parts
        ]
    answer["citations"] = _with_snippets(conn, blobs, record["citations"], record["question"], record["answer"])
    return answer


def _with_snippets(conn, blobs, refs, question, answer):
    citations = []
    for citation in refs:
        citation = dict(citation)
        found = conn.execute("""
            SELECT c.char_start, c.char_end, s.digest FROM qa_chunks c
            JOIN sources s ON s.id = c.source_id WHERE c.id = ? AND c.source_id = ?
        """, (citation["id"], citation["source_id"])).fetchone()
        if found and found["char_start"] is not None and found["char_end"] is not None:
            try:
                original = blobs.path(found["digest"]).read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                original = ""
            start, end = found["char_start"], found["char_end"]
            if 0 <= start < end <= len(original):
                snippet = _evidence_line(original[start:end].strip(), question, answer or "")
                if snippet:
                    citation["snippet"] = snippet
        citations.append(citation)
    return citations


class Chat:
    def __init__(self, store, qa):
        self.store, self.qa = store, qa
        self.space = Space(store)
        self.active_runs = ActiveRunRegistry()

    def cancel(self, actor, team_id, session_id, *, request_id=None, reason="user_stopped"):
        with self.store.database.connect() as conn:
            _check_team(conn, actor, team_id)
            self._session(conn, actor, session_id, team_id)
        return self.active_runs.cancel(actor["id"], session_id, request_id=request_id, reason=reason)

    def _source_name(self, actor, key):
        try:
            source = self.store.source_info(actor, key)
        except StoreError as error:
            if error.status != 404:
                raise
            return None
        return source.get("origin", {}).get("container_name") or source["name"]

    def _source_names(self, actor, keys, name_of=None):
        name_of = name_of or partial(self._source_name, actor)
        return list(dict.fromkeys(name for key in keys if (name := name_of(key))))

    def _reply(self, conn, actor, record, replacements=None, *, name_of=None, display_of=None):
        replacements = replacements or {}
        answer = _public_answer(record, conn, self.store.blobs,
                                source_names=lambda keys: self._source_names(
                                    actor, [replacements.get(key, key) for key in keys], name_of))
        for citation in answer["citations"]:
            citation["source_id"] = replacements.get(citation["source_id"], citation["source_id"])
        self._citation_display(actor, answer["citations"], display_of)
        return answer

    def _history_reply(self, conn, actor, team_id, record, version_cache, reply):
        try:
            self.qa._validate_record(conn, actor, record)
        except StoreError as error:
            if error.status != 404:
                raise
        else:
            return reply(record)

        def current(source_id):
            if source_id not in version_cache:
                match = conn.execute("""
                    SELECT active.source_id
                    FROM space_sources old JOIN space_items item ON item.id = old.item_id
                    JOIN sources original ON original.id = old.source_id
                    JOIN space_sources active ON active.item_id = item.id AND active.version = item.active_version
                    JOIN sources replacement ON replacement.id = active.source_id
                    WHERE old.source_id = ? AND item.team_id = ? AND item.deleted_at IS NULL
                        AND old.version != active.version AND replacement.status = 'ready'
                        AND replacement.project_id = original.project_id
                        AND replacement.digest = original.digest AND replacement.visibility = original.visibility
                """, (source_id, team_id)).fetchone()
                version_cache[source_id] = match["source_id"] if match else source_id
            return version_cache[source_id]

        def evidence(ref):
            return {**ref, "source_id": current(ref["source_id"])}

        # Recheck everything the answer model saw. Search candidates that never
        # entered its context remain protected by the separate run/audit API.
        validated = {**record, "context_refs": [evidence(ref) for ref in record["context_refs"]],
                     "retrieval": []}
        try:
            self.qa._validate_record(conn, actor, validated)
        except StoreError as error:
            if error.status != 404:
                raise
        else:
            citations = [evidence(ref) for ref in record["citations"]]
            if not citations or self.qa.retriever.evidence_visible(conn, actor, record["projects"], citations):
                # Keep the original chunk IDs for saved snippets and inline citation positions.
                return reply(record, version_cache)
        return {"run_id": record["run_id"], "status": "insufficient_evidence", "citations": [],
                "answer": "这条历史答复的引用资料已更新或不可访问，请重新提问。"}

    def _citation_metadata(self, actor, key):
        try:
            item = self.space.detail(actor, key, include_content=False)
        except StoreError as error:
            if error.status != 404:
                raise
            return None
        title = item["title"]
        if archive_id := item.get("archiveId"):
            with self.store.database.connect() as conn:
                archive = self.space.archives.metadata(conn, archive_id)
            if archive is not None:
                title = archive["name"] + " · 群聊归档"
        return {"title": title, "kind": item["type"], "project_name": next(iter(item["tags"]), None)}

    def _citation_display(self, actor, citations, display_of=None):
        display_of = display_of or cache(partial(self._citation_metadata, actor))
        for citation in citations:
            citation["display"] = display_of(citation["source_id"])

    @staticmethod
    def _session(conn, actor, session_id, team_id):
        row = conn.execute("SELECT * FROM chat_sessions WHERE id = ? AND actor_id = ?",
                           (session_id, actor["id"])).fetchone()
        if row is None or row["team_id"] != team_id or row["deleted_at"] is not None:
            raise StoreError(404, "not_found")
        return row

    @contextmanager
    def _turn(self, actor, team_id, session_id, question, *, generate_title, include_lease=False):
        lease, now = identifier(), time()
        with self.store.database.connect(write=True) as conn:
            _check_team(conn, actor, team_id)
            created = conn.execute("""
                INSERT INTO chat_sessions(id, actor_id, team_id, conversation_id, title, updated_at, title_pending)
                VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(actor_id, id) DO NOTHING
            """, (session_id, actor["id"], team_id, "chat:" + identifier(),
                  question[:36], now, int(generate_title))).rowcount == 1
            row = self._session(conn, actor, session_id, team_id)
            if row["lease_until"] is not None and row["lease_until"] > now:
                raise StoreError(409, "chat_turn_in_progress")
            conn.execute("""
                UPDATE chat_sessions SET lease_token = ?, lease_until = ?, updated_at = ?
                WHERE conversation_id = ?
            """, (lease, now + 900, now, row["conversation_id"]))
            projects = _team_projects(conn, team_id)
            initial = conn.execute("SELECT 1 FROM qa_runs WHERE conversation_id = ? AND actor_id = ? LIMIT 1",
                                   (row["conversation_id"], actor["id"])).fetchone() is None
        try:
            values = (row["conversation_id"], projects, initial, created)
            yield (*values, lease) if include_lease else values
        finally:
            with self.store.database.connect(write=True) as conn:
                conn.execute("""
                    UPDATE chat_sessions SET lease_token = NULL, lease_until = NULL
                    WHERE conversation_id = ? AND lease_token = ?
                """, (row["conversation_id"], lease))

    def _generate_title(self, generate, actor, team_id, session_id, question):
        try:
            candidate = generate(question)
        except StoreError:
            candidate = None
        title = " ".join(candidate.split()) if isinstance(candidate, str) else ""
        with self.store.database.connect(write=True) as conn:
            try:
                _check_team(conn, actor, team_id)
                row = self._session(conn, actor, session_id, team_id)
            except StoreError:
                return None
            if not row["title_pending"]:
                return None
            title = title if 0 < len(title) <= 60 else row["title"]
            conn.execute("UPDATE chat_sessions SET title = ?, title_pending = 0 WHERE conversation_id = ?",
                         (title, row["conversation_id"]))
        return title

    def ask(self, actor, team_id, session_id, question, request_id, *, on_event=None,
            on_title_task=None, include_timeline=False, project_scope=None, cancel_token=None):
        question = question.strip()
        if not question:
            raise StoreError(422, "invalid_question")
        token = cancel_token if cancel_token is not None else CancellationToken()
        token.raise_if_cancelled()
        generate = getattr(self.qa.model, "generate_title", None)
        with self._turn(actor, team_id, session_id, question, generate_title=callable(generate), include_lease=True) as (
            conversation, projects, initial, created, lease_token,
        ):
            self.active_runs.register(actor["id"], session_id, request_id, token)
            try:
                if project_scope is not None:
                    requested = frozenset(project_scope)
                    if not requested or not requested <= projects:
                        raise StoreError(404,'not_found')
                    projects = requested
                if created and callable(generate):
                    task = _title_pool.submit(self._generate_title, generate, actor, team_id, session_id, question)
                    if on_title_task:
                        on_title_task(task)
                defer_parts = False
                hold_for_summary = False
                summarizer = getattr(self.qa.model, "summarize_answer", None)

                def progress(kind, data):
                    nonlocal defer_parts, hold_for_summary
                    if token.is_cancelled():
                        return
                    with self.store.database.connect() as conn:
                        actor_now = self.store.actor_by_id(conn, actor["id"])
                        _check_team(conn, actor_now, team_id)
                        self._session(conn, actor_now, session_id, team_id)
                    if kind == "reading":
                        hold_for_summary = callable(summarizer)
                        data = {"stage": "reading_sources", "status": "completed",
                                "source_names": self._source_names(actor_now, data["source_ids"])}
                        kind = "progress"
                    elif kind == "reset":
                        defer_parts = False
                    elif kind == "part":
                        if defer_parts or hold_for_summary:
                            return
                        with self.store.database.connect() as conn:
                            citations = _with_snippets(conn, self.store.blobs, data["citations"], data["question"], data["text"])
                        self._citation_display(actor_now, citations)
                        if any(citation["display"] is None for citation in citations):
                            defer_parts = True
                            return
                        data = {"text": data["text"], "citation_ids": data["citation_ids"], "citations": citations,
                                **({"presentation_role": data["presentation_role"]} if data.get("presentation_role") else {})}
                    elif kind == "delta" and hold_for_summary:
                        return
                    on_event(kind, data)

                try:
                    result = self.qa.answer(actor, question, None, conversation_id=conversation, request_id=request_id,
                                            search_first=True, evidence_mode="records", include_steps=True,
                                            include_timeline=include_timeline, allowed_projects=projects, initial_turn=initial,
                                            on_event=progress if on_event else None, lease_token=lease_token,
                                            cancel_token=token, team_id=team_id)
                except RunFailure as error:
                    with self.store.database.connect() as conn:
                        _check_team(conn, actor, team_id)
                        self._session(conn, actor, session_id, team_id)
                        if error.run_id:
                            self.qa._run(conn, actor, error.run_id)
                    raise
                token.raise_if_cancelled()
                with self.store.database.connect() as conn:
                    _check_team(conn, actor, team_id)
                    self._session(conn, actor, session_id, team_id)
                    record = self.qa._run(conn, actor, result["run_id"])
                if callable(summarizer) and record["status"] == "answered" and record["citations"]:
                    token.raise_if_cancelled()
                    parts = record.get("answer_parts") or []
                    lead_conclusion = (
                        parts[0]["text"].strip()
                        if len(parts) >= 2
                        and parts[0].get("presentation_role") == "conclusion"
                        and not parts[0].get("citation_ids")
                        and "\n\n".join(part["text"] for part in parts) == record["answer"]
                        else None
                    )
                    remaining_parts = parts[1:] if lead_conclusion is not None else parts
                    remaining_answer = "\n\n".join(part["text"] for part in remaining_parts) if lead_conclusion is not None else record["answer"]
                    if (
                        lead_conclusion
                        and 0 < len(lead_conclusion) <= 72
                        and "\n" not in lead_conclusion
                        and "\r" not in lead_conclusion
                        and _summary_numbers(lead_conclusion) <= _summary_numbers(remaining_answer)
                    ):
                        # Reuse the model's concise uncited lead conclusion as the bold top summary
                        # and promote remaining cited points as the body so there is never a duplicate heading.
                        summary = lead_conclusion
                        elapsed = 0
                        step = {"stage": "summarizing", "status": "completed"}
                    else:
                        if on_event:
                            progress("progress", {"stage": "summarizing", "status": "running"})
                        started = perf_counter()
                        summary = self._summarize(summarizer, record)
                        elapsed = round((perf_counter() - started) * 1000)
                        step = {"stage": "summarizing", "status": "completed" if summary else "unavailable"}
                    with self.store.database.connect(write=True) as conn:
                        _check_team(conn, actor, team_id)
                        self._session(conn, actor, session_id, team_id)
                        record = self.qa._run(conn, actor, result["run_id"])
                        record["processing_steps"] = [*record.get("processing_steps", []), step]
                        record["summary_elapsed_ms"] = elapsed
                        if summary:
                            record["summary"] = summary
                            if lead_conclusion is not None and remaining_parts:
                                record["answer_parts"] = remaining_parts
                                record["answer"] = remaining_answer
                        conn.execute("UPDATE qa_runs SET record = ? WHERE id = ? AND actor_id = ?",
                                     (json.dumps(record, ensure_ascii=False), result["run_id"], actor["id"]))
                    if on_event:
                        progress("progress", step)
                token.raise_if_cancelled()
                with self.store.database.connect() as conn:
                    _check_team(conn, actor, team_id)
                    self._session(conn, actor, session_id, team_id)
                    answer = self._reply(conn, actor, self.qa._run(conn, actor, result["run_id"]))
                if on_event and hold_for_summary:
                    self._emit_final_parts(answer, on_event)
                return answer
            finally:
                self.active_runs.unregister(actor["id"], session_id, request_id)

    @staticmethod
    def _summarize(summarizer, record):
        try:
            summary = summarizer(record["question"], record["answer"])
        except StoreError:
            summary = None
        if isinstance(summary, str):
            summary = summary.strip()
            if (0 < len(summary) <= 72 and "\n" not in summary and "\r" not in summary
                    and _summary_numbers(summary) <= _summary_numbers(record["answer"])):
                return summary
        # An existing complete sentence can be reused verbatim when condensation fails.
        first = re.match(r"[^\n。！？]+[。！？]", record["answer"].strip())
        if first and len(first[0]) <= 72 and not first[0].startswith(("#", "-", "*", ">")):
            return first[0]
        return None

    @staticmethod
    def _emit_final_parts(answer, on_event):
        if summary := answer.get("summary"):
            on_event("summary", {"text": summary})
        parts = answer.get("answer_parts", [])
        if not parts and answer.get("answer"):
            on_event("delta", {"text": answer["answer"]})
            return
        citations = {item["id"]: item for item in answer["citations"] if item.get("display")}
        for part in parts:
            ids = [key for key in part["citation_ids"] if key in citations]
            on_event("part", {**part, "citation_ids": ids, "citations": [citations[key] for key in ids], "finalized": True})

    def list(self, actor, team_id):
        with self.store.database.connect() as conn:
            _check_team(conn, actor, team_id)
            # Deduplicate presentation lookups within this request. Each turn still validates its evidence.
            reply = partial(self._reply, conn, actor, name_of=cache(partial(self._source_name, actor)),
                            display_of=cache(partial(self._citation_metadata, actor)))
            sessions = conn.execute("""
                SELECT id, title, conversation_id, updated_at FROM chat_sessions
                WHERE actor_id = ? AND team_id = ? AND deleted_at IS NULL
                ORDER BY updated_at DESC, id
            """, (actor["id"], team_id)).fetchall()
            response = []
            version_cache = {}
            for session in sessions:
                turns = []
                for row in conn.execute("""
                    SELECT record, created_at FROM qa_runs WHERE actor_id = ? AND conversation_id = ?
                    ORDER BY created_at, id
                """, (actor["id"], session["conversation_id"])):
                    record = json.loads(row["record"])
                    if record["status"] not in ("failed", "cancelled"):
                        turns.append({"question": record["question"], "created_at": row["created_at"],
                                      "reply": self._history_reply(conn, actor, team_id, record, version_cache, reply)})
                response.append({"id": session["id"], "title": session["title"],
                                 "updated_at": session["updated_at"], "turns": turns})
            return response

    def change(self, actor, team_id, session_id, title=None):
        with self.store.database.connect(write=True) as conn:
            _check_team(conn, actor, team_id)
            row = self._session(conn, actor, session_id, team_id)
            if title is None:
                conn.execute("UPDATE chat_sessions SET deleted_at = ? WHERE conversation_id = ?",
                             (time(), row["conversation_id"]))
            else:
                if not title.strip():
                    raise StoreError(422, "invalid_name")
                conn.execute("UPDATE chat_sessions SET title = ?, title_pending = 0 WHERE conversation_id = ?",
                             (title.strip(), row["conversation_id"]))
