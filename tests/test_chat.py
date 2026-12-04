import asyncio
from concurrent.futures import Future
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import httpx

from harness.backend import create_app
from harness.backend.chat import Chat, _evidence_line, _public_answer
from harness.backend.chat_api import Ask, chat_routes
from harness.qa.answer_stream import AnswerDelta, AnswerParts
from harness.qa.providers import ChatModel, ModelRequestError


class Embeddings:
    name = "chat-fixture"

    def embed(self, texts):
        return [[1.0] for _ in texts]


class Model:
    name = "chat-fixture"

    def __init__(self):
        self.calls = []

    def complete(self, task, payload):
        self.calls.append((task, payload))
        if task == "classify_request":
            return {"action": "work", "work_reason": "team_evidence"}
        if task == "contextualize_question":
            return {"action": "continue", "query": "618营销 · 通用 权重"}
        if task == "interpret":
            return {"intent": "current"}
        if task == "select_projects":
            return {"action": "select", "project_ids": [payload["project_catalog"][0]["id"]],
                    "scope_reference": "team_shared"}
        if task == "respond":
            evidence = payload["evidence"]
            if not evidence:
                return {"status": payload["required_status"] or "insufficient_evidence", "answer": "证据不足"}
            text = evidence[0]["text"].splitlines()[-1]
            return {"status": payload["required_status"] or "answered", "answer": text,
                    "citation_ids": [evidence[0]["id"]]}
        raise AssertionError(task)


class ChatTests(unittest.TestCase):
    def test_history_orders_by_latest_message_even_when_replies_finish_out_of_order(self):
        chat = Chat(self.store, self.qa)
        actor = self.store.authenticate(self.owner)
        team = self.team["id"]
        with patch("harness.backend.chat.time", side_effect=[100, 200, 300, 400]):
            with chat._turn(actor, team, "older", "第一条问题", generate_title=False):
                with chat._turn(actor, team, "newer", "第二条问题", generate_title=False):
                    pass
            self.assertEqual([row["id"] for row in chat.list(actor, team)], ["newer", "older"])
            with chat._turn(actor, team, "older", "追问", generate_title=False):
                self.assertEqual([row["id"] for row in chat.list(actor, team)], ["older", "newer"])

    def test_stream_delivers_done_while_title_is_still_pending(self):
        future = Future()

        def ask(*_args, on_title_task, **_kwargs):
            on_title_task(future)
            return {"answer": "权重待确认。"}

        router = chat_routes(SimpleNamespace(ask=ask), lambda: None)
        endpoint = next(route.endpoint for route in router.routes if route.path == "/chat/ask/stream")

        async def check():
            response = await endpoint(
                Ask(team_id="team", session_id="session", content="KPI 权重是多少？"),
                SimpleNamespace(state=SimpleNamespace(request_id="request")), {},
            )
            frames = response.body_iterator
            self.assertEqual(json.loads((await anext(frames))[5:])["type"], "done")
            self.assertFalse(future.done())
            future.set_result("KPI 权重")
            self.assertEqual(json.loads((await anext(frames))[5:]), {"type": "title", "title": "KPI 权重"})
            with self.assertRaises(StopAsyncIteration):
                await anext(frames)

        asyncio.run(check())

    def test_first_question_titles_session_without_blocking_answer(self):
        started, release = Event(), Event()
        received = []

        def title(question):
            received.append(question)
            started.set()
            release.wait(5)
            return "618 营销考核权重"

        self.model.generate_title = title
        actor = self.store.authenticate(self.owner)
        chat = Chat(self.store, self.qa)
        team = self.team["id"]
        question = "618营销 · 通用 权重是多少？"
        tasks = []
        try:
            chat.ask(actor, team, "title-first", question, "first", on_title_task=tasks.append)
            self.assertTrue(started.wait(2))
            self.assertFalse(tasks[0].done())
        finally:
            release.set()
        tasks[0].result(timeout=3)
        chat.ask(actor, team, "title-first", "那具体是多少？", "second", on_title_task=tasks.append)
        self.assertEqual(received, [question])
        self.assertEqual(len(tasks), 1)
        self.assertEqual(chat.list(actor, team)[0]["title"], "618 营销考核权重")

    def test_title_stream_updates_sidebar_and_falls_back_on_model_error(self):
        def unavailable(_question):
            raise ModelRequestError("chat_title", "timeout", 1)

        team = self.team["id"]
        question = "618营销 · 通用 权重是多少？"
        for session, generate, expected in (
            ("generated", lambda _: "618 营销考核权重", "618 营销考核权重"),
            ("fallback", unavailable, question),
        ):
            with self.subTest(session=session):
                self.model.generate_title = generate
                response = self.client.post(
                    "/api/v1/chat/ask/stream", headers={"Authorization": "Bearer " + self.owner},
                    json={"team_id": team, "session_id": session, "content": question},
                )
                events = [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:")]
                self.assertEqual([event["title"] for event in events if event["type"] == "title"], [expected])
                self.assertIn("done", [event["type"] for event in events])

    def test_pending_title_does_not_overwrite_an_explicit_rename(self):
        release = Event()

        def title(_question):
            release.wait(5)
            return "自动标题"

        self.model.generate_title = title
        actor = self.store.authenticate(self.owner)
        chat = Chat(self.store, self.qa)
        team = self.team["id"]
        question = "618营销 · 通用 权重是多少？"
        tasks = []
        try:
            chat.ask(actor, team, "title-rename", question, "first", on_title_task=tasks.append)
            chat.change(actor, team, "title-rename", question)
        finally:
            release.set()
        tasks[0].result(timeout=3)
        self.assertEqual(chat.list(actor, team)[0]["title"], question)

    def test_summary_rejects_new_numbers_and_reuses_an_existing_sentence(self):
        answer = {"question": "KPI 定了吗？", "answer": "KPI 尚未定稿。旧纪要建议调到 20%。"}
        self.assertEqual(Chat._summarize(lambda *_: "KPI 已调到 25%。", answer), "KPI 尚未定稿。")

    def test_stream_part_carries_its_clickable_citation_before_done(self):
        def stream_model(task, data, on_part):
            self.assertNotIn("browser_layout", data)
            evidence = data["evidence"][0]
            parts = [{"text": text, "citation_ids": [evidence["id"]], "presentation_role": role}
                     for role, text in [
                         ("conclusion", "618营销权重待确认。"),
                         ("point", "团队的记录仍标记为待确认。"),
                         ("analysis", "后续核对时，以权重确认记录为准。"),
                     ]]
            for part in parts:
                on_part(part)
            return {"status": "answered", "answer_parts": parts}, {}

        self.model.stream_answer_parts_with_usage = stream_model
        original_complete = self.model.complete
        self.model.complete = lambda task, data: ({"parts": []} if task == "review_answer_citations"
                                                   else original_complete(task, data))
        with self.client.stream(
            "POST", "/api/v1/chat/ask/stream",
            headers={"Authorization": "Bearer " + self.owner},
            json={"team_id": self.team["id"], "session_id": "stream-part", "content": "618营销 · 通用 权重是多少？"},
        ) as response:
            events = [json.loads(line[5:]) for line in response.iter_lines() if line.startswith("data:")]
        roles = ["conclusion", "point", "analysis"]
        streamed = [event for event in events if event["type"] == "part"]
        self.assertEqual([part["presentation_role"] for part in streamed], roles)
        self.assertLess(events.index(streamed[-1]), len(events) - 1)
        self.assertEqual(events[-1]["type"], "done")
        self.assertEqual(streamed[0]["text"], "618营销权重待确认。")
        for part in streamed:
            self.assertEqual(part["citation_ids"], [part["citations"][0]["id"]])
            self.assertEqual(part["citations"][0]["display"]["title"], "规则资料.md")
        finalized = events[-1]["answer"]["answer_parts"]
        self.assertEqual([part["presentation_role"] for part in finalized], roles)
        sessions = self.call("GET", "/chat/sessions", params={"team_id": self.team["id"]})
        self.assertEqual(sessions[0]["turns"][0]["reply"]["answer_parts"], finalized)
        self.assertFalse(any(event["type"] == "delta" for event in events))

    def test_summary_uses_verified_body_and_is_emitted_before_it(self):
        def stream_model(task, data, on_part):
            self.assertNotIn("browser_layout", data)
            part = {"text": "618营销权重待确认。", "citation_ids": [data["evidence"][0]["id"]]}
            on_part(part)
            return {"status": "answered", "answer_parts": [part]}, {}

        questions = []

        def summarize(question, answer):
            questions.append((question, answer))
            return "权重尚未确定。"

        self.model.stream_answer_parts_with_usage = stream_model
        self.model.summarize_answer = summarize
        original = self.model.complete

        def complete(task, data):
            if task == "review_answer_citations":
                return {"parts": [{"part_index": 0, "text": "618营销权重尚未确定。",
                                   "citation_ids": data["parts"][0]["citation_ids"]}]}
            return original(task, data)

        self.model.complete = complete
        question = "618营销 · 通用 权重是多少？"
        with self.client.stream(
            "POST", "/api/v1/chat/ask/stream", headers={"Authorization": "Bearer " + self.owner},
            json={"team_id": self.team["id"], "session_id": "stream-summary", "content": question},
        ) as response:
            events = [json.loads(line[5:]) for line in response.iter_lines() if line.startswith("data:")]
        body = [event for event in events if event["type"] in {"summary", "part", "delta", "done"}]
        self.assertEqual([event["type"] for event in body], ["summary", "part", "done"])
        self.assertEqual(body[0]["text"], "权重尚未确定。")
        self.assertEqual(body[1]["text"], "618营销权重尚未确定。")
        self.assertTrue(body[1]["citations"])
        self.assertEqual(questions, [(question, body[1]["text"])])
        history = self.call("GET", "/chat/sessions", params={"team_id": self.team["id"]})
        self.assertEqual(history[0]["turns"][0]["reply"]["summary"], body[0]["text"])

    def test_stream_never_emits_a_part_with_a_citation_outside_current_evidence(self):
        def stream_model(task, data, on_part):
            on_part({"text": "等待权限核验的内容。", "citation_ids": [self.unrelated + ":1"]})
            self.fail("out-of-scope citation was accepted")

        self.model.stream_answer_parts_with_usage = stream_model
        with self.client.stream(
            "POST", "/api/v1/chat/ask/stream",
            headers={"Authorization": "Bearer " + self.owner},
            json={"team_id": self.team["id"], "session_id": "denied-part", "content": "618营销 · 通用 权重是多少？"},
        ) as response:
            events = [json.loads(line[5:]) for line in response.iter_lines() if line.startswith("data:")]
        self.assertFalse(any(event["type"] == "part" for event in events))
        self.assertEqual(events[-1], {"type": "error", "code": "invalid_model_output", "status": 502})

    def test_stream_progress_and_draft_then_authoritative_answer(self):
        def stream_model(task, data, on_delta):
            on_delta("读取原始")
            on_delta("资料。")
            return self.model.complete(task, data), {}

        self.model.stream_answer_with_usage = stream_model
        with self.client.stream(
            "POST", "/api/v1/chat/ask/stream",
            headers={"Authorization": "Bearer " + self.owner},
            json={"team_id": self.team["id"], "session_id": "streaming", "content": "618营销 · 通用 权重是多少？"},
        ) as response:
            self.assertEqual(response.status_code, 200)
            events = [json.loads(line[5:]) for line in response.iter_lines() if line.startswith("data:")]
        self.assertEqual(events[0]["stage"], "request_classification")
        reading = next(i for i, row in enumerate(events) if row.get("stage") == "reading_sources")
        first_delta = next(i for i, row in enumerate(events) if row["type"] == "delta")
        self.assertLess(reading, first_delta)
        self.assertEqual(events[reading]["source_names"], ["规则资料.md"])
        self.assertEqual("".join(row["text"] for row in events if row["type"] == "delta"), "读取原始资料。")
        self.assertEqual(events[-1]["type"], "done")
        self.assertEqual(events[-1]["answer"]["citations"][0]["source_id"], self.source)
        self.assertEqual(events[-1]["answer"]["citations"][0]["display"],
                         {"title": "规则资料.md", "kind": "document", "project_name": "通用"})
        completed_steps = events[-1]["answer"]["processing_steps"]
        self.assertEqual(next(step for step in completed_steps if step["stage"] == "reading_sources"),
                         {"stage": "reading_sources", "status": "completed", "source_names": ["规则资料.md"]})
        sessions = self.call("GET", "/chat/sessions", params={"team_id": self.team["id"]})
        self.assertEqual(sessions[0]["turns"][0]["reply"]["processing_steps"], completed_steps)
        self.assertEqual(sessions[0]["turns"][0]["reply"]["citations"], events[-1]["answer"]["citations"])
        self.assertNotIn(self.unrelated, json.dumps(events))

    def test_stream_refuses_team_nonmember_before_emitting_progress(self):
        with self.client.stream(
            "POST", "/api/v1/chat/ask/stream",
            headers={"Authorization": "Bearer " + self.peer},
            json={"team_id": self.team["id"], "session_id": "denied", "content": "权重是多少？"},
        ) as response:
            events = [json.loads(line[5:]) for line in response.iter_lines() if line.startswith("data:")]
        self.assertEqual(events, [{"type": "error", "status": 404, "code": "not_found"}])

    def test_locate_selects_table_row_and_code_assertion(self):
        table = "| 指标 | 目标 | 完成情况 |\n| 活动参与人数 | 500 | 380 |\n| 活动策划数量 | 2个 | 1个 | 50% |"
        self.assertEqual(_evidence_line(table, "活动策划完成了几个？", "目标2个，完成1个。"),
                         "| 活动策划数量 | 2个 | 1个 | 50% |")
        code = 'mockMvc.perform(delete("/api/v1/entities/1"))\n    .andExpect(status().isNoContent());'
        self.assertEqual(_evidence_line(code, "删除返回什么？", "HTTP 204"), ".andExpect(status().isNoContent());")

    def test_browser_reply_carries_only_verified_citation_ids_for_each_part(self):
        record = {
            "question": "接口返回什么？", "answer": "新增返回 201 Created。\n\n删除返回 204。",
            "citations": [{"id": "create", "source_id": self.source},
                          {"id": "delete", "source_id": self.source}],
            "answer_parts": [{"text": "新增返回 201 Created。", "citation_ids": ["create", "discarded"]},
                             {"text": "删除返回 204。", "citation_ids": ["delete"]}],
        }
        with self.store.database.connect() as conn:
            reply = _public_answer(record, conn, self.store.blobs)
        self.assertEqual(reply["answer_parts"], [
            {"text": "新增返回 201 Created。", "citation_ids": ["create"]},
            {"text": "删除返回 204。", "citation_ids": ["delete"]},
        ])

    def setUp(self):
        root = self.enterContext(TemporaryDirectory())
        self.model = Model()
        app = create_app(Path(root), qa_model=self.model, embedder=Embeddings())
        self.store = app.state.store
        self.qa = app.state.qa
        self.client = self.enterContext(TestClient(app))
        self.owner = self.account("owner")
        self.peer = self.account("peer")
        self.team = self.create_team("618营销")
        self.other = self.create_team("旁项目")
        self.source = self.add_source(self.team, "618营销 权重待确认。")
        self.unrelated = self.add_source(self.other, "旁项目 权重已确认 99。")
        while self.store.process_next():
            pass
        while self.qa.retriever.index_next():
            pass

    def account(self, name):
        email = name + "@example.com"
        self.store.create_user(email, "test-password")
        return self.store.login(email, "test-password")

    def call(self, method, path, token=None, expected=200, **kwargs):
        response = self.client.request(method, "/api/v1" + path,
                                       headers={"Authorization": "Bearer " + (token or self.owner)}, **kwargs)
        self.assertEqual(response.status_code, expected, response.text)
        return response.json() if response.content else None

    def create_team(self, name):
        return self.call("POST", "/teams", expected=201, json={"name": name})

    def add_source(self, team, content):
        return self.call("POST", f"/projects/{team['sharedProjectId']}/sources", expected=202,
                         json={"filename": "规则资料.md", "content": content})["id"]

    def ask(self, team_id, question="618营销 · 通用 权重是多少？", token=None, expected=200, **options):
        return self.call("POST", "/chat/ask", token, expected, json={
            "team_id": team_id, "session_id": "browser-session", "content": question, **options,
        })

    def test_team_scope_history_and_session_lifecycle(self):
        key = self.team["id"]
        first = self.ask(key)
        self.assertEqual(first["status"], "answered")
        self.assertEqual([row["source_id"] for row in first["citations"]], [self.source])
        self.assertTrue(first["processing_steps"])
        self.assertNotIn("timeline", first)
        self.assertNotIn("conversation_id", first)
        second = self.ask(key, "那么具体是多少？", include_timeline=True)
        self.assertIsInstance(second["timeline"], list)
        contextual = next(data for task, data in self.model.calls if task == "contextualize_question")
        self.assertTrue(contextual["history"])
        self.assertEqual({row["id"] for row in contextual["project_catalog"]}, {self.team["sharedProjectId"]})
        self.assertEqual([row["source_id"] for row in second["citations"]], [self.source])
        self.assertTrue(all("旁项目" not in str(data) for _, data in self.model.calls))
        with self.store.database.connect() as conn:
            conversation = conn.execute("SELECT conversation_id FROM chat_sessions").fetchone()[0]
        self.call("POST", "/qa/ask", expected=404, json={
            "question": "权重是多少？", "conversation_id": conversation, "evidence_mode": "records",
        })
        path = "/chat/sessions/browser-session"
        self.assertEqual(self.call("GET", "/chat/sessions", params={"team_id": self.other["id"]}), [])
        self.ask(self.other["id"], expected=404)
        self.call("PATCH", path, expected=204, params={"team_id": key}, json={"title": "已改名"})
        history = self.call("GET", "/chat/sessions", params={"team_id": key})
        self.assertEqual(history[0]["title"], "已改名")
        self.assertEqual([turn["reply"]["run_id"] for turn in history[0]["turns"]], [first["run_id"], second["run_id"]])
        self.call("POST", "/teams/join", self.peer, json={"invite_code": self.team["inviteCode"]})
        self.assertEqual(self.call("GET", "/chat/sessions", self.peer, params={"team_id": key}), [])
        self.call("DELETE", path, self.peer, 404, params={"team_id": key})
        self.call("DELETE", path, expected=204, params={"team_id": key})
        self.assertEqual(self.call("GET", "/chat/sessions", params={"team_id": key}), [])
        self.ask(key, expected=404)

    def test_history_recovers_same_body_revision_but_hides_changed_evidence(self):
        team = self.team["id"]
        result = self.ask(team)
        history = lambda: self.call("GET", "/chat/sessions", params={"team_id": team})[0]["turns"][0]
        self.call("PATCH", f"/space/items/{self.source}/rename", expected=204, json={"title": "新资料.md"})
        while self.store.process_next():
            pass
        while self.qa.retriever.index_next():
            pass
        turn = history()
        self.assertEqual(turn["reply"]["answer"], result["answer"])
        current = turn["reply"]["citations"][0]["source_id"]
        self.assertNotEqual(current, self.source)
        self.call("GET", f"/space/items/{current}")
        self.call("PUT", f"/space/items/{current}", json={"title": "新资料.md", "content": "当前权重已变更。"})
        while self.store.process_next():
            pass
        while self.qa.retriever.index_next():
            pass
        hidden = history()
        self.assertEqual(hidden["question"], turn["question"])
        self.assertIn("重新提问", hidden["reply"]["answer"])
        self.assertEqual(hidden["reply"]["citations"], [])

    def test_team_revocation_denies_history_and_inflight_id_cannot_be_reused(self):
        key = self.team["id"]
        self.call("POST", "/teams/join", self.peer, json={"invite_code": self.team["inviteCode"]})
        self.ask(key, token=self.peer)
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE chat_sessions SET lease_until = 9999999999")
        self.ask(key, token=self.peer, expected=409)
        peer_id = self.store.authenticate(self.peer)["id"]
        self.call("DELETE", f"/teams/{key}/members/{peer_id}", expected=204)
        self.call("GET", "/chat/sessions", self.peer, 404, params={"team_id": key})
        self.ask(key, token=self.peer, expected=404)


class ModelStreamingTests(unittest.TestCase):
    def test_title_provider_sends_only_the_first_question(self):
        requests = []

        def handle(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"title":"KPI 权重"}'}}]})

        model = ChatModel("https://api.deepseek.com", "test-key", "deepseek-flash")
        self.addCleanup(model.close)
        model._client.close()
        model._client = httpx.Client(transport=httpx.MockTransport(handle))
        self.assertEqual(model.generate_title("KPI 权重是多少？"), "KPI 权重")
        self.assertEqual(len(requests), 1)
        self.assertEqual(json.loads(requests[0]["messages"][1]["content"]), {"question": "KPI 权重是多少？"})
        self.assertEqual(requests[0]["max_tokens"], 80)

    def test_parts_wait_for_text_and_its_citations_even_when_they_arrive_in_separate_chunks(self):
        parser = AnswerParts()
        self.assertEqual(parser.push('{"answer_parts":[{"text":"返回 201"'), [])
        self.assertEqual(parser.push(',"citation_ids":["first"]},'), [
            {"text": "返回 201", "citation_ids": ["first"]},
        ])
        self.assertEqual(parser.push('{"citation_ids":["second"],"text":"返回 2'), [])
        self.assertEqual(parser.push('04"}]}'), [
            {"text": "返回 204", "citation_ids": ["second"]},
        ])

    def test_stream_ignores_reasoning_tokens_and_citation_ids(self):
        requested = []
        pieces = [
            {"reasoning_content": "PRIVATE_REASONING"},
            {"content": '{"status":"answered","answer_parts":[{"citation_ids":["PRIVATE_ID"],"text":"第'},
            {"content": '一项"},{"text":"第二项\\u'},
            {"content": '3002","citation_ids":[]}],"answer":"另一字段"}'},
        ]
        frames = [{"choices": [{"delta": piece, "finish_reason": None}]} for piece in pieces]
        frames.extend([{"choices": [{"delta": {}, "finish_reason": "stop"}]},
                       {"choices": [], "usage": {"total_tokens": 17}}])
        wire = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n"

        def serve(request):
            requested.append(json.loads(request.content))
            return httpx.Response(200, text=wire)

        model = ChatModel("https://example.invalid/v1", "unused", "fixture")
        model.close()
        model._client = httpx.Client(transport=httpx.MockTransport(serve))
        self.addCleanup(model.close)
        deltas = []
        answer, usage = model.stream_answer_with_usage("respond", {}, deltas.append)
        self.assertTrue(requested[0]["stream"])
        self.assertGreaterEqual(len(deltas), 2)
        self.assertEqual("".join(deltas), "第一项\n\n第二项。")
        self.assertEqual(answer["answer_parts"][0]["citation_ids"], ["PRIVATE_ID"])
        self.assertEqual(usage, {"total_tokens": 17})

    def test_partial_escapes_and_surrogate_pairs(self):
        delta = AnswerDelta()
        self.assertEqual(delta.push('{"answer":"中\\ud83d'), "中")
        self.assertEqual(delta.push('\\ude0a\\n'), "😊\n")
        self.assertEqual(delta.push('文"}'), "文")
