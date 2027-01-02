import json
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import httpx

from harness.agent.cancellation import ActiveRunRegistry, CancellationToken, TurnCancelledError
from harness.qa.providers import ChatModel, ToolCallItem


class _FakeStreamResponse:
    """Minimal context-managed SSE response for testing streaming tool calls and cancellation."""

    def __init__(self, lines, *, status_code=200, gate: threading.Event | None = None):
        self._lines = list(lines)
        self.status_code = status_code
        self._gate = gate
        self.closed = threading.Event()
        self.request = httpx.Request("POST", "https://api.deepseek.com/chat/completions")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}",
                request=self.request,
                response=httpx.Response(self.status_code, request=self.request),
            )

    def close(self):
        self.closed.set()
        if self._gate is not None:
            self._gate.set()

    def iter_lines(self):
        for item in self._lines:
            if item == "__WAIT__":
                if self._gate is not None:
                    self._gate.wait(timeout=5.0)
                if self.closed.is_set():
                    raise httpx.ReadError("stream closed by cancel", request=self.request)
                continue
            if self.closed.is_set():
                raise httpx.ReadError("stream closed by cancel", request=self.request)
            yield item


class CancellationTokenTests(unittest.TestCase):
    def test_idempotent_cancel_and_callback_lifecycle(self):
        token = CancellationToken()
        events = []

        def flaky():
            events.append("flaky")
            raise RuntimeError("boom")

        unreg_removed = token.on_cancel(lambda: events.append("removed"))
        unreg_removed()
        token.on_cancel(flaky)
        token.on_cancel(lambda: events.append("second"))

        self.assertTrue(token.cancel("user_stopped"))
        self.assertFalse(token.cancel("later_reason"))
        self.assertEqual(token.reason, "user_stopped")
        self.assertEqual(events, ["flaky", "second"])

        # Registering after cancellation runs immediately without raising.
        token.on_cancel(lambda: events.append("late"))
        self.assertEqual(events, ["flaky", "second", "late"])

        with self.assertRaises(TurnCancelledError) as ctx:
            token.raise_if_cancelled()
        self.assertEqual(ctx.exception.reason, "user_stopped")

    def test_parent_child_propagation_and_detach(self):
        parent = CancellationToken()
        with parent.child_scope() as detached_child:
            self.assertFalse(detached_child.is_cancelled())
        # Cancelling parent after child_scope exit does not leak to detached_child.
        active_child, detach_active = parent.child()
        other_child, detach_other = parent.child()
        try:
            # Child cancel does not cancel parent.
            self.assertTrue(other_child.cancel("local_timeout"))
            self.assertFalse(parent.is_cancelled())
            self.assertFalse(active_child.is_cancelled())

            # Parent cancel propagates to active children.
            self.assertTrue(parent.cancel("client_disconnected"))
            self.assertTrue(active_child.is_cancelled())
            self.assertEqual(active_child.reason, "client_disconnected")
            self.assertFalse(detached_child.is_cancelled())
        finally:
            detach_active()
            detach_other()

    def test_cancellable_sleep_wakes_immediately(self):
        token = CancellationToken()

        def trigger():
            time.sleep(0.03)
            token.cancel("user_stopped")

        t = threading.Thread(target=trigger, daemon=True)
        t.start()
        started = time.perf_counter()
        with self.assertRaises(TurnCancelledError) as ctx:
            token.sleep(5.0)
        elapsed = time.perf_counter() - started
        t.join(timeout=1.0)
        self.assertLess(elapsed, 0.5)
        self.assertEqual(ctx.exception.reason, "user_stopped")

    def test_active_run_registry_enforces_actor_and_request_isolation(self):
        registry = ActiveRunRegistry()
        token = CancellationToken()
        registry.register("actor-a", "sess-1", "req-1", token)
        self.assertTrue(registry.is_active("actor-a", "sess-1"))

        # Another actor cannot cancel actor-a's run.
        self.assertFalse(registry.cancel("actor-b", "sess-1"))
        self.assertFalse(token.is_cancelled())

        # Wrong request_id does not cancel.
        self.assertFalse(registry.cancel("actor-a", "sess-1", request_id="req-old"))
        self.assertFalse(token.is_cancelled())

        # Matching actor + session cancels cleanly.
        self.assertTrue(registry.cancel("actor-a", "sess-1", request_id="req-1", reason="user_stopped"))
        self.assertTrue(token.is_cancelled())
        self.assertEqual(token.reason, "user_stopped")
        self.assertFalse(registry.is_active("actor-a", "sess-1"))

        # Unregister ignores mismatched request_id and removes matching one.
        token2 = CancellationToken()
        registry.register("actor-a", "sess-1", "req-2", token2)
        registry.unregister("actor-a", "sess-1", "req-1")
        self.assertTrue(registry.is_active("actor-a", "sess-1"))
        registry.unregister("actor-a", "sess-1", "req-2")
        self.assertFalse(registry.is_active("actor-a", "sess-1"))


class ToolTransportTests(unittest.TestCase):
    def test_streaming_parallel_tool_calls_reassembly(self):
        sse_lines = [
            'data: ' + json.dumps({
                "choices": [{"delta": {"tool_calls": [
                    {"index": 0, "id": "call_a", "type": "function",
                     "function": {"name": "search_knowledge", "arguments": '{"query":'}},
                ]}, "finish_reason": None}],
            }),
            'data: ' + json.dumps({
                "choices": [{"delta": {"tool_calls": [
                    {"index": 1, "id": "call_b", "type": "function",
                     "function": {"name": "lookup_entity_memory", "arguments": '{"query":"总部搬迁"}'}},
                    {"index": 0, "function": {"arguments": '"618预算"}'}},
                ]}, "finish_reason": None}],
            }),
            'data: ' + json.dumps({
                "choices": [{"delta": {}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 35, "total_tokens": 155},
            }),
            "data: [DONE]",
        ]
        fake_response = _FakeStreamResponse(sse_lines)
        model = ChatModel("https://api.deepseek.com", "test-key", "deepseek-flash")
        tools = [{"type": "function", "function": {"name": "search_knowledge", "parameters": {"type": "object"}}}]

        with patch.object(model._client, "stream", return_value=fake_response) as stream_mock:
            result = model.complete_with_tools(
                "agent_loop",
                [{"role": "user", "content": "查一下预算"}],
                tools=tools,
            )

        self.assertEqual(result.finish_reason, "tool_calls")
        self.assertEqual(result.content, "")
        self.assertEqual(result.usage["total_tokens"], 155)
        self.assertEqual(result.tool_calls, (
            ToolCallItem(id="call_a", name="search_knowledge", arguments='{"query":"618预算"}'),
            ToolCallItem(id="call_b", name="lookup_entity_memory", arguments='{"query":"总部搬迁"}'),
        ))
        sent_json = stream_mock.call_args.kwargs["json"]
        self.assertEqual(sent_json["tools"], tools)
        self.assertEqual(sent_json["tool_choice"], "auto")
        self.assertEqual(sent_json["thinking"], {"type": "disabled"})

    def test_streaming_text_omits_tools_when_none(self):
        sse_lines = [
            'data: ' + json.dumps({"choices": [{"delta": {"content": "总预算"}, "finish_reason": None}]}),
            'data: ' + json.dumps({"choices": [{"delta": {"content": "10000元"}, "finish_reason": "stop"}]}),
            "data: [DONE]",
        ]
        fake_response = _FakeStreamResponse(sse_lines)
        model = ChatModel("https://api.deepseek.com", "test-key", "deepseek-chat")
        deltas = []

        with patch.object(model._client, "stream", return_value=fake_response) as stream_mock:
            result = model.complete_with_tools(
                "agent_finalize",
                [{"role": "user", "content": "总结"}],
                tools=None,
                on_delta=deltas.append,
            )

        self.assertEqual(result.content, "总预算10000元")
        self.assertEqual(result.tool_calls, ())
        self.assertEqual(result.finish_reason, "stop")
        self.assertEqual(deltas, ["总预算", "10000元"])
        sent_json = stream_mock.call_args.kwargs["json"]
        self.assertNotIn("tools", sent_json)
        self.assertNotIn("tool_choice", sent_json)

    def test_non_streaming_tool_calls_parsing(self):
        request = httpx.Request("POST", "https://api.deepseek.com/chat/completions")
        response = httpx.Response(200, request=request, json={
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "list_authorized_projects", "arguments": "{}"},
                    }],
                },
            }],
            "usage": {"total_tokens": 42},
        })
        model = ChatModel("https://api.deepseek.com", "test-key", "deepseek-chat")
        with patch.object(model._client, "post", return_value=response):
            result = model.complete_with_tools(
                "agent_loop",
                [{"role": "user", "content": "有哪些项目"}],
                tools=[{"type": "function", "function": {"name": "list_authorized_projects"}}],
                stream=False,
            )
        self.assertEqual(result.tool_calls, (ToolCallItem(id="call_1", name="list_authorized_projects", arguments="{}"),))
        self.assertEqual(result.usage["total_tokens"], 42)

    def test_mid_stream_cancellation_closes_response_immediately(self):
        gate = threading.Event()
        sse_lines = [
            'data: ' + json.dumps({"choices": [{"delta": {"content": "正在"}, "finish_reason": None}]}),
            "__WAIT__",
            'data: ' + json.dumps({"choices": [{"delta": {"content": "继续"}, "finish_reason": "stop"}]}),
        ]
        fake_response = _FakeStreamResponse(sse_lines, gate=gate)
        model = ChatModel("https://api.deepseek.com", "test-key", "deepseek-chat")
        token = CancellationToken()

        def stop_soon():
            time.sleep(0.03)
            token.cancel("user_stopped")

        worker = threading.Thread(target=stop_soon, daemon=True)
        worker.start()
        started = time.perf_counter()
        with patch.object(model._client, "stream", return_value=fake_response) as stream_mock:
            with self.assertRaises(TurnCancelledError) as ctx:
                model.complete_with_tools(
                    "agent_loop",
                    [{"role": "user", "content": "查一下"}],
                    cancel_token=token,
                )
        elapsed = time.perf_counter() - started
        worker.join(timeout=1.0)
        self.assertEqual(ctx.exception.reason, "user_stopped")
        self.assertTrue(fake_response.closed.is_set())
        self.assertEqual(stream_mock.call_count, 1)  # Must NOT retry after cancel
        self.assertLess(elapsed, 0.5)

    def test_cancellation_during_retry_backoff_aborts_without_second_attempt(self):
        overloaded = _FakeStreamResponse([], status_code=429)
        model = ChatModel("https://api.deepseek.com", "test-key", "deepseek-chat")
        token = CancellationToken()

        def stop_during_backoff():
            time.sleep(0.03)
            token.cancel("client_disconnected")

        worker = threading.Thread(target=stop_during_backoff, daemon=True)
        worker.start()
        started = time.perf_counter()
        with patch.object(model._client, "stream", return_value=overloaded) as stream_mock:
            with self.assertRaises(TurnCancelledError) as ctx:
                model.complete_with_tools(
                    "agent_loop",
                    [{"role": "user", "content": "查一下"}],
                    cancel_token=token,
                )
        elapsed = time.perf_counter() - started
        worker.join(timeout=1.0)
        self.assertEqual(ctx.exception.reason, "client_disconnected")
        self.assertEqual(stream_mock.call_count, 1)
        self.assertLess(elapsed, 0.5)

    def test_turn_client_isolates_cancellation_from_shared_pool(self):
        model = ChatModel("https://api.deepseek.com", "test-key", "deepseek-chat")
        token = CancellationToken()
        shared = model._client
        fake_turn = MagicMock()
        with patch("harness.qa.providers.httpx.Client", return_value=fake_turn):
            with model.turn_client(token) as client:
                self.assertIs(client, fake_turn)
                self.assertIsNot(client, shared)
                token.cancel("user_stopped")
                fake_turn.close.assert_called_once()
        self.assertFalse(shared.is_closed)
        model.close()


if __name__ == "__main__":
    unittest.main()
