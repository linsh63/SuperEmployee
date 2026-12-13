import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from unittest.mock import call, patch

import httpx
from fastapi.testclient import TestClient
from pydantic import ValidationError

from evaluation.m4.metrics import extract_trajectory
from harness.backend import create_app
from harness.backend.knowledge import ChangeService
from harness.backend.runtime import timings
from harness.backend.store import StoreError
from harness.qa.__main__ import main as qa_main
from harness.qa.providers import ChatModel, EmbeddingUnavailable, ModelRequestError
from harness.qa.service import Draft, Route


PREFIX = "/api/v1"
QA_TIMINGS = {"db", "fts", "embed", "vector", "llm", "total"}


class ChatModelTests(unittest.TestCase):
    def test_model_calls_reuse_one_http_client_and_close_it(self):
        response = httpx.Response(200, request=httpx.Request("POST", "https://api.deepseek.com"), json={
            "choices": [{"message": {"content": '{"action":"clarify"}'}}],
        })
        with (patch("harness.qa.providers.httpx.Client") as client,
              patch("harness.qa.providers.httpx.post", side_effect=AssertionError("unexpected unpooled transport"))):
            transport = client.return_value
            transport.post.return_value = response
            model = ChatModel("https://api.deepseek.com", "test-key", "test-chat", timeout=10)
            for _ in range(2):
                self.assertEqual(model.complete("route", {}), {"action": "clarify"})
            model.close()
        client.assert_called_once()
        self.assertEqual(transport.post.call_count, 2)
        self.assertEqual(transport.post.call_args.kwargs["timeout"], 10)
        transport.close.assert_called_once()

    def test_json_object_survives_surrounding_prose_but_arrays_are_rejected(self):
        for text in ('结果如下：\n{"action":"clarify"}\n以上。', ' ```json\n{"action":"clarify"}\n``` '):
            self.assertEqual(ChatModel._parse_json_text(text), {"action": "clarify"})
        for text in ('[{"action":"clarify"}]', '[{"action":"clarify"}]\nDone.', '"clarify"', 'prose {bad}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                ChatModel._parse_json_text(text)

    def test_bad_provider_envelopes_return_502_with_safe_diagnostics(self):
        for endpoint, body in (
            ("https://api.deepseek.com", {"choices": [{"message": {"content": None}}]}),
            ("https://api.deepseek.com", {"choices": [{"message": {"content": "PRIVATE REPLY"}}]}),
            ("https://example.com/v1/responses", {"output": ["PRIVATE REPLY"]}),
            ("https://example.com/v1/responses", []),
        ):
            with self.subTest(endpoint=endpoint, body=body):
                response = httpx.Response(200, request=httpx.Request("POST", endpoint), json=body)
                model = ChatModel(endpoint, "PRIVATE KEY", "test-model")
                with (patch("harness.qa.providers.httpx.Client.post", return_value=response),
                      self.assertLogs("harness.qa.providers", level="WARNING") as logs,
                      self.assertRaises(StoreError) as caught):
                    model.complete_json("respond", "PRIVATE PROMPT", {"q": "PRIVATE QUESTION"}, max_tokens=100)
                self.assertEqual((caught.exception.status, caught.exception.code), (502, "invalid_model_output"))
                self.assertIn("stage=respond reason=json_parse", logs.output[0])
                self.assertNotIn("PRIVATE", logs.output[0])

    def test_retries_transient_overload_with_thinking_disabled(self):
        request = httpx.Request("POST", "https://api.deepseek.com/chat/completions")
        overloaded = httpx.Response(503, request=request)
        success = httpx.Response(200, request=request, json={
            "choices": [{"message": {"content": '{"status":"answered"}'}}],
        })
        model = ChatModel("https://api.deepseek.com", "test-key", "deepseek-flash")
        with (
            patch("harness.qa.providers.httpx.Client.post", side_effect=[overloaded, success]) as post,
            patch("harness.qa.providers.sleep") as pause,
        ):
            self.assertEqual(model.complete("respond", {}), {"status": "answered"})
        self.assertEqual(post.call_count, 2)
        pause.assert_called_once_with(1)
        self.assertEqual(post.call_args.kwargs["json"]["max_tokens"], 1500)
        self.assertEqual(post.call_args.kwargs["json"]["thinking"], {"type": "disabled"})

    def test_third_attempt_recovers_after_two_overloads(self):
        request = httpx.Request("POST", "https://api.deepseek.com/chat/completions")
        overloaded = httpx.Response(503, request=request)
        success = httpx.Response(200, request=request, json={
            "choices": [{"message": {"content": '{"status":"answered"}'}}],
        })
        model = ChatModel("https://api.deepseek.com", "test-key", "deepseek-flash")
        with (
            patch("harness.qa.providers.httpx.Client.post", side_effect=[overloaded, overloaded, success]) as post,
            patch("harness.qa.providers.sleep") as pause,
        ):
            self.assertEqual(model.complete("respond", {}), {"status": "answered"})
        self.assertEqual(post.call_count, 3)
        self.assertEqual(pause.call_args_list, [call(1), call(2)])

    def test_transport_retries_respect_short_retry_after_and_report_exhaustion(self):
        request = httpx.Request("POST", "https://api.deepseek.com/chat/completions")
        limited = httpx.Response(429, request=request, headers={"Retry-After": "4"})
        model = ChatModel("https://api.deepseek.com", "test-key", "deepseek-flash")
        with (
            patch("harness.qa.providers.httpx.Client.post", side_effect=[
                limited, httpx.ReadTimeout("timeout"), httpx.RemoteProtocolError("connection closed"),
            ]) as post,
            patch("harness.qa.providers.sleep") as pause,
        ):
            with self.assertRaises(ModelRequestError) as failure:
                model.complete("route", {})
        self.assertEqual(failure.exception.attempts, 3)
        self.assertEqual(post.call_count, 3)
        self.assertEqual(pause.call_args_list, [call(4), call(2)])

    def test_nonretryable_provider_error_reports_only_safe_diagnostics(self):
        request = httpx.Request("POST", "https://api.deepseek.com/chat/completions")
        response = httpx.Response(401, request=request, text="sensitive provider response")
        model = ChatModel("https://api.deepseek.com", "test-key", "deepseek-flash")
        with patch("harness.qa.providers.httpx.Client.post", return_value=response) as post:
            with self.assertRaisesRegex(StoreError, r"respond.*HTTP 401"):
                model.complete("respond", {})
        post.assert_called_once()

    def test_responses_api_endpoint_and_usage_normalization(self):
        request = httpx.Request("POST", "https://api.v3.cm/v1/responses")
        response = httpx.Response(200, request=request, json={
            "status": "completed",
            "output": [{
                "type": "message",
                "content": [{"type": "output_text", "text": '```json\n{"ok": true}\n```'}],
            }],
            "usage": {"input_tokens": 120, "output_tokens": 35, "total_tokens": 155},
        })
        model = ChatModel("https://api.v3.cm/v1/responses", "test-key", "gpt-5.6-luna")
        self.assertEqual(model.endpoint, "https://api.v3.cm/v1/responses")
        with patch("harness.qa.providers.httpx.Client.post", return_value=response) as post:
            parsed, usage = model.complete_json("judge", "Return JSON.", {"q": "test"}, max_tokens=1400)
        self.assertEqual(parsed, {"ok": True})
        self.assertEqual(usage, {"prompt_tokens": 120, "completion_tokens": 35, "total_tokens": 155})
        sent = post.call_args.kwargs["json"]
        self.assertEqual(sent["text"], {"format": {"type": "json_object"}})
        self.assertIn("json", sent["input"].casefold())
        self.assertEqual(sent["max_output_tokens"], 2400)
        self.assertNotIn("messages", sent)


class TestEmbeddings:
    name = "test-embeddings"

    def embed(self, texts):
        return [[1.0, 0.0] if "促销" in text else [0.0, 1.0] for text in texts]


class ModelValidationTests(unittest.TestCase):
    def test_null_placeholder_fields_and_clarify_reasons(self):
        for reason in ("scope_unresolved", "ambiguous_project", "", None, " time_unresolved "):
            route = Route.model_validate({
                "action": "clarify", "project_ids": None, "query": None, "clarify_reason": reason,
            })
            self.assertEqual((route.project_ids, route.query), ([], ""))
            self.assertEqual(route.clarify_reason, "time_unresolved" if reason == " time_unresolved " else None)
        raw = {"status": "clarify", "answer": "请选择项目。", "citation_ids": None, "followup_query": None}
        self.assertEqual(Draft.model_validate(raw).citation_ids, [])
        self.assertEqual(Draft.model_validate(raw).followup_query, "")
        self.assertEqual(Draft.model_validate({**raw, "citation_ids": [" source:1 "]}).citation_ids, ["source:1"])
        with self.assertRaises(ValidationError):
            Draft.model_validate({**raw, "citation_ids": "source:1"})
        with self.assertRaises(ValidationError):
            Route.model_validate({"action": "search", "project_ids": [12]})

    def test_optional_date_defaults_to_utc_plus_eight(self):
        raw = {"action": "search", "project_ids": [" shared "], "query": ""}
        for incoming, expected in (
            (None, None), ("", None), (" NuLl ", None),
            ("2026-12-02", "2026-12-02T00:00:00+08:00"),
            ("2026-12-02T09:00:00", "2026-12-02T09:00:00+08:00"),
            (" 2026-12-02T09:00:00-03:00 ", "2026-12-02T09:00:00-03:00"),
        ):
            with self.subTest(value=incoming):
                route = Route.model_validate({**raw, "knowledge_at": incoming})
                self.assertEqual(route.project_ids, ["shared"])
                actual = route.knowledge_at.isoformat() if route.knowledge_at else None
                self.assertEqual(actual, expected)
        for value in ("公开日期尚未确定", "2026-02-31", "0001-01-01", "9999-12-31T23:00:00+00:00"):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                Route.model_validate({**raw, "knowledge_at": value})


class TestModel:
    name = "test-model"

    def __init__(self):
        self.inputs = []
        self.target = []
        self.invalid_citations = False

    def complete(self, task, data):
        self.inputs.append((task, data))
        if task == "route":
            return {"action": "search", "project_ids": self.target, "query": "促销资格"}
        ids = [item["id"] for item in data.get("evidence", [])]
        if self.invalid_citations:
            ids = ["unknown-chunk"]
        return {
            "status": data.get("required_status") or "answered",
            "answer": "依据当前可用资料回答。",
            "citation_ids": ids,
        }


class QATests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = TestModel()
        self.embedder = TestEmbeddings()
        self.app = create_app(self.root, qa_model=self.model, embedder=self.embedder)
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)
        self.store = self.app.state.store
        admin = self.store.bootstrap_admin("qa@example.com", "testing-password")
        other = self.store.create_user("member@example.com", "testing-password")
        self.admin = admin
        self.token = self.login("qa@example.com")
        self.member_token = self.login("member@example.com")
        self.a = self.store.create_project(admin, "运营活动 A")["id"]
        self.b = self.store.create_project(admin, "运营活动 B")["id"]
        self.store.set_membership(admin, self.a, other["id"], "member")
        self.put(self.a, "项目 A 促销资格需要评价达到 90 分。")
        self.put(self.b, "项目 B 促销资格需要评价达到 70 分。")
        self.put("shared", "促销资格仅适用项目 B 的建议。", applies_to=[self.b])
        while self.app.state.qa.retriever.index_next():
            pass

    def login(self, email):
        response = self.client.post(f"{PREFIX}/auth/login", json={
            "email": email, "password": "testing-password",
        })
        self.assertEqual(response.status_code, 200)
        return {"Authorization": "Bearer " + response.json()["access_token"]}

    def put(self, project, content, **options):
        response = self.client.post(
            f"{PREFIX}/projects/{project}/sources", headers=self.token,
            json={"filename": "促销.md", "content": content, **options},
        )
        self.assertEqual(response.status_code, 202, response.text)
        self.assertTrue(self.store.process_next())
        return response.json()["id"]

    def ask(self, ids, question="A 的促销资格是什么？", token=None, **extra):
        return self.client.post(f"{PREFIX}/answers", headers=token or self.token, json={
            "question": question, "scope": {"kind": "projects", "project_ids": ids}, **extra,
        })

    def test_harness_filters_project_before_answering(self):
        self.model.target = [self.a]
        response = self.ask([self.a, self.b])
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["scope"]["project_ids"], [self.a])
        self.assertTrue(body["citations"])
        self.assertEqual({c["project_id"] for c in body["citations"]}, {self.a})
        evidence = self.model.inputs[-1][1]["evidence"]
        self.assertTrue(any("90 分" in entry["text"] for entry in evidence))
        self.assertTrue(all("70 分" not in entry["text"] for entry in evidence))
        trace = self.client.get(f"{PREFIX}/runs/{body['run_id']}", headers=self.token)
        self.assertEqual(trace.status_code, 200, trace.text)
        self.assertTrue(trace.json()["retrieval"][0]["vector_ids"])
        self.assertEqual(trace.json()["request_id"], response.headers["X-Request-ID"])

    def test_unselected_project_is_suggested_and_never_retrieved(self):
        self.model.target = [self.b]
        body = self.ask([self.a], "B 的促销资格是什么？").json()
        self.assertEqual(body["status"], "clarify")
        self.assertEqual(body["scope_issue"]["candidate_project_ids"], [self.b])
        self.assertEqual(self.model.inputs[-1][1]["evidence"], [])

    def test_scope_issue_sends_selected_and_candidate_names_without_project_ids(self):
        self.model.target = [self.b]
        for scope, selected_name in (
            ({"kind": "projects", "project_ids": [self.a]}, "运营活动 A"),
            ({"kind": "team_shared"}, "团队共享"),
        ):
            with self.subTest(scope=scope["kind"]):
                response = self.ask([self.a], "B 的促销资格是什么？", scope=scope)
                self.assertEqual(response.status_code, 200, response.text)
                body = response.json()
                self.assertEqual(body["status"], "clarify")
                self.assertEqual(body["scope"], scope)
                self.assertEqual(body["scope_issue"], {
                    "reason": "project_not_selected", "candidate_project_ids": [self.b],
                })
                task, payload = self.model.inputs[-1]
                self.assertEqual(task, "respond")
                self.assertEqual(payload["projects"], [])
                self.assertEqual(payload["evidence"], [])
                self.assertEqual(payload["selected_projects"], [{"name": selected_name}])
                self.assertEqual(payload["candidate_projects"], [{"name": "运营活动 B"}])
                self.assertEqual(payload["scope_issue"], {"reason": "project_not_selected"})
                for project in (self.a, self.b):
                    self.assertNotIn(project, json.dumps(payload))

    def test_route_exact_visible_name_and_redundant_shared_stay_in_selected_scope(self):
        self.model.target = [" shared ", " 运营活动 B ", self.b]
        response = self.ask([self.a, self.b], "B 的促销资格是什么？")
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["scope"]["project_ids"], [self.b])
        self.assertEqual(body["status"], "answered")
        trace = self.app.state.qa.run(self.admin, body["run_id"])
        self.assertEqual([entry["project_ids"] for entry in trace["retrieval"]], [[self.b]])
        self.assertEqual({item["project_id"] for item in body["citations"]}, {self.b, "shared"})
        missing = self.ask([self.a]).json()
        self.assertEqual(missing["scope_issue"]["candidate_project_ids"], [self.b])

    def test_route_does_not_guess_ambiguous_or_unauthorized_names(self):
        self.store.create_project(self.admin, "运营活动 A")
        for token, name in ((self.token, "运营活动 A"), (self.member_token, "运营活动 B")):
            with self.subTest(name=name):
                self.model.target = ["shared", name]
                response = self.ask([self.a], token=token)
                self.assertEqual(response.status_code, 200, response.text)
                body = response.json()
                self.assertEqual(body["scope_issue"], {"reason": "scope_unresolved", "candidate_project_ids": []})
                self.assertEqual(body["citations"], [])

    def test_scope_clarification_rechecks_candidate_permissions_before_model_call(self):
        member = self.client.get(f"{PREFIX}/auth/me", headers=self.member_token).json()
        self.store.set_membership(self.admin, self.b, member["id"], "member")
        self.model.target = [self.b]
        complete = self.model.complete

        def model(task, payload):
            reply = complete(task, payload)
            if task == "route":
                self.store.set_membership(self.admin, self.b, member["id"], None)
            return reply

        with patch.object(self.model, "complete", side_effect=model):
            response = self.ask([self.a], "B 的促销资格是什么？", token=self.member_token)
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["code"], "not_found")
        self.assertEqual([task for task, _ in self.model.inputs], ["route"])

    def test_route_diagnostics_contain_only_known_field_names(self):
        bad_route = {"action": "search", "project_ids": ["PRIVATE ID"], "knowledge_at": "PRIVATE MODEL DATE"}
        with (patch.object(self.model, "complete", return_value=bad_route),
              self.assertLogs("harness.qa.service", level="WARNING") as logs):
            response = self.ask([self.a], "PRIVATE QUESTION")
        self.assertEqual(response.status_code, 502)
        self.assertIn("stage=route reason=validation", logs.output[0])
        self.assertIn("knowledge_at", logs.output[0])
        self.assertNotIn("PRIVATE", logs.output[0])

    def test_model_receives_database_verified_rule_status_and_utc_plus_eight_times(self):
        qa = self.app.state.qa
        now = datetime(2030, 1, 10, 3, tzinfo=timezone.utc)
        qa.knowledge_clock = lambda: now
        self.model.target = [self.a]
        source = self.put(self.a, "正式规则自 2030-01-10T09:00:00+08:00 生效。促销资格需要 95 分。", governed=True)
        self.assertTrue(qa.retriever.index_next())
        changes = ChangeService(self.store, qa, knowledge_clock=lambda: datetime(2030, 1, 9, tzinfo=timezone.utc))
        proposed = changes.propose(self.admin, project_id=self.a, rule_key="promotion-threshold", source_id=source)
        effective_at = datetime(2030, 1, 10, 1, tzinfo=timezone.utc)
        version = changes.publish(self.admin, proposed["id"], confirmed=True,
                                  effective_at=effective_at.timestamp(), request_id="test-publish")["version_id"]
        for requested, expected_utc, expected_cst, status in (
            (None, "2030-01-10T03:00:00+00:00", "2030-01-10T11:00:00+08:00", "effective_at_requested_time"),
            ("2030-01-10T09:00:00+08:00", "2030-01-10T01:00:00+00:00", "2030-01-10T09:00:00+08:00",
             "effective_at_requested_time"),
            ("2030-01-11T09:00:00+08:00", "2030-01-11T01:00:00+00:00", "2030-01-11T09:00:00+08:00",
             "scheduled_for_requested_time"),
        ):
            with self.subTest(requested=requested):
                response = self.ask([self.a], knowledge_at=requested)
                self.assertEqual(response.status_code, 200, response.text)
                body = response.json()
                route, respond = [data for _, data in self.model.inputs[-2:]]
                for payload in (route, respond):
                    self.assertEqual(payload["server_time"], "2030-01-10T03:00:00+00:00")
                    self.assertEqual(payload["server_time_cst"], "2030-01-10T11:00:00+08:00")
                self.assertEqual(route["knowledge_at"], expected_utc if requested else None)
                self.assertEqual(route["knowledge_at_cst"], expected_cst if requested else None)
                self.assertEqual(respond["knowledge_at"], expected_utc)
                self.assertEqual(respond["knowledge_at_cst"], expected_cst)
                rule = next(item for item in respond["evidence"] if item["source_id"] == source)
                self.assertEqual(rule["knowledge_version_id"], version)
                self.assertEqual(rule["rule_effective_status"], status)
                discussion = next(item for item in respond["evidence"] if item["knowledge_version_id"] is None)
                self.assertNotIn("rule_effective_status", discussion)
                self.assertEqual(body["knowledge_at"], expected_utc)
                citation = next(item for item in body["citations"] if item["source_id"] == source)
                self.assertEqual(citation["knowledge_version_id"], version)
                self.assertNotIn("rule_effective_status", citation)

    def test_api_rejects_knowledge_time_outside_the_renderable_range(self):
        response = self.ask([self.a], knowledge_at="9999-12-31T23:00:00+00:00")
        self.assertEqual(response.status_code, 422, response.text)
        self.assertEqual(response.json()["code"], "invalid_knowledge_at")
        self.assertEqual(self.model.inputs, [])

    def test_forbidden_scope_does_not_call_the_model(self):
        response = self.ask([self.a, self.b], token=self.member_token)
        self.assertEqual(response.status_code, 404)
        self.assertEqual(self.model.inputs, [])

    def test_scope_changes_remove_out_of_scope_history(self):
        self.model.target = [self.b]
        initial = self.ask([self.b], "说一下 B 的促销资格").json()
        self.model.target = [self.a]
        response = self.ask([self.a], conversation_id=initial["conversation_id"])
        self.assertEqual(response.status_code, 200, response.text)
        routing = [data for task, data in self.model.inputs if task == "route"]
        self.assertEqual(routing[-1]["history"], [])

    def test_older_snapshot_never_sends_history_from_a_later_index_revision(self):
        qa = self.app.state.qa
        clock = datetime(2030, 1, 10, 3, tzinfo=timezone.utc)
        qa.knowledge_clock = lambda: clock
        with self.store.database.connect() as conn:
            earlier = self.store.database.revision(conn)
        later = self.put(self.a, "后来导入的促销资料。")
        self.assertTrue(qa.retriever.index_next())
        self.model.target = [self.a]
        scope = {"kind": "projects", "project_ids": [self.a]}
        first = qa.answer(self.admin, "促销资格更新了什么？", scope)
        self.assertIn(later, {item["source_id"] for item in first["citations"]})
        second = qa.answer(self.admin, "以前是什么？", scope, conversation_id=first["conversation_id"],
                           snapshot_revision=earlier)
        self.assertNotIn(later, {item["source_id"] for item in second["citations"]})
        for _, data in self.model.inputs[-2:]:
            self.assertEqual(data["history"], [])

    def test_oversized_route_rewrite_keeps_original_question_intact(self):
        question = "TPOL004 的住宿限额是多少？POL-004 的票据提交期限又是多少天？"
        planned = {"action": "search", "project_ids": [self.a], "query": "改写内容" * 125 + question}
        complete = self.model.complete
        with patch.object(self.model, "complete",
                          side_effect=lambda task, data: planned if task == "route" else complete(task, data)):
            response = self.ask([self.a], question)
        self.assertEqual(response.status_code, 200, response.text)
        trace = self.app.state.qa.run(self.admin, response.json()["run_id"])
        self.assertEqual([entry["query"] for entry in trace["retrieval"]], [question])

    def test_citations_must_come_from_the_current_evidence(self):
        self.model.target = [self.a]
        self.model.invalid_citations = True
        response = self.ask([self.a])
        self.assertEqual(response.status_code, 502, response.text)
        self.assertEqual(response.json()["code"], "invalid_model_output")

    def test_normalized_output_still_rejects_missing_citations_and_wrong_status(self):
        complete = self.model.complete
        for target, result, reason in (
            ([self.a], {"status": "answered", "answer": "PRIVATE ANSWER", "citation_ids": None}, "citation"),
            ([], {"status": "insufficient_evidence", "answer": "PRIVATE ANSWER", "citation_ids": []}, "status_mismatch"),
            ([self.a], {"status": "answered", "answer": " ", "citation_ids": []}, "empty_answer"),
        ):
            with self.subTest(reason=reason):
                self.model.target = target
                with (patch.object(self.model, "complete",
                                   side_effect=lambda task, data: complete(task, data) if task == "route" else result),
                      self.assertLogs("harness.qa.service", level="WARNING") as logs):
                    response = self.ask([self.a])
                self.assertEqual(response.status_code, 502)
                self.assertIn(f"stage=respond reason={reason}", logs.output[0])
                self.assertNotIn("PRIVATE", logs.output[0])

    def test_baselines_use_the_same_query_and_actual_scope(self):
        service = self.app.state.qa
        scope = {"kind": "projects", "project_ids": [self.a, self.b]}
        question = "促销资格是什么？"
        direct = service.answer(self.admin, question, scope, mode="direct")
        rag = service.answer(self.admin, question, scope, mode="rag")
        self.assertEqual(direct["citations"], [])
        trace = service.run(self.admin, rag["run_id"])
        self.assertEqual(len(trace["retrieval"]), 1)
        self.assertTrue({self.a, self.b}.issubset({item["project_id"] for item in rag["citations"]}))
        self.assertEqual([task for task, _ in self.model.inputs], ["direct", "respond"])

    def test_cli_keeps_completed_results_when_a_mode_fails(self):
        argv = ["harness.qa", "--data-dir", str(self.root), "--email", self.admin["email"],
                "--mode", "all", "--project", self.a, "--question", "促销资格是什么？"]
        stdout, stderr = StringIO(), StringIO()
        with (
            patch("sys.argv", argv),
            patch("harness.qa.__main__.AnswerService") as service,
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            service.return_value.answer.side_effect = [
                {"status": "insufficient_evidence"}, StoreError(503, "model_unavailable"),
            ]
            with self.assertRaises(SystemExit) as caught:
                qa_main()
        self.assertEqual(caught.exception.code, 1)
        self.assertIn('"direct"', stdout.getvalue())
        self.assertIn("rag: model_unavailable", stderr.getvalue())

    def test_comparison_preserves_applicability_of_shared_evidence(self):
        self.model.target = [self.a, self.b]
        response = self.ask([self.a, self.b], "A 和 B 的促销资格有什么不同？")
        self.assertEqual(response.status_code, 200, response.text)
        shared = next(item for item in response.json()["citations"] if item["project_id"] == "shared")
        self.assertEqual(shared["applicable_project_ids"], [self.b])

    def test_run_is_rechecked_after_permission_revocation(self):
        self.model.target = [self.a]
        result = self.ask([self.a], token=self.member_token).json()
        response = self.client.get(f"{PREFIX}/auth/me", headers=self.member_token)
        self.store.set_membership(self.admin, self.a, response.json()["id"], None)
        trace = self.client.get(f"{PREFIX}/runs/{result['run_id']}", headers=self.member_token)
        self.assertEqual(trace.status_code, 404)

    def test_followup_search_runs_once_in_the_same_scope(self):
        self.model.target = [self.a]
        complete = self.model.complete
        replies = []

        def model(task, data):
            result = complete(task, data)
            if task == "respond":
                replies.append(result)
                result["status"] = "insufficient_evidence"
                result["followup_query"] = "评价门槛" if len(replies) == 1 else "口碑要求"
            return result

        with patch.object(self.model, "complete", side_effect=model):
            response = self.ask([self.a, self.b])
        self.assertEqual(response.status_code, 200, response.text)
        trace = self.app.state.qa.run(self.admin, response.json()["run_id"])
        self.assertEqual(len(replies), 2)
        self.assertEqual([entry["project_ids"] for entry in trace["retrieval"]], [[self.a], [self.a]])

    def test_partial_answer_retries_once_and_merges_evidence_in_the_same_scope(self):
        self.model.target = [self.a]
        followup = "促销资料提交有哪些要求？"
        extra_source = self.put(self.a, "促销资料由运营同事提交。")
        qa = self.app.state.qa
        self.assertTrue(qa.retriever.index_next())
        complete = self.model.complete
        search = qa.retriever.search
        respond_payloads = []

        def model(task, data):
            reply = complete(task, data)
            if task == "respond":
                respond_payloads.append(data)
                reply["followup_query"] = followup if len(respond_payloads) == 1 else "不应执行第三次查询"
            return reply

        def retrieve(actor, projects, query, *, snapshot):
            evidence, trace = search(actor, projects, query, snapshot=snapshot)
            if query != followup:
                evidence = [item for item in evidence if item["source_id"] != extra_source]
            return evidence, {**trace, "evidence_ids": [item["id"] for item in evidence]}

        with (patch.object(self.model, "complete", side_effect=model),
              patch.object(qa.retriever, "search", side_effect=retrieve) as retrieval):
            response = self.ask([self.a, self.b], "促销资格和资料提交要求分别是什么？")
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["status"], "answered")
        self.assertEqual(body["scope"]["project_ids"], [self.a])
        trace = qa.run(self.admin, body["run_id"])
        self.assertEqual(trace["llm_calls"], 3)
        self.assertEqual([entry["query"] for entry in trace["retrieval"]], ["促销资格", followup])
        self.assertEqual([entry["project_ids"] for entry in trace["retrieval"]], [[self.a], [self.a]])
        self.assertEqual(retrieval.call_args_list[0].kwargs["snapshot"], retrieval.call_args_list[1].kwargs["snapshot"])
        self.assertEqual(len(respond_payloads), 2)
        first = [item["id"] for item in respond_payloads[0]["evidence"]]
        second = [item["id"] for item in respond_payloads[1]["evidence"]]
        self.assertEqual(len(first), 1)
        self.assertEqual(len(second), 2)
        self.assertTrue(set(first) < set(second))
        self.assertIn(extra_source, {item["source_id"] for item in body["citations"]})
        trajectory = extract_trajectory(trace, "harness")
        self.assertEqual(trajectory["nodes"], ["route", "retrieve", "respond", "prepare_retry", "retrieve", "respond"])
        self.assertEqual(next(item["arguments"]["status"] for item in trajectory["tool_calls"]
                              if item["name"] == "respond"), "answered")

    def test_complete_answer_with_empty_followup_stops_after_first_search(self):
        self.model.target = [self.a]
        complete = self.model.complete

        def model(task, data):
            result = complete(task, data)
            if task == "respond":
                result["followup_query"] = ""
            return result

        with patch.object(self.model, "complete", side_effect=model):
            response = self.ask([self.a])
        self.assertEqual(response.status_code, 200, response.text)
        run = self.app.state.qa.run(self.admin, response.json()["run_id"])
        self.assertEqual(run["llm_calls"], 2)
        self.assertEqual(len(run["retrieval"]), 1)

    def test_followup_repeating_query_with_other_punctuation_is_ignored(self):
        qa = self.app.state.qa
        route = {"action": "search", "project_ids": [self.a], "query": "促销资格是什么?"}
        complete = self.model.complete
        for followup in (" 促销资格是什么？！  ", "。?!…"):
            with self.subTest(followup=followup):
                def model(task, data):
                    if task == "route":
                        return route
                    return {**complete(task, data), "followup_query": followup}

                with patch.object(self.model, "complete", side_effect=model):
                    response = self.ask([self.a])
                self.assertEqual(response.status_code, 200, response.text)
                trace = qa.run(self.admin, response.json()["run_id"])
                self.assertEqual(trace["llm_calls"], 2)
                self.assertEqual([entry["query"] for entry in trace["retrieval"]], [route["query"]])

    def test_answer_persists_http_timings_prompt_and_token_usage(self):
        self.assertEqual(self.client.get("/healthz").json()["embeddings"], "ready")
        self.model.target = [self.a]
        qa = self.app.state.qa
        provider = ChatModel("https://api.deepseek.com", "test-key", "test-chat")

        def complete(url, **kwargs):
            payload = json.loads(kwargs["json"]["messages"][1]["content"])
            task = "route" if "project_catalog" in payload else "respond"
            usage = {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15,
                     "provider_internal": "ignore"}
            return httpx.Response(200, request=httpx.Request("POST", url), json={
                "choices": [{"message": {"content": json.dumps(self.model.complete(task, payload))}}],
                "usage": usage,
            })

        with patch.object(qa, "model", provider), patch("harness.qa.providers.httpx.Client.post", side_effect=complete):
            response = self.ask([self.a])
        self.assertEqual(response.status_code, 200, response.text)
        run = qa.run(self.admin, response.json()["run_id"])
        self.assertTrue(QA_TIMINGS <= run["timings_ms"].keys())
        self.assertTrue(all(run["timings_ms"][key] > 0 for key in QA_TIMINGS))
        self.assertIn("auth", run["timings_ms"])
        self.assertTrue(run["prompt_version"])
        self.assertEqual(run["llm_calls"], 2)
        self.assertEqual(run["usage"], {"prompt_tokens": 24, "completion_tokens": 6, "total_tokens": 30})

    def test_cli_records_local_timings_for_complete_only_model(self):
        self.model.target = [self.a]
        argv = ["harness.qa", "--data-dir", str(self.root), "--email", self.admin["email"],
                "--project", self.a, "--question", "促销资格是什么？"]
        stdout = StringIO()
        self.assertIsNone(timings.get())
        with (patch("sys.argv", argv), redirect_stdout(stdout),
              patch("harness.qa.__main__.configured_model", return_value=self.model),
              patch("harness.qa.__main__.configured_embedder", return_value=self.embedder)):
            qa_main()
        run = self.app.state.qa.run(self.admin, json.loads(stdout.getvalue())["run_id"])
        self.assertTrue(QA_TIMINGS <= run["timings_ms"].keys())
        self.assertGreater(run["timings_ms"]["total"], 0)
        self.assertEqual(run["llm_calls"], 2)
        self.assertEqual(run["usage"], {})
        self.assertIsNone(timings.get())

    def test_empty_vector_results_and_embedding_failure_have_distinct_traces(self):
        retriever = self.app.state.qa.retriever
        empty = self.store.create_project(self.admin, "无资料")["id"]
        _, trace = retriever.search(self.admin, [empty], "促销资格")
        self.assertFalse(trace["vector_ids"])
        self.assertFalse(trace["degraded"])
        self.assertIsNone(trace.get("degraded_reason"))
        with patch.object(self.embedder, "embed", side_effect=EmbeddingUnavailable("cache")):
            evidence, trace = retriever.search(self.admin, [self.a], "促销资格")
        self.assertTrue(evidence)
        self.assertTrue(trace["lexical_ids"])
        self.assertTrue(trace["degraded"])
        self.assertEqual(trace["degraded_reason"], "embedding_unavailable")
        with patch.object(self.embedder, "embed", return_value=[]):
            evidence, trace = retriever.search(self.admin, [self.a], "促销资格")
        self.assertTrue(evidence)
        self.assertEqual(trace["degraded_reason"], "embedding_encoding_failed")
        with self.store.database.connect(write=True) as connection:
            source_ids = "SELECT id FROM sources WHERE project_id = ?"
            connection.execute(f"UPDATE qa_index SET dense_ready = 0 WHERE source_id IN ({source_ids})", (self.a,))
            connection.execute(f"UPDATE qa_chunks SET vector = NULL WHERE source_id IN ({source_ids})", (self.a,))
        evidence, trace = retriever.search(self.admin, [self.a], "促销资格")
        self.assertTrue(evidence)
        self.assertEqual(trace["degraded_reason"], "embedding_index_incomplete")

    def test_respond_failure_persists_only_authorized_evidence_and_keeps_503(self):
        self.put(self.a, "促销资格机密", visibility="owners")
        qa = self.app.state.qa
        while qa.retriever.index_next():
            pass
        self.model.target = [self.a]
        complete = self.model.complete

        def fail(task, data):
            if task == "respond":
                raise ModelRequestError(task, "sensitive provider payload", 2)
            return complete(task, data)

        with patch.object(self.model, "complete", side_effect=fail):
            response = self.ask([self.a], token=self.member_token)
        self.assertEqual(response.status_code, 503, response.text)
        body = response.json()
        self.assertEqual(body["code"], "model_unavailable")
        self.assertEqual(body["request_id"], response.headers["X-Request-ID"])
        self.assertEqual(len(body["evidence"]), 1)
        self.assertEqual(set(body["evidence"][0]), {"source_id", "project_id", "locator",
                                                   "knowledge_version_id", "applicable_project_ids"})
        self.assertEqual(body["evidence"][0]["project_id"], self.a)
        url = f"{PREFIX}/runs/{body['run_id']}"
        self.assertEqual(self.client.get(url, headers=self.token).status_code, 404)
        trace = self.client.get(url, headers=self.member_token).json()
        self.assertEqual(trace["status"], "failed")
        self.assertEqual(trace["failure"], {
            "code": "model_unavailable", "stage": "respond", "attempts": 2, "retry_count": 1,
        })
        self.assertEqual(trace["llm_calls"], 2)
        self.assertTrue(QA_TIMINGS <= trace["timings_ms"].keys())
        self.assertEqual({item["source_id"] for item in trace["context_refs"]},
                         {item["source_id"] for item in body["evidence"]})
        self.assertTrue(trace["retrieval"][0]["evidence_ids"])
        self.assertNotIn("sensitive provider payload", json.dumps(trace))

    def test_route_failure_records_empty_evidence(self):
        with patch.object(self.model, "complete", side_effect=ModelRequestError("route", "HTTP 401", 1)):
            response = self.ask([self.a])
        self.assertEqual(response.status_code, 503, response.text)
        body = response.json()
        self.assertEqual(body["evidence"], [])
        trace = self.app.state.qa.run(self.admin, body["run_id"])
        self.assertEqual(trace["failure"]["stage"], "route")
        self.assertEqual(trace["context_refs"], [])
        self.assertEqual(trace["retrieval"], [])
        self.assertEqual(trace["llm_calls"], 1)

    def test_revocation_during_failed_response_returns_no_evidence_or_run(self):
        user_id = self.client.get(f"{PREFIX}/auth/me", headers=self.member_token).json()["id"]
        self.model.target = [self.a]
        complete = self.model.complete

        def revoke(task, data):
            if task == "respond":
                self.store.set_membership(self.admin, self.a, user_id, None)
                raise ModelRequestError(task, "HTTP 503", 2)
            return complete(task, data)

        with patch.object(self.model, "complete", side_effect=revoke):
            response = self.ask([self.a], token=self.member_token)
        self.assertEqual(response.status_code, 404, response.text)
        self.assertEqual(set(response.json()), {"code", "request_id"})
        with self.store.database.connect() as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM qa_runs").fetchone()[0], 0)
