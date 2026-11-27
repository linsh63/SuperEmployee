import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from harness.backend import create_app
from harness.backend.store import StoreError
from harness.qa.__main__ import main as qa_main
from harness.qa.providers import ChatModel


PREFIX = "/api/v1"


class ChatModelTests(unittest.TestCase):
    def test_retries_transient_overload_with_thinking_disabled(self):
        request = httpx.Request("POST", "https://api.deepseek.com/chat/completions")
        overloaded = httpx.Response(503, request=request)
        success = httpx.Response(200, request=request, json={
            "choices": [{"message": {"content": '{"status":"answered"}'}}],
        })
        model = ChatModel("https://api.deepseek.com", "test-key", "deepseek-flash")
        with (
            patch("harness.qa.providers.httpx.post", side_effect=[overloaded, success]) as post,
            patch("harness.qa.providers.sleep") as pause,
        ):
            self.assertEqual(model.complete("respond", {}), {"status": "answered"})
        self.assertEqual(post.call_count, 2)
        pause.assert_called_once()
        self.assertEqual(post.call_args.kwargs["json"]["thinking"], {"type": "disabled"})

    def test_nonretryable_provider_error_reports_only_safe_diagnostics(self):
        request = httpx.Request("POST", "https://api.deepseek.com/chat/completions")
        response = httpx.Response(401, request=request, text="sensitive provider response")
        model = ChatModel("https://api.deepseek.com", "test-key", "deepseek-flash")
        with patch("harness.qa.providers.httpx.post", return_value=response) as post:
            with self.assertRaisesRegex(StoreError, r"respond.*HTTP 401"):
                model.complete("respond", {})
        post.assert_called_once()


class TestEmbeddings:
    name = "test-embeddings"

    def embed(self, texts):
        return [[1.0, 0.0] if "促销" in text else [0.0, 1.0] for text in texts]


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

    def test_citations_must_come_from_the_current_evidence(self):
        self.model.target = [self.a]
        self.model.invalid_citations = True
        response = self.ask([self.a])
        self.assertEqual(response.status_code, 502, response.text)
        self.assertEqual(response.json()["code"], "invalid_model_output")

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
