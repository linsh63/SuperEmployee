from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fastapi.testclient import TestClient

from harness.backend import create_app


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

    def ask(self, team_id, question="618营销 · 通用 权重是多少？", token=None, expected=200):
        return self.call("POST", "/chat/ask", token, expected, json={
            "team_id": team_id, "session_id": "browser-session", "content": question,
        })

    def test_team_scope_history_and_session_lifecycle(self):
        key = self.team["id"]
        first = self.ask(key)
        self.assertEqual(first["status"], "answered")
        self.assertEqual([row["source_id"] for row in first["citations"]], [self.source])
        self.assertTrue(first["processing_steps"])
        self.assertIsInstance(first["timeline"], list)
        self.assertNotIn("conversation_id", first)
        second = self.ask(key, "那么具体是多少？")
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
