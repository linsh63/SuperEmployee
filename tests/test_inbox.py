"""Recipient and outbox behavior through the browser and worker entry points."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from harness.backend import create_app
from harness.backend.__main__ import main


PASSWORD = "testing-password"
INBOX = "/api/v1/inbox"


class Embeddings:
    name = "inbox-test"

    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


class InboxTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.model = Mock(spec=["name", "complete"])
        self.model.name = "test-inbox"
        self.app = create_app(self.root, qa_model=self.model, embedder=Embeddings())
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)
        self.store = self.app.state.store
        self.author = self.store.bootstrap_admin("author@example.com", PASSWORD)
        self.owner = self.store.create_user("owner@example.com", PASSWORD)
        self.member = self.store.create_user("member@example.com", PASSWORD)
        self.project = self.store.create_project(self.author, "协作项目")["id"]
        self.store.set_membership(self.author, self.project, self.owner["id"], "owner")
        self.store.set_membership(self.author, self.project, self.member["id"], "member")
        self.author_headers = self.headers(self.author)
        self.owner_headers = self.headers(self.owner)
        self.member_headers = self.headers(self.member)

    def headers(self, actor):
        token = self.store.login(actor["email"], PASSWORD)
        return {"Authorization": f"Bearer {token}"}

    def change(self, rule_key="review"):
        source = self.client.post(f"/api/v1/projects/{self.project}/sources", headers=self.author_headers, json={
            "filename": f"{rule_key}.txt", "content": "供审阅的审批条件。", "governed": True,
        })
        self.assertEqual(source.status_code, 202, source.text)
        self.assertTrue(self.store.process_next())
        response = self.client.post("/api/v1/changes", headers=self.author_headers, json={
            "project_id": self.project, "rule_key": rule_key, "source_id": source.json()["id"],
        })
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()["id"]

    def queue(self, *, headers=None, **fields):
        return self.client.post(f"{INBOX}/deliveries", headers=headers or self.author_headers, json=fields)

    def worker_once(self):
        args = ["harness.backend", "--data-dir", str(self.root), "worker", "--once"]
        with patch("sys.argv", args):
            self.assertIsNone(main())

    def test_queued_review_delivers_once_and_read_is_recipient_only(self):
        change = self.change()
        body = dict(operation_id="review-occurrence", kind="change_review", resource_id=change,
                    recipient_id=self.owner["id"])
        queued = self.queue(**body)
        self.assertEqual(queued.status_code, 202, queued.text)
        item_id = queued.json()["id"]
        self.assertEqual(queued.json()["status"], "queued")
        self.assertEqual(self.queue(**body).json()["id"], item_id)
        self.assertEqual(self.client.get(INBOX, headers=self.owner_headers).json(), [])
        self.worker_once()
        self.worker_once()
        status = self.client.get(f"{INBOX}/deliveries/{item_id}", headers=self.author_headers)
        self.assertEqual(status.json()["status"], "delivered")
        messages = self.client.get(INBOX, headers=self.owner_headers).json()
        self.assertEqual([message["id"] for message in messages], [item_id])
        self.assertEqual(messages[0]["resource_path"], f"/api/v1/changes/{change}")
        self.assertTrue(messages[0]["unread"])
        self.assertEqual(self.client.get(f"{INBOX}/{item_id}", headers=self.member_headers).status_code, 404)
        self.assertEqual(self.client.get(f"{INBOX}/deliveries/{item_id}", headers=self.owner_headers).status_code, 404)
        self.assertEqual(self.client.post(f"{INBOX}/{item_id}/read", headers=self.member_headers).status_code, 404)
        read = self.client.post(f"{INBOX}/{item_id}/read", headers=self.owner_headers)
        self.assertFalse(read.json()["unread"])
        self.assertEqual(self.client.post(f"{INBOX}/{item_id}/read", headers=self.owner_headers).json(), read.json())
        self.assertEqual(self.queue(**body).json()["id"], item_id)

    def test_recipient_demotion_before_delivery_cancels_the_original_item(self):
        body = dict(operation_id="revoked-occasion", kind="change_review", resource_id=self.change(),
                    recipient_id=self.owner["id"])
        queued = self.queue(**body)
        self.assertEqual(queued.status_code, 202, queued.text)
        item_id = queued.json()["id"]
        self.store.set_membership(self.author, self.project, self.owner["id"], "member")
        self.worker_once()
        status = self.client.get(f"{INBOX}/deliveries/{item_id}", headers=self.author_headers).json()
        self.assertEqual(status["status"], "cancelled")
        self.assertEqual(self.client.get(INBOX, headers=self.owner_headers).json(), [])
        self.assertEqual(self.client.get(f"{INBOX}/{item_id}", headers=self.owner_headers).status_code, 404)
        self.store.set_membership(self.author, self.project, self.owner["id"], "owner")
        same = self.queue(**body).json()
        self.assertEqual((same["id"], same["status"]), (item_id, "cancelled"))

    def test_opening_delivered_review_rechecks_permission(self):
        queued = self.queue(operation_id="review-now", kind="change_review", resource_id=self.change(),
                            recipient_id=self.owner["id"])
        item_id = queued.json()["id"]
        self.worker_once()
        self.assertEqual(self.client.get(f"{INBOX}/{item_id}", headers=self.owner_headers).status_code, 200)
        self.store.set_membership(self.author, self.project, self.owner["id"], "member")
        self.assertEqual(self.client.get(INBOX, headers=self.owner_headers).json(), [])
        self.assertEqual(self.client.get(f"{INBOX}/{item_id}", headers=self.owner_headers).status_code, 404)
        self.assertEqual(self.client.post(f"{INBOX}/{item_id}/read", headers=self.owner_headers).status_code, 404)

    def test_answer_delivery_keeps_run_ownership_and_current_project_gate(self):
        source = self.client.post(f"/api/v1/projects/{self.project}/sources", headers=self.author_headers, json={
            "filename": "证据.txt", "content": "交接材料由负责人审核。",
        }).json()["id"]
        self.assertTrue(self.store.process_next())
        self.assertTrue(self.app.state.qa.retriever.index_next())
        question = "交接材料由谁审核？"
        self.model.complete.side_effect = [
            {"action": "search", "project_ids": [self.project], "query": question},
            {"status": "answered", "answer": "由负责人审核。", "citation_ids": [source + ":1"]},
        ]
        answer = self.client.post("/api/v1/answers", headers=self.member_headers, json={
            "question": question, "scope": {"kind": "projects", "project_ids": [self.project]},
        })
        self.assertEqual(answer.status_code, 200, answer.text)
        run_id = answer.json()["run_id"]
        body = dict(operation_id="answer-occasion", kind="answer", resource_id=run_id,
                    recipient_id=self.member["id"])
        self.assertEqual(self.queue(**body).status_code, 404)
        queued = self.queue(headers=self.member_headers, **body)
        self.assertEqual(queued.status_code, 202, queued.text)
        self.worker_once()
        message = self.client.get(f"{INBOX}/{queued.json()['id']}", headers=self.member_headers)
        self.assertEqual(message.json()["resource_path"], f"/api/v1/runs/{run_id}")
        self.assertEqual(self.client.get(message.json()["resource_path"],
                                         headers=self.member_headers).json()["answer"], "由负责人审核。")
        self.store.set_membership(self.author, self.project, self.member["id"], None)
        self.assertEqual(self.client.get(f"{INBOX}/{queued.json()['id']}", headers=self.member_headers).status_code, 404)

    def test_unauthorized_sender_and_different_idempotent_parameters_are_rejected(self):
        first, second = self.change(), self.change("another-review")
        body = dict(operation_id="review", kind="change_review", resource_id=first, recipient_id=self.owner["id"])
        self.assertEqual(self.queue(headers=self.member_headers, **body).status_code, 404)
        self.assertEqual(self.queue(**body).status_code, 202)
        self.assertEqual(self.queue(**{**body, "resource_id": second}).status_code, 409)
        self.assertEqual(self.queue(**{**body, "operation_id": "bad-recipient",
                                      "recipient_id": self.member["id"]}).status_code, 404)

    def test_parallel_workers_cannot_deliver_twice(self):
        queued = self.queue(operation_id="parallel", kind="change_review", resource_id=self.change(),
                            recipient_id=self.owner["id"])
        self.assertEqual(queued.status_code, 202, queued.text)
        with ThreadPoolExecutor(max_workers=2) as workers:
            processed = list(workers.map(lambda _: self.app.state.inbox.process_next(), range(2)))
        self.assertEqual(sorted(processed), [False, True])
        self.assertEqual(len(self.client.get(INBOX, headers=self.owner_headers).json()), 1)
