import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from harness.backend import create_app
from harness.backend.feishu import FeishuWorker
from harness.channels import FeishuAdapter


class Embeddings:
    name = "fixture"

    def embed(self, texts):
        return [[1.0] for _ in texts]


class AnswerModel:
    name = "fixture"

    def complete(self, task, data):
        if task == "interpret":
            return {"intent": "current"}
        if task == "select_projects":
            return {"action": "select", "project_ids": [data["evidence"][0]["project_id"]]}
        if task == "respond":
            return {"status": data["required_status"] or "answered", "answer": "报表每周四提交。",
                    "citation_ids": [row["id"] for row in data["evidence"][:1]]}
        raise AssertionError(task)

    def complete_json(self, task, _instructions, data, *, max_tokens):
        if task == "attribute_segments":
            project_id = data["projects"][0]["id"]
            return {"results": [{"id": unit["id"], "parts": [
                {"quote": None, "kind": "fact", "project_ids": [project_id]},
            ]} for unit in data["units"]]}, {}
        if task == "feishu_file_intent":
            if data["question"] == "把报表文件发给我":
                return {"kind": "file", "file_id": data["files"][0]["id"], "send_request_span": "发给我"}, {}
            if data["question"] == "报表什么时候提交？":
                return {"kind": "both", "file_id": data["files"][0]["id"],
                        "send_request_span": "报表什么时候提交？"}, {}
            return {"kind": "answer", "file_id": None}, {}
        raise AssertionError(task)


class Transport:
    def __init__(self):
        self.members = ["ou_reader"]
        self.roster_complete = True
        self.sent = []
        self.downloaded = []
        self.uploaded = []
        self.content = "报表每周四提交。\n".encode()

    def __call__(self, request):
        if request.method == "GET":
            return {"code": 0, "data": {"has_more": False, "member_total": len(self.members),
                                        "trigger_security_conf_limit": not self.roster_complete,
                                        "items": [{"member_id": member} for member in self.members]}}
        self.sent.append(request)
        return {"code": 0, "data": {"message_id": f"sent-{len(self.sent)}"}}

    def download(self, message_id, file_key):
        self.downloaded.append((message_id, file_key))
        return self.content

    def upload(self, filename, stream):
        self.uploaded.append((filename, stream.read()))
        return "file_uploaded"


class FeishuWorkerTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.app = create_app(Path(root.name), qa_model=AnswerModel(), embedder=Embeddings())
        self.store = self.app.state.store
        self.admin = self.store.bootstrap_admin("admin@example.com", "sample-password")
        self.reader = self.store.create_user("reader@example.com", "sample-password")
        self.other = self.store.create_user("other@example.com", "sample-password")
        self.project = self.store.create_project(self.admin, "数据平台")["id"]
        self.store.set_membership(self.admin, self.project, self.reader["id"], "member")
        self.transport = Transport()
        self.adapter = FeishuAdapter(workspace_id="tenant", application_id="app", transport=self.transport,
                                     verify_ingress=lambda *_: True)
        self.worker = FeishuWorker(app=self.app, adapter=self.adapter, operator_id=self.admin["id"],
                                   members={"ou_reader": self.reader["id"], "ou_other": self.other["id"]},
                                   bot_open_id="ou_bot", resources=self.transport)
        self.room = self.worker.bind_room("group", "报表项目群", [self.project])

    def event(self, key, *, text=None, file=None, ask=False, chat="group"):
        payload = {"header": {"event_type": "im.message.receive_v1", "event_id": f"event-{key}",
                              "tenant_key": "tenant", "app_id": "app"}, "event": {
            "sender": {"sender_type": "user", "sender_id": {"open_id": "ou_reader"}},
            "message": {"chat_type": "group", "chat_id": chat, "message_id": key,
                        "message_type": "file" if file else "text",
                        "content": json.dumps({"file_key": "file_received", "file_name": file} if file else {
                            "text": ("@_user_1 " if ask else "") + text,
                        }),
                        "mentions": [{"key": "@_user_1", "id": {"open_id": "ou_bot"}}] if ask else []},
        }}
        event, = self.adapter.parse_inbound(json.dumps(payload).encode())
        return event

    def index(self):
        while self.app.state.mixed.process_next():
            pass
        while self.store.process_next():
            pass
        while self.app.state.qa.retriever.index_next():
            pass

    def drain(self):
        while self.worker.process_next():
            pass

    def join_event(self, key, *, chat="group", member="ou_other"):
        payload = {
            "schema": "2.0",
            "header": {"event_type": "im.chat.member.user.added_v1", "event_id": key,
                       "tenant_key": "tenant", "app_id": "app"},
            "event": {"chat_id": chat, "external": False, "operator_id": {"open_id": "ou_reader"},
                      "users": [{"tenant_key": "tenant", "user_id": {"open_id": member}}]},
        }
        event, = self.adapter.parse_inbound(json.dumps(payload).encode())
        return event

    def test_prebound_newcomer_gains_only_the_main_group_project_after_verified_join(self):
        rival = self.store.create_project(self.admin, "旁项目")["id"]
        shared = self.store.queue_import(self.admin, "shared", "通用制度.txt", "请及时提交报表。", [], "project", "fixture")
        other_file = self.store.queue_import(self.admin, rival, "旁项目.txt", "仅旁项目成员可读。", [], "project", "fixture")
        with self.store.database.connect(write=True) as conn:
            # An explicit shared membership represents a pre-enrolled demo team member.
            conn.execute("INSERT INTO memberships VALUES (?, 'shared', 'member')", (self.other["id"],))
            self.store.database.bump_revision(conn)
        self.worker.accept(self.event("upload", file="报表.md"))
        self.drain()
        self.index()
        file_id = self.store.list_sources(self.reader, self.project)[0]["id"]
        headers = {"Authorization": f"Bearer {self.store.login(self.other['email'], 'sample-password')}"}
        with TestClient(self.app) as client:
            def get(path):
                return client.get(f"/api/v1{path}", headers=headers)

            self.assertEqual([p["id"] for p in get("/projects").json()], ["shared"])
            self.assertEqual(get(f"/sources/{shared['id']}/raw").status_code, 200)
            self.assertEqual(get(f"/sources/{file_id}/raw").status_code, 404)
            self.assertEqual(get(f"/projects/{self.project}/sources").status_code, 404)
            self.assertEqual(get(f"/sources/{other_file['id']}/raw").status_code, 404)
            self.assertTrue(self.worker.accept(self.join_event("joined")))
            self.assertEqual(get(f"/sources/{file_id}/raw").status_code, 404)
            self.transport.members.append("ou_other")
            self.drain()
            self.assertFalse(self.worker.accept(self.join_event("joined")))
            self.assertEqual({(p["id"], p["role"]) for p in get("/projects").json()},
                             {("shared", "member"), (self.project, "member")})
            self.assertEqual([row["id"] for row in get(f"/projects/{self.project}/sources").json()], [file_id])
            self.assertEqual(get(f"/sources/{file_id}/raw").content, self.transport.content)
            self.assertEqual(get(f"/sources/{other_file['id']}/raw").status_code, 404)
            result = client.post("/api/v1/qa/ask", headers=headers, json={
                "question": "报表什么时候提交？", "scope_project_ids": [self.project], "evidence_mode": "records",
            })
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.json()["citations"][0]["source_id"], file_id)
        self.assertEqual(self.transport.sent, [])

    def test_join_requires_confirmed_roster_and_preexisting_team_membership(self):
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT INTO memberships VALUES (?, 'shared', 'member')", (self.other["id"],))
        self.assertTrue(self.worker.accept(self.join_event("stale")))
        self.drain()
        self.assertEqual({row["id"] for row in self.store.list_projects(self.other)}, {"shared"})
        self.transport.members.append("ou_other")
        self.transport.roster_complete = False
        self.assertTrue(self.worker.accept(self.join_event("partial")))
        self.drain()
        self.assertEqual({row["id"] for row in self.store.list_projects(self.other)}, {"shared"})
        self.transport.roster_complete = True
        with self.store.database.connect(write=True) as conn:
            conn.execute("DELETE FROM memberships WHERE user_id=? AND project_id='shared'", (self.other["id"],))
            self.store.database.bump_revision(conn)
        self.assertTrue(self.worker.accept(self.join_event("not-enrolled")))
        self.drain()
        self.assertEqual(self.store.list_projects(self.other), [])
        self.assertFalse(self.worker.accept(self.join_event("unknown-room", chat="unbound")))
        self.assertFalse(self.worker.accept(self.join_event("unknown-user", member="ou_unbound")))
        rival = self.store.create_project(self.admin, "旁项目")["id"]
        self.worker.bind_room("collaboration", "协作群", [self.project, rival])
        self.assertFalse(self.worker.accept(self.join_event("joined-collaboration", chat="collaboration")))

    def test_group_text_is_appended_once_and_never_answers_without_mention(self):
        ordinary = self.event("msg1", text="报表每周四提交。")
        self.assertTrue(self.worker.accept(ordinary))
        self.assertFalse(self.worker.accept(ordinary.model_copy(update={"event_id": "other-receipt"})))
        self.assertFalse(self.worker.accept(self.event("other", text="不采集", chat="unknown")))
        self.drain()
        self.index()
        history = self.app.state.group_answers.messages(self.reader, self.room)
        self.assertEqual([row["event_id"] for row in history["messages"]], ["msg1"])
        self.assertEqual(self.transport.sent, [])

    def test_real_index_pending_status_answer_and_original_file_return(self):
        file_event = self.event("upload", file="报表.md")
        self.assertTrue(self.worker.accept(file_event))
        self.assertFalse(self.worker.accept(file_event))
        self.drain()
        self.assertTrue(self.worker.accept(self.event("pending", text="把报表文件发给我", ask=True)))
        self.drain()
        self.assertIn("正在处理", self.transport.sent[-1].body["content"])
        self.assertEqual(self.transport.uploaded, [])
        self.index()
        self.assertTrue(self.worker.accept(self.event("ask", text="报表什么时候提交？", ask=True)))
        self.assertTrue(self.worker.accept(self.event("get", text="把报表文件发给我", ask=True)))
        self.drain()
        sent = self.transport.sent
        self.assertTrue(any("报表每周四提交" in row.body["content"] for row in sent))
        self.assertEqual([(row.path, json.loads(row.body["content"])) for row in sent if row.body["msg_type"] == "file"],
                         [("/open-apis/im/v1/messages/get/reply", {"file_key": "file_uploaded"})])
        self.assertEqual(self.transport.uploaded, [("报表.md", self.transport.content)])
        self.assertEqual(self.transport.downloaded, [("upload", "file_received")])
        with self.store.database.connect() as conn:
            self.assertTrue(all(row["status"] == "sent" and row["receipt"] for row in
                                conn.execute("SELECT status, receipt FROM feishu_deliveries")))

    def test_file_delivery_rechecks_group_membership_before_upload(self):
        self.worker.accept(self.event("upload", file="报表.md"))
        self.drain()
        self.index()
        self.worker.accept(self.event("get", text="把报表文件发给我", ask=True))
        self.worker.process_next()
        self.transport.members.append("ou_other")
        self.drain()
        self.assertEqual(self.transport.uploaded, [])
        self.assertFalse(any(row.body["msg_type"] == "file" for row in self.transport.sent))
        with self.store.database.connect() as conn:
            receipt = conn.execute("SELECT status FROM feishu_deliveries WHERE source_id IS NOT NULL").fetchone()
            self.assertEqual(receipt["status"], "failed")

    def test_file_access_requires_current_room_membership_in_addition_to_project_role(self):
        self.store.set_membership(self.admin, self.project, self.other["id"], "member")
        self.worker.accept(self.event("upload", file="报表.md"))
        self.drain()
        self.index()
        self.assertEqual(len(self.store.list_sources(self.reader, self.project)), 1)
        self.assertEqual(self.store.list_sources(self.other, self.project), [])
        evidence, trace = self.app.state.qa.retriever.search(self.other, [self.project], "报表什么时候提交？")
        self.assertEqual(evidence, [])
        self.assertEqual(trace["lexical_ids"], [])
        self.assertEqual(trace["vector_ids"], [])
        # A verified member can read the already-ingested project file after joining.
        self.transport.members.append("ou_other")
        self.worker.accept(self.event("refresh", text="报表口径同步。"))
        self.drain()
        self.assertEqual(len(self.store.list_sources(self.other, self.project)), 1)

    def test_missing_download_scope_surfaces_as_failed_without_repeated_provider_calls(self):
        with patch.object(self.transport, "download", side_effect=PermissionError) as download:
            self.worker.accept(self.event("upload", file="报表.md"))
            self.drain()
        download.assert_called_once()
        self.worker.accept(self.event("get", text="把报表文件发给我", ask=True))
        self.drain()
        self.assertIn("处理失败", self.transport.sent[-1].body["content"])
        with self.store.database.connect() as conn:
            receipt = conn.execute("SELECT error FROM feishu_events WHERE error IS NOT NULL").fetchone()
            self.assertEqual(receipt["error"], "feishu_resource_permission_required")
