import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from fastapi.testclient import TestClient

from harness.backend import create_app
from harness.backend.feishu import FeishuWorker
from harness.backend.feishu_setup import FeishuSetup
from harness.backend.teams import TeamService
from harness.channels import FeishuAdapter


class MemberSourceTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(TemporaryDirectory())
        self.minute_permission = "edit"
        self.in_group = True
        self.owner_in_group = True
        self.wire = Mock(side_effect=self.provider)
        self.setup = FeishuSetup("", FeishuAdapter(
            workspace_id="tenant", application_id="app", transport=self.wire, verify_ingress=lambda *_: False,
        ))
        self.app = create_app(Path(root), qa_model=Mock(), embedder=Mock(), feishu_setup=self.setup)
        self.store = self.app.state.store
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)
        self.owner, self.owner_auth = self.account("owner")
        self.member, self.member_auth = self.account("member")
        self.outside, self.outside_auth = self.account("outside")
        self.team = self.call("POST", "/teams", self.owner_auth, 201, {"name": "营销"})
        self.setup.team_id = self.team["id"]
        self.base = f"/teams/{self.team['id']}"
        self.call("POST", "/teams/join", self.member_auth, 200, {"invite_code": self.team["inviteCode"]})
        self.project = self.call("POST", self.base + "/projects", self.owner_auth, 201, {
            "name": "618", "bound_group_ids": ["internal-main"], "new_external_groups": [{
                "id": "internal-main", "platform": "internal", "platformLabel": "内部",
                "groupName": "项目主群", "isMultiProject": False,
            }],
        })["id"]
        self.path = self.base + f"/projects/{self.project}"
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT INTO memberships VALUES (?, ?, 'member')", (self.member["id"], self.project))
            for user, open_id in ((self.owner, "ou_owner"), (self.member, "ou_member")):
                conn.execute("INSERT INTO team_feishu_identities VALUES (?, ?, 'app', 'tenant', ?)",
                             (self.team["id"], user["id"], open_id))
        self.service = TeamService(self.store, self.setup, self.app.state.feishu_minutes)

    def account(self, name):
        user = self.store.create_user(name + "@example.test", "testing-password")
        return user, {"Authorization": "Bearer " + self.store.login(user["email"], "testing-password")}

    def call(self, method, path, headers, status=200, body=None):
        response = self.client.request(method, "/api/v1" + path, headers=headers, json=body)
        self.assertEqual(response.status_code, status, response.text)
        return response.json() if response.headers.get("content-type", "").startswith("application/json") else None

    def provider(self, request):
        if request.path == "/open-apis/im/v1/chats":
            return {"code": 0, "data": {"has_more": False, "items": [
                {"chat_id": "oc_visible", "name": "可见协作群"}, {"chat_id": "oc_hidden", "name": "其他群"},
            ]}}
        if request.path.endswith("/members") and "/im/" in request.path:
            ids = ["ou_owner", "ou_member"] if "oc_visible" in request.path and self.in_group else ["ou_owner"]
            if "oc_visible" in request.path and not self.owner_in_group:
                ids = [key for key in ids if key != "ou_owner"]
            return {"code": 0, "data": {"has_more": False, "member_total": len(ids),
                                        "items": [{"member_id": key} for key in ids]}}
        if "/im/v1/chats/" in request.path:
            return {"code": 0, "data": {"chat_mode": "group", "external": False, "tenant_key": "tenant"}}
        if request.path.endswith("/calendars"):
            return {"code": 0, "data": {"has_more": False, "calendar_list": [
                {"calendar_id": "demo", "type": "shared", "role": "owner"},
            ]}}
        if request.path.endswith("/instance_view"):
            return {"code": 0, "data": {"items": [{
                "summary": "项目周会", "start_time": {"timestamp": str(int(request.query["start_time"]) + 300)},
                "vchat": {"vc_type": "vc", "meeting_url": "https://vc.feishu.cn/j/123456789"},
            }]}}
        if "/drive/" in request.path:
            return {"code": 0, "data": {"items": [
                {"member_id": "ou_member", "member_type": "openid", "perm": self.minute_permission},
            ]}}
        if request.path.endswith("/artifacts"):
            return {"code": 0, "data": {"summary": "会议纪要", "transcript": "618 项目按计划上线。"}}
        if "/minutes/v1/" in request.path:
            return {"code": 0, "data": {"minute": {"title": "项目纪要", "owner_id": "ou_owner"}}}
        raise AssertionError(request.path)

    @staticmethod
    def group_source(chat="oc_visible"):
        return {
            "data_sources": [{"id": "ds-" + chat, "kind": "group_chat", "provider": "feishu",
                              "providerLabel": "飞书", "name": "协作群", "externalRefId": chat}],
            "new_external_groups": [{"id": chat, "platform": "feishu", "platformLabel": "飞书",
                                     "groupName": "协作群", "isMultiProject": True}],
        }

    def sources(self):
        return self.call("GET", "/teams", self.owner_auth)[0]["projects"][0]["dataSources"]

    def test_member_can_list_own_groups_and_existing_calendar_directory(self):
        self.setup.refresh_groups()
        listing = self.call("GET", self.base + "/feishu/groups", self.member_auth)
        self.assertEqual([group["id"] for group in listing["groups"]], ["oc_visible"])
        meetings = self.call("GET", self.base + "/feishu/calendar-meetings", self.member_auth)
        self.assertEqual(meetings["status"], "ready")
        self.assertEqual(meetings["meetings"][0]["meetingNumber"], "123456789")
        for suffix in ("/feishu/groups", "/feishu/calendar-meetings"):
            self.call("GET", self.base + suffix, self.outside_auth, 404)
        with self.store.database.connect(write=True) as conn:
            conn.execute("DELETE FROM team_feishu_identities WHERE user_id=?", (self.member["id"],))
        for suffix in ("/feishu/groups", "/feishu/calendar-meetings"):
            self.call("GET", self.base + suffix, self.member_auth, 403)

    def test_queued_source_rechecks_membership_instead_of_trusting_cached_picker(self):
        self.setup.refresh_groups()
        visible = self.call("GET", self.base + "/feishu/groups", self.member_auth)
        self.assertEqual([group["id"] for group in visible["groups"]], ["oc_visible"])
        job = self.call("POST", self.path + "/source-requests", self.member_auth, 202, self.group_source())
        self.in_group = False
        self.assertTrue(self.service.process_project_request())
        status = self.call("GET", self.base + "/project-requests/" + job["id"], self.member_auth)
        self.assertEqual((status["status"], status["error"]), ("failed", "feishu_group_not_verified"))
        self.assertEqual(self.sources(), [])

    def test_member_adds_verified_group_without_granting_membership(self):
        with self.store.database.connect() as conn:
            before = conn.execute("SELECT * FROM memberships ORDER BY user_id,project_id").fetchall()
        self.call("PUT", self.path + "/data-sources", self.member_auth, 204, self.group_source())
        self.assertEqual(self.sources()[0]["externalRefId"], "oc_visible")
        with self.store.database.connect() as conn:
            after = conn.execute("SELECT * FROM memberships ORDER BY user_id,project_id").fetchall()
        self.assertEqual([tuple(row) for row in after], [tuple(row) for row in before])

    def test_member_contributed_group_syncs_without_manager_in_group(self):
        self.owner_in_group = False
        self.call("PUT", self.path + "/data-sources", self.member_auth, 204, self.group_source())
        adapter = FeishuAdapter(workspace_id="tenant", application_id="app", transport=self.wire,
                                verify_ingress=lambda *_: True)
        worker = FeishuWorker(app=self.app, adapter=adapter, operator_id=self.owner["id"],
                              members={"ou_owner": self.owner["id"], "ou_member": self.member["id"]},
                              bot_open_id="ou_bot", resources=self.wire)
        payload = {"header": {"event_type": "im.message.receive_v1", "event_id": "member-source-note",
                               "tenant_key": "tenant", "app_id": "app"}, "event": {
            "sender": {"sender_type": "user", "sender_id": {"open_id": "ou_member"}},
            "message": {"chat_type": "group", "chat_id": "oc_visible", "message_id": "note-1",
                        "message_type": "text", "content": '{"text":"618 项目周五验收。"}'},
        }}
        event, = worker.adapter.parse_inbound(json.dumps(payload).encode())
        self.assertTrue(worker.accept(event))
        self.assertTrue(worker.process_next())
        with self.store.database.connect() as conn:
            status = conn.execute("SELECT status,error FROM feishu_events").fetchone()
            self.assertEqual(tuple(status), ("done", None))
            source = conn.execute('''SELECT c.actor_id,p.project_id FROM room_messages m
                JOIN containers c ON c.id=m.container_id JOIN container_projects p ON p.container_id=c.id''').fetchone()
            self.assertEqual(tuple(source), (self.member["id"], self.project))
        with self.store.database.connect(write=True) as conn:
            conn.execute("DELETE FROM memberships WHERE user_id=? AND project_id=?", (self.member["id"], self.project))
        payload["header"]["event_id"] = "member-source-note-revoked"
        payload["event"]["message"]["message_id"] = "note-2"
        event, = worker.adapter.parse_inbound(json.dumps(payload).encode())
        self.assertTrue(worker.accept(event))
        self.assertTrue(worker.process_next())
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM room_messages").fetchone()[0], 1)
            self.assertEqual(conn.execute("SELECT count(*) FROM feishu_events WHERE error='feishu_source_operator_not_verified'").fetchone()[0], 1)

    def test_member_cannot_guess_hidden_group_or_register_unused_group(self):
        self.call("PUT", self.path + "/data-sources", self.member_auth, 404, self.group_source("oc_hidden"))
        body = self.group_source()
        body["new_external_groups"].append({"id": "oc_unused", "platform": "feishu", "platformLabel": "飞书",
                                            "groupName": "无关群", "isMultiProject": True})
        self.call("PUT", self.path + "/data-sources", self.member_auth, 403, body)
        self.assertEqual(self.sources(), [])

    def test_member_can_append_but_cannot_replace_or_remove_sources_or_manage_project(self):
        self.call("PUT", self.path + "/data-sources", self.owner_auth, 204, self.group_source())
        self.call("PUT", self.path + "/data-sources", self.member_auth, 403, {"data_sources": []})
        changed = self.group_source()
        changed["data_sources"][0]["name"] = "改写来源"
        self.call("PUT", self.path + "/data-sources", self.member_auth, 403, changed)
        self.call("PATCH", self.path, self.member_auth, 403, {"name": "篡改项目"})
        self.call("PUT", self.path + "/groups", self.member_auth, 403, {"bound_group_ids": ["oc_visible"]})
        self.call("DELETE", self.path, self.member_auth, 403)

    def test_member_queue_preserves_latest_sources_and_rechecks_project_access(self):
        job = self.call("POST", self.path + "/source-requests", self.member_auth, 202, self.group_source())
        self.assertEqual(self.sources(), [])
        old = {"id": "doc", "kind": "document", "provider": "internal", "providerLabel": "内部", "name": "已有资料"}
        self.call("PUT", self.path + "/data-sources", self.owner_auth, 204, {"data_sources": [old]})
        self.assertTrue(self.service.process_project_request())
        status = self.call("GET", self.base + "/project-requests/" + job["id"], self.member_auth)
        self.assertEqual(status["status"], "ready")
        self.assertEqual({row["id"] for row in self.sources()}, {"doc", "ds-oc_visible"})
        self.call("GET", self.base + "/project-requests/" + job["id"], self.outside_auth, 404)
        job = self.call("POST", self.path + "/source-requests", self.member_auth, 202, self.group_source("oc_hidden"))
        with self.store.database.connect(write=True) as conn:
            conn.execute("DELETE FROM memberships WHERE user_id=? AND project_id=?", (self.member["id"], self.project))
        self.assertTrue(self.service.process_project_request())
        self.call("GET", self.base + "/project-requests/" + job["id"], self.member_auth, 404)
        self.call("PUT", self.path + "/data-sources", self.member_auth, 404, self.group_source())

    def test_member_can_add_only_meetings_in_existing_visible_directory(self):
        def source(number):
            return {"id": "meeting-" + number, "kind": "meeting", "provider": "feishu_meeting",
                    "providerLabel": "飞书会议", "name": "周会", "externalRefId": number}
        self.call("PUT", self.path + "/data-sources", self.member_auth, 204, {"data_sources": [source("123456789")]})
        self.call("PUT", self.path + "/data-sources", self.member_auth, 404,
                  {"data_sources": [*self.sources(), source("987654321")]})

    def test_minutes_import_allows_verified_project_member_and_keeps_source_acl(self):
        minute = {"id": "minutes", "kind": "meeting", "provider": "feishu_minutes", "providerLabel": "飞书妙记",
                  "name": "会议纪要", "externalRefId": "https://demo.feishu.cn/minutes/obcnq3b9jl72l83w4f149w9c"}
        self.minute_permission = "view"
        self.call("PUT", self.path + "/data-sources", self.member_auth, 403, {"data_sources": [minute]})
        self.assertEqual(self.sources(), [])
        self.minute_permission = "edit"
        self.call("PUT", self.path + "/data-sources", self.member_auth, 204, {"data_sources": [minute]})
        self.assertTrue(self.app.state.feishu_minutes.process_next())
        result = self.call("GET", self.path + "/feishu-minutes/minutes", self.member_auth)
        self.assertEqual(result["status"], "imported")
