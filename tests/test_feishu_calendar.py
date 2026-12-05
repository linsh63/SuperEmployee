from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from fastapi.testclient import TestClient

from harness.backend import create_app
from harness.backend.feishu_setup import FeishuSetup
from harness.channels import FeishuAdapter


class FeishuCalendarTests(unittest.TestCase):
    def setUp(self):
        self.wire = Mock()
        self.setup = FeishuSetup("", FeishuAdapter(workspace_id="tenant", application_id="app", transport=self.wire,
                                                   verify_ingress=lambda *_: False))
        root = self.enterContext(TemporaryDirectory())
        app = create_app(Path(root), qa_model=Mock(), embedder=Mock(), feishu_setup=self.setup)
        self.store = app.state.store
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.owner, self.owner_auth = self.account("owner")
        self.reader, self.reader_auth = self.account("reader")
        self.other, self.other_auth = self.account("other")
        team = self.client.post("/api/v1/teams", json={"name": "电商"}, headers=self.owner_auth).json()
        self.setup.team_id = team["id"]
        response = self.client.post("/api/v1/teams/join", json={"invite_code": team["inviteCode"]}, headers=self.reader_auth)
        self.assertEqual(response.status_code, 200)
        self.path = f"/api/v1/teams/{team['id']}/feishu/calendar-meetings"

    def account(self, name):
        email = name + "@example.test"
        user = self.store.create_user(email, "sample-password")
        return user, {"Authorization": "Bearer " + self.store.login(email, "sample-password")}

    def bind_owner(self):
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT INTO team_feishu_identities VALUES (?, ?, ?, ?, ?)",
                         (self.setup.team_id, self.owner["id"], "app", "tenant", "ou_owner"))

    def test_calendar_directory_requires_team_membership_and_bound_identity(self):
        for headers, status in ((self.reader_auth, 403), (self.other_auth, 404), (self.owner_auth, 403)):
            self.assertEqual(self.client.get(self.path, headers=headers).status_code, status)
        self.wire.assert_not_called()
        self.bind_owner()
        self.wire.return_value = {"code": 99991672}
        self.assertEqual(self.client.get(self.path, headers=self.owner_auth).json(), {
            "status": "permission_required", "meetings": [],
        })

    def test_lists_next_instances_from_app_owned_calendars_with_provider_titles(self):
        self.bind_owner()

        def response(request):
            if request.path.endswith("/calendars"):
                return {"code": 0, "data": {"calendar_list": [
                    {"calendar_id": "other_calendar", "type": "shared", "role": "reader"},
                    {"calendar_id": "project@example.test", "type": "shared", "role": "owner"},
                ], "has_more": False}}
            self.assertIn("project%40example.test", request.path)
            start = int(request.query["start_time"])

            def event(number, title, offset, **fields):
                return {"summary": title, "start_time": {"timestamp": str(start + offset)},
                        "vchat": {"vc_type": "vc", "meeting_url": f"vc.feishu.cn/j/{number}"}, **fields}

            return {"code": 0, "data": {"items": [
                event("123456789", "项目周会", 300), event("123456789", "下一场周会", 600),
                event("222222222", "私密", 200, visibility="private"),
                event("333333333", "已取消", 200, status="cancelled"),
                event("444444444", "已结束", -10),
            ]}}

        self.wire.side_effect = response
        result = self.client.get(self.path, headers=self.owner_auth)
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["status"], "ready")
        meeting, = result.json()["meetings"]
        self.assertEqual((meeting["meetingNumber"], meeting["name"]), ("123456789", "项目周会"))
        self.assertEqual(self.wire.call_count, 2)

    def test_configured_shared_calendar_requires_current_read_access(self):
        self.bind_owner()
        self.setup.calendar.calendar_ids = ("project@example.test",)
        self.wire.return_value = {"code": 0, "data": {
            "calendar_id": "project@example.test", "type": "shared", "role": "free_busy_reader",
        }}
        result = self.client.get(self.path, headers=self.owner_auth).json()
        self.assertEqual(result, {"status": "calendar_access_required", "meetings": []})
        self.assertEqual(self.wire.call_args.args[0].path, "/open-apis/calendar/v4/calendars/project%40example.test")

    def test_configured_shared_calendar_accepts_feishu_flat_calendar_details(self):
        self.bind_owner()
        self.setup.calendar.calendar_ids = ("project@example.test",)
        self.wire.side_effect = [
            {"code": 0, "data": {"calendar_id": "project@example.test", "type": "shared", "role": "reader"}},
            {"code": 0, "data": {"items": []}},
        ]
        result = self.client.get(self.path, headers=self.owner_auth).json()
        self.assertEqual(result, {"status": "ready", "meetings": []})
        self.assertTrue(self.wire.call_args.args[0].path.endswith('/events/instance_view'))
