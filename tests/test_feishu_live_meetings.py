import json
from email.utils import formatdate
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from harness.backend import create_app
from harness.backend.feishu import FeishuWorker
from harness.backend.feishu_live_meetings import FeishuLiveMeetings
from harness.channels import FeishuAdapter
from harness.channels.feishu_sdk import FeishuSDK
from tests.test_mixed_ingestion import Embeddings


APP, TENANT, BOT, HOST = "cli_test", "tenant_test", "ou_bot", "ou_host"
NUMBER, MEETING = "123456789", 7012345678901234567


class LiveMeetingsTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.model = SimpleNamespace(name="test-model", complete_json=Mock(return_value=(
            {"summary": "运营需要在周五交接，技术风险仍待确认。"}, {},
        )))
        self.app = create_app(Path(directory), qa_model=self.model, embedder=Embeddings())
        self.store = self.app.state.store
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)
        self.owner, self.owner_headers = self.account("owner")
        self.reader, self.reader_headers = self.account("reader")
        team = self.request("POST", "/teams", 201, {"name": "产品团队"})
        self.team_id = team["id"]
        self.request("POST", "/teams/join", 200, {"invite_code": team["inviteCode"]}, reader=True)
        self.project_path = f"/teams/{self.team_id}/projects"
        self.project_id = self.request("POST", self.project_path, 201, {
            "name": "上线项目", "bound_group_ids": ["main"], "new_external_groups": [
                {"id": "main", "platform": "internal", "platformLabel": "站内", "groupName": "上线项目", "isMultiProject": False},
            ],
        })["id"]
        self.source_path = f"{self.project_path}/{self.project_id}/data-sources"
        self.sessions_path = f"/teams/{self.team_id}/feishu/meetings"
        self.now = 1_790_000_000
        self.transport = Mock(return_value={"code": 0, "data": {"meeting": {"id": str(MEETING)}}})
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT INTO team_feishu_identities VALUES (?, ?, ?, ?, ?)",
                         (self.team_id, self.owner["id"], APP, TENANT, HOST))
            conn.executemany("INSERT INTO memberships VALUES (?, ?, 'member')",
                             [(self.owner["id"], self.project_id), (self.reader["id"], self.project_id)])
        self.worker = FeishuLiveMeetings(self.store, self.app.state.mixed, self.model,
                                         team_id=self.team_id, app_id=APP, tenant_id=TENANT,
                                         bot_open_id=BOT, transport=self.transport, clock=lambda: self.now,
                                         poll_invites=False)

    def account(self, name):
        actor = self.store.create_user(f"{name}@example.com", "testing-password")
        return actor, {"Authorization": "Bearer " + self.store.login(actor["email"], "testing-password")}

    def request(self, method, path, expected=200, body=None, *, reader=False):
        response = self.client.request(method, "/api/v1" + path, json=body,
                                       headers=self.reader_headers if reader else self.owner_headers)
        self.assertEqual(response.status_code, expected, response.text)
        return response.json() if response.content else None

    def binding(self, *, enabled=True, project=None):
        sources = [{"id": "upcoming", "kind": "meeting", "provider": "feishu_minutes", "providerLabel": "飞书妙记",
                    "name": "https://vc.feishu.cn/j/123456789"}] if enabled else []
        path = f"{self.project_path}/{project}/data-sources" if project else self.source_path
        self.request("PUT", path, 204, {"data_sources": sources})

    def project(self, name, group):
        return self.request("POST", self.project_path, 201, {
            "name": name, "bound_group_ids": [group], "new_external_groups": [
                {"id": group, "platform": "internal", "platformLabel": "站内", "groupName": name, "isMultiProject": False},
            ],
        })["id"]

    def payload(self, name, body, *, event_id="event-1", timestamp=None, tenant=TENANT):
        stamp = self.now * 1000 if timestamp is None else timestamp
        return {"schema": "2.0", "header": {"app_id": APP, "tenant_key": tenant,
                                            "event_id": event_id, "create_time": str(stamp),
                                            "event_type": f"vc.bot.meeting_{name}_v1"}, "event": body}

    def invite(self, *, inviter=HOST, tenant=TENANT, host=HOST, meeting=MEETING, event_id="invite"):
        return self.payload("invited", {
            "meeting": {"id": meeting, "meeting_no": NUMBER, "topic": "项目周会", "host_user": {"id": {"open_id": host}}},
            "bot": {"id": {"open_id": BOT}}, "inviter": {"id": {"open_id": inviter}},
            "call_id": "call-123", "invite_time": self.now,
        }, tenant=tenant, event_id=event_id)

    def captions(self, text, *, stamp=None, event_id="activity", sentence="s-1", meeting=MEETING):
        return self.payload("activity", {"meeting": {"id": meeting}, "meeting_activity_items": [{
            "activity_event_type": "transcript_received",
            "transcript_received_items": [{"sentence_id": sentence, "speaker": {"id": {"open_id": HOST}, "name": "运营同事"},
                                           "text": text, "start_time_ms": "1000", "end_time_ms": "4000"}],
        }]}, event_id=event_id, timestamp=stamp)

    def end(self):
        return self.payload("ended", {"meeting": {"id": MEETING, "end_time": self.now}}, event_id="ended")

    def enterprise(self, kind="started", *, host=HOST, tenant=TENANT, meeting=MEETING):
        event = self.payload(kind, {"meeting": {
            "id": str(meeting), "meeting_no": NUMBER, "topic": "项目周会", "host_user": {"id": {"open_id": host}},
        }}, tenant=tenant, event_id=f"enterprise-{kind}-{meeting}")
        event["header"]["event_type"] = f"vc.meeting.all_meeting_{kind}_v1"
        return event

    def test_enterprise_start_uses_bound_project_and_archives_after_enterprise_end(self):
        self.binding()
        self.worker.auto_join_bound_meetings = True
        self.assertTrue(self.worker.accept(self.enterprise()))
        self.assertFalse(self.worker.accept(self.enterprise()))
        self.assertFalse(self.worker.accept(self.invite()))
        self.assertTrue(self.worker.process_next())
        join = self.transport.call_args.args[0]
        self.assertEqual(join.body, {"join_type": 1, "join_identify": {"meeting_no": NUMBER}})
        self.assertTrue(self.worker.accept(self.enterprise("ended")))
        self.transport.return_value = {"code": 0, "data": {"events": [{
            "event_id": "caption", "payload": {"activity_event_type": "transcript_received", "meeting": {"id": MEETING},
            "transcript_received_items": [{"sentence_id": "s1", "text": "运营周五交接。"}]},
        }]}}
        self.assertTrue(self.worker.process_next())
        self.now += 10
        self.assertTrue(self.worker.process_next())
        session, = self.request("GET", self.sessions_path)
        self.assertEqual(session["status"], "archived")
        item, = self.request("GET", f"/space/items?team_id={self.team_id}")
        self.assertIn("运营周五交接。", item["content"])

    def test_recurring_meeting_binding_archives_each_instance_once(self):
        self.binding()
        self.worker.auto_join_bound_meetings = True
        for meeting, caption in ((MEETING, "运营周五交接。"), (MEETING + 1, "下周安排联调。")):
            start = self.enterprise(meeting=meeting)
            self.assertTrue(self.worker.accept(start))
            self.assertFalse(self.worker.accept(start))
            self.transport.return_value = {"code": 0, "data": {"meeting": {"id": str(meeting)}}}
            self.assertTrue(self.worker.process_next())
            self.assertTrue(self.worker.accept(self.enterprise("ended", meeting=meeting)))
            self.transport.return_value = {"code": 0, "data": {"events": [{
                "event_id": "caption", "payload": {"activity_event_type": "transcript_received", "meeting": {"id": meeting},
                "transcript_received_items": [{"sentence_id": "s1", "text": caption}]},
            }]}}
            self.assertTrue(self.worker.process_next())
            self.now += 10
            self.assertTrue(self.worker.process_next())
            self.assertFalse(self.worker.accept(start))
            self.now += 604_800

        sessions = self.request("GET", self.sessions_path)
        self.assertEqual([session["status"] for session in sessions], ["archived", "archived"])
        self.assertEqual(len({session["container_id"] for session in sessions}), 2)
        space = f"/space/items?team_id={self.team_id}"
        items = self.request("GET", space)
        self.assertEqual(len(items), 2)
        for caption in ("运营周五交接。", "下周安排联调。"):
            self.assertEqual(sum(caption in item["content"] for item in items), 1)
        self.assertEqual(self.request("GET", space, reader=True), [])

    def test_shared_meeting_joins_once_and_archives_independently_for_bound_projects(self):
        second = self.project("运营项目", "operations")
        later = self.project("仅下场生效", "later")
        unverified = self.project("未授权项目", "unverified")
        with self.store.database.connect(write=True) as conn:
            conn.executemany("INSERT INTO memberships VALUES (?, ?, 'member')", [
                (self.owner["id"], second), (self.owner["id"], later), (self.reader["id"], second),
            ])
        for project in (self.project_id, second, unverified):
            self.binding(project=project)
        self.worker.auto_join_bound_meetings = True
        self.assertTrue(self.worker.accept(self.enterprise()))
        self.assertFalse(self.worker.accept(self.enterprise()))
        self.binding(project=later)
        self.assertTrue(self.worker.process_next())
        self.assertTrue(self.worker.accept(self.enterprise("ended")))
        self.transport.return_value = {"code": 0, "data": {"events": [{
            "event_id": "caption", "payload": {"activity_event_type": "transcript_received", "meeting": {"id": MEETING},
            "transcript_received_items": [{"sentence_id": "s1", "text": "两个项目周五交接。"}]},
        }]}}
        self.assertTrue(self.worker.process_next())
        self.now += 10
        self.assertTrue(self.worker.process_next())
        self.assertEqual(sum(call.args[0].path.endswith('/bots/join') for call in self.transport.call_args_list), 1)
        self.model.complete_json.assert_called_once()
        space = f"/space/items?team_id={self.team_id}"
        items = self.request("GET", space)
        self.assertEqual({item["projectId"] for item in items}, {self.project_id, second})
        self.assertTrue(all("两个项目周五交接。" in item["content"] for item in items))
        self.assertEqual(self.request("GET", space, reader=True), [])
        while self.app.state.mixed.process_next():
            pass
        while self.store.process_next():
            pass
        while self.app.state.qa.retriever.index_next():
            pass
        primary, = self.request("GET", self.sessions_path)
        by_project = {item["projectId"]: item for item in self.request("GET", space)}
        self.assertTrue(all(item["sourceIds"] for item in by_project.values()))
        self.binding(project=primary["project_id"], enabled=False)
        surviving, = self.request("GET", space)
        session, = self.request("GET", self.sessions_path)
        self.assertEqual(session["container_id"], surviving["id"])
        self.assertNotEqual(surviving["projectId"], primary["project_id"])
        for source in by_project[primary["project_id"]]["sourceIds"]:
            self.request("GET", f"/sources/{source}/raw", 404)
        evidence, _ = self.app.state.qa.retriever.search(self.owner, [surviving["projectId"]], "周五交接")
        self.assertTrue(any("两个项目周五交接。" in item["text"] for item in evidence))

    def test_feishu_clock_with_host_skew_accepts_fresh_event_and_rejects_replay(self):
        self.binding()
        self.worker.auto_join_bound_meetings = True
        sdk = FeishuSDK.__new__(FeishuSDK)
        sdk._meeting_clock_sample = None
        sdk._meeting_clock_refresh = 0
        sdk._request = Mock(return_value=SimpleNamespace(
            headers={"Date": formatdate(self.now, usegmt=True)}, status_code=200, content=b'{"code":0}',
        ))
        with patch("harness.channels.feishu_sdk.time", return_value=self.now + 650), \
                patch("harness.channels.feishu_sdk.monotonic", return_value=100) as ticks:
            sdk.sync_meeting_clock()
            self.assertEqual(sdk.meeting_time(), self.now)
            self.worker.clock = sdk.meeting_time
            expired = self.enterprise(meeting=MEETING + 1)
            expired["header"]["create_time"] = str((self.now - 121) * 1_000)
            self.assertFalse(self.worker.accept(expired))
            self.assertTrue(self.worker.accept(self.enterprise()))
            ticks.return_value += 15
            sdk.sync_meeting_clock()
            self.assertTrue(self.worker.process_next())
            self.transport.assert_called_once()
            sdk._request.assert_called_once()

    def test_enterprise_start_requires_opt_in_binding_and_verified_host_until_join(self):
        self.binding()
        self.assertFalse(self.worker.accept(self.enterprise()))
        self.worker.auto_join_bound_meetings = True
        with self.assertLogs("harness.backend.feishu_live_meetings", "INFO") as logs:
            self.assertFalse(self.worker.accept(self.enterprise(host="ou_other")))
        self.assertIn("reason=host_unverified", logs.output[0])
        self.assertNotIn("ou_other", logs.output[0])
        self.assertFalse(self.worker.accept(self.enterprise(tenant="other")))
        self.binding(enabled=False)
        self.assertFalse(self.worker.accept(self.enterprise()))
        self.binding()
        self.assertTrue(self.worker.accept(self.enterprise()))
        self.binding(enabled=False)
        self.assertTrue(self.worker.process_next())
        self.transport.assert_not_called()
        session, = self.request("GET", self.sessions_path)
        self.assertEqual(session["error"], "meeting_project_unverified")

    def test_invitation_joins_once_and_archives_summary_with_latest_captions(self):
        self.binding()
        self.assertTrue(self.worker.accept(self.invite()))
        self.assertFalse(self.worker.accept(self.invite(event_id="retry-invitation")))
        self.assertTrue(self.worker.process_next())
        wire, = self.transport.call_args.args
        self.assertEqual((wire.method, wire.path), ("POST", "/open-apis/vc/v1/bots/join"))
        self.assertEqual(wire.body, {"join_type": 1, "join_identify": {"meeting_no": NUMBER}, "call_id": "call-123"})
        self.assertTrue(self.worker.accept(self.captions("运营周四交接。")))
        self.assertTrue(self.worker.accept(self.captions("运营周五交接。", stamp=self.now * 1000 + 2, event_id="rev")))
        self.assertFalse(self.worker.accept(self.captions("运营周三交接。", stamp=self.now * 1000 + 1, event_id="old")))
        self.assertTrue(self.worker.accept(self.end()))
        self.assertFalse(self.worker.accept(self.end()))
        self.now += 10
        self.assertTrue(self.worker.process_next())
        self.assertFalse(self.worker.process_next())
        self.transport.assert_called_once()
        self.model.complete_json.assert_called_once()
        session, = self.request("GET", self.sessions_path)
        self.assertEqual(session["status"], "archived")
        space_path = f"/space/items?team_id={self.team_id}"
        item, = self.request("GET", space_path)
        self.assertIn("运营周五交接。", item["content"])
        self.assertIn("技术风险仍待确认", item["content"])
        self.assertNotIn("运营周四交接。", item["content"])
        self.assertEqual(self.request("GET", space_path, reader=True), [])
        self.assertTrue(self.app.state.mixed.process_next())
        while self.store.process_next():
            pass
        while self.app.state.qa.retriever.index_next():
            pass
        self.model.complete_json.assert_called_once()
        indexed, = self.request("GET", space_path)
        source, = indexed["sourceIds"]
        self.request("GET", f"/sources/{source}/raw", 404, reader=True)
        self.binding(enabled=False)
        self.assertEqual(self.request("GET", space_path), [])
        self.request("GET", f"/sources/{source}/raw", 404)

    def test_without_project_binding_only_inviter_can_read_private_summary(self):
        self.assertTrue(self.worker.accept(self.invite()))
        self.assertTrue(self.worker.process_next())
        self.assertTrue(self.worker.accept(self.captions("运营周五交接。")))
        self.assertTrue(self.worker.accept(self.end()))
        self.now += 10
        self.assertTrue(self.worker.process_next())
        session, = self.request("GET", self.sessions_path)
        self.assertEqual(session["status"], "private")
        self.assertIsNone(session["container_id"])
        self.assertIn("周五交接", session["summary"])
        self.assertEqual(self.request("GET", self.sessions_path, reader=True), [])
        self.assertEqual(self.request("GET", f"/space/items?team_id={self.team_id}"), [])

    def test_rejects_other_tenants_and_unknown_inviter_before_sending_join(self):
        self.assertFalse(self.worker.accept(self.invite(inviter="ou_external", host="ou_external")))
        self.assertFalse(self.worker.accept(self.invite(tenant="other")))
        self.assertFalse(self.worker.accept(self.invite(host="ou_external")))
        self.assertFalse(self.worker.accept(self.captions("未加入会议的字幕")))
        self.assertFalse(self.worker.process_next())
        self.transport.assert_not_called()

    def test_reports_when_host_has_not_enabled_ai_summary(self):
        self.transport.return_value = {"code": 121027}
        key = self.worker.queue_number(self.owner["id"], NUMBER)
        self.assertTrue(self.worker.process_next(session_id=key))
        session, = self.request("GET", self.sessions_path)
        self.assertEqual((session["status"], session["error"]), ("failed", "meeting_ai_summary_required"))
        self.model.complete_json.assert_not_called()

    def test_ended_meeting_without_transcription_is_reported_without_fabrication(self):
        self.assertTrue(self.worker.accept(self.invite()))
        self.assertTrue(self.worker.process_next())
        self.assertTrue(self.worker.accept(self.end()))
        self.now += 10
        self.assertTrue(self.worker.process_next())
        session, = self.request("GET", self.sessions_path)
        self.assertEqual((session["status"], session["error"]), ("failed", "meeting_no_transcript"))
        self.model.complete_json.assert_not_called()

    def test_native_invite_uses_number_poll_and_keeps_the_final_page_when_end_arrives(self):
        self.worker.poll_invites = True
        self.binding()

        def last_page(_request):
            self.assertTrue(self.worker.accept(self.end()))
            return {"code": 0, "data": {"has_more": False, "events": [{
                "event_id": "final-caption", "payload": {"activity_event_type": "transcript_received",
                "meeting": {"id": MEETING}, "transcript_received_items": [{"sentence_id": "s1", "text": "下周交接。"}]},
            }]}}

        self.assertTrue(self.worker.accept(self.invite()))
        self.assertTrue(self.worker.process_next())
        self.assertEqual(self.transport.call_args.args[0].body["call_id"], "call-123")
        self.transport.side_effect = last_page
        self.assertTrue(self.worker.process_next())
        self.assertEqual(self.transport.call_args.args[0].method, "GET")
        self.now += 10
        self.assertTrue(self.worker.process_next())
        item, = self.request("GET", f"/space/items?team_id={self.team_id}")
        self.assertIn("下周交接。", item["content"])

    def test_project_group_can_request_meeting_without_a_separate_cli(self):
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE team_groups SET platform='feishu' WHERE id='main'")
            conn.execute("INSERT INTO team_feishu_identities VALUES (?, ?, ?, ?, ?)",
                         (self.team_id, self.reader["id"], APP, TENANT, "ou_reader"))

        def send(wire):
            if wire.method == "GET":
                return {"code": 0, "data": {"has_more": False, "member_total": 2, "items": [
                    {"member_id": HOST}, {"member_id": "ou_reader"},
                ]}}
            return {"code": 0, "data": {"message_id": "reply"}}

        adapter = FeishuAdapter(workspace_id=TENANT, application_id=APP, transport=send, verify_ingress=lambda *_: True)
        group = FeishuWorker(app=self.app, adapter=adapter, operator_id=self.owner["id"],
                             members={HOST: self.owner["id"], "ou_reader": self.reader["id"]},
                             bot_open_id=BOT, resources=send, meetings=self.worker)
        def command(sender, message_id):
            event, = adapter.parse_inbound(json.dumps({
                "header": {"event_type": "im.message.receive_v1", "event_id": message_id, "tenant_key": TENANT, "app_id": APP},
                "event": {"sender": {"sender_type": "user", "sender_id": {"open_id": sender}},
                          "message": {"chat_type": "group", "chat_id": "main", "message_id": message_id,
                                      "message_type": "text", "content": json.dumps({"text": "@_user_1 加入会议 123 456 789"}),
                                      "mentions": [{"key": "@_user_1", "id": {"open_id": BOT}}]}},
            }).encode())
            self.assertTrue(group.accept(event))
            self.assertTrue(group.process_next())

        command("ou_reader", "m1")
        self.assertFalse(self.worker.process_next())
        command(HOST, "m2")
        self.assertTrue(self.worker.process_next())
        self.assertEqual(self.transport.call_args.args[0].body["join_identify"], {"meeting_no": NUMBER})

    def test_explicit_meeting_number_joins_and_polls_without_event_subscription(self):
        self.binding()

        def page(event_id, text, cursor, more=False):
            return {"code": 0, "data": {"page_token": cursor, "has_more": more, "events": [{
                "event_id": event_id, "meeting_id": str(MEETING), "payload": {
                    "activity_event_type": "transcript_received", "transcript_received_items": [{
                        "sentence_id": "s1", "text": text, "speaker": {"id": HOST, "name": "主持人"},
                        "start_time_ms": "1000",
                    }],
                },
            }]}}

        original = page("e1", "运营周四交接。", "cursor-1", True)
        revised = page("e2", "运营周五交接。", "cursor-2")
        event = revised["data"]["events"][0]
        event.pop("meeting_id")
        event["payload"]["meeting"] = {"id": MEETING}
        event["payload"]["transcript_received_items"][0]["start_time_ms"] = "2026-12-04T23:20:07+08:00"
        revised["data"]["events"].append(original["data"]["events"][0])
        self.transport.side_effect = [
            {"code": 0, "data": {"meeting": {"id": str(MEETING), "topic": "项目周会"}}},
            original, revised, {"code": 120004},
        ]
        key = self.worker.queue_number(self.owner["id"], NUMBER)
        self.assertEqual(self.worker.queue_number(self.owner["id"], NUMBER), key)
        self.assertTrue(self.worker.process_next())
        self.assertTrue(self.worker.process_next())
        self.assertTrue(self.worker.process_next())
        self.assertFalse(self.worker.process_next())
        poll = [call.args[0] for call in self.transport.call_args_list if call.args[0].method == "GET"]
        self.assertEqual(poll[0].query["meeting_id"], str(MEETING))
        self.assertEqual(poll[1].query["page_token"], "cursor-1")
        self.now += 10
        self.assertTrue(self.worker.process_next())
        self.now += 10
        self.assertTrue(self.worker.process_next())
        result, = self.request("GET", f"/space/items?team_id={self.team_id}")
        self.assertIn("运营周五交接。", result["content"])
        self.assertNotIn("运营周四交接。", result["content"])
        self.assertEqual(sum(c.args[0].method == "POST" for c in self.transport.call_args_list), 1)
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute("SELECT started_ms FROM feishu_live_captions").fetchone()[0], 1796397607000)

    def test_polled_bot_departure_drains_remaining_caption_page_before_archiving(self):
        self.binding()
        self.transport.side_effect = [
            {"code": 0, "data": {"meeting": {"id": str(MEETING)}}},
            {"code": 0, "data": {"page_token": "more", "has_more": True, "events": [{
                "event_id": "left", "payload": {"activity_event_type": "participant_left", "meeting": {"id": MEETING},
                "participant_left_items": [{"participant": {"id": BOT}, "leave_reason": 2}]},
            }]}},
            {"code": 0, "data": {"has_more": False, "events": [{
                "event_id": "last-caption", "payload": {"activity_event_type": "transcript_received", "meeting": {"id": MEETING},
                "transcript_received_items": [{"sentence_id": "last", "text": "会议最后一条发言。"}]},
            }]}},
        ]
        key = self.worker.queue_number(self.owner["id"], NUMBER)
        for _ in range(3):
            self.assertTrue(self.worker.process_next(session_id=key))
        self.now += 10
        self.assertTrue(self.worker.process_next(session_id=key))
        session, = self.request("GET", self.sessions_path)
        self.assertEqual(session["status"], "archived")
        item, = self.request("GET", f"/space/items?team_id={self.team_id}")
        self.assertIn("会议最后一条发言。", item["content"])
