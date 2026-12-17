"""Main-group departures revoke project access through the real API and SQLite."""

import base64
import json
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from audit_system_integrity import AuditFixture
from harness.backend import create_app
from harness.backend.feishu import FeishuWorker
from harness.backend.teams import TeamService
from harness.channels.base import AudienceSnapshot
from harness.channels import FeishuAdapter
from harness.channels.feishu_sdk import FeishuSDK
from test_feishu_worker import AnswerModel, Embeddings


class FeishuRevocationTests(AuditFixture):
    def member_event(self, key, kind="deleted", member="ou_reader", chat="oc_a"):
        payload = self.envelope(key)
        payload["header"]["event_type"] = f"im.chat.member.user.{kind}_v1"
        payload["event"] = {"chat_id": chat, "external": False,
                            "users": [{"tenant_key": "tenant-a", "user_id": {"open_id": member}}]}
        events = self.adapter.parse_inbound(json.dumps(payload).encode())
        self.assertEqual(len(events), 1, "Membership events must reach the worker")
        return events[0]

    def leave(self, key="reader-left"):
        event = self.member_event(key)
        self.assertTrue(self.worker.accept(event))
        self.assertTrue(self.worker.process_next())
        return event

    def visible_projects(self, token=None):
        return {row["id"] for row in self.request("GET", "/projects", token or self.reader_token).json()}

    def raw_status(self, token=None):
        return self.request("GET", f"/sources/{self.source}/raw", token or self.reader_token).status_code

    def assert_project_hidden(self):
        self.assertNotIn(self.project, self.visible_projects())
        team = self.request("GET", "/teams", self.reader_token).json()[0]
        self.assertNotIn(self.project, {row["id"] for row in team["projects"]})
        self.assertIn(self.team["sharedProjectId"], self.visible_projects())
        self.assertEqual(self.raw_status(), 404)
        self.assertEqual(self.request("GET", f"/space/items/{self.source}", self.reader_token).status_code, 404)
        items = self.request("GET", f'/space/items?team_id={self.team["id"]}', self.reader_token).json()
        self.assertNotIn(self.source, {row["id"] for row in items})
        self.assertEqual(self.request("GET", f"/projects/{self.project}/sources", self.reader_token).status_code, 404)
        self.assertEqual(self.request("GET", f"/projects/{self.project}/search?q=预算", self.reader_token).status_code, 404)
        self.assertEqual(self.request("GET", f"/containers/{self.room}/raw", self.reader_token).status_code, 404)

    def test_roster_change_revokes_project_lists_space_and_originals(self):
        # Exercise the existing refresh path independently of event parsing.
        self.assertIn(self.project, self.visible_projects())  # warm the permission cache
        self.transport.groups["oc_a"] = ["ou_owner"]
        self.worker._refresh_audience(self.room, "oc_a")
        self.assert_project_hidden()
        self.assertEqual(self.raw_status(self.owner_token), 200)

    def test_departure_without_another_message_revokes_access_and_is_idempotent(self):
        self.transport.groups["oc_a"] = ["ou_owner"]
        event = self.leave()
        self.assert_project_hidden()
        self.assertFalse(self.worker.accept(event))
        self.assertEqual(self.transport.sent, [])

    def test_old_answers_citations_run_and_attachment_are_not_readable(self):
        file = self.store.queue_import(self.owner, self.project, "with-attachment.md", "报表每周四提交。",
            [SimpleNamespace(name="detail.txt", content_base64=base64.b64encode(b"private file").decode())],
            "project", "revocation-file")
        self.drain()
        info = self.request("GET", f'/sources/{file["id"]}', self.reader_token).json()
        attachment_path = f'/sources/{file["id"]}/attachments/{info["attachments"][0]["id"]}'
        self.assertEqual(self.request("GET", attachment_path, self.reader_token).status_code, 200)
        answer = self.request("POST", "/chat/ask", self.reader_token, {
            "team_id": self.team["id"], "session_id": "before-leaving", "content": "audit project报表什么时候提交？",
        }).json()
        self.assertTrue(answer["citations"], answer)
        self.transport.groups["oc_a"] = ["ou_owner"]
        self.worker._refresh_audience(self.room, "oc_a")
        history = self.request("GET", f'/chat/sessions?team_id={self.team["id"]}', self.reader_token).json()
        reply = history[0]["turns"][0]["reply"]
        self.assertEqual(reply["citations"], [])
        self.assertNotIn("每周四", json.dumps(reply, ensure_ascii=False))
        self.assertEqual(self.request("GET", f'/runs/{answer["run_id"]}', self.reader_token).status_code, 404)
        self.assertEqual(self.request("GET", attachment_path, self.reader_token).status_code, 404)
        self.assertEqual(self.request("POST", "/qa/ask", self.reader_token, {
            "question": "报表什么时候提交？", "scope_project_ids": [self.project],
        }).status_code, 404)

    def test_revocation_during_streaming_does_not_emit_more_answer_text(self):
        def streaming(_task, data, on_delta):
            self.transport.groups["oc_a"] = ["ou_owner"]
            self.worker._refresh_audience(self.room, "oc_a")
            on_delta("private-answer-after-departure")
            return {"status": "answered", "answer": "private-answer-after-departure",
                    "citation_ids": [data["evidence"][0]["id"]]}, {}

        with patch.object(self.app.state.qa.model, "stream_answer_with_usage", side_effect=streaming, create=True):
            response = self.request("POST", "/chat/ask/stream", self.reader_token, {
                "team_id": self.team["id"], "session_id": "leaving-mid-stream", "content": "audit project预算多少？",
            })
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("private-answer-after-departure", response.text)
        frames = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        self.assertTrue(any(frame["type"] == "error" and frame.get("status") == 404 for frame in frames), frames)
        self.assertFalse(any(frame["type"] == "done" for frame in frames), frames)

    def test_slow_old_roster_cannot_restore_access_after_a_later_departure(self):
        full = self.adapter.fetch_audience("oc_a")
        fetch = self.adapter.fetch_audience

        def old_snapshot(_chat):
            # A newer observer commits a departure while this request is in flight.
            self.transport.groups["oc_a"] = ["ou_owner"]
            with patch.object(self.adapter, "fetch_audience", side_effect=fetch):
                self.worker._refresh_audience(self.room, "oc_a")
            return full

        with patch.object(self.adapter, "fetch_audience", side_effect=old_snapshot):
            self.worker._refresh_audience(self.room, "oc_a")
        self.assert_project_hidden()

    def test_unknown_people_in_complete_roster_do_not_prevent_known_departure(self):
        self.transport.groups["oc_a"] = ["ou_owner", "ou_unmapped"]
        _, deliverable = self.worker._refresh_audience(self.room, "oc_a")
        self.assertFalse(deliverable)
        self.assert_project_hidden()

    def test_incomplete_roster_is_not_used_to_infer_absence(self):
        partial = AudienceSnapshot(conversation_id="oc_a", members=(), complete=False, reason="provider_truncated")
        with patch.object(self.adapter, "fetch_audience", return_value=partial):
            self.worker._refresh_audience(self.room, "oc_a")
        self.assertEqual(self.raw_status(), 200)

    def test_complete_empty_roster_revokes_the_last_user(self):
        self.transport.groups["oc_a"] = []
        self.worker._refresh_audience(self.room, "oc_a")
        self.assert_project_hidden()

    def test_authenticated_departure_denies_access_even_if_roster_is_unavailable(self):
        unavailable = AudienceSnapshot(conversation_id="oc_a", members=(), complete=False, reason="transport_failed")
        event = self.member_event("offline-leave")
        self.assertTrue(self.worker.accept(event))
        with patch.object(self.adapter, "fetch_audience", return_value=unavailable):
            self.assertTrue(self.worker.process_next())
        self.assert_project_hidden()
        self.assertEqual(self.transport.sent, [])

    def test_delayed_departure_uses_current_roster_and_does_not_remove_rejoined_user(self):
        self.leave("delayed-leave")  # platform says the member is already back
        self.assertEqual(self.raw_status(), 200)

    def test_rejoin_recovers_access_and_duplicate_departure_cannot_revoke_it(self):
        self.transport.groups["oc_a"] = ["ou_owner"]
        old = self.leave("first-leave")
        self.assertEqual(self.raw_status(), 404)
        self.transport.groups["oc_a"].append("ou_reader")
        self.assertTrue(self.worker.accept(self.member_event("rejoined", kind="added")))
        self.assertTrue(self.worker.process_next())
        self.assertEqual(self.raw_status(), 200)
        self.assertFalse(self.worker.accept(old))
        self.assertEqual(self.raw_status(), 200)

    def test_saved_identity_can_be_revoked_without_bootstrap_mapping(self):
        self.worker = FeishuWorker(app=self.app, adapter=self.adapter, operator_id=self.owner["id"],
            members={"ou_owner": self.owner["id"]}, bot_open_id="ou_bot", resources=self.transport)
        self.transport.groups["oc_a"] = ["ou_owner"]
        self.leave("saved-reader-left")
        self.assert_project_hidden()

    def test_project_owner_or_team_admin_does_not_bypass_departure(self):
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE memberships SET role='owner' WHERE user_id=? AND project_id=?",
                         (self.reader["id"], self.project))
        TeamService(self.store, self.setup).change_member(self.owner, self.team["id"], self.reader["id"], "admin")
        self.transport.groups["oc_a"] = ["ou_owner"]
        self.worker._refresh_audience(self.room, "oc_a")
        self.assert_project_hidden()

    def test_other_project_and_team_common_access_are_preserved(self):
        second = self.request("POST", f'/teams/{self.team["id"]}/projects', self.owner_token,
            {"name": "other project", **self.binding("oc_b")}).json()["id"]
        room = self.worker.bind_room("oc_b", "other group", [second])
        self.worker.sync_member(room, "oc_b", "ou_reader")
        self.transport.groups["oc_a"] = ["ou_owner"]
        self.leave()
        self.assert_project_hidden()
        self.assertIn(second, self.visible_projects())

    def test_background_reconciliation_recovers_a_missed_departure(self):
        self.transport.groups["oc_a"] = ["ou_owner"]
        service = TeamService(self.store, self.setup)
        self.assertTrue(callable(getattr(service, "reconcile_feishu_memberships", None)),
                        "The background service must reconcile missed departures")
        service.reconcile_feishu_memberships()
        self.assert_project_hidden()
        # Reopening the server must preserve the revocation, without editing startup JSON.
        reopened = create_app(self.root, qa_model=AnswerModel(), embedder=Embeddings(), feishu_setup=self.setup)
        self.assertNotIn(self.project, {row["id"] for row in reopened.state.store.list_projects(self.reader)})

    def test_departure_from_an_additional_source_is_not_a_project_exit(self):
        # A collaboration source has no primary_project_id and cannot revoke this project's rights.
        self.transport.groups["oc_extra"] = ["ou_owner", "ou_reader"]
        path = f'/teams/{self.team["id"]}/projects/{self.project}/data-sources'
        self.assertEqual(self.request("PUT", path, self.owner_token, {
            "data_sources": [{"id": "extra", "kind": "group_chat", "provider": "feishu",
                              "providerLabel": "飞书", "name": "extra", "externalRefId": "oc_extra"}],
            "new_external_groups": self.binding("oc_extra")["new_external_groups"],
        }).status_code, 204)
        self.transport.groups["oc_extra"] = ["ou_owner"]
        self.worker.accept(self.member_event("extra-left", chat="oc_extra"))
        while self.worker.process_next():
            pass
        self.assertEqual(self.raw_status(), 200)


class FeishuMembershipContractTests(unittest.TestCase):
    def test_official_sdk_subscribes_to_departures(self):
        sdk = FeishuSDK.__new__(FeishuSDK)
        sdk.app_id, sdk.secret, sdk.lark = "fixture-app", "fixture-secret", MagicMock()
        builder = sdk.lark.EventDispatcherHandler.builder.return_value
        builder.register_p2_im_message_receive_v1.return_value = builder
        builder.register_p2_im_chat_member_user_added_v1.return_value = builder
        builder.register_p2_im_chat_member_user_deleted_v1.return_value = builder
        with patch("harness.channels.feishu_sdk.signal.signal"), patch("harness.channels.feishu_sdk.signal.alarm"):
            sdk.listen(lambda _event: None, member_events=True)
        builder.register_p2_im_chat_member_user_deleted_v1.assert_called_once()
        builder.register_p2_im_message_recalled_v1.assert_called_once()

    def test_full_pagination_without_optional_member_total_is_authoritative(self):
        pages = iter([
            {"code": 0, "data": {"has_more": True, "page_token": "next", "items": [{"member_id": "ou_a"}]}},
            {"code": 0, "data": {"has_more": False, "items": [{"member_id": "ou_b"}]}},
        ])
        adapter = FeishuAdapter(workspace_id="tenant-a", application_id="app-a",
            transport=lambda _: next(pages), verify_ingress=lambda *_: True)
        self.assertTrue(adapter.fetch_audience("oc_a").complete)

    def test_empty_terminal_page_can_confirm_no_human_members(self):
        adapter = FeishuAdapter(workspace_id="tenant-a", application_id="app-a", verify_ingress=lambda *_: True,
            transport=lambda _: {"code": 0, "data": {"has_more": False, "items": []}})
        roster = adapter.fetch_audience("oc_a")
        self.assertTrue(roster.complete)
        self.assertEqual(roster.members, ())


if __name__ == "__main__":
    unittest.main()
