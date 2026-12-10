"""Atomic main-group replacement, live routing and preserved evidence history."""

import json
from time import time
import unittest
from unittest.mock import patch

from audit_system_integrity import AuditFixture
from harness.backend import create_app
from harness.backend.feishu import FeishuWorker
from harness.backend.store import StoreError
from harness.backend.team_api import BindingInput
from harness.backend.teams import TeamService
from test_feishu_worker import AnswerModel, Embeddings


class FeishuRebindingTests(AuditFixture):
    def setUp(self):
        super().setUp()
        self.newcomer = self.store.create_user("newcomer@example.com", "fixture-password")
        TeamService(self.store).join(self.newcomer, self.team["inviteCode"])
        self.new_token = self.store.login(self.newcomer["email"], "fixture-password")
        with self.store.database.connect(write=True) as conn:
            conn.execute("""INSERT INTO team_feishu_identities(team_id,app_id,tenant_id,user_id,open_id)
                VALUES (?, 'app-a', 'tenant-a', ?, 'ou_new')""", (self.team["id"], self.newcomer["id"]))
            conn.execute("UPDATE memberships SET role='owner' WHERE project_id=? AND user_id=?",
                         (self.project, self.owner["id"]))
        self.transport.groups["oc_b"] = ["ou_owner", "ou_new"]
        self.path = f'/teams/{self.team["id"]}/projects/{self.project}/groups'

    def switch(self, chat="oc_b", expected=204):
        response = self.request("PUT", self.path, self.owner_token, self.binding(chat))
        self.assertEqual(response.status_code, expected, response.text)
        return response

    def bound(self):
        return self.request("GET", "/teams", self.owner_token).json()[0]["projects"][0]["boundGroupIds"]

    def raw(self, token):
        return self.request("GET", f"/sources/{self.source}/raw", token).status_code

    def event(self, key, *, chat="oc_a", sender="ou_owner", text="项目资料已更新。"):
        payload = self.envelope(key, text=text, sender=sender)
        payload["event"]["message"]["chat_id"] = chat
        payload["event"]["message"]["create_time"] = str(int(time() * 1000))
        event, = self.adapter.parse_inbound(json.dumps(payload).encode())
        return event

    def consume(self, event):
        self.assertTrue(self.worker.accept(event))
        self.assertTrue(self.worker.process_next())
        self.drain()

    def test_active_binding_can_switch_and_members_follow_the_new_group(self):
        self.assertEqual(self.raw(self.reader_token), 200)
        self.assertEqual(self.raw(self.new_token), 404)
        self.switch()
        self.assertEqual(self.bound(), ["oc_b"])
        self.assertEqual(self.raw(self.reader_token), 404)
        self.assertEqual(self.raw(self.new_token), 200)
        self.assertEqual(self.raw(self.owner_token), 200)
        roles = {p["id"]: p["role"] for p in self.request("GET", "/projects", self.owner_token).json()}
        self.assertEqual(roles[self.project], "owner")

    def test_new_group_collects_without_restarting_worker_or_editing_json(self):
        self.switch()
        self.consume(self.event("new-main-note", chat="oc_b", sender="ou_new", text="新主群的确定记录。"))
        rows = self.request("GET", f'/space/items?team_id={self.team["id"]}', self.new_token).json()
        self.assertTrue(any("新主群的确定记录" in row["content"] for row in rows), rows)

    def test_old_group_stops_accepting_messages_and_membership_changes(self):
        self.switch()
        self.assertFalse(self.worker.accept(self.event("old-main-note")))
        payload = self.envelope("old-join")
        payload["header"]["event_type"] = "im.chat.member.user.added_v1"
        payload["event"] = {"chat_id": "oc_a", "users": [{"user_id": {"open_id": "ou_reader"}}]}
        change, = self.adapter.parse_inbound(json.dumps(payload).encode())
        self.assertFalse(self.worker.accept(change))
        self.assertEqual(self.raw(self.reader_token), 404)

    def test_queued_old_group_message_cannot_enter_the_new_binding(self):
        old = self.event("old-queued", text="切换前未处理的旧群消息。")
        self.assertTrue(self.worker.accept(old))
        self.switch()
        while self.worker.process_next():
            pass
        self.drain()
        with self.store.database.connect() as conn:
            count = conn.execute("SELECT count(*) FROM room_messages WHERE event_id='old-queued'").fetchone()[0]
        self.assertEqual(count, 0)
        self.assertEqual(self.transport.sent, [])

    def test_failed_platform_verification_keeps_old_permissions_and_route(self):
        self.transport.groups["oc_b"] = ["ou_new"]  # the acting owner is not in this group
        self.switch(expected=404)
        self.assertEqual(self.bound(), ["oc_a"])
        self.assertEqual(self.raw(self.reader_token), 200)
        self.assertEqual(self.raw(self.new_token), 404)
        self.consume(self.event("old-still-live"))

    def test_transaction_failure_restores_binding_permissions_and_history(self):
        with patch.object(TeamService, "_changed", side_effect=StoreError(503, "fixture_write_failure")):
            self.switch(expected=503)
        self.assertEqual(self.bound(), ["oc_a"])
        self.assertEqual(self.raw(self.reader_token), 200)
        self.assertEqual(self.raw(self.new_token), 404)
        self.consume(self.event("after-rollback"))

    def test_group_already_bound_to_other_project_cannot_be_taken(self):
        second = self.request("POST", f'/teams/{self.team["id"]}/projects', self.owner_token,
            {"name": "another project", **self.binding("oc_b")})
        self.assertEqual(second.status_code, 201, second.text)
        self.switch(expected=409)
        self.assertEqual(self.bound(), ["oc_a"])
        self.assertEqual(self.raw(self.reader_token), 200)

    def test_repeat_same_binding_is_idempotent(self):
        self.switch()
        self.consume(self.event("new-after-first", chat="oc_b", sender="ou_new"))
        with self.store.database.connect() as conn:
            before = conn.execute("SELECT room_id FROM feishu_rooms WHERE chat_id='oc_b'").fetchone()[0]
        self.switch()
        with self.store.database.connect() as conn:
            after = conn.execute("SELECT room_id FROM feishu_rooms WHERE chat_id='oc_b'").fetchone()[0]
        self.assertEqual(before, after)
        self.assertEqual(self.raw(self.new_token), 200)

    def test_repeated_switching_back_keeps_distinct_intakes_and_no_permission_leak(self):
        rooms = {self.room}
        for index in range(3):
            self.switch("oc_b")
            self.consume(self.event(f"b-{index}", chat="oc_b", sender="ou_new"))
            self.assertEqual(self.raw(self.reader_token), 404)
            self.assertEqual(self.raw(self.new_token), 200)
            self.switch("oc_a")
            self.consume(self.event(f"a-{index}"))
            self.assertEqual(self.raw(self.reader_token), 200)
            self.assertEqual(self.raw(self.new_token), 404)
            with self.store.database.connect() as conn:
                current = conn.execute("SELECT room_id FROM feishu_rooms WHERE primary_project_id=?",
                                       (self.project,)).fetchone()[0]
            self.assertNotIn(current, rooms)
            rooms.add(current)

    def test_existing_evidence_and_citation_ids_survive_a_change(self):
        self.consume(self.event("historic-note", text="项目已确定历史规则。"))
        old = self.request("GET", f'/space/items?team_id={self.team["id"]}', self.owner_token).json()
        historical = next(row for row in old if row["type"] == "group_chat")
        self.switch()
        detail = self.request("GET", "/space/items/" + historical["id"], self.owner_token)
        self.assertEqual(detail.status_code, 200, detail.text)
        self.assertIn("历史规则", detail.json()["content"])
        self.assertEqual(self.request("GET", "/space/items/" + historical["id"], self.reader_token).status_code, 404)
        # New project membership alone does not expand an old private intake grant.
        self.assertEqual(self.request("GET", "/space/items/" + historical["id"], self.new_token).status_code, 404)

    def test_other_projects_and_team_common_are_not_deleted(self):
        self.transport.groups["oc_c"] = ["ou_owner", "ou_reader"]
        second = self.request("POST", f'/teams/{self.team["id"]}/projects', self.owner_token,
            {"name": "unrelated", **self.binding("oc_c")}).json()["id"]
        room = self.worker.bind_room("oc_c", "unrelated", [second])
        self.worker.sync_member(room, "oc_c", "ou_reader")
        self.switch()
        projects = {row["id"] for row in self.request("GET", "/projects", self.reader_token).json()}
        self.assertEqual(projects, {self.team["sharedProjectId"], second})

    def test_server_restart_preserves_the_replacement(self):
        self.switch()
        app = create_app(self.root, qa_model=AnswerModel(), embedder=Embeddings(), feishu_setup=self.setup)
        worker = FeishuWorker(app=app, adapter=self.adapter, operator_id=self.owner["id"],
            members={"ou_owner": self.owner["id"]}, bot_open_id="ou_bot", resources=self.transport)
        self.worker = worker
        self.consume(self.event("after-restart", chat="oc_b", sender="ou_new"))
        self.assertEqual(self.bound(), ["oc_b"])
        self.assertFalse(self.worker.accept(self.event("old-after-restart")))

    def test_source_group_can_be_promoted_to_main_without_losing_its_records(self):
        source = {"id": "source-b", "kind": "group_chat", "provider": "feishu", "providerLabel": "飞书",
                  "name": "group b", "externalRefId": "oc_b"}
        path = self.path.rsplit("/", 1)[0] + "/data-sources"
        response = self.request("PUT", path, self.owner_token,
            {"data_sources": [source], "new_external_groups": self.binding("oc_b")["new_external_groups"]})
        self.assertEqual(response.status_code, 204, response.text)
        self.consume(self.event("extra-before-promotion", chat="oc_b", text="来源群已有记录。"))
        self.switch()
        project = self.request("GET", "/teams", self.owner_token).json()[0]["projects"][0]
        self.assertEqual(project["dataSources"], [])
        self.consume(self.event("main-after-promotion", chat="oc_b", sender="ou_new"))
        self.assertEqual(self.raw(self.new_token), 200)

    def test_non_admin_cannot_replace_main_group(self):
        response = self.request("PUT", self.path, self.reader_token, self.binding("oc_b"))
        self.assertEqual(response.status_code, 403)
        self.assertEqual(self.bound(), ["oc_a"])

    def test_stale_browser_binding_cannot_overwrite_a_newer_choice(self):
        body = {**self.binding("oc_b"), "expected_bound_group_id": "oc_old"}
        response = self.request("PUT", self.path, self.owner_token, body)
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(response.json()["code"], "group_binding_changed")
        self.assertEqual(self.bound(), ["oc_a"])

    def test_concurrent_replacement_does_not_overwrite_the_winning_transaction(self):
        self.transport.groups["oc_c"] = ["ou_owner", "ou_reader"]
        original = self.setup.verify_group
        service = TeamService(self.store, self.setup)

        def interleave(chat, actor):
            result = original(chat, actor)
            if chat == "oc_b":
                with patch.object(self.setup, "verify_group", side_effect=original):
                    service.update_project(self.owner, self.team["id"], self.project, "group",
                                           BindingInput(**self.binding("oc_c")))
            return result

        with patch.object(self.setup, "verify_group", side_effect=interleave):
            self.switch(expected=409)
        self.assertEqual(self.bound(), ["oc_c"])
        self.assertEqual(self.raw(self.new_token), 404)

    def test_switch_during_message_processing_stops_the_old_write(self):
        original = self.worker.group.post_message

        def interleave(*args, **kwargs):
            self.switch()
            return original(*args, **kwargs)

        self.assertTrue(self.worker.accept(self.event("inflight-old")))
        with patch.object(self.worker.group, "post_message", side_effect=interleave):
            self.assertTrue(self.worker.process_next())
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM room_messages WHERE event_id='inflight-old'").fetchone()[0], 0)
        self.assertEqual(self.bound(), ["oc_b"])

    def test_switch_uses_current_provider_name_and_not_stale_browser_metadata(self):
        original = self.adapter.transport

        def renamed(request):
            result = original(request)
            if request.path.endswith("/chats/oc_b"):
                result["data"]["name"] = "主群最新名称"
            return result

        with patch.object(self.adapter, "transport", side_effect=renamed):
            self.switch()
        team = self.request("GET", "/teams", self.owner_token).json()[0]
        self.assertEqual(next(group["groupName"] for group in team["externalGroups"] if group["id"] == "oc_b"), "主群最新名称")

    def test_old_group_can_continue_only_as_an_explicit_source_of_other_project(self):
        self.transport.groups["oc_c"] = ["ou_owner", "ou_reader"]
        second = self.request("POST", f'/teams/{self.team["id"]}/projects', self.owner_token,
            {"name": "second project", **self.binding("oc_c")}).json()["id"]
        source = {"id": "source-a", "kind": "group_chat", "provider": "feishu", "providerLabel": "飞书",
                  "name": "a", "externalRefId": "oc_a"}
        response = self.request("PUT", f'/teams/{self.team["id"]}/projects/{second}/data-sources', self.owner_token,
                                {"data_sources": [source]})
        self.assertEqual(response.status_code, 204, response.text)
        self.switch()
        self.consume(self.event("source-a-after-switch", text="仅另一个项目接收的来源消息。"))
        rows = self.request("GET", f'/space/items?team_id={self.team["id"]}', self.owner_token).json()
        received = [row for row in rows if "仅另一个项目接收" in row["content"]]
        self.assertTrue(received, rows)
        self.assertTrue(all(row["projectId"] == second for row in received), received)

    def test_listener_restart_resolves_stale_bootstrap_to_current_main_group(self):
        from harness.channels import feishu_live

        self.switch()
        config = feishu_live.Settings(tenant_key="tenant-a", bot_open_id="ou_bot",
            operator_email=self.owner["email"], members={"ou_owner": self.owner["email"]},
            rooms=[{"chat_id": "oc_a", "name": "old configuration", "project_ids": [self.project]}])
        self.assertTrue(callable(getattr(feishu_live, "_runtime_rooms", None)))
        resolved = feishu_live._runtime_rooms(self.store, config)
        self.assertEqual([row.chat_id for row in resolved], ["oc_b"])
        self.assertEqual(resolved[0].project_ids, [self.project])

    def test_unseen_delayed_message_cannot_enter_a_later_binding(self):
        delayed = self.event("previous-binding-unseen")
        self.switch("oc_b")
        self.switch("oc_a")
        self.assertFalse(self.worker.accept(delayed), "An unseen old message must not enter a later intake")
        self.consume(self.event("current-binding-fresh"))


if __name__ == "__main__":
    unittest.main()
