"""Loss of a Feishu group stops collection and access without deleting history."""

import hashlib
import json
from time import time
import unittest
from unittest.mock import MagicMock, patch

from audit_system_integrity import AuditFixture, FixtureTransport
from harness.backend import create_app
from harness.backend.teams import TeamService
from harness.backend.feishu import FeishuWorker
from harness.channels import FeishuAdapter
from harness.channels.base import ChannelInputError
from harness.channels.feishu_sdk import FeishuSDK
from test_feishu_worker import AnswerModel, Embeddings


class LifecycleTransport(FixtureTransport):
    def __init__(self):
        super().__init__()
        self.present = {chat: True for chat in self.groups}
        self.group_status = {chat: "normal" for chat in self.groups}
        self.failed = False

    def __call__(self, request):
        if self.failed:
            raise OSError("controlled offline fixture")
        if request.method == "GET" and "/chats/" in request.path:
            chat = request.path.split("/chats/", 1)[1].split("/")[0]
            if request.path.endswith("/members/is_in_chat"):
                return {"code": 0, "data": {"is_in_chat": self.present.get(chat, False)}}
            if request.path.endswith("/members") and not self.present.get(chat, False):
                return {"code": 232011, "data": {}}
            result = super().__call__(request)
            if request.path.endswith("/" + chat) and result["code"] == 0:
                result["data"]["chat_status"] = self.group_status.get(chat, "normal")
            return result
        return super().__call__(request)


class GroupLifecycleTests(AuditFixture):
    def setUp(self):
        super().setUp()
        self.transport = LifecycleTransport()
        self.adapter.transport = self.transport
        self.worker.resources = self.transport
        self.assertTrue(self.accept_message("retained", "报表每周四提交。"))
        self.archive = next(item for item in self.items() if item["type"] == "group_chat")

    def items(self, token=None):
        response = self.request("GET", f'/space/items?team_id={self.team["id"]}', token or self.reader_token)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def event(self, key, kind="bot_removed", *, chat="oc_a", stamp=None):
        name = {"bot_removed": "im.chat.member.bot.deleted_v1", "group_disbanded": "im.chat.disbanded_v1",
                "bot_added": "im.chat.member.bot.added_v1"}[kind]
        payload = {"header": {"event_type": name, "event_id": key, "app_id": "app-a", "tenant_key": "tenant-a",
                              "create_time": str(int((time() if stamp is None else stamp) * 1000))},
                   "event": {"chat_id": chat, "external": False, "operator_id": {"open_id": "ou_unmapped_admin"},
                             "operator_tenant_key": "tenant-a"}}
        events = self.adapter.parse_inbound(json.dumps(payload).encode())
        self.assertEqual(len(events), 1, "Verified lifecycle events must not disappear")
        return events[0]

    def remove(self, key="removed", kind="bot_removed", chat="oc_a"):
        self.transport.present[chat] = False
        if kind == "group_disbanded":
            self.transport.group_status[chat] = "dissolved"
        event = self.event(key, kind, chat=chat)
        self.assertTrue(self.worker.accept(event), "An unbound operator must not prevent lifecycle processing")
        return event

    def raw(self, token=None):
        return self.request("GET", f'/sources/{self.source}/raw', token or self.reader_token)

    def restore(self, key="added"):
        self.transport.present["oc_a"] = True
        self.assertTrue(self.worker.accept(self.event(key, "bot_added")))
        for _ in range(20):
            if not self.worker.process_next():
                break

    def test_bot_removed_stops_access_immediately_and_retains_original_files(self):
        before = self.raw().content
        self.assertEqual(self.raw().status_code, 200)
        with self.store.database.connect() as conn:
            original = conn.execute("SELECT digest FROM sources WHERE id=?", (self.source,)).fetchone()[0]
        self.remove()
        self.assertEqual(self.raw().status_code, 404)
        self.assertEqual(self.raw(self.owner_token).status_code, 404)
        self.assertEqual(self.store.blobs.path(original).read_bytes(), before)
        self.assertEqual(self.request("GET", f'/space/items/{self.archive["id"]}', self.reader_token).status_code, 404)
        self.assertTrue(self.request("GET", "/projects", self.reader_token).json())  # common access remains

    def test_disbanded_group_stops_ingestion_and_cannot_auto_reactivate(self):
        self.remove(kind="group_disbanded")
        self.assertEqual(self.raw().status_code, 404)
        event, = self.adapter.parse_inbound(json.dumps(self.envelope("after-disband")).encode())
        self.assertFalse(self.worker.accept(event))
        self.transport.present["oc_a"] = True
        self.transport.group_status["oc_a"] = "normal"  # stale provider data cannot resurrect a disbanded ID
        self.worker.accept(self.event("impossible-added", "bot_added"))
        while self.worker.process_next():
            pass
        self.assertEqual(self.raw().status_code, 404)

    def test_manager_can_replace_failed_main_but_cannot_read_its_documents(self):
        self.remove()
        owner = self.request("GET", "/teams", self.owner_token).json()[0]
        project = next(project for project in owner["projects"] if project["id"] == self.project)
        self.assertEqual(project.get("primaryGroupState", {}).get("status"), "bot_removed")
        self.assertEqual(self.raw(self.owner_token).status_code, 404)
        reader = self.request("GET", "/teams", self.reader_token).json()[0]
        self.assertNotIn(self.project, {project["id"] for project in reader["projects"]})
        changed = self.request("PUT", f'/teams/{self.team["id"]}/projects/{self.project}/groups', self.owner_token,
                               self.binding("oc_b"))
        self.assertEqual(changed.status_code, 204, changed.text)
        self.assertEqual(self.raw().status_code, 200)

    def test_readding_bot_requires_reverification_and_preserves_archive_identity(self):
        self.remove()
        self.assertEqual(self.raw().status_code, 404)
        self.restore()
        self.assertEqual(self.raw().status_code, 200)
        archive = next(item for item in self.items() if item["type"] == "group_chat")
        self.assertEqual(archive["id"], self.archive["id"])
        self.assertEqual(archive["content"], self.archive["content"])

    def test_offline_member_departure_is_not_restored_with_the_bot(self):
        self.remove()
        self.transport.groups["oc_a"] = ["ou_owner"]
        self.restore()
        self.assertEqual(self.raw().status_code, 404)
        self.assertEqual(self.raw(self.owner_token).status_code, 200)

    def test_duplicate_or_old_removal_does_not_undo_verified_recovery(self):
        old = self.remove("once")
        self.restore()
        self.assertEqual(self.raw().status_code, 200)
        self.assertFalse(self.worker.accept(old))
        self.worker.accept(self.event("delayed-old", stamp=time()-120))
        self.assertEqual(self.raw().status_code, 200)

    def test_clock_skew_cannot_discard_a_new_authenticated_removal(self):
        # An imprecise/local verification clock is not authority over platform event order.
        with patch("harness.backend.group_lifecycle.binding_time",return_value=time()+600):
            self.worker.lifecycle.reconcile("oc_a")
        self.remove("removed-with-skewed-host-clock")
        self.assertEqual(self.raw().status_code,404)

    def test_missed_bot_removal_is_detected_by_platform_reconciliation(self):
        self.transport.present["oc_a"] = False
        TeamService(self.store, self.setup).reconcile_feishu_memberships()
        self.assertEqual(self.raw().status_code, 404)

    def test_dissolved_save_is_detected_even_without_a_disband_event(self):
        self.transport.group_status["oc_a"] = "dissolved_save"
        TeamService(self.store, self.setup).reconcile_feishu_memberships()
        self.assertEqual(self.raw().status_code, 404)

    def test_transient_timeout_does_not_invent_a_group_dissolution(self):
        self.transport.failed = True
        service = TeamService(self.store, self.setup)
        try:
            service.reconcile_feishu_memberships()
        except OSError:
            pass
        self.assertEqual(self.raw().status_code, 200)

    def test_old_answer_is_redacted_after_group_loss(self):
        answer = self.request("POST", "/chat/ask", self.reader_token, {
            "team_id": self.team["id"], "session_id": "before-group-loss", "content": "audit project报表什么时候提交？",
        }).json()
        self.assertTrue(answer["citations"], answer)
        self.remove()
        history = self.request("GET", f'/chat/sessions?team_id={self.team["id"]}', self.reader_token).json()
        reply = history[0]["turns"][0]["reply"]
        self.assertEqual(reply["citations"], [])
        self.assertNotIn("每周四", json.dumps(reply, ensure_ascii=False))

    def test_group_loss_survives_server_recreation(self):
        self.remove()
        app = create_app(self.root, qa_model=AnswerModel(), embedder=Embeddings(), feishu_setup=self.setup)
        self.assertNotIn(self.project, {row["id"] for row in app.state.store.list_projects(self.reader)})

    def test_retained_pending_file_import_resumes_after_verified_recovery(self):
        payload=self.envelope("pending-file")
        payload["event"]["message"].update(message_type="file",content=json.dumps({"file_key":"fixture-file","file_name":"report.md"}))
        event,=self.adapter.parse_inbound(json.dumps(payload).encode())
        self.assertTrue(self.worker.accept(event));self.assertTrue(self.worker.process_next())
        with self.store.database.connect() as conn:
            source=conn.execute("SELECT source_id FROM feishu_files WHERE event_id=?",(event.idempotency_key,)).fetchone()
            if source is None:
                source=conn.execute("SELECT source_id FROM feishu_files ORDER BY rowid DESC LIMIT 1").fetchone()
        self.assertIsNotNone(source)
        source_id=source["source_id"]
        self.remove()
        self.assertTrue(self.store.process_next())
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute("SELECT status FROM sources WHERE id=?",(source_id,)).fetchone()[0],"failed")
        self.restore()
        self.drain()
        self.assertEqual(self.request("GET",f'/sources/{source_id}/raw',self.reader_token).status_code,200)

    def test_retained_unclassified_message_resumes_without_duplicate_evidence(self):
        payload=self.envelope("pending-record","失效前已接收的确定项目资料。")
        event,=self.adapter.parse_inbound(json.dumps(payload).encode())
        self.assertTrue(self.worker.accept(event));self.assertTrue(self.worker.process_next())
        with self.store.database.connect() as conn:
            original=conn.execute("SELECT container_id FROM room_messages WHERE event_id='pending-record'").fetchone()[0]
        self.remove()
        self.assertTrue(self.app.state.mixed.process_next())
        self.restore()
        self.drain()
        with self.store.database.connect() as conn:
            status=conn.execute("SELECT status FROM containers WHERE id=?",(original,)).fetchone()[0]
            count=conn.execute("SELECT count(*) FROM room_messages WHERE event_id='pending-record'").fetchone()[0]
        self.assertEqual(status,"classified")
        self.assertEqual(count,1)

    def test_classified_but_unimported_message_evidence_resumes_with_original_source_id(self):
        payload=self.envelope("pending-projection","已归属但尚未导入的项目证据。")
        event,=self.adapter.parse_inbound(json.dumps(payload).encode())
        self.assertTrue(self.worker.accept(event));self.assertTrue(self.worker.process_next())
        self.assertTrue(self.app.state.mixed.process_next())
        with self.store.database.connect() as conn:
            source=conn.execute("""SELECT p.source_id FROM room_messages m JOIN segments g ON g.container_id=m.container_id
                JOIN source_projections p ON p.segment_id=g.id WHERE m.event_id='pending-projection'""").fetchone()[0]
        self.remove();self.assertTrue(self.store.process_next())
        self.restore();self.drain()
        self.assertEqual(self.request("GET",f'/sources/{source}/raw',self.reader_token).status_code,200)

    def test_unrelated_group_event_does_not_affect_current_projects(self):
        self.worker.accept(self.event("unrelated", chat="oc_unknown"))
        self.assertEqual(self.raw().status_code, 200)

    def test_wrong_tenant_event_is_rejected(self):
        payload = {"header": {"event_type": "im.chat.disbanded_v1", "event_id": "wrong-tenant",
                               "app_id": "app-a", "tenant_key": "tenant-b"}, "event": {"chat_id": "oc_a"}}
        with self.assertRaises(ChannelInputError):
            self.adapter.parse_inbound(json.dumps(payload).encode())
        self.assertEqual(self.raw().status_code, 200)

    def test_redacted_operator_is_not_required_to_suspend_a_group(self):
        payload={"header":{"event_type":"im.chat.member.bot.deleted_v1","event_id":"no-operator",
                           "app_id":"app-a","tenant_key":"tenant-a","create_time":str(int(time()*1000))},
                 "event":{"chat_id":"oc_a"}}
        event,=self.adapter.parse_inbound(json.dumps(payload).encode())
        self.assertTrue(self.worker.accept(event))
        self.assertEqual(self.raw().status_code,404)

    def test_delayed_good_roster_does_not_undo_a_concurrent_bot_removal(self):
        full=self.adapter.fetch_audience("oc_a")
        def interleave(_chat):
            self.remove("removed-during-probe")
            return full
        with patch.object(self.adapter,"fetch_audience",side_effect=interleave):
            self.worker.lifecycle.reconcile("oc_a")
        self.assertEqual(self.raw().status_code,404)

    def test_removal_of_old_group_does_not_revoke_a_replaced_healthy_main(self):
        path=f'/teams/{self.team["id"]}/projects/{self.project}/groups'
        result=self.request("PUT",path,self.owner_token,self.binding("oc_b"))
        self.assertEqual(result.status_code,204,result.text)
        self.remove("old-main-removed")
        self.assertEqual(self.raw().status_code,200)

    def test_verified_known_newcomer_can_join_during_the_bots_absence(self):
        self.remove()
        TeamService(self.store).join(self.outsider,self.team["inviteCode"])
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT INTO team_feishu_identities(team_id,app_id,tenant_id,user_id,open_id) VALUES (?,'app-a','tenant-a',?,'ou_new')",
                         (self.team["id"],self.outsider["id"]))
        self.transport.groups["oc_a"].append("ou_new")
        self.restore()
        self.assertEqual(self.raw(self.outsider_token).status_code,200)
        # Joining the project does not add the newcomer to an old message's private reader grant.
        self.assertEqual(self.request("GET",f'/space/items/{self.archive["id"]}',self.outsider_token).status_code,404)

    def test_healthy_reconciliation_does_not_repeatedly_invalidate_clients(self):
        service=TeamService(self.store,self.setup)
        service.reconcile_feishu_memberships()
        revision=self.request("GET","/auth/access-revision",self.reader_token).json()["revision"]
        service.reconcile_feishu_memberships()
        self.assertEqual(self.request("GET","/auth/access-revision",self.reader_token).json()["revision"],revision)

    def test_worker_does_not_consume_another_apps_lifecycle_receipt(self):
        admin=self.store.bootstrap_admin("other-app-admin@example.com","fixture-password")
        project=self.store.create_project(admin,"other app legacy project")["id"]
        other_adapter=FeishuAdapter(workspace_id="tenant-b",application_id="app-b",transport=self.transport,
                                   verify_ingress=lambda *_:True)
        other=FeishuWorker(app=self.app,adapter=other_adapter,operator_id=admin["id"],members={},
                           bot_open_id="ou_other_bot",resources=self.transport)
        other.bind_room("oc_other","other app group",[project])
        body={"header":{"event_type":"im.chat.member.bot.deleted_v1","event_id":"other-app-removal",
                        "app_id":"app-b","tenant_key":"tenant-b","create_time":str(int(time()*1000))},
              "event":{"chat_id":"oc_other"}}
        event,=other_adapter.parse_inbound(json.dumps(body).encode())
        self.assertTrue(other.accept(event))
        self.worker.process_next()
        with self.store.database.connect() as conn:
            status=conn.execute("SELECT status FROM feishu_group_events WHERE id=?",(event.idempotency_key,)).fetchone()[0]
        self.assertEqual(status,"queued")
        self.assertTrue(other.process_next())

    def test_extra_source_loss_does_not_revoke_a_healthy_main_group(self):
        self.transport.groups["oc_extra"] = ["ou_owner", "ou_reader"]
        self.transport.present["oc_extra"] = True
        source = {"id": "extra", "kind": "group_chat", "provider": "feishu", "providerLabel": "飞书",
                  "name": "extra", "externalRefId": "oc_extra"}
        path = f'/teams/{self.team["id"]}/projects/{self.project}/data-sources'
        result = self.request("PUT", path, self.owner_token, {"data_sources": [source],
            "new_external_groups": self.binding("oc_extra")["new_external_groups"]})
        self.assertEqual(result.status_code, 204, result.text)
        payload = self.envelope("extra-record", "额外来源中的确定资料。")
        payload["event"]["message"]["chat_id"] = "oc_extra"
        event, = self.adapter.parse_inbound(json.dumps(payload).encode())
        self.assertTrue(self.worker.accept(event));self.assertTrue(self.worker.process_next());self.drain()
        before = self.request("GET", "/projects", self.reader_token).json()
        revision=self.request("GET","/auth/access-revision",self.reader_token).json()["revision"]
        archive = next(item for item in self.items() if "额外来源" in item["content"])
        self.remove("extra-removed", chat="oc_extra")
        self.assertEqual(self.raw().status_code, 200)
        self.assertEqual(self.request("GET", f'/space/items/{archive["id"]}', self.reader_token).status_code, 404)
        after = self.request("GET", "/projects", self.reader_token).json()
        self.assertEqual({row["id"] for row in before}, {row["id"] for row in after})
        self.assertGreater(self.request("GET","/auth/access-revision",self.reader_token).json()["revision"],revision)

    def test_late_extra_source_message_does_not_cross_a_disconnect_and_recovery(self):
        self.transport.groups["oc_extra"]=["ou_owner","ou_reader"]
        self.transport.present["oc_extra"]=True
        source={"id":"extra","kind":"group_chat","provider":"feishu","providerLabel":"飞书",
                "name":"extra","externalRefId":"oc_extra"}
        path=f'/teams/{self.team["id"]}/projects/{self.project}/data-sources'
        result=self.request("PUT",path,self.owner_token,{"data_sources":[source],
             "new_external_groups":self.binding("oc_extra")["new_external_groups"]})
        self.assertEqual(result.status_code,204,result.text)
        payload=self.envelope("extra-before-disconnect","恢复后才延迟送达的旧来源消息。")
        payload["event"]["message"]["chat_id"]="oc_extra"
        payload["event"]["message"]["create_time"]=str(int(time()*1000))
        delayed,=self.adapter.parse_inbound(json.dumps(payload).encode())
        self.remove("extra-disconnected",chat="oc_extra")
        self.transport.present["oc_extra"]=True
        self.assertTrue(self.worker.accept(self.event("extra-added","bot_added",chat="oc_extra")))
        while self.worker.process_next():pass
        self.assertFalse(self.worker.accept(delayed))

    def test_cannot_process_or_send_queued_work_after_loss(self):
        payload = self.envelope("queued-question", "@_user_1 报表什么时候提交？")
        payload["event"]["message"]["mentions"] = [{"key": "@_user_1", "id": {"open_id": "ou_bot"}}]
        event, = self.adapter.parse_inbound(json.dumps(payload).encode())
        self.assertTrue(self.worker.accept(event))
        self.remove()
        for _ in range(20):
            if not self.worker.process_next():
                break
        self.assertEqual(self.transport.sent, [])

    def test_startup_skips_failed_groups_instead_of_reopening_their_routes(self):
        from harness.channels.feishu_live import Settings, _runtime_rooms
        self.remove()
        config = Settings(tenant_key="tenant-a", bot_open_id="ou_bot", operator_email=self.owner["email"],
            members={"ou_owner": self.owner["email"]},
            rooms=[{"chat_id": "oc_a", "name": "old", "project_ids": [self.project]}])
        self.assertEqual(_runtime_rooms(self.store, config), [])


class LifecycleSDKContractTests(unittest.TestCase):
    def test_sdk_registers_all_group_lifecycle_events(self):
        sdk = FeishuSDK.__new__(FeishuSDK)
        sdk.app_id, sdk.secret, sdk.lark = "fixture-app", "fixture-secret", MagicMock()
        builder = sdk.lark.EventDispatcherHandler.builder.return_value
        builder.register_p2_im_message_receive_v1.return_value = builder
        with patch("harness.channels.feishu_sdk.signal.signal"), patch("harness.channels.feishu_sdk.signal.alarm"):
            sdk.listen(lambda _event: None, member_events=True)
        for name in ("register_p2_im_chat_member_bot_added_v1", "register_p2_im_chat_member_bot_deleted_v1",
                     "register_p2_im_chat_disbanded_v1"):
            getattr(builder, name).assert_called_once()


if __name__ == "__main__":
    unittest.main()
