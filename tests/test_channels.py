import json
import unittest

from harness.channels import (
    ArtifactRequest,
    ChannelCapabilityError,
    ChannelInputError,
    FeishuAdapter,
    InboundAck,
    OutboundMessage,
    QQAdapter,
    TencentMeetingAdapter,
    WeComAdapter,
)
from evaluation.feishu_smoke import FeishuSmoke


def wire(payload):
    return json.dumps(payload, ensure_ascii=False).encode()


def verified(raw, headers):
    return headers.get("verified-transport") == "yes"


def parse(adapter, payload):
    return adapter.parse_inbound(wire(payload), headers={"verified-transport": "yes"})


class FakeTransport:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


class ChannelTests(unittest.TestCase):
    def make(self, adapter_type, transport=None, **kwargs):
        return adapter_type(workspace_id="workspace", application_id="bot",
                            verify_ingress=verified, transport=transport, **kwargs)

    def feishu(self, event_type, event):
        return {
            "schema": "2.0",
            "header": {
                "event_id": "event-1", "event_type": event_type, "app_id": "bot",
                "tenant_key": "workspace", "create_time": "1760000000000",
            },
            "event": event,
        }

    def outbound(self, **kwargs):
        return OutboundMessage(
            workspace_id="workspace", application_id="bot", conversation_id="group",
            delivery_id="delivery-1", text="受限结果请在工作台查看。", **kwargs,
        )

    def test_feishu_group_uses_authenticated_event_and_thread_ids(self):
        adapter = self.make(FeishuAdapter)
        payload = self.feishu("im.message.receive_v1", {
            "sender": {"sender_id": {"open_id": "ou_user"}, "tenant_key": "workspace"},
            "message": {
                "chat_id": "group", "chat_type": "group", "root_id": "root", "parent_id":"parent", "message_id": "om_msg",
                "message_type": "text", "content": '{"text":"查看跨项目周会安排"}',
            },
        })
        with self.assertRaises(ChannelInputError):
            adapter.parse_inbound(wire(payload))
        event, = parse(adapter, payload)
        self.assertEqual((event.provider, event.kind, event.thread_id), ("feishu", "group_message", "root"))
        self.assertEqual((event.actor.id, event.actor.namespace), ("ou_user", "open_id"))
        self.assertEqual((event.parent_message_id,event.root_message_id),('parent','root'))
        self.assertEqual(event.idempotency_key, parse(adapter, payload)[0].idempotency_key)
        ack = InboundAck.for_event(event, "duplicate")
        self.assertEqual((ack.idempotency_key, ack.status), (event.idempotency_key, "duplicate"))
        payload["event"]["message"]["chat_type"] = "p2p"
        payload["event"]["message"]["content"] = "never parse this"
        self.assertEqual(parse(adapter, payload), ())
        payload["header"]["tenant_key"] = "other-tenant"
        with self.assertRaises(ChannelInputError):
            parse(adapter, payload)

    def test_feishu_recall_has_no_actor_and_requires_verified_binding(self):
        adapter = self.make(FeishuAdapter)
        payload = self.feishu('im.message.recalled_v1', {
            'chat_id': 'group', 'message_id': 'om_msg', 'recall_time': '1760000001000',
            'recall_type': 'group_manager',
        })
        with self.assertRaises(ChannelInputError):
            adapter.parse_inbound(wire(payload))
        event, = parse(adapter, payload)
        self.assertEqual((event.kind, event.conversation_id, event.message_id),
                         ('message_recalled', 'group', 'om_msg'))
        self.assertIsNone(event.actor)
        self.assertEqual(event.occurred_at.timestamp(), 1760000001)
        payload['header']['app_id'] = 'another-app'
        with self.assertRaises(ChannelInputError):
            parse(adapter, payload)
        payload['header']['app_id'] = 'bot'
        payload['event'].pop('message_id')
        with self.assertRaises(ChannelInputError):
            parse(adapter, payload)

    def test_feishu_smoke_reply_requires_the_test_group_and_its_bot_mention(self):
        transport = FakeTransport({"code": 0, "data": {"message_id": "om_result"}})
        smoke = FeishuSmoke("bot", reply_chat="group", bot_open_id="ou_bot",
                            transport=transport, submit=lambda action, *args: action(*args))
        payload = self.feishu("im.message.receive_v1", {
            "sender": {"sender_type": "user", "sender_id": {"open_id": "ou_user"}},
            "message": {
                "chat_id": "group", "chat_type": "group", "message_type": "text",
                "message_id": "om_msg", "content": '{"text":"@_user_1 ping"}',
                "mentions": [{"key": "@_user_1", "id": {"open_id": "ou_bot"}}],
            },
        })
        for key, value in (("chat_type", "p2p"), ("chat_id", "other_group"),
                           ("mentions", [{"key": "@_user_1", "id": {"open_id": "ou_other"}}])):
            changed = {**payload, "event": {**payload["event"], "message": {**payload["event"]["message"], key: value}}}
            smoke.handle(changed)
        self.assertEqual(transport.requests, [])
        smoke.handle(payload)
        smoke.handle(payload)
        sent, = transport.requests
        self.assertEqual(sent.path, "/open-apis/im/v1/messages/om_msg/reply")
        self.assertEqual(json.loads(sent.body["content"])["text"], "SuperEmployee 联调成功。")

    def test_feishu_bot_join_and_card_receive_no_owner_authority(self):
        join, = parse(self.make(FeishuAdapter), self.feishu("im.chat.member.bot.added_v1", {
            "chat_id": "group", "operator_id": {"open_id": "ou_user"}, "external": False,
        }))
        self.assertEqual((join.kind, join.actor.id), ("bot_added", "ou_user"))
        payload = self.feishu("card.action.trigger", {
            "operator": {"open_id": "ou_user", "tenant_key": "workspace"},
            "context": {"open_chat_id": "group", "open_message_id": "card-1"},
            "action": {"value": {"action_id": "approve", "correlation_id": "matter-1"}},
        })
        self.assertEqual(parse(self.make(FeishuAdapter), payload), ())
        adapter = self.make(FeishuAdapter, is_group_conversation=lambda chat: chat == "group")
        claim, = parse(adapter, payload)
        self.assertEqual((claim.kind, claim.action.action_id), ("card_action", "approve"))
        self.assertEqual(claim.action.correlation_id, "matter-1")
        self.assertNotIn("authorized", claim.model_dump())

    def test_feishu_outbound_uuid_and_incomplete_audience(self):
        transport = FakeTransport(
            {"code": 0, "data": {"message_id": "om_result"}},
            {"code": 0, "data": {"items": [{"member_id": "ou_user"}], "has_more": True}},
        )
        adapter = self.make(FeishuAdapter, transport)
        receipt = adapter.send(self.outbound(reply_to="om_original", thread_id="root"))
        self.assertEqual((receipt.status, receipt.provider_receipt_id), ("accepted", "om_result"))
        sent = transport.requests[0]
        self.assertEqual(sent.path, "/open-apis/im/v1/messages/om_original/reply")
        self.assertEqual(sent.body["uuid"], "delivery-1")
        self.assertTrue(sent.body["reply_in_thread"])
        snapshot = adapter.fetch_audience("group")
        self.assertFalse(snapshot.complete)
        self.assertEqual(snapshot.reason, "missing_page_token")

    def test_wecom_group_reply_ack_and_dm_rejection(self):
        transport = FakeTransport(
            {"headers": {"req_id": "req-1"}, "errcode": 0},
            {"headers": {"req_id": "different"}, "errcode": 0},
        )
        adapter = self.make(WeComAdapter, transport)
        frame = {
            "cmd": "aibot_msg_callback", "headers": {"req_id": "req-1"},
            "body": {
                "msgid": "msg-1", "chattype": "group", "chatid": "group", "from": {"userid": "sender"},
                "msgtype": "text", "text": {"content": "会议纪要更新了"},
            },
        }
        msg, = parse(adapter, frame)
        self.assertEqual((msg.actor.id, msg.message_id, msg.reply_handle), ("sender", "msg-1", "req-1"))
        self.assertEqual(adapter.send(self.outbound(reply_handle=msg.reply_handle)).status, "accepted")
        self.assertEqual(transport.requests[0].path, "aibot_respond_msg")
        self.assertEqual(adapter.send(self.outbound()).status, "unknown")
        push = transport.requests[1]
        self.assertEqual(push.body["body"]["chatid"], "group")
        self.assertEqual(push.body["headers"]["req_id"], push.correlation_id)
        frame["body"] = {"chattype": "single", "text": None}
        self.assertEqual(parse(adapter, frame), ())
        frame["cmd"] = "aibot_event_callback"
        frame["body"] = {
            "chattype": "group", "chatid": "group", "from": {"userid": "sender"},
            "event": {"eventtype": "template_card_event", "event_key": "confirm", "task_id": "ticket"},
        }
        action, = parse(adapter, frame)
        self.assertEqual((action.kind, action.action.action_id), ("card_action", "confirm"))

    def test_qq_scope_receipt_and_retry_are_separate(self):
        transport = FakeTransport(TimeoutError(), {"id": "msg-sent"})
        adapter = self.make(QQAdapter, transport)
        frame = {
            "op": 0, "t": "GROUP_AT_MESSAGE_CREATE",
            "d": {
                "group_openid": "group", "author": {"member_openid": "member"},
                "content": "<@!bot> 周会结论是什么？", "id": "msg-1", "timestamp": "2026-11-30T09:00:00+08:00",
            },
        }
        item, = parse(adapter, frame)
        self.assertEqual((item.actor.namespace, item.actor.id, item.text),
                         ("group_member_openid", "member", "周会结论是什么？"))
        msg = self.outbound(reply_to=item.message_id, reply_sequence=1)
        self.assertEqual(adapter.send(msg).status, "unknown")
        self.assertEqual(len(transport.requests), 1)
        self.assertEqual(adapter.send(msg).provider_receipt_id, "msg-sent")
        self.assertEqual(transport.requests[0], transport.requests[1])
        self.assertEqual(transport.requests[0].body["msg_seq"], 1)
        frame["t"] = "C2C_MESSAGE_CREATE"
        self.assertEqual(parse(adapter, frame), ())
        frame["t"] = "GROUP_MESSAGE_CREATE"
        self.assertEqual(parse(adapter, frame), ())

    def test_tencent_meeting_distinct_lifecycle_and_stable_batched_items(self):
        adapter = self.make(TencentMeetingAdapter)
        first = {"meeting_info": {"meeting_id": "meeting-A", "meeting_code": "123456789"},
                 "recording_files": [{"record_file_id": "record-A"}], "job_id": "job-A", "result": 1}
        second = {"meeting_info": {"meeting_id": "meeting-B"},
                  "recording_files": [{"record_file_id": "record-B"}], "job_id": "job-B", "result": 2}
        payload = {"event": "smart.minutes", "trace_id": "trace", "payload": [first, second]}
        a, b = parse(adapter, payload)
        self.assertNotEqual(a.idempotency_key, b.idempotency_key)
        self.assertEqual((a.conversation_id, a.artifacts[0].record_file_id, b.artifact_outcome),
                         ("meeting-A", "record-A", "failed"))
        payload["payload"] = [second, first]
        self.assertEqual([x.idempotency_key for x in parse(adapter, payload)],
                         [b.idempotency_key, a.idempotency_key])
        for provider_kind, canonical_kind in (
            ("meeting.end", "meeting_ended"),
            ("recording.completed", "recording_completed"),
            ("smart.transcripts", "transcript_ready"),
        ):
            payload["event"] = provider_kind
            self.assertEqual(parse(adapter, payload)[0].kind, canonical_kind)
        payload["event"] = "meeting.ended"
        self.assertEqual(parse(adapter, payload), ())
        with self.assertRaises(ChannelCapabilityError):
            adapter.send(self.outbound())
        request = adapter.build_artifact_request(ArtifactRequest(
            operator_id="meeting-open-id", meeting_id="meeting-A", record_file_id="record-A",
            kind="paragraphs",
        ))
        self.assertEqual(request.path, "/v1/records/mcp/transcripts/paragraphs")
        self.assertEqual(request.query["record_file_id"], "record-A")

    def test_roster_requires_all_pages_and_a_verifiable_member_count(self):
        def page(*ids, has_more=False, token=None, total=2):
            return {"code": 0, "data": {
                "items": [{"member_id": member} for member in ids],
                "has_more": has_more, "page_token": token, "member_total": total,
            }}

        transport = FakeTransport(page("ou_a", has_more=True, token="page-2"), page("ou_b"))
        full = self.make(FeishuAdapter, transport).fetch_audience("group")
        self.assertTrue(full.complete)
        self.assertEqual([actor.id for actor in full.members], ["ou_a", "ou_b"])
        self.assertEqual(transport.requests[-1].query["page_token"], "page-2")
        incomplete = self.make(FeishuAdapter, FakeTransport(page("ou_a"))).fetch_audience("group")
        self.assertFalse(incomplete.complete)
        self.assertEqual(incomplete.reason, "unverified_member_total")

    def test_receipts_distinguish_provider_rejections_and_malformed_success(self):
        for adapter_type, failure, malformed in (
            (FeishuAdapter, {"code": 42}, {"code": 0, "data": {}}),
            (QQAdapter, {"code": 42, "id": "receipt"}, {"code": False, "id": "receipt"}),
        ):
            with self.subTest(provider=adapter_type.provider):
                adapter = self.make(adapter_type, FakeTransport(failure, malformed))
                self.assertEqual(adapter.send(self.outbound()).status, "rejected")
                self.assertEqual(adapter.send(self.outbound()).status, "unknown")


if __name__ == "__main__":
    unittest.main()
