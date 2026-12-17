"""Feishu v2 events and group messages. Card callbacks require a known group."""

import json
from urllib.parse import quote

from .base import (
    AudienceSnapshot, CardAction, ChannelAdapter, ChannelCapabilityError, ChannelInputError,
    ExternalActor, GroupFile, MessageMention, WireRequest, as_object, digest, epoch, identifier, optional_identifier,
)


class FeishuAdapter(ChannelAdapter):
    provider = "feishu"

    def __init__(self, *, is_group_conversation=None, **kwargs):
        super().__init__(**kwargs)
        self.is_group_conversation = is_group_conversation

    def _actor(self, values, tenant=None):
        for namespace in ("open_id", "user_id", "union_id"):
            if values.get(namespace):
                return ExternalActor(id=identifier(values[namespace]), namespace=namespace,
                                     tenant_id=optional_identifier(tenant))
        raise ChannelInputError("missing Feishu actor identity")

    def _normalize(self, payload):
        header = as_object(payload.get("header"))
        if (header.get("tenant_key"), header.get("app_id")) != (self.workspace_id, self.application_id):
            raise ChannelInputError("Feishu event belongs to a different channel binding")
        kind = header.get("event_type")
        if kind == 'im.message.recalled_v1':
            event = as_object(payload.get('event'))
            # The official event has no sender/operator identity. It only withdraws
            # evidence; it cannot grant a project right or decide a business rule.
            return (self._event(event_id=identifier(header.get('event_id')), kind='message_recalled',
                conversation_id=identifier(event.get('chat_id')), message_id=identifier(event.get('message_id')),
                occurred_at=epoch(event.get('recall_time') or header.get('create_time'), milliseconds=True)),)
        lifecycle = {"im.chat.member.bot.added_v1": "bot_added", "im.chat.member.bot.deleted_v1": "bot_removed",
                     "im.chat.disbanded_v1": "group_disbanded"}
        if kind in lifecycle:
            event = as_object(payload.get("event"))
            if event.get("external") is True:
                return ()
            operator = event.get("operator_id")
            actor = self._actor(operator, event.get("operator_tenant_key")) if isinstance(operator, dict) and any(
                operator.get(key) for key in ("open_id","user_id","union_id")) else None
            return (self._event(event_id=identifier(header.get("event_id")), kind=lifecycle[kind],
                conversation_id=identifier(event.get("chat_id")), actor=actor,
                occurred_at=epoch(header.get("create_time"), milliseconds=True)),)
        if kind in {"im.chat.member.user.added_v1", "im.chat.member.user.deleted_v1"}:
            return self._member_changes(header, as_object(payload.get("event")),
                                        "member_joined" if kind.endswith("added_v1") else "member_left")
        if kind not in ("im.message.receive_v1", "card.action.trigger"):
            return ()
        event = as_object(payload.get("event"))
        if kind == "im.message.receive_v1":
            fields = self._group_message(event)
        else:
            fields = self._card(event)
        if fields is None:
            return ()
        message = event.get("message") if kind == "im.message.receive_v1" else None
        occurred_at = message.get("create_time") if message else None
        return (self._event(event_id=identifier(header.get("event_id")),
                            occurred_at=epoch(occurred_at or header.get("create_time"),
                                              milliseconds=True), **fields),)

    def _member_changes(self, header, event, kind):
        if event.get("external") is True:
            return ()
        users = event.get("users")
        if not isinstance(users, list):
            raise ChannelInputError("invalid Feishu member changes")
        chat_id = identifier(event.get("chat_id"))
        source_event_id = identifier(header.get("event_id"))
        occurred_at = epoch(header.get("create_time"), milliseconds=True)
        joined = []
        for value in users:
            user = as_object(value)
            actor = self._actor(as_object(user.get("user_id")), user.get("tenant_key"))
            joined.append(self._event(
                kind=kind, conversation_id=chat_id, actor=actor, occurred_at=occurred_at,
                source_event_id=source_event_id,
                event_id=digest((source_event_id, actor.namespace, actor.tenant_id, actor.id)),
            ))
        return tuple(joined)

    def _group_message(self, event):
        message = as_object(event.get("message"))
        message_type = message.get("message_type")
        if message.get("chat_type") != "group" or message_type not in {"text", "file"}:
            return None
        sender = as_object(event.get("sender"))
        if sender.get("sender_type", "user") != "user":
            return None
        encoded = message.get("content")
        if not isinstance(encoded, str):
            raise ChannelInputError("invalid Feishu message content")
        content = as_object(json.loads(encoded))
        text = content.get("text") if message_type == "text" else None
        if message_type == "text" and (not isinstance(text, str) or not text.strip()):
            raise ChannelInputError("missing Feishu message text")
        file = (GroupFile(key=identifier(content.get("file_key")), name=identifier(content.get("file_name")))
                if message_type == "file" else None)
        mentions = []
        for value in message.get("mentions") or []:
            value = as_object(value)
            mentions.append(MessageMention(key=identifier(value.get("key")),
                                           actor=self._actor(as_object(value.get("id")), sender.get("tenant_key"))))
        return {
            "kind": "group_message",
            "conversation_id": identifier(message.get("chat_id")),
            "thread_id": optional_identifier(message.get("thread_id") or message.get("root_id")),
            "parent_message_id": optional_identifier(message.get('parent_id')),
            "root_message_id": optional_identifier(message.get('root_id')),
            "message_id": identifier(message.get("message_id")),
            "actor": self._actor(as_object(sender.get("sender_id")), sender.get("tenant_key")),
            "text": text,
            "mentions": tuple(mentions),
            "file": file,
        }

    def _card(self, event):
        context = as_object(event.get("context"))
        chat = optional_identifier(context.get("open_chat_id"))
        # The callback has no reliable chat_type. The host resolves known groups.
        if chat is None or self.is_group_conversation is None or self.is_group_conversation(chat) is not True:
            return None
        operator = as_object(event.get("operator"))
        value = as_object(as_object(event.get("action")).get("value"))
        return {
            "kind": "card_action",
            "conversation_id": chat,
            "message_id": identifier(context.get("open_message_id")),
            "actor": self._actor(operator, operator.get("tenant_key")),
            "action": CardAction(action_id=identifier(value.get("action_id")),
                                 correlation_id=optional_identifier(value.get("correlation_id"))),
        }

    def build_outbound(self, message):
        self._check_destination(message)
        if message.reply_handle is not None or message.reply_sequence is not None:
            raise ChannelCapabilityError("unsupported Feishu reply coordinates")
        if message.thread_id and not message.reply_to:
            raise ChannelCapabilityError("Feishu thread reply requires an original message")
        if message.file_key:
            msg_type, content = "file", {"file_key": message.file_key}
        elif message.card is not None:
            msg_type, content = "interactive", message.card
        else:
            msg_type, content = "text", {"text": message.text}
        body = {
            "msg_type": msg_type,
            "content": json.dumps(content, ensure_ascii=False),
            "uuid": message.delivery_id,
        }
        query = {}
        if message.destination_kind == "direct":
            path = "/open-apis/im/v1/messages"
            query["receive_id_type"] = "open_id"
            body["receive_id"] = message.conversation_id
        elif message.reply_to:
            path = f"/open-apis/im/v1/messages/{quote(message.reply_to, safe='')}/reply"
            body["reply_in_thread"] = message.thread_id is not None
        else:
            path = "/open-apis/im/v1/messages"
            query["receive_id_type"] = "chat_id"
            body["receive_id"] = message.conversation_id
        return WireRequest(provider=self.provider, method="POST", path=path, body=body, query=query,
                           correlation_id=message.delivery_id)

    def _provider_ack(self, request, payload):
        code = payload.get("code")
        if type(code) is int and code != 0:
            return "rejected", None, "provider_rejected"
        data = payload.get("data")
        if type(code) is int and isinstance(data, dict):
            message_id = data.get("message_id")
            if isinstance(message_id, str) and message_id.strip() and len(message_id) <= 256:
                return "accepted", message_id, None
        return super()._provider_ack(request, payload)

    def fetch_audience(self, conversation_id, *, max_pages=20):
        """Return fail-closed roster evidence. The caller still maps members and checks ACLs."""
        conversation_id = identifier(conversation_id)
        if type(max_pages) is not int or not 1 <= max_pages <= 100:
            raise ChannelInputError("invalid Feishu roster page limit")
        if self.transport is None:
            return AudienceSnapshot(conversation_id=conversation_id, members=(), complete=False,
                                    reason="transport_unavailable")
        members = {}
        tokens = set()
        known_total = None
        query = {"member_id_type": "open_id", "page_size": "50"}
        path = f"/open-apis/im/v1/chats/{quote(conversation_id, safe='')}/members"
        reason = "page_limit"
        for _ in range(max_pages):
            try:
                page = as_object(self.transport(WireRequest(provider=self.provider, method="GET",
                                                           path=path, query=query)))
                if type(page.get("code")) is not int or page["code"] != 0:
                    reason = ("bot_not_in_chat" if page.get("code") == 232011 else
                              "permission_required" if page.get("code") in {99991672, 99991679, 232034, 232025}
                              else "provider_rejected")
                    break
                data = as_object(page.get("data"))
                if data.get("trigger_security_conf_limit") is True:
                    reason = "provider_truncated"
                    break
                if not isinstance(data.get("items"), list) or type(data.get("has_more")) is not bool:
                    raise ChannelInputError("malformed Feishu roster page")
                total = data.get("member_total")
                if total is not None:
                    if type(total) is not int or total < 0 or (known_total is not None and total != known_total):
                        reason = "inconsistent_member_total"
                        break
                    known_total = total
                for item in data["items"]:
                    item = as_object(item)
                    who = ExternalActor(id=identifier(item.get("member_id")),
                                        namespace=identifier(item.get("member_id_type", "open_id")),
                                        tenant_id=optional_identifier(item.get("tenant_key")))
                    key = (who.namespace, who.tenant_id, who.id)
                    if key in members:
                        return AudienceSnapshot(conversation_id=conversation_id, members=tuple(members.values()),
                                                complete=False, reason="duplicate_member")
                    members[key] = who
                if not data["has_more"]:
                    # The official members API does not require member_total in its
                    # response. A terminal page after verified pagination is authoritative;
                    # when a total is supplied, it must still match. Bots are excluded.
                    complete = known_total is None or known_total == len(members)
                    return AudienceSnapshot(conversation_id=conversation_id, members=tuple(members.values()),
                                            complete=complete, reason=None if complete else "unverified_member_total")
                token = optional_identifier(data.get("page_token"))
                if token is None or token in tokens:
                    reason = "missing_page_token" if token is None else "repeated_page_token"
                    break
                tokens.add(token)
                query = {**query, "page_token": token}
            except OSError:
                reason = "transport_failed"
                break
            except ChannelInputError:
                reason = "malformed_roster"
                break
        return AudienceSnapshot(conversation_id=conversation_id, members=tuple(members.values()),
                                complete=False, reason=reason)
