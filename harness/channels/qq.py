"""Official QQ group mention ingress and group OpenAPI v2 delivery."""

from datetime import datetime
from urllib.parse import quote

from .base import (
    ChannelAdapter, ChannelCapabilityError, ChannelInputError, ExternalActor, WireRequest,
    as_object, digest, identifier, optional_identifier,
)


class QQAdapter(ChannelAdapter):
    provider = "qq"

    def _normalize(self, payload):
        if payload.get("t") != "GROUP_AT_MESSAGE_CREATE":
            return ()
        if type(payload.get("op")) is not int or payload["op"] != 0:
            raise ChannelInputError("invalid QQ dispatch opcode")
        body = as_object(payload.get("d"))
        group = identifier(body.get("group_openid"))
        person = identifier(as_object(body.get("author")).get("member_openid"))
        message_id = identifier(body.get("id"))
        text = body.get("content")
        if not isinstance(text, str):
            raise ChannelInputError("missing QQ message text")
        text = text.strip()
        for prefix in (f"<@!{self.application_id}>", f"<@{self.application_id}>"):
            if text.startswith(prefix):
                text = text[len(prefix):].strip()
                break
        if not text:
            return ()
        timestamp = optional_identifier(body.get("timestamp"))
        try:
            occurred_at = datetime.fromisoformat(timestamp) if timestamp else None
        except ValueError:
            raise ChannelInputError("invalid QQ timestamp") from None
        return (self._event(event_id="message:" + digest((group, message_id)), source_event_id=message_id,
                            kind="group_message", conversation_id=group, message_id=message_id,
                            actor=ExternalActor(id=person, namespace="group_member_openid"),
                            occurred_at=occurred_at, text=text),)

    def build_outbound(self, message):
        self._check_destination(message)
        if message.card is not None or message.thread_id is not None or message.reply_handle is not None:
            raise ChannelCapabilityError("unsupported QQ group delivery features")
        if (message.reply_to is None) != (message.reply_sequence is None):
            raise ChannelCapabilityError("QQ passive reply requires source message ID and sequence")
        body = {"msg_type": 0, "content": message.text}
        if message.reply_to is not None:
            body["msg_id"] = message.reply_to
            body["msg_seq"] = message.reply_sequence
        path = f"/v2/groups/{quote(message.conversation_id, safe='')}/messages"
        return WireRequest(provider=self.provider, method="POST", path=path, body=body,
                           correlation_id=message.delivery_id)

    def _provider_ack(self, request, payload):
        code = payload.get("err_code", payload.get("code", 0))
        if type(code) is int and code != 0:
            return "rejected", None, "provider_rejected"
        message_id = payload.get("id")
        if type(code) is int and code == 0 and isinstance(message_id, str) and message_id.strip() and len(message_id) <= 256:
            return "accepted", message_id, None
        return super()._provider_ack(request, payload)
