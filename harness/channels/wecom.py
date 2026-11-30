"""WeCom intelligent group bot WebSocket frames."""

from .base import (
    CardAction, ChannelAdapter, ChannelCapabilityError, ChannelInputError, ExternalActor,
    WireRequest, as_object, digest, epoch, identifier, optional_identifier,
)


class WeComAdapter(ChannelAdapter):
    provider = "wecom"

    def _normalize(self, payload):
        command = payload.get("cmd")
        if command not in ("aibot_msg_callback", "aibot_event_callback"):
            return ()
        body = as_object(payload.get("body"))
        if body.get("chattype") != "group":
            return ()
        if command == "aibot_event_callback":
            event = as_object(body.get("event"))
            if event.get("eventtype") != "template_card_event":
                return ()
            action = CardAction(action_id=identifier(event.get("event_key")),
                                correlation_id=optional_identifier(event.get("task_id")))
            text, kind = None, "card_action"
        else:
            if body.get("msgtype") != "text":
                return ()
            text = as_object(body.get("text")).get("content")
            if not isinstance(text, str) or not text.strip():
                raise ChannelInputError("missing WeCom message text")
            action, kind = None, "group_message"
        request_id = identifier(as_object(payload.get("headers")).get("req_id"))
        message_id = optional_identifier(body.get("msgid"))
        if kind == "group_message" and message_id is None:
            raise ChannelInputError("missing WeCom message identity")
        conversation_id = identifier(body.get("chatid"))
        actor = ExternalActor(id=identifier(as_object(body.get("from")).get("userid")), namespace="userid")
        # A callback request ID is transport correlation. A card can be delivered
        # again with the same business message ID, so bind it to its action and actor.
        if kind == "card_action":
            event_id = "card:" + digest((conversation_id, actor.id, message_id or request_id,
                                         action.action_id, action.correlation_id))
            source_event_id = message_id or request_id
        else:
            event_id = "message:" + digest((conversation_id, message_id))
            source_event_id = message_id
        return (self._event(event_id=event_id, source_event_id=source_event_id, kind=kind,
                            conversation_id=conversation_id, message_id=message_id, actor=actor,
                            occurred_at=epoch(body.get("create_time"), milliseconds=False),
                            reply_handle=request_id, text=text, action=action),)

    def build_outbound(self, message):
        self._check_destination(message)
        if message.thread_id is not None or message.reply_sequence is not None:
            raise ChannelCapabilityError("unsupported WeCom reply coordinates")
        if message.reply_to is not None and message.reply_handle is None:
            raise ChannelCapabilityError("WeCom reply requires a callback request ID")
        if message.card is not None:
            body = {"msgtype": "template_card", "template_card": message.card}
        elif message.reply_handle is not None:
            body = {"msgtype": "text", "text": {"content": message.text}}
        else:
            body = {"msgtype": "markdown", "markdown": {"content": message.text}}
        if message.reply_handle is None:
            body["chatid"] = message.conversation_id
            command = "aibot_send_msg"
            request_id = command + "_" + digest(message.delivery_id)[:32]
        else:
            command, request_id = "aibot_respond_msg", message.reply_handle
        frame = {"cmd": command, "headers": {"req_id": request_id}, "body": body}
        return WireRequest(provider=self.provider, method="WS", path=command, body=frame,
                           correlation_id=request_id)

    def _provider_ack(self, request, payload):
        headers = payload.get("headers")
        code = payload.get("errcode")
        if isinstance(headers, dict) and headers.get("req_id") == request.correlation_id and type(code) is int:
            return ("accepted", request.correlation_id, None) if code == 0 else ("rejected", None, "provider_rejected")
        return super()._provider_ack(request, payload)
