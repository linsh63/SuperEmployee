"""Types for verified channel ingress and caller-controlled network delivery."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from hashlib import sha256
import json
from typing import Annotated, Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError, model_validator


Provider = Literal["feishu", "wecom", "qq", "tencent_meeting"]
EventKind = Literal[
    "message_recalled",
    "group_message", "bot_added", "bot_removed", "group_disbanded", "member_joined", "member_left", "card_action", "meeting_ended",
    "recording_completed", "transcript_ready", "minutes_ready", "minutes_failed",
]
Identifier = Annotated[str, Field(min_length=1, max_length=256)]
Verifier = Callable[[bytes, Mapping[str, str]], bool]


class ChannelInputError(ValueError):
    """Invalid or unverified input. The caller should fail closed."""


class ChannelCapabilityError(ValueError):
    """Operation unavailable on this adapter or transport configuration."""


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class ExternalActor(_Contract):
    id: Identifier
    namespace: Identifier
    tenant_id: Identifier | None = None


class MessageMention(_Contract):
    key: Identifier
    actor: ExternalActor


class GroupFile(_Contract):
    key: Identifier
    name: Identifier


class CardAction(_Contract):
    """Untrusted action claim until the application resolves and authorizes its actor."""

    action_id: Identifier
    correlation_id: Identifier | None = None


class ArtifactRef(_Contract):
    record_file_id: Identifier
    language: Identifier | None = None


class InboundEvent(_Contract):
    """Provider-verified evidence only. No project ACL or rule authority is inferred."""

    provider: Provider
    workspace_id: Identifier
    application_id: Identifier
    event_id: Identifier
    source_event_id: Identifier
    kind: EventKind
    conversation_id: Identifier
    actor: ExternalActor | None = None
    thread_id: Identifier | None = None
    parent_message_id: Identifier | None = None
    root_message_id: Identifier | None = None
    message_id: Identifier | None = None
    occurred_at: AwareDatetime | None = None
    text: str | None = Field(default=None, max_length=16_000)
    mentions: tuple[MessageMention, ...] = ()
    file: GroupFile | None = None
    reply_handle: Identifier | None = None
    action: CardAction | None = None
    artifacts: tuple[ArtifactRef, ...] = ()
    artifact_outcome: Literal["ready", "failed"] | None = None
    meeting_job_id: Identifier | None = None
    meeting_code: Identifier | None = None

    @property
    def idempotency_key(self) -> str:
        return digest((self.provider, self.workspace_id, self.application_id, self.event_id))


class InboundAck(_Contract):
    """Caller-owned persistence result, created only after the inbox transaction."""

    idempotency_key: Identifier
    status: Literal["accepted", "duplicate"]

    @classmethod
    def for_event(cls, event: InboundEvent, status: Literal["accepted", "duplicate"]) -> "InboundAck":
        return cls(idempotency_key=event.idempotency_key, status=status)


class OutboundMessage(_Contract):
    """Delivery supplied by business code after recipient authorization."""

    workspace_id: Identifier
    application_id: Identifier
    conversation_id: Identifier
    delivery_id: Identifier
    destination_kind: Literal["group", "direct"] = "group"
    text: Annotated[str, Field(min_length=1, max_length=16_000)] | None = None
    file_key: Identifier | None = None
    thread_id: Identifier | None = None
    reply_to: Identifier | None = None
    reply_handle: Identifier | None = None
    reply_sequence: Annotated[int, Field(ge=1)] | None = None
    card: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _message_content(self):
        if self.destination_kind == "direct" and (self.reply_to or self.thread_id or self.reply_handle):
            raise ValueError("direct delivery cannot reply into a group conversation")
        if self.file_key is None and self.text is None:
            raise ValueError("text is required for a non-file message")
        if self.file_key is not None and (self.text is not None or self.card is not None):
            raise ValueError("file messages carry only a file reference")
        return self


class OutboundReceipt(_Contract):
    """Vendor acceptance result. Acceptance neither establishes readership nor authorizes an action."""

    provider: Provider
    delivery_id: Identifier
    status: Literal["accepted", "rejected", "unknown"]
    provider_receipt_id: Identifier | None = None
    reason: Identifier | None = None


class WireRequest(_Contract):
    provider: Provider
    method: Literal["GET", "POST", "WS"]
    path: Identifier
    body: dict[str, Any] | None = None
    query: dict[str, str] = Field(default_factory=dict)
    correlation_id: Identifier | None = None


Transport = Callable[[WireRequest], Mapping[str, Any]]


class AudienceSnapshot(_Contract):
    conversation_id: Identifier
    members: tuple[ExternalActor, ...]
    complete: bool
    reason: Identifier | None = None


class ArtifactRequest(_Contract):
    operator_id: Identifier
    meeting_id: Identifier
    record_file_id: Identifier
    kind: Literal["paragraphs", "minutes"]


def as_object(value: Any) -> dict:
    if not isinstance(value, dict):
        raise ChannelInputError("expected provider object")
    return value


def identifier(value: Any) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 256:
        raise ChannelInputError("invalid provider identifier")
    return value


def optional_identifier(value: Any) -> str | None:
    return None if value is None or value == "" else identifier(value)


def digest(parts) -> str:
    encoded = json.dumps(parts, ensure_ascii=True, separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


def epoch(value: Any, *, milliseconds: bool) -> datetime | None:
    if value is None or value == "":
        return None
    if type(value) is not int and not (isinstance(value, str) and value.isdecimal()):
        raise ChannelInputError("invalid provider timestamp")
    try:
        return datetime.fromtimestamp(int(value) / (1_000 if milliseconds else 1), tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        raise ChannelInputError("invalid provider timestamp") from None


class ChannelAdapter(ABC):
    provider: Provider
    maximum_frame_bytes = 1_048_576

    def __init__(self, *, workspace_id: str, application_id: str, verify_ingress: Verifier,
                 transport: Transport | None = None):
        self.workspace_id = identifier(workspace_id)
        self.application_id = identifier(application_id)
        self.verify_ingress = verify_ingress
        self.transport = transport

    def parse_inbound(self, raw_body: bytes, *, headers: Mapping[str, str] | None = None) -> tuple[InboundEvent, ...]:
        """Verify the exact decoded bytes, then normalize the supported group/source events.

        The injected verifier can validate a signed raw frame or attest an authenticated
        SDK connection and its decoded frame. Unsupported events yield an empty tuple.
        """
        if not isinstance(raw_body, bytes) or len(raw_body) > self.maximum_frame_bytes:
            raise ChannelInputError("invalid provider frame size")
        if self.verify_ingress(raw_body, headers or {}) is not True:
            raise ChannelInputError("unverified provider frame")
        try:
            return self._normalize(as_object(json.loads(raw_body)))
        except (UnicodeDecodeError, json.JSONDecodeError, ValidationError, RecursionError):
            raise ChannelInputError("malformed provider frame") from None

    @abstractmethod
    def _normalize(self, payload: dict) -> tuple[InboundEvent, ...]:
        ...

    def _event(self, *, event_id: str, source_event_id: str | None = None, **fields) -> InboundEvent:
        return InboundEvent(provider=self.provider, workspace_id=self.workspace_id,
                            application_id=self.application_id, event_id=event_id,
                            source_event_id=source_event_id or event_id, **fields)

    def _check_destination(self, message: OutboundMessage) -> None:
        if (message.workspace_id, message.application_id) != (self.workspace_id, self.application_id):
            raise ChannelInputError("outbound destination belongs to a different channel binding")
        if message.file_key is not None and self.provider != "feishu":
            raise ChannelCapabilityError("file delivery unavailable for this provider")
        if message.destination_kind == "direct" and self.provider != "feishu":
            raise ChannelCapabilityError("direct delivery unavailable for this provider")

    def build_outbound(self, message: OutboundMessage) -> WireRequest:
        raise ChannelCapabilityError("outbound group messages unsupported")

    def _provider_ack(self, request: WireRequest, payload: Mapping[str, Any]) -> tuple[str, str | None, str | None]:
        return "unknown", None, "unrecognized_provider_ack"

    def send(self, message: OutboundMessage) -> OutboundReceipt:
        """Perform one attempt. The Outbox owns retry policy and ambiguous sends."""
        request = self.build_outbound(message)
        if self.transport is None:
            raise ChannelCapabilityError("outbound transport not configured")
        try:
            payload = self.transport(request)
        except OSError:
            status, receipt_id, reason = "unknown", None, "transport_failed"
        else:
            if isinstance(payload, Mapping):
                status, receipt_id, reason = self._provider_ack(request, payload)
            else:
                status, receipt_id, reason = "unknown", None, "unrecognized_provider_ack"
        return OutboundReceipt(provider=self.provider, delivery_id=message.delivery_id, status=status,
                               provider_receipt_id=receipt_id, reason=reason)
