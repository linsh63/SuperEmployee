"""Offline-testable Team Pulse channel protocol adapters."""

from .base import (
    ArtifactRef, ArtifactRequest, AudienceSnapshot, CardAction, ChannelAdapter,
    ChannelCapabilityError, ChannelInputError, ExternalActor, InboundAck, InboundEvent,
    OutboundMessage, OutboundReceipt, WireRequest,
)
from .feishu import FeishuAdapter
from .qq import QQAdapter
from .tencent_meeting import TencentMeetingAdapter
from .wecom import WeComAdapter

__all__ = [
    "ArtifactRef", "ArtifactRequest", "AudienceSnapshot", "CardAction", "ChannelAdapter",
    "ChannelCapabilityError", "ChannelInputError", "ExternalActor", "FeishuAdapter",
    "InboundAck", "InboundEvent", "OutboundMessage", "OutboundReceipt", "QQAdapter",
    "TencentMeetingAdapter", "WeComAdapter", "WireRequest",
]
