"""Tencent Meeting event envelopes and bounded artifact reads."""

from collections.abc import Mapping
import json
from urllib.parse import quote

from .base import (
    ArtifactRef, ArtifactRequest, ChannelAdapter, ChannelCapabilityError, ChannelInputError,
    ExternalActor, WireRequest, as_object, digest, epoch, identifier, optional_identifier,
)


_LIFECYCLE = {
    "meeting.end": "meeting_ended",
    "recording.completed": "recording_completed",
    "smart.transcripts": "transcript_ready",
    "smart.minutes": "minutes_ready",
}


class TencentMeetingAdapter(ChannelAdapter):
    provider = "tencent_meeting"
    maximum_batch_items = 100

    def _normalize(self, payload):
        provider_kind = payload.get("event")
        if not isinstance(provider_kind, str) or provider_kind not in _LIFECYCLE:
            return ()
        trace_id = identifier(payload.get("trace_id"))
        items = payload.get("payload")
        if not isinstance(items, list) or not 1 <= len(items) <= self.maximum_batch_items:
            raise ChannelInputError("invalid Tencent Meeting event batch")
        events = [self._meeting_event(trace_id, provider_kind, as_object(item)) for item in items]
        return tuple({event.idempotency_key: event for event in events}.values())

    def _meeting_event(self, trace_id, provider_kind, item):
        meeting = as_object(item.get("meeting_info"))
        meeting_id = identifier(meeting.get("meeting_id"))
        meeting_code = optional_identifier(meeting.get("meeting_code"))
        occurred_at = epoch(item.get("operate_time"), milliseconds=True)
        recording_files = item.get("recording_files", [])
        if not isinstance(recording_files, list):
            raise ChannelInputError("invalid Tencent Meeting artifact list")
        artifacts = []
        for entry in recording_files:
            entry = as_object(entry)
            artifacts.append(ArtifactRef(record_file_id=identifier(entry.get("record_file_id")),
                                         language=optional_identifier(entry.get("lang"))))
        operator = as_object(item.get("operator", {}))
        actor = None
        for namespace in ("open_id", "uuid", "userid"):
            if operator.get(namespace):
                actor = ExternalActor(id=identifier(operator[namespace]), namespace=namespace)
                break
        kind = _LIFECYCLE[provider_kind]
        job_id, outcome = None, None
        if provider_kind == "smart.minutes":
            job_id = identifier(item.get("job_id"))
            result = item.get("result")
            if type(result) is not int or result not in (1, 2):
                raise ChannelInputError("unknown Tencent Meeting minutes outcome")
            if result == 1:
                outcome = "ready"
            else:
                kind, outcome = "minutes_failed", "failed"
        elif provider_kind != "meeting.end":
            outcome = "ready"
        event_id = digest((trace_id, provider_kind, meeting_id, job_id, outcome,
                           occurred_at.isoformat() if occurred_at else None,
                           sorted((entry.record_file_id, entry.language or "") for entry in artifacts)))
        return self._event(event_id=event_id, source_event_id=trace_id, kind=kind,
                           conversation_id=meeting_id, meeting_code=meeting_code,
                           occurred_at=occurred_at, actor=actor, artifacts=tuple(artifacts),
                           artifact_outcome=outcome, meeting_job_id=job_id)

    def build_artifact_request(self, artifact: ArtifactRequest) -> WireRequest:
        """Translate a single artifact read. The caller supplies the authorized operator."""
        query = {"operator_id": artifact.operator_id, "operator_id_type": "2"}
        if artifact.kind == "minutes":
            path = "/v1/smart/minutes/" + quote(artifact.record_file_id, safe="")
            query["lang"] = "default"
        else:
            path = "/v1/records/mcp/transcripts/paragraphs"
            query.update(record_file_id=artifact.record_file_id, meeting_id=artifact.meeting_id)
        return WireRequest(provider=self.provider, method="GET", path=path, query=query)

    def fetch_artifact(self, artifact: ArtifactRequest) -> dict:
        """Perform one read. The transport must apply the same limit during network read."""
        if self.transport is None:
            raise ChannelCapabilityError("artifact transport not configured")
        payload = self.transport(self.build_artifact_request(artifact))
        if not isinstance(payload, Mapping):
            raise ChannelInputError("invalid Tencent Meeting artifact response")
        try:
            encoded = json.dumps(dict(payload), ensure_ascii=False).encode()
        except (TypeError, ValueError, RecursionError):
            raise ChannelInputError("invalid Tencent Meeting artifact response") from None
        if len(encoded) > self.maximum_frame_bytes:
            raise ChannelInputError("Tencent Meeting artifact response exceeds limit")
        return json.loads(encoded)
