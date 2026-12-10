"""Read one approved Feishu Minutes artifact through the official OpenAPI transport."""

from dataclasses import dataclass
import re
from urllib.parse import urlsplit

from .base import WireRequest


class MinutesError(Exception):
    def __init__(self, code, *, retryable=False):
        super().__init__(code)
        self.code = code
        self.retryable = retryable


@dataclass(frozen=True)
class MinuteLink:
    token: str
    url: str

    @classmethod
    def parse(cls, value):
        try:
            url = urlsplit(value.strip())
            host = url.hostname or ""
            port = url.port
        except ValueError:
            raise MinutesError("invalid_feishu_minutes_link") from None
        domain = re.fullmatch(r"(?:[a-z0-9-]+\.)*(?:feishu\.cn|larkoffice\.com|larksuite\.com)", host)
        match = re.fullmatch(r"/minutes/([a-z0-9]{8,100})/?", url.path, re.ASCII)
        if url.scheme != "https" or not domain or url.username is not None or port is not None or not match:
            raise MinutesError("invalid_feishu_minutes_link")
        return cls(match[1], f"https://{host}/minutes/{match[1]}")


@dataclass(frozen=True)
class MinuteArtifact:
    title: str
    recorded_at: float | None
    transcript: str
    summary: str
    readers: frozenset[str]


class FeishuMinutesClient:
    def __init__(self, transport):
        self.transport = transport

    def _get(self, path, **query):
        try:
            result = self.transport(WireRequest(provider="feishu", method="GET", path=path, query=query))
        except OSError:
            raise MinutesError("feishu_minutes_unavailable", retryable=True) from None
        code = result.get("code") if isinstance(result, dict) else None
        if code == 0 and isinstance(data := result.get("data"), dict):
            return data
        if code == 2091003:
            raise MinutesError("feishu_minutes_not_ready", retryable=True)
        if code in (2091005, 99991672, 99991679, 1063002):
            raise MinutesError("feishu_minutes_permission_denied")
        if code == 1063004:
            raise MinutesError("feishu_minutes_acl_unverified")
        if code in (2091002, 2091004):
            raise MinutesError("feishu_minutes_not_found")
        raise MinutesError("feishu_minutes_unavailable", retryable=True)

    def verify_access(self, link, actor_open_id):
        path = f"/open-apis/minutes/v1/minutes/{link.token}"
        minute = self._get(path, user_id_type="open_id").get("minute")
        if not isinstance(minute, dict) or not isinstance(title := minute.get("title"), str) or not title.strip():
            raise MinutesError("feishu_minutes_invalid_response")
        owner = minute.get("owner_id")
        owner = owner if isinstance(owner, str) and owner.startswith("ou_") else None
        try:
            collaborators = self._get(f"/open-apis/drive/v1/permissions/{link.token}/members",
                                      type="minutes", fields="external_label").get("items")
        except MinutesError as error:
            # A bot with view access can read text even when sharing settings hide the roster.
            # In that case, the owner from the metadata is the only verified reader.
            if error.code != "feishu_minutes_acl_unverified" or owner is None or owner != actor_open_id:
                raise
            collaborators = []
        if not isinstance(collaborators, list):
            raise MinutesError("feishu_minutes_acl_unverified")
        direct = {row["member_id"]: row.get("perm") for row in collaborators
                  if isinstance(row, dict) and row.get("member_type") == "openid"
                  and isinstance(row.get("member_id"), str) and row["member_id"].startswith("ou_")
                  and row.get("external_label") in (None, False)}
        if owner is not None:
            direct[owner] = "full_access"
        if direct.get(actor_open_id) not in ("full_access", "edit"):
            raise MinutesError("feishu_minutes_importer_not_verified")
        return minute, direct

    def read(self, link, actor_open_id, *, verified_access=None):
        minute, direct = verified_access if verified_access is not None else self.verify_access(link, actor_open_id)
        title = minute["title"]
        path = f"/open-apis/minutes/v1/minutes/{link.token}"
        artifacts = self._get(path + "/artifacts")
        transcript = artifacts.get("transcript")
        if not isinstance(transcript, str) or not transcript.strip():
            raise MinutesError("feishu_minutes_not_ready", retryable=True)
        summary = artifacts.get("summary")
        readers = frozenset(open_id for open_id, perm in direct.items() if perm in ("view", "edit", "full_access"))
        return MinuteArtifact(title, _recorded_at(minute.get("create_time")), transcript,
                              summary.strip() if isinstance(summary, str) else "", readers)


def _recorded_at(value):
    try:
        stamp = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if stamp >= 10_000_000_000:
        stamp /= 1000
    return stamp if 0 < stamp < 10_000_000_000 else None
