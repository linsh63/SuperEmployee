"""Verified Feishu group selection for one connected Team workspace."""

from concurrent.futures import ThreadPoolExecutor
import os
from threading import Lock
from time import monotonic

from harness.channels import FeishuAdapter
from harness.channels.base import WireRequest
from harness.channels.feishu_sdk import FeishuSDK

from .feishu_calendar import FeishuCalendarDirectory
from .feishu_bindings import binding_time
from .store import StoreError


class FeishuSetup:
    def __init__(self, team_id, adapter, *, calendar_ids=()):
        self.team_id = team_id
        self.adapter = adapter
        self.calendar = FeishuCalendarDirectory(adapter.transport, calendar_ids)
        self._groups = None
        self._lock = Lock()

    def _get(self, path, query):
        try:
            result = self.adapter.transport(WireRequest(provider="feishu", method="GET", path=path, query=query))
        except OSError:
            raise StoreError(503, "feishu_unavailable") from None
        if result.get("code") != 0:
            raise StoreError(503, "feishu_group_lookup_failed")
        return result["data"]

    def refresh_groups(self):
        groups = []
        query = {"page_size": "100"}
        for _ in range(20):
            page = self._get("/open-apis/im/v1/chats", query)
            groups.extend(group for group in page["items"] if not group.get("external")
                          and group.get("chat_mode") != "p2p" and group.get("chat_id") and group.get("name")
                          and group.get("tenant_key", self.adapter.workspace_id) == self.adapter.workspace_id)
            if not page["has_more"]:
                break
            token = page.get("page_token")
            if not token or query.get("page_token") == token:
                raise StoreError(503, "feishu_group_lookup_failed")
            query["page_token"] = token
        else:
            raise StoreError(503, "feishu_group_lookup_failed")

        def with_members(group):
            roster = self.adapter.fetch_audience(group["chat_id"])
            if roster.reason == "transport_failed":
                raise StoreError(503, "feishu_unavailable")
            if not roster.complete:
                return None
            ids = {member.id for member in roster.members if member.namespace == "open_id"
                   and member.tenant_id in (None, self.adapter.workspace_id)}
            return {"id": group["chat_id"], "groupName": group["name"], "memberCount": len(roster.members)}, ids

        with ThreadPoolExecutor(max_workers=6) as pool:
            items = [item for item in pool.map(with_members, groups) if item]
        with self._lock:
            self._groups = monotonic(), items

    def list_groups(self, open_id):
        with self._lock:
            snapshot = self._groups
        if snapshot is None or monotonic() - snapshot[0] > 60:
            return None
        return [group for group, members in snapshot[1] if open_id in members]

    def verify_group(self, chat_id, open_id):
        if not chat_id.startswith("oc_"):
            raise StoreError(422, "invalid_feishu_group")
        sync_clock = getattr(type(self.adapter.transport), "sync_meeting_clock", None)
        if callable(sync_clock):
            self.adapter.transport.sync_meeting_clock()
        group = self._get(f"/open-apis/im/v1/chats/{chat_id}", {})
        if group.get("chat_status") in {"dissolved","dissolved_save"}:
            raise StoreError(422,"feishu_group_disbanded")
        if (group.get("chat_mode") not in {"group", "topic"} or group.get("external")
                or group.get("tenant_key", self.adapter.workspace_id) != self.adapter.workspace_id):
            raise StoreError(422, "invalid_feishu_group")
        roster = self.adapter.fetch_audience(chat_id)
        if roster.reason == "transport_failed":
            raise StoreError(503, "feishu_unavailable")
        if not roster.complete or not any(member.id == open_id and member.namespace == "open_id"
                                          and member.tenant_id in (None, self.adapter.workspace_id)
                                          for member in roster.members):
            raise StoreError(404, "feishu_group_not_verified")
        return {"name": group.get("name") or chat_id, "roster": roster,
                "verified_at": binding_time(self.adapter.transport)}


def configured_feishu_setup():
    team, tenant, app_id, secret = (os.environ.get(key) for key in (
        "HARNESS_FEISHU_TEAM_ID", "HARNESS_FEISHU_TENANT", "FEISHU_APP_ID", "FEISHU_APP_SECRET",
    ))
    if not all((team, tenant, app_id, secret)):
        return None
    sdk = FeishuSDK(app_id, secret)
    adapter = FeishuAdapter(workspace_id=tenant, application_id=app_id, transport=sdk,
                            verify_ingress=lambda *_: False)
    calendar_ids = tuple(dict.fromkeys(value.strip() for value in os.getenv("HARNESS_FEISHU_CALENDAR_IDS", "").split(",")
                                      if value.strip()))
    return FeishuSetup(team, adapter, calendar_ids=calendar_ids)
