"""Read the configured team's Feishu video meeting directory."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import re
from time import time
from urllib.parse import quote

from harness.channels.base import WireRequest
from harness.channels.feishu_meetings import meeting_number

from .store import StoreError


CALENDARS = "/open-apis/calendar/v4/calendars"
CALENDAR_ID = re.compile(r"[a-zA-Z0-9_.:@-]{1,160}")
READ_ROLES = {"reader", "writer", "owner"}
MAX_CALENDARS = 8


class FeishuCalendarDirectory:
    def __init__(self, transport, calendar_ids=()):
        self.transport = transport
        self.calendar_ids = calendar_ids

    def _get(self, path, **query):
        try:
            result = self.transport(WireRequest(provider="feishu", method="GET", path=path, query=query))
        except OSError:
            raise StoreError(503, "unavailable") from None
        if not isinstance(result, dict):
            raise StoreError(503, "unavailable")
        if result.get("code") in (99991672, 99991679):
            raise StoreError(403, "permission_required")
        if result.get("code") in (190002,190012,191002,191003,193001,193002,193003):
            error = StoreError(403, "calendar_access_required")
            error.provider_code = result["code"]
            raise error
        if result.get("code") != 0 or not isinstance(result.get("data"), dict):
            raise StoreError(503, "unavailable")
        return result["data"]

    @staticmethod
    def _id(calendar):
        key = calendar.get("calendar_id") if isinstance(calendar, dict) else None
        return key if isinstance(key, str) and CALENDAR_ID.fullmatch(key) else None

    @staticmethod
    def _readable(calendar):
        return (calendar.get("type") in ("shared", "primary") and calendar.get("role") in READ_ROLES
                and not calendar.get("is_deleted") and not calendar.get("is_third_party"))

    def _calendars(self):
        if self.calendar_ids:
            calendars = []
            for key in self.calendar_ids[:MAX_CALENDARS]:
                if not CALENDAR_ID.fullmatch(key):
                    raise StoreError(403, "calendar_access_required")
                calendar = self._get(f"{CALENDARS}/{quote(key, safe='')}")
                if self._id(calendar) == key and calendar.get("type") == "shared" and self._readable(calendar):
                    calendars.append(key)
            return calendars

        owned = []
        pages = set()
        query = {"page_size": "50"}
        for _ in range(10):
            page = self._get(CALENDARS, **query)
            for calendar in page.get("calendar_list") or []:
                if (key := self._id(calendar)) and calendar.get("role") == "owner" and self._readable(calendar):
                    if key not in owned:
                        owned.append(key)
            if len(owned) >= MAX_CALENDARS or not page.get("has_more"):
                return owned[:MAX_CALENDARS]
            token = page.get("page_token")
            if not isinstance(token, str) or not token or token in pages:
                break
            pages.add(token)
            query["page_token"] = token
        raise StoreError(503, "unavailable")

    def _events(self, calendar, start, end, *, include_hidden=False):
        data = self._get(f"{CALENDARS}/{quote(calendar, safe='')}/events/instance_view",
                         start_time=str(start), end_time=str(end))
        meetings = []
        for event in data.get("items") or []:
            if not isinstance(event, dict) or (not include_hidden and (
                event.get("visibility") == "private" or event.get("status") == "cancelled")):
                continue
            call, when = event.get("vchat"), event.get("start_time")
            if not isinstance(call, dict) or call.get("vc_type") != "vc" or not isinstance(when, dict):
                continue
            link, stamp, name = call.get("meeting_url"), str(when.get("timestamp")), event.get("summary")
            if not isinstance(link, str) or not stamp.isascii() or not stamp.isdigit() or len(stamp) > 12:
                continue
            reference = link.strip()
            if reference.startswith(("vc.feishu.cn/", "vc.larksuite.com/", "vc.larkoffice.com/")):
                reference = "https://" + reference
            number = meeting_number(reference)
            if number and (start-86400 if include_hidden else start) <= int(stamp) <= end and isinstance(name, str) and name.strip():
                entry = {"meetingNumber": number, "name": name.strip()[:120],
                         "startsAt": datetime.fromtimestamp(int(stamp), timezone.utc).isoformat()}
                if include_hidden:
                    entry.update(_calendar=calendar,_event=event.get("event_id"),_raw=event)
                meetings.append(entry)
        return meetings

    def list_meetings(self, *, observer=None):
        started = time()
        try:
            calendars = self._calendars()
            if not calendars:
                return {"status": "calendar_access_required", "meetings": []}
            start = int(time())
            end = start + 30 * 86400
            with ThreadPoolExecutor(max_workers=4) as pool:
                events = [event for page in pool.map(lambda key: self._events(key, start, end,include_hidden=True), calendars) for event in page]
        except StoreError as error:
            return {"status": error.code, "meetings": []}
        unique = {}
        if observer:
            observer(events,started)
        for event in sorted(events, key=lambda item: (item["startsAt"], item["name"], item["meetingNumber"])):
            if event["_raw"].get("visibility")=="private" or event["_raw"].get("status")=="cancelled":
                continue
            if datetime.fromisoformat(event["startsAt"]).timestamp()<start:
                continue
            unique.setdefault(event["meetingNumber"],{key:value for key,value in event.items() if not key.startswith("_")})
        return {"status": "ready", "meetings": list(unique.values())[:50]}
