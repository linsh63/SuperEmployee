"""Official Feishu VC event names and the meeting-number join request."""

import re
from urllib.parse import urlsplit

from .base import WireRequest


INVITED = "vc.bot.meeting_invited_v1"
ACTIVITY = "vc.bot.meeting_activity_v1"
ENDED = "vc.bot.meeting_ended_v1"
ENTERPRISE_STARTED = "vc.meeting.all_meeting_started_v1"
ENTERPRISE_ENDED = "vc.meeting.all_meeting_ended_v1"
MEETING_EVENTS = (INVITED, ACTIVITY, ENDED, ENTERPRISE_STARTED, ENTERPRISE_ENDED)


def meeting_number(value):
    """Accept a pasted nine-digit meeting number or the official join URL."""
    value = value.strip()
    if re.fullmatch(r"[0-9 ]+", value, re.ASCII):
        value = value.replace(" ", "")
        return value if len(value) == 9 else None
    try:
        url = urlsplit(value)
        if (url.scheme != "https" or url.hostname not in {"vc.feishu.cn", "vc.larksuite.com", "vc.larkoffice.com"}
                or url.username is not None or url.port is not None):
            return None
    except ValueError:
        return None
    match = re.fullmatch(r"/j/([0-9]{9})/?", url.path, re.ASCII)
    return match[1] if match else None


def numeric_id(value):
    if type(value) is int or isinstance(value, str):
        value = str(value)
        if re.fullmatch(r"[0-9]{1,22}", value, re.ASCII) and any(char != "0" for char in value):
            return value
    return None


def meeting_join_request(number, call_id=None):
    body = {"join_type": 1, "join_identify": {"meeting_no": number}}
    if call_id:
        body["call_id"] = call_id
    return WireRequest(provider="feishu", method="POST", path="/open-apis/vc/v1/bots/join", body=body)


def meeting_events_request(meeting_id, cursor):
    query = {"meeting_id": meeting_id, "user_id_type": "open_id", "page_size": "100"}
    if cursor:
        query["page_token"] = cursor
    return WireRequest(provider="feishu", method="GET", path="/open-apis/vc/v1/bots/events", query=query)
