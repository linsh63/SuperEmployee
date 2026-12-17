"""Official SDK transport for Feishu IM and its authenticated event stream."""

from email.utils import parsedate_to_datetime
from io import BytesIO
import json
import logging
import signal
from time import monotonic, time

from .base import WireRequest
from .feishu_meetings import MEETING_EVENTS


logger = logging.getLogger(__name__)


class SDKLogFilter(logging.Filter):
    def __init__(self, on_connected=lambda: None):
        super().__init__()
        self.on_connected = on_connected

    def filter(self, record):
        # The SDK logs a URL with temporary credentials upon connection.
        if record.getMessage().startswith("connected to wss://"):
            self.on_connected()
            record.msg, record.args = "Feishu long connection connected", ()
            return True
        return False


def _startup_timeout(_signum, _frame):
    logger.error("Feishu long connection timed out during startup")
    raise SystemExit(1)


def _use_websocket_proxy(proxy):
    from lark_oapi.ws import client as sdk_ws

    # SDK 2bff3fb disables environment proxy discovery by default.
    direct_options = sdk_ws._ws_connect_kwargs
    sdk_ws._ws_connect_kwargs = lambda headers=None: {**direct_options(headers), "proxy": proxy}


class FeishuSDK:
    def __init__(self, app_id, secret, *, proxy=None):
        import lark_oapi as lark

        self.lark = lark
        self.app_id, self.secret = app_id, secret
        self.client = lark.Client.builder().app_id(app_id).app_secret(secret).timeout(10).build()
        self._meeting_clock_sample = None
        self._meeting_clock_refresh = 0
        if proxy:
            _use_websocket_proxy(proxy)

    def _request(self, wire: WireRequest, *, headers=None):
        lark = self.lark
        request = (lark.BaseRequest.builder().http_method(lark.HttpMethod[wire.method])
                   .uri(wire.path).token_types({lark.AccessTokenType.TENANT})
                   .queries(list(wire.query.items())).headers(headers or {}).body(wire.body).build())
        try:
            return self.client.request(request).raw
        except Exception as error:
            logger.warning("feishu_api_unavailable type=%s", type(error).__name__)
            raise OSError("Feishu API unavailable") from None

    def __call__(self, wire: WireRequest):
        try:
            return json.loads(self._request(wire).content)
        except (ValueError, TypeError):
            logger.warning("feishu_api_invalid_response")
            raise OSError("Feishu API unavailable") from None

    def sync_meeting_clock(self):
        started = monotonic()
        if started < self._meeting_clock_refresh:
            return
        self._meeting_clock_refresh = started + 60
        request = WireRequest(provider="feishu", method="GET", path="/open-apis/bot/v3/info")
        try:
            raw = self._request(request, headers={"Cache-Control": "no-cache"})
            sent = (started + monotonic()) / 2
            headers = {key.lower(): value for key, value in raw.headers.items()}
            date = parsedate_to_datetime(headers["date"])
            if date.tzinfo is None or raw.status_code != 200 or json.loads(raw.content).get("code") != 0:
                raise ValueError("unusable Feishu clock sample")
            self._meeting_clock_sample = (date.timestamp(), sent)
        except (OSError, AttributeError, ValueError, TypeError, KeyError, OverflowError):
            logger.warning("feishu_meeting_clock_unavailable")
            return
        self._meeting_clock_refresh = started + 600
        logger.info("feishu_meeting_clock_synced offset_seconds=%s", round(self.meeting_time() - time()))

    def meeting_time(self):
        sample = self._meeting_clock_sample
        return sample[0] + monotonic() - sample[1] if sample else time()

    def download(self, message_id, file_key):
        from harness.backend.feishu import MAX_FILE_BYTES

        request = (self.lark.im.v1.GetMessageResourceRequest.builder()
                   .message_id(message_id).file_key(file_key).type("file").build())
        try:
            response = self.client.im.v1.message_resource.get(request)
        except Exception as error:
            logger.warning("feishu_download_failed type=%s", type(error).__name__)
            raise OSError("Feishu attachment download failed") from None
        if (not response.success() or response.file is None
                or response.raw.headers.get("Content-Type", "").startswith("application/json")):
            logger.warning("feishu_download_rejected code=%s", response.code)
            if response.code == 99991672:
                raise PermissionError("Feishu attachment permission required")
            raise OSError("Feishu attachment unavailable")
        with response.file as stream:
            return stream.read(MAX_FILE_BYTES + 1)

    def upload(self, filename, stream):
        lark = self.lark
        payload = (filename, BytesIO(stream.read()), "application/octet-stream")
        body = lark.im.v1.CreateFileRequestBody.builder().file_type("stream").file_name(filename).file(payload).build()
        try:
            response = self.client.im.v1.file.create(lark.im.v1.CreateFileRequest.builder().request_body(body).build())
        except Exception as error:
            logger.warning("feishu_upload_failed type=%s", type(error).__name__)
            raise OSError("Feishu attachment upload failed") from None
        if not response.success() or not response.data or not response.data.file_key:
            logger.warning("feishu_upload_rejected code=%s", response.code)
            raise OSError("Feishu attachment upload rejected")
        return response.data.file_key

    def listen(self, accept, *, member_events=False, meeting_events=False):
        lark = self.lark
        sdk_logger = logging.getLogger("Lark")
        redact = SDKLogFilter(lambda: signal.alarm(0))
        sdk_logger.addFilter(redact)
        def dispatch(data):
            accept(json.loads(lark.JSON.marshal(data)))

        builder = lark.EventDispatcherHandler.builder("", "").register_p2_im_message_receive_v1(dispatch)
        builder.register_p2_im_message_recalled_v1(dispatch)
        if member_events:
            builder.register_p2_im_chat_member_user_added_v1(dispatch)
            builder.register_p2_im_chat_member_user_deleted_v1(dispatch)
            builder.register_p2_im_chat_member_bot_added_v1(dispatch)
            builder.register_p2_im_chat_member_bot_deleted_v1(dispatch)
            builder.register_p2_im_chat_disbanded_v1(dispatch)
        if meeting_events:
            # The official push fixtures use nested actor IDs and sometimes put the meeting
            # on the activity envelope. Preserve that payload instead of coercing typed fields.
            for event_type in MEETING_EVENTS:
                builder.register_p2_customized_event(event_type, dispatch)
        dispatcher = builder.build()
        ws = lark.ws.Client(self.app_id, self.secret, event_handler=dispatcher, log_level=lark.LogLevel.INFO)
        ws.on_reconnecting = lambda: logger.info("Feishu connection interrupted, reconnecting")
        previous = signal.signal(signal.SIGALRM, _startup_timeout)
        logger.info("Opening Feishu long connection")
        signal.alarm(25)
        try:
            ws.start()
        except KeyboardInterrupt:
            return
        except Exception as error:
            logger.error("Feishu connection failed: %s (code=%s)", type(error).__name__, getattr(error, "code", "-"))
            raise SystemExit(1) from None
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous)
            sdk_logger.removeFilter(redact)
