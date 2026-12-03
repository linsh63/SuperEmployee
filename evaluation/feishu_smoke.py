"""Verify a test Feishu application's SDK connection and scoped group round trip."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os

from cachetools import TTLCache

from harness.channels import ChannelInputError, FeishuAdapter, OutboundMessage
from harness.channels.feishu_sdk import FeishuSDK


logger = logging.getLogger(__name__)


class FeishuSmoke:
    def __init__(self, app_id, *, reply_chat=None, bot_open_id=None, transport=None, submit=None):
        self.app_id = app_id
        self.reply_chat = reply_chat
        self.bot_open_id = bot_open_id
        self.transport = transport
        self.submit = submit
        self.replies = TTLCache(maxsize=128, ttl=3600)

    def handle(self, payload):
        """Accept a decoded callback from the authenticated SDK connection."""
        header = payload.get("header") or {}
        event = payload.get("event") or {}
        if header.get("app_id") != self.app_id or (event.get("sender") or {}).get("sender_type") != "user":
            return
        try:
            adapter = FeishuAdapter(
                workspace_id=header.get("tenant_key"), application_id=self.app_id, transport=self.transport,
                verify_ingress=lambda _raw, _headers: True,
            )
            events = adapter.parse_inbound(json.dumps(payload).encode())
        except ChannelInputError:
            logger.warning("Invalid Feishu event")
            return
        if not events:
            return
        inbound, = events
        if inbound.kind != "group_message" or inbound.text is None:
            return
        text = inbound.text.lstrip()
        ping_mentions = {
            mention["id"]["open_id"] for mention in (event["message"].get("mentions") or [])
            if mention.get("key") and (mention.get("id") or {}).get("open_id")
            and text.startswith(mention["key"]) and text.removeprefix(mention["key"]).strip().casefold() == "ping"
        }
        logger.info("group_message chat_id=%s ping_mentions=%s",
                    inbound.conversation_id, ",".join(sorted(ping_mentions)) or "-")
        if ping_mentions:
            logger.info("test_identity tenant_key=%s sender_open_id=%s",
                        inbound.workspace_id, inbound.actor.id if inbound.actor.namespace == "open_id" else "-")
        if (inbound.conversation_id != self.reply_chat or self.bot_open_id not in ping_mentions
                or inbound.idempotency_key in self.replies):
            return
        self.replies[inbound.idempotency_key] = True
        self.submit(self._reply, adapter, inbound)

    @staticmethod
    def _reply(adapter, inbound):
        try:
            receipt = adapter.send(OutboundMessage(
                workspace_id=inbound.workspace_id, application_id=inbound.application_id,
                conversation_id=inbound.conversation_id, delivery_id=inbound.idempotency_key[:32],
                reply_to=inbound.message_id, text="SuperEmployee 联调成功。",
            ))
        except Exception as error:
            logger.error("reply_failed type=%s", type(error).__name__)
            return
        logger.info("reply_result status=%s", receipt.status)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--reply-chat", help="only send the fixed ping reply in this test group")
    parser.add_argument("--bot-open-id", help="required bot mention target for the ping reply")
    parser.add_argument("--ws-proxy", action="store_true", help="use the current HTTPS proxy for WebSocket traffic")
    args = parser.parse_args()
    app_id, app_secret = os.environ.get("FEISHU_APP_ID"), os.environ.get("FEISHU_APP_SECRET")
    if not app_id or not app_secret:
        parser.error("set FEISHU_APP_ID and FEISHU_APP_SECRET for the test version")
    if bool(args.reply_chat) != bool(args.bot_open_id):
        parser.error("--reply-chat and --bot-open-id must be provided together")
    proxy = (os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY")) if args.ws_proxy else None
    if args.ws_proxy and not proxy:
        parser.error("--ws-proxy requires an HTTPS proxy in the terminal")
    try:
        sdk = FeishuSDK(app_id, app_secret, proxy=proxy)
    except ImportError:
        parser.error("the official Python SDK and its runtime dependencies are required")
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    with ThreadPoolExecutor(max_workers=1) as pool:
        smoke = FeishuSmoke(app_id, reply_chat=args.reply_chat, bot_open_id=args.bot_open_id,
                            transport=sdk, submit=pool.submit)
        sdk.listen(smoke.handle)


if __name__ == "__main__":
    main()
