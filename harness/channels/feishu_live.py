"""Run one explicitly configured Feishu test tenant against a Harness workspace."""

from argparse import ArgumentParser
import json
import logging
import os
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from harness.backend import create_app
from harness.backend.__main__ import BackgroundWorker
from harness.backend.feishu import FeishuWorker
from harness.backend.feishu_live_meetings import FeishuLiveMeetings
from harness.backend.store import StoreError
from harness.backend.teams import managed_project
from harness.qa.providers import configured_model

from .base import ChannelInputError, Identifier
from .feishu import FeishuAdapter
from .feishu_meetings import ACTIVITY, MEETING_EVENTS
from .feishu_sdk import FeishuSDK


logger = logging.getLogger(__name__)


class Room(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    chat_id: Identifier
    name: Identifier
    project_ids: list[Identifier] = Field(min_length=1, max_length=10)


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    tenant_key: Identifier
    bot_open_id: Identifier
    operator_email: Identifier
    members: dict[Identifier, Identifier] = Field(min_length=1, max_length=100)
    rooms: list[Room] = Field(min_length=1, max_length=20)


def _identity(store, config):
    with store.database.connect() as conn:
        ids = {}
        for email in [config.operator_email, *config.members.values()]:
            account = conn.execute("SELECT id FROM users WHERE email = ?", (email.lower(),)).fetchone()
            if account is None:
                raise StoreError(404, "feishu_mapping_account_missing")
            ids[email] = account["id"]
    if len({ids[email] for email in config.members.values()}) != len(config.members):
        raise StoreError(422, "duplicate_feishu_identity_mapping")
    return ids[config.operator_email], {open_id: ids[email] for open_id, email in config.members.items()}


def _runtime_rooms(store, config, app_id=None):
    """Bootstrap IDs identify projects; the server's current binding wins on restart."""
    resolved = {}
    with store.database.connect() as conn:
        for room in config.rooms:
            managed = [project for key in room.project_ids if (project := managed_project(conn, key)) is not None]
            if not managed:
                resolved[room.chat_id] = room
                continue
            if len(room.project_ids) != 1:
                raise StoreError(422, "dedicated_group_required")
            project, = managed
            if project["archived_at"] is not None:
                logger.info("feishu_group_skipped reason=project_archived")
                continue
            blocked=conn.execute("""SELECT 1 FROM feishu_group_states WHERE tenant_id=? AND chat_id=?
                AND (? IS NULL OR app_id=?) AND status!='active'""",
                (config.tenant_key,project["main_group_id"],app_id,app_id)).fetchone()
            if blocked:
                logger.info("feishu_group_skipped reason=source_unavailable")
                continue
            group = conn.execute("SELECT name FROM team_groups WHERE id = ?", (project["main_group_id"],)).fetchone()
            current = Room(chat_id=project["main_group_id"], name=group["name"], project_ids=[project["project_id"]])
            resolved[current.chat_id] = current
    return list(resolved.values())


def _meeting_worker(app, team_id, app_id, config, sdk, *, auto_join_bound_meetings=False):
    if not team_id:
        return None
    with app.state.store.database.connect() as conn:
        if not conn.execute("""
            SELECT 1 FROM team_feishu_identities i JOIN team_members m
                ON m.team_id = i.team_id AND m.user_id = i.user_id
            WHERE i.team_id = ? AND i.app_id = ? AND i.tenant_id = ? AND m.role IN ('owner', 'admin')
        """, (team_id, app_id, config.tenant_key)).fetchone():
            raise StoreError(403, "meeting_team_requires_verified_admin")
    return FeishuLiveMeetings(app.state.store, app.state.mixed, app.state.qa.model, team_id=team_id,
                              app_id=app_id, tenant_id=config.tenant_key,
                              bot_open_id=config.bot_open_id, transport=sdk, clock=sdk.meeting_time,
                              auto_join_bound_meetings=auto_join_bound_meetings)


def _attend_meeting(app, meetings, operator, number):
    key = meetings.queue_number(operator, number)
    logger.info("feishu_meeting_queued session=%s", key)
    store = app.state.store
    while True:
        worked = meetings.process_next(session_id=key)
        with store.database.connect() as conn:
            row = conn.execute("SELECT status, error, container_id FROM feishu_live_meetings WHERE id = ?",
                               (key,)).fetchone()
        if row["status"] == "failed":
            raise StoreError(502, row["error"])
        if row["status"] in ("archived", "private"):
            if row["container_id"]:
                while app.state.mixed.process_next():
                    pass
                while store.process_next():
                    pass
                while app.state.qa.retriever.index_next():
                    pass
            logger.info("feishu_meeting_finished status=%s container_id=%s error=%s",
                        row["status"], row["container_id"], row["error"])
            return
        if not worked:
            sleep(0.5)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="existing isolated demo workspace")
    parser.add_argument("--config", type=Path, required=True, help="local group, project and identity mapping")
    parser.add_argument("--ws-proxy", action="store_true", help="use the terminal HTTPS proxy for WebSocket traffic")
    parser.add_argument("--verify-only", action="store_true", help="bind and verify the group roster, then exit")
    parser.add_argument("--sync-member", nargs=2, metavar=("CHAT_ID", "OPEN_ID"),
                        help="recover one missed join from the official roster, then exit")
    parser.add_argument("--meeting-team-id", help="accept invited Feishu meetings for this Team on the existing connection")
    parser.add_argument("--auto-join-bound-meetings", action="store_true",
                        help="join explicitly bound project meetings after an enterprise meeting-start event")
    parser.add_argument("--join-meeting", help="join this approved meeting number or link and poll until capture ends")
    args = parser.parse_args()
    if args.verify_only and args.sync_member:
        parser.error("choose either --verify-only or --sync-member")
    if args.join_meeting and (not args.meeting_team_id or args.verify_only or args.sync_member):
        parser.error("--join-meeting requires --meeting-team-id and a continuous-run configuration")
    if args.auto_join_bound_meetings and (not args.meeting_team_id or args.verify_only or args.sync_member or args.join_meeting):
        parser.error("--auto-join-bound-meetings requires --meeting-team-id in listener mode")
    if not (args.data_dir / "harness.sqlite3").is_file():
        parser.error("initialize the demo workspace first")
    try:
        config = Settings.model_validate_json(args.config.read_bytes())
    except (OSError, ValidationError):
        parser.error("invalid Feishu configuration")
    app_id, secret = os.environ.get("FEISHU_APP_ID"), os.environ.get("FEISHU_APP_SECRET")
    model = configured_model()
    if not app_id or not secret or (model is None and not (args.verify_only or args.sync_member)):
        parser.error("configure the Feishu test application and, for continuous sync, DeepSeek")
    proxy = (os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY")) if args.ws_proxy else None
    if args.ws_proxy and not proxy:
        parser.error("--ws-proxy requires an HTTPS proxy")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        sdk = FeishuSDK(app_id, secret, proxy=proxy)
    except ImportError:
        parser.error("the official Feishu Python SDK is required")
    app = create_app(args.data_dir, qa_model=model)
    adapter = FeishuAdapter(workspace_id=config.tenant_key, application_id=app_id, transport=sdk,
                            verify_ingress=lambda _body, _headers: True)
    try:
        operator, members = _identity(app.state.store, config)
        meetings = _meeting_worker(app, args.meeting_team_id, app_id, config, sdk,
                                   auto_join_bound_meetings=args.auto_join_bound_meetings)
        if args.join_meeting:
            try:
                sdk.sync_meeting_clock()
                _attend_meeting(app, meetings, operator, args.join_meeting)
            except KeyboardInterrupt:
                logger.info("feishu_meeting_poll_stopped; rerun this command to resume an active capture")
            finally:
                model.close()
            return
        worker = FeishuWorker(app=app, adapter=adapter, operator_id=operator, members=members,
                              bot_open_id=config.bot_open_id, resources=sdk, meetings=meetings)
        rooms = {}
        for room in _runtime_rooms(app.state.store, config, app_id):
            rooms[room.chat_id] = worker.bind_room(room.chat_id, room.name, room.project_ids)
            logger.info("feishu_group_bound project_count=%s", len(room.project_ids))
    except StoreError as error:
        parser.error(error.code)
    if args.verify_only or args.sync_member:
        try:
            if args.sync_member:
                chat_id, open_id = args.sync_member
                if chat_id not in rooms:
                    parser.error("chat is not bound")
                worker.sync_member(rooms[chat_id], chat_id, open_id)
                logger.info("feishu_member_sync_verified")
            else:
                for chat_id, room_id in rooms.items():
                    verified, complete = worker._refresh_audience(room_id, chat_id)
                    logger.info("feishu_roster_verified mapped_members=%s complete=%s", len(verified), complete)
                    if not complete:
                        parser.error("group roster is incomplete or contains unmapped accounts")
        except (StoreError, OSError) as error:
            parser.error(error.code if isinstance(error, StoreError) else "Feishu roster service unavailable")
        finally:
            if model is not None:
                model.close()
        return
    embedded_worker = os.environ.get("FEISHU_EMBEDDED_WORKER", "1").strip().lower() not in {"0", "false", "no", "off"}
    background = BackgroundWorker(app.state.store, app.state.qa) if embedded_worker else None
    stop = Event()

    def _reconcile_interval() -> int:
        raw = os.environ.get("FEISHU_RECONCILE_INTERVAL_SECONDS", "3600").strip()
        try:
            return max(30, int(raw))
        except ValueError:
            return 3600

    reconcile_interval = _reconcile_interval()

    def work():
        next_reconcile = 0
        while not stop.is_set():
            try:
                if monotonic() >= next_reconcile:
                    next_reconcile = monotonic() + reconcile_interval
                    worker.reconcile_memberships()
                work_done = worker.process_next()
                indexed = background.process_next() if background is not None else False
            except Exception as error:
                logger.error("feishu_worker_cycle_failed type=%s", type(error).__name__)
                stop.wait(2)
            else:
                if not (work_done or indexed):
                    stop.wait(0.35)

    def receive(payload):
        try:
            kind = (payload.get("header") or {}).get("event_type")
            if meetings and kind in MEETING_EVENTS:
                if kind != ACTIVITY:
                    logger.info("feishu_meeting_event_received kind=%s", kind)
                accepted = meetings.accept(payload)
                if kind != ACTIVITY:
                    logger.info("feishu_meeting_event kind=%s accepted=%s", kind, accepted)
                return
            for event in adapter.parse_inbound(json.dumps(payload, ensure_ascii=False).encode()):
                if worker.accept(event):
                    logger.info("feishu_event_%s kind=%s",
                                'applied' if event.kind == 'message_recalled' else 'queued',
                                "attachment" if event.file else event.kind)
        except ChannelInputError:
            logger.warning("invalid_feishu_callback")

    def work_meetings():
        while not stop.is_set():
            try:
                sdk.sync_meeting_clock()
                if meetings.process_next():
                    continue
            except Exception as error:
                logger.error("feishu_meeting_worker_cycle_failed type=%s", type(error).__name__)
            stop.wait(0.5)

    processors = [Thread(target=work, name="feishu-worker", daemon=True)]
    if meetings:
        sdk.sync_meeting_clock()
        processors.append(Thread(target=work_meetings, name="feishu-meeting-worker", daemon=True))
    for processor in processors:
        processor.start()
    try:
        if meetings:
            logger.info("feishu_meeting_listener_enabled auto_join_bound=%s", args.auto_join_bound_meetings)
        sdk.listen(receive, member_events=True, meeting_events=meetings is not None)
    finally:
        stop.set()
        for processor in processors:
            processor.join(timeout=2)
        if not any(processor.is_alive() for processor in processors):
            model.close()


if __name__ == "__main__":
    main()
