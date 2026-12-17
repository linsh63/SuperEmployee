import json
from time import time
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from harness.backend import create_app
from harness.backend.feishu import FeishuWorker
from harness.backend.feishu_setup import FeishuSetup
from harness.backend.team_api import ProjectInput, SourcesInput
from harness.backend.teams import TeamService
from harness.backend.store import StoreError
from harness.channels import FeishuAdapter


class Embeddings:
    name = "fixture"

    def embed(self, texts):
        return [[1.0] for _ in texts]


class AnswerModel:
    name = "fixture"

    def complete(self, task, data):
        if task == "classify_request":
            if data["question"] == "你好":
                return {"action": "reply", "work_reason": None, "reply": "你好，有什么可以帮你？"}
            return {"action": "work", "work_reason": "team_evidence"}
        if task == "interpret":
            return {"intent": "current"}
        if task == "select_projects":
            return {"action": "select", "project_ids": [data["evidence"][0]["project_id"]]}
        if task == "respond":
            return {"status": data["required_status"] or "answered", "answer": "报表每周四提交。",
                    "citation_ids": [row["id"] for row in data["evidence"][:1]]}
        raise AssertionError(task)

    def complete_json(self, task, _instructions, data, *, max_tokens):
        if task == "attribute_segments":
            project_id = data["projects"][0]["id"]
            return {"results": [{"id": unit["id"], "parts": [
                {"quote": None, "kind": "fact", "project_ids": [project_id]},
            ]} for unit in data["units"]]}, {}
        if task == "feishu_file_intent":
            if data["question"] == "把报表文件发给我":
                return {"kind": "file", "file_id": data["files"][0]["id"], "send_request_span": "发给我"}, {}
            if data["question"] == "报表什么时候提交？也把文件发给我。":
                return {"kind": "both", "file_id": data["files"][0]["id"],
                        "send_request_span": "把文件发给我"}, {}
            return {"kind": "answer", "file_id": None}, {}
        raise AssertionError(task)


class Transport:
    def __init__(self):
        self.members = ["ou_reader"]
        self.roster_complete = True
        self.sent = []
        self.downloaded = []
        self.uploaded = []
        self.content = "报表每周四提交。\n".encode()

    def __call__(self, request):
        if request.method == "GET":
            return {"code": 0, "data": {"has_more": False, "member_total": len(self.members),
                                        "trigger_security_conf_limit": not self.roster_complete,
                                        "items": [{"member_id": member} for member in self.members]}}
        self.sent.append(request)
        return {"code": 0, "data": {"message_id": f"sent-{len(self.sent)}"}}

    def download(self, message_id, file_key):
        self.downloaded.append((message_id, file_key))
        return self.content

    def upload(self, filename, stream):
        self.uploaded.append((filename, stream.read()))
        return "file_uploaded"


class FeishuWorkerTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.app = create_app(Path(root.name), qa_model=AnswerModel(), embedder=Embeddings())
        self.store = self.app.state.store
        self.admin = self.store.bootstrap_admin("admin@example.com", "sample-password")
        self.reader = self.store.create_user("reader@example.com", "sample-password")
        self.other = self.store.create_user("other@example.com", "sample-password")
        self.project = self.store.create_project(self.admin, "数据平台")["id"]
        self.store.set_membership(self.admin, self.project, self.reader["id"], "member")
        self.transport = Transport()
        self.adapter = FeishuAdapter(workspace_id="tenant", application_id="app", transport=self.transport,
                                     verify_ingress=lambda *_: True)
        self.worker = FeishuWorker(app=self.app, adapter=self.adapter, operator_id=self.admin["id"],
                                   members={"ou_reader": self.reader["id"], "ou_other": self.other["id"]},
                                   bot_open_id="ou_bot", resources=self.transport)
        self.room = self.worker.bind_room("group", "报表项目群", [self.project])

    def event(self, key, *, text=None, file=None, ask=False, chat="group", sender="ou_reader"):
        payload = {"header": {"event_type": "im.message.receive_v1", "event_id": f"event-{key}",
                              "tenant_key": "tenant", "app_id": "app"}, "event": {
            "sender": {"sender_type": "user", "sender_id": {"open_id": sender}},
            "message": {"chat_type": "group", "chat_id": chat, "message_id": key,
                        "create_time": str(int(time() * 1000)),
                        "message_type": "file" if file else "text",
                        "content": json.dumps({"file_key": "file_received", "file_name": file} if file else {
                            "text": ("@_user_1 " if ask else "") + text,
                        }),
                        "mentions": [{"key": "@_user_1", "id": {"open_id": "ou_bot"}}] if ask else []},
        }}
        event, = self.adapter.parse_inbound(json.dumps(payload).encode())
        return event

    def index(self):
        while self.app.state.mixed.process_next():
            pass
        while self.store.process_next():
            pass
        while self.app.state.qa.retriever.index_next():
            pass

    def drain(self):
        while self.worker.process_next():
            pass

    def recall_event(self, key, *, chat='group', callback=None):
        payload = {'header': {'event_type': 'im.message.recalled_v1', 'event_id': callback or 'recall-'+key,
                             'tenant_key': 'tenant', 'app_id': 'app'},
                   'event': {'chat_id': chat, 'message_id': key, 'recall_time': str(int(time()*1000)),
                             'recall_type': 'message_owner'}}
        event, = self.adapter.parse_inbound(json.dumps(payload).encode())
        return event

    def message_source(self, key):
        with self.store.database.connect() as conn:
            return conn.execute('''SELECT p.source_id, m.container_id FROM room_messages m
                JOIN segments g ON g.container_id=m.container_id JOIN source_projections p ON p.segment_id=g.id
                WHERE m.room_id=? AND m.event_id=?''', (self.room, key)).fetchone()

    def test_recall_hides_raw_projected_message_and_search_without_removing_audit(self):
        for key in ('withdrawn', 'retained'):
            self.assertTrue(self.worker.accept(self.event(key, text='报表每周四提交。')))
        self.drain(); self.index()
        row = self.message_source('withdrawn')
        retained = self.message_source('retained')
        self.assertEqual(self.store.source_file(self.reader, row['source_id'])[1].read_text(), '报表每周四提交。')
        self.assertTrue(self.worker.accept(self.recall_event('withdrawn')))
        with self.assertRaises(StoreError):
            self.store.source_file(self.reader, row['source_id'])
        with self.assertRaises(StoreError):
            self.app.state.mixed.raw(self.reader, row['container_id'])
        messages = self.app.state.group_answers.messages(self.reader, self.room)
        self.assertNotIn('withdrawn', str(messages))
        self.assertIn('retained', str(messages))
        evidence, _ = self.app.state.qa.retriever.search(self.reader, [self.project], '报表', channel='all')
        self.assertNotIn(row['source_id'], {e['source_id'] for e in evidence})
        self.assertEqual(self.store.source_file(self.reader, retained['source_id'])[1].read_text(), '报表每周四提交。')
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT count(*) FROM room_messages').fetchone()[0], 2)
            self.assertEqual(conn.execute('SELECT count(*) FROM feishu_message_recalls').fetchone()[0], 1)

    def test_recall_is_durable_idempotent_and_blocks_out_of_order_receive(self):
        event = self.recall_event('late')
        self.assertTrue(self.worker.accept(event))
        self.assertFalse(self.worker.accept(event))
        self.assertFalse(self.worker.accept(self.recall_event('late', callback='second-callback')))
        from harness.backend.store import BackendStore
        reopened = BackendStore(self.store.database.path.parent)
        with reopened.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT count(*) FROM feishu_message_recalls').fetchone()[0], 1)
        self.assertFalse(self.worker.accept(self.event('late', text='已撤回消息的延迟投递。')))
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT count(*) FROM feishu_events').fetchone()[0], 0)

    def test_recall_does_not_create_unknown_rooms_or_cross_binding(self):
        event = self.recall_event('unknown', chat='not-bound')
        before = len(self.app.state.group_answers.rooms(self.reader))
        self.assertTrue(self.worker.accept(event))
        self.assertEqual(len(self.app.state.group_answers.rooms(self.reader)), before)
        self.assertFalse(self.worker.accept(event.model_copy(update={'workspace_id': 'other-tenant'})))
        self.assertFalse(self.worker.accept(event.model_copy(update={'application_id': 'other-app'})))
        self.assertTrue(self.worker.accept(self.event('unknown', text='另一个群的同名消息不受影响。')))
        self.drain(); self.index()
        self.assertIsNotNone(self.message_source('unknown'))

    def test_recall_before_projection_stops_queued_ingestion(self):
        self.worker.accept(self.event('not-indexed', text='未完成投影就被撤回。'))
        self.drain()
        self.worker.accept(self.recall_event('not-indexed'))
        self.index()
        self.assertIsNone(self.message_source('not-indexed'))

    def test_recall_after_worker_claim_blocks_late_post(self):
        self.worker.accept(self.event('claimed', text='在后台领取之后撤回。'))
        job = self.worker._claim('feishu_events')
        self.worker.accept(self.recall_event('claimed'))
        self.worker._run('feishu_events', job, self.worker._process_event, 'done')
        self.index()
        self.assertIsNone(self.message_source('claimed'))
        self.assertEqual(self.transport.downloaded, [])

    def test_received_reply_coordinates_reach_the_native_message_transaction(self):
        event=self.event('reply-child',text='同意引用的提案。').model_copy(update={
            'thread_id':'thread','parent_message_id':'parent','root_message_id':'root'})
        self.assertTrue(self.worker.accept(event))
        self.drain()
        with self.store.database.connect() as conn:
            row=conn.execute('''SELECT c.thread_id,c.parent_message_id,c.root_message_id
                FROM room_messages m JOIN room_message_context c ON c.container_id=m.container_id
                WHERE m.event_id=?''',('reply-child',)).fetchone()
        self.assertEqual(tuple(row),('thread','parent','root'))

    def test_recall_is_not_an_existence_probe_for_unrelated_group_reader(self):
        self.worker._refresh_audience(self.room, 'group')
        self.app.state.group_answers.post_message(self.reader, self.room, 'retained-control', '合法消息。', 'control')
        event = self.recall_event('private-recalled')
        self.worker.accept(event)
        from harness.backend.feishu_recalls import message_key
        for actor in (self.reader, self.other):
            with self.assertRaises(StoreError) as error:
                self.app.state.group_answers.post_message(actor, self.room, 'private-recalled', '重投原文。', message_key(event))
            self.assertEqual(error.exception.status, 404)

    def test_recall_between_member_check_and_message_commit_blocks_late_post(self):
        self.worker.accept(self.event('post-race', text='入库前一刻撤回。'))
        original = self.app.state.group_answers.post_message
        def raced(*args, **kwargs):
            self.worker.accept(self.recall_event('post-race'))
            return original(*args, **kwargs)
        with patch.object(self.app.state.group_answers, 'post_message', side_effect=raced):
            self.drain()
        self.assertIsNone(self.message_source('post-race'))
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT count(*) FROM room_messages').fetchone()[0], 0)

    def test_recalled_file_cannot_be_read_or_sent(self):
        self.worker.accept(self.event('file-to-recall', file='report.md'))
        self.drain(); self.index()
        with self.store.database.connect() as conn:
            source = conn.execute('SELECT source_id FROM feishu_files').fetchone()[0]
        self.store.source_file(self.reader, source)
        self.worker.accept(self.recall_event('file-to-recall'))
        with self.assertRaises(StoreError):
            self.store.source_file(self.reader, source)
        with self.store.database.connect() as conn:
            self.assertEqual(self.worker._files(conn, self.reader, self.room), {})

    def test_recall_during_file_import_denies_source_before_file_mapping_commits(self):
        self.worker.accept(self.event('file-race', file='race.md'))
        original = self.store.queue_import
        observed = []
        def raced(*args, **kwargs):
            result = original(*args, **kwargs)
            self.store.source_info(self.reader, result['id'])
            self.worker.accept(self.recall_event('file-race'))
            try:
                self.store.source_info(self.reader, result['id'])
            except StoreError as error:
                observed.append(error.status)
            return result
        with patch.object(self.store, 'queue_import', side_effect=raced):
            self.drain()
        self.assertEqual(observed, [404])
        self.index()

    def test_recall_during_multi_project_file_intake_hides_raw_before_mapping(self):
        second = self.store.create_project(self.admin, '第二项目')['id']
        self.store.set_membership(self.admin, second, self.reader['id'], 'member')
        room = self.worker.bind_room('multi', '多项目协作群', [self.project, second])
        self.worker.accept(self.event('multi-file', file='multi.md', chat='multi'))
        original = self.app.state.mixed.submit
        observed = []
        def raced(*args, **kwargs):
            result = original(*args, **kwargs)
            self.app.state.mixed.raw(self.reader, result['id'])
            self.worker.accept(self.recall_event('multi-file', chat='multi'))
            try:
                self.app.state.mixed.raw(self.reader, result['id'])
            except StoreError as error:
                observed.append(error.status)
            return result
        with patch.object(self.app.state.mixed, 'submit', side_effect=raced):
            self.drain()
        self.assertEqual(observed, [404])
        self.index()
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT count(*) FROM feishu_files WHERE room_id=?', (room,)).fetchone()[0], 1)
            self.assertEqual(conn.execute('SELECT count(*) FROM source_projections').fetchone()[0], 0)

    def test_recalled_question_cancels_unsent_reply(self):
        self.worker.accept(self.event('question-recall', text='你好', ask=True))
        self.assertTrue(self.worker.process_next())
        self.assertFalse(self.transport.sent)
        self.worker.accept(self.recall_event('question-recall'))
        self.drain()
        self.assertFalse(self.transport.sent)

    def join_event(self, key, *, chat="group", member="ou_other"):
        payload = {
            "schema": "2.0",
            "header": {"event_type": "im.chat.member.user.added_v1", "event_id": key,
                       "tenant_key": "tenant", "app_id": "app"},
            "event": {"chat_id": chat, "external": False, "operator_id": {"open_id": "ou_reader"},
                      "users": [{"tenant_key": "tenant", "user_id": {"open_id": member}}]},
        }
        event, = self.adapter.parse_inbound(json.dumps(payload).encode())
        return event

    def test_team_picker_verifies_group_and_new_primary_accepts_messages(self):
        team = TeamService(self.store).create(self.admin, "飞书接入", "")
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT INTO team_feishu_identities VALUES (?,?,?,?,?)",
                         (team["id"], self.admin["id"], "app", "tenant", "ou_owner"))
        self.worker.members["ou_owner"] = self.admin["id"]
        self.transport.members = ["ou_owner"]

        def directory_transport(request):
            if request.path == "/open-apis/im/v1/chats":
                return {"code": 0, "data": {"has_more": False, "items": [
                    {"chat_id": "oc_new_project", "name": "新品项目群"},
                    {"chat_id": "oc_hidden", "name": "其他团队讨论"},
                ]}}
            if request.path.endswith("/oc_hidden/members"):
                return {"code": 0, "data": {"has_more": False, "member_total": 1,
                                           "items": [{"member_id": "ou_other"}]}}
            if request.path == "/open-apis/im/v1/chats/oc_new_project":
                return {"code": 0, "data": {"chat_mode": "group", "external": False, "tenant_key": "tenant"}}
            return self.transport(request)

        directory = FeishuSetup(team["id"], FeishuAdapter(workspace_id="tenant", application_id="app",
                                transport=directory_transport, verify_ingress=lambda *_: False))
        app = create_app(self.store.database.path.parent, qa_model=AnswerModel(), embedder=Embeddings(),
                         feishu_setup=directory)
        admin = {"Authorization": "Bearer " + self.store.login(self.admin["email"], "sample-password")}
        member = {"Authorization": "Bearer " + self.store.login(self.reader["email"], "sample-password")}
        with TestClient(app) as client:
            base = f"/api/v1/teams/{team['id']}"
            client.post("/api/v1/teams/join", headers=member, json={"invite_code": team["inviteCode"]}).raise_for_status()
            self.assertEqual(client.get(base + "/feishu/groups", headers=member).status_code, 403)
            directory.refresh_groups()
            listing = client.get(base + "/feishu/groups", headers=admin).raise_for_status().json()
            self.assertTrue(listing["ready"])
            group, = listing["groups"]
            self.assertEqual(group["id"], "oc_new_project")
            project = client.post(base + "/projects", headers=admin, json={
                "name": group["groupName"], "bound_group_ids": [group["id"]],
                "new_external_groups": [{"id": group["id"], "groupName": group["groupName"],
                                         "platform": "feishu", "platformLabel": "飞书", "isMultiProject": False}],
            }).raise_for_status().json()
            self.assertTrue(self.worker.accept(self.event("new-project-note", text="新品周四校验。",
                                                          chat=group["id"], sender="ou_owner")))
            self.drain()
            self.index()
            items = client.get("/api/v1/space/items", headers=admin,
                               params={"team_id": team["id"]}).raise_for_status().json()
            self.assertTrue(any(row["content"] == "新品周四校验。" and row["projectId"] == project["id"] for row in items))

    def test_async_feishu_project_keeps_unverified_groups_out_of_the_workspace(self):
        team = TeamService(self.store).create(self.admin, "项目接入", "")
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT INTO team_feishu_identities VALUES (?,?,?,?,?)",
                         (team["id"], self.admin["id"], "app", "tenant", "ou_owner"))
        directory = FeishuSetup(team["id"], self.adapter)
        service = TeamService(self.store, directory)

        def request(chat):
            return ProjectInput(name=chat, bound_group_ids=[chat], new_external_groups=[{
                "id": chat, "groupName": chat, "platform": "feishu", "platformLabel": "飞书",
                "isMultiProject": False,
            }])

        with patch.object(directory, "verify_group") as verify:
            pending = service.queue_project(self.admin, team["id"], request("oc_pending"))
            verify.assert_not_called()
            self.assertEqual(pending["status"], "pending")
            self.assertEqual(service.list(self.admin)[0]["projects"], [])
            self.assertTrue(service.process_project_request())
            verify.assert_called_once_with("oc_pending", "ou_owner")
        completed = service.project_request(self.admin, team["id"], pending["id"])
        self.assertEqual(completed["status"], "ready")
        self.assertEqual(len(service.list(self.admin)[0]["projects"]), 1)

        with patch.object(directory, "verify_group", side_effect=StoreError(404, "feishu_group_not_verified")):
            rejected = service.queue_project(self.admin, team["id"], request("oc_rejected"))
            self.assertTrue(service.process_project_request())
        rejected = service.project_request(self.admin, team["id"], rejected["id"])
        self.assertEqual(rejected["status"], "failed")
        self.assertEqual(rejected["error"], "feishu_group_not_verified")
        self.assertEqual(len(service.list(self.admin)[0]["projects"]), 1)

    def test_queued_sources_append_to_latest_project_configuration_after_verification(self):
        team = TeamService(self.store).create(self.admin, "后台添加来源", "")
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT INTO team_feishu_identities VALUES (?,?,?,?,?)",
                         (team["id"], self.admin["id"], "app", "tenant", "ou_owner"))
        project = TeamService(self.store).create_project(self.admin, team["id"], ProjectInput(
            name="结算项目", bound_group_ids=["main"], new_external_groups=[{
                "id": "main", "groupName": "主群", "platform": "internal",
                "platformLabel": "内部", "isMultiProject": False,
            }]))
        directory = FeishuSetup(team["id"], self.adapter)
        service = TeamService(self.store, directory)
        added = SourcesInput(new_external_groups=[{
            "id": "oc_source", "groupName": "协作群", "platform": "feishu",
            "platformLabel": "飞书", "isMultiProject": True,
        }], data_sources=[{
            "id": "ds_group", "name": "协作群", "kind": "group_chat", "provider": "feishu",
            "providerLabel": "飞书", "externalRefId": "oc_source",
        }])
        with patch.object(directory, "verify_group") as verify:
            job = service.queue_project(self.admin, team["id"], added, target_project_id=project["id"])
            self.assertEqual(job["status"], "pending")
            verify.assert_not_called()
            self.assertEqual(service.list(self.admin)[0]["projects"][0]["dataSources"], [])
            service.update_project(self.admin, team["id"], project["id"], "sources", SourcesInput(data_sources=[{
                "id": "ds_doc", "name": "新补充文档", "kind": "document",
                "provider": "internal", "providerLabel": "内部",
            }]))
            self.assertTrue(service.process_project_request())
            verify.assert_called_once_with("oc_source", "ou_owner")
        self.assertEqual(service.project_request(self.admin, team["id"], job["id"])["status"], "ready")
        self.assertEqual([source["id"] for source in service.list(self.admin)[0]["projects"][0]["dataSources"]],
                         ["ds_doc", "ds_group"])

    def test_archived_feishu_main_group_can_be_reused_without_inheriting_messages(self):
        teams = TeamService(self.store)
        team = teams.create(self.admin, "复用项目群", "")
        self.worker.members["ou_owner"] = self.admin["id"]
        self.transport.members = ["ou_owner"]
        chat = "oc_reusable"

        def create(name):
            return teams.create_project(self.admin, team["id"], ProjectInput(
                name=name, bound_group_ids=[chat], new_external_groups=[{
                    "id": chat, "groupName": "原飞书群", "platform": "feishu",
                    "platformLabel": "飞书", "isMultiProject": False,
                }],
            ))

        first = create("旧项目")
        old_room = self.worker.bind_room(chat, "原飞书群", [first["id"]])
        self.worker.sync_member(old_room, chat, "ou_owner")
        old_event = self.event("old-note", text="旧项目的原始群消息。", chat=chat, sender="ou_owner")
        self.assertTrue(self.worker.accept(old_event))
        self.drain()
        self.index()
        # Reproduce rows archived by a version that kept their live channel binding.
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE team_projects SET archived_at = 1 WHERE project_id = ?", (first["id"],))
            conn.execute("DELETE FROM memberships WHERE project_id = ?", (first["id"],))
        second = create("新项目")
        new_room = self.worker.bind_room(chat, "原飞书群", [second["id"]])
        self.assertNotEqual(old_room, new_room)
        self.assertFalse(self.worker.accept(old_event))
        self.worker.sync_member(new_room, chat, "ou_owner")
        self.assertTrue(self.worker.accept(self.event("new-note", text="新项目的原始群消息。", chat=chat,
                                                      sender="ou_owner")))
        self.drain()
        self.index()
        admin = {"Authorization": "Bearer " + self.store.login(self.admin["email"], "sample-password")}
        with TestClient(self.app) as client:
            space = client.get("/api/v1/space/items", headers=admin,
                               params={"team_id": team["id"]}).raise_for_status().json()
        self.assertEqual([(row["content"], row["projectId"]) for row in space],
                         [("新项目的原始群消息。", second["id"])])
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM room_messages WHERE room_id = ?",
                                          (old_room,)).fetchone()[0], 1)
        teams.update_project(self.admin, team["id"], second["id"], "archive")
        with self.store.database.connect() as conn:
            self.assertIsNone(conn.execute("SELECT 1 FROM feishu_rooms WHERE chat_id = ?", (chat,)).fetchone())

    def test_saved_feishu_source_collects_messages_without_granting_project_access(self):
        self.worker.operator_id = self.admin["id"]
        admin = {"Authorization": "Bearer " + self.store.login(self.admin["email"], "sample-password")}
        def group(chat, name, collaboration=False):
            return {"id": chat, "groupName": name, "platform": "feishu",
                    "platformLabel": "飞书", "isMultiProject": collaboration}

        with TestClient(self.app) as client:
            base = "/api/v1/teams"
            team = client.post(base, headers=admin, json={"name": "报表协作"}).raise_for_status().json()
            project = client.post(f"{base}/{team['id']}/projects", headers=admin, json={
                "name": "结算报表", "bound_group_ids": ["oc_main"],
                "new_external_groups": [group("oc_main", "结算专属群")],
            }).raise_for_status().json()
            self.worker.members["ou_operator"] = self.admin["id"]
            project_member = {"Authorization": "Bearer " + self.store.login(self.other["email"], "sample-password")}
            client.post(f"{base}/join", headers=project_member,
                        json={"invite_code": team["inviteCode"]}).raise_for_status()
            self.transport.members = ["ou_operator", "ou_other"]
            main_room = self.worker.bind_room("oc_main", "结算专属群", [project["id"]])
            self.worker.sync_member(main_room, "oc_main", "ou_operator")
            self.worker.sync_member(main_room, "oc_main", "ou_other")
            self.transport.members = ["ou_operator", "ou_reader"]
            self.assertFalse(self.worker.accept(self.event("before", text="还未授权", chat="oc_source")))
            source_url = f"{base}/{team['id']}/projects/{project['id']}/data-sources"
            client.put(source_url, headers=admin, json={
                "new_external_groups": [group("oc_source", "报表协作群", True)],
                "data_sources": [{"id": "ds_source", "kind": "group_chat", "name": "报表协作群",
                                  "provider": "feishu", "providerLabel": "飞书", "externalRefId": "oc_source"}],
            }).raise_for_status()
            self.assertFalse(self.worker.accept(self.join_event("source-join", chat="oc_source", member="ou_reader")))
            message = self.event("report-submit", text="结算报表每周四提交。", chat="oc_source")
            self.assertTrue(self.worker.accept(message))
            self.assertFalse(self.worker.accept(message))
            self.drain()
            self.index()
            space_url = "/api/v1/space/items"
            listing = client.get(space_url, headers=admin, params={"team_id": team["id"]}).raise_for_status().json()
            item, = [row for row in listing if row["content"] == "结算报表每周四提交。"]
            self.assertEqual(item["authorName"], "飞书群同步")
            self.assertEqual(item["sourceDetail"], "飞书群同步 · 报表协作群")
            self.assertEqual(item["archiveMessages"][0]["author"], "reader")
            with self.store.database.connect() as conn:
                self.assertFalse(conn.execute("SELECT 1 FROM memberships WHERE user_id=? AND project_id=?",
                                              (self.reader["id"], project["id"])).fetchone())
            hits, _ = self.app.state.qa.retriever.search(self.admin, [project["id"]], "结算报表什么时候提交？")
            self.assertTrue(set(item["sourceIds"]) & {hit["source_id"] for hit in hits})
            self.assertEqual(client.get(f"{space_url}/{item['id']}", headers=project_member).status_code, 404)
            hits, _ = self.app.state.qa.retriever.search(self.other, [project["id"]], "结算报表什么时候提交？")
            self.assertEqual(hits, [])
            revision_url = "/api/v1/space/revision"
            revision = client.get(revision_url, headers=admin, params={"team_id": team["id"]}).json()["revision"]
            with patch.object(self.app.state.qa.model, "complete_json", return_value=({"results": [{
                "id": "report-chatter", "parts": [{"quote": None, "kind": "noise", "project_ids": []}],
            }]}, {})):
                self.assertTrue(self.worker.accept(self.event("report-chatter", text="nice!", chat="oc_source")))
                self.drain()
                self.index()
            self.assertGreater(client.get(revision_url, headers=admin,
                                          params={"team_id": team["id"]}).json()["revision"], revision)
            listing = client.get(space_url, headers=admin, params={"team_id": team["id"]}).raise_for_status().json()
            raw, = [record for record in listing if "nice!" in record["content"]]
            self.assertEqual(raw["id"], item["id"])
            noise = next(message for message in raw["archiveMessages"] if message["text"] == "nice!")
            self.assertEqual(noise["sourceIds"], [])
            self.assertEqual(noise["author"], "reader")
            self.assertTrue(noise["sentAt"])
            self.assertEqual(client.get(f"{space_url}/{raw['id']}", headers=admin).raise_for_status().json(), raw)
            self.assertEqual(client.get(f"{space_url}/{raw['id']}", headers=project_member).status_code, 404)
            client.put(source_url, headers=admin, json={"data_sources": []}).raise_for_status()
            self.assertEqual(client.get(f"{space_url}/{item['id']}", headers=admin).status_code, 404)
            self.assertEqual(client.get(f"{space_url}/{raw['id']}", headers=admin).status_code, 404)
            hits, _ = self.app.state.qa.retriever.search(self.admin, [project["id"]], "结算报表什么时候提交？")
            self.assertEqual(hits, [])
            self.assertFalse(self.worker.accept(self.event("after", text="来源已移除", chat="oc_source")))

    def test_dedicated_group_can_be_added_as_source_without_granting_target_membership(self):
        headers = {"Authorization": "Bearer " + self.store.login(self.admin["email"], "sample-password")}
        with TestClient(self.app) as client:
            team = client.post("/api/v1/teams", headers=headers, json={"name": "协作"}).raise_for_status().json()
            path = f"/api/v1/teams/{team['id']}/projects"

            def project(name, group_id, sources=()):
                return client.post(path, headers=headers, json={
                    "name": name, "bound_group_ids": [group_id], "data_sources": list(sources),
                    "new_external_groups": [{"id": group_id, "groupName": name, "platform": "feishu",
                                             "platformLabel": "飞书", "isMultiProject": False}],
                }).raise_for_status().json()["id"]

            original = project("原项目", "oc_origin")
            source = {"id": "source", "kind": "group_chat", "name": "原项目", "provider": "feishu",
                      "providerLabel": "飞书", "externalRefId": "oc_origin"}
            target = project("协作项目", "oc_target", [source])
            source_path = f"{path}/{target}/data-sources"
            client.put(source_path, headers=headers, json={"data_sources": []}).raise_for_status()
            client.put(source_path, headers=headers, json={"data_sources": [source]}).raise_for_status()
            for user in (self.reader, self.other):
                token = self.store.login(user["email"], "sample-password")
                client.post("/api/v1/teams/join", headers={"Authorization": "Bearer " + token},
                            json={"invite_code": team["inviteCode"]}).raise_for_status()
            self.worker.members["ou_operator"] = self.admin["id"]
            self.transport.members = ["ou_operator", "ou_reader"]
            room = self.worker.bind_room("oc_origin", "原项目", [original])
            for user_id, project_id in ((self.admin["id"], original), (self.admin["id"], target),
                                        (self.other["id"], target)):
                with self.store.database.connect(write=True) as conn:
                    conn.execute("INSERT INTO memberships VALUES (?, ?, 'member')", (user_id, project_id))
            self.worker.sync_member(room, "oc_origin", "ou_reader")
            self.assertTrue(self.worker.accept(self.event("reused-source", text="协作项目报表周四提交。", chat="oc_origin")))
            self.drain()
            with self.store.database.connect() as conn:
                scopes = conn.execute("""
                    SELECT p.project_id FROM room_messages m JOIN container_projects p ON p.container_id = m.container_id
                    WHERE m.event_id = 'reused-source'
                """).fetchall()
                self.assertEqual({row[0] for row in scopes}, {original, target})
            with patch.object(self.app.state.qa.model, "complete_json", return_value=({"results": [{
                "id": "u1", "parts": [{"kind": "fact", "quote": None, "project_ids": [target]}],
            }]}, {})):
                while self.app.state.mixed.process_next():
                    pass
            self.index()
            qa = self.app.state.qa.retriever
            with self.store.database.connect() as conn:
                indexed = conn.execute("""
                    SELECT s.project_id, s.status, g.kind FROM room_messages m JOIN segments g ON g.container_id = m.container_id
                    LEFT JOIN source_projections p ON p.segment_id = g.id LEFT JOIN sources s ON s.id = p.source_id
                    WHERE m.event_id = 'reused-source'
                """).fetchall()
                self.assertIn((target, "ready", "fact"), [tuple(row) for row in indexed])
            self.assertTrue(qa.search(self.admin, [target], "协作项目报表")[0])
            self.assertEqual(qa.search(self.other, [target], "协作项目报表")[0], [])
            with self.store.database.connect() as conn:
                self.assertNotIn(target, self.store._project_roles(conn, self.reader))
            client.put(source_path, headers=headers, json={"data_sources": []}).raise_for_status()
            self.assertEqual(qa.search(self.admin, [target], "协作项目报表")[0], [])

    def test_team_onboarding_grants_only_verified_dedicated_group(self):
        def headers(actor):
            return {"Authorization": f"Bearer {self.store.login(actor['email'], 'sample-password')}"}

        owner = self.store.create_user("team-owner@example.com", "sample-password")
        admin, employee = headers(owner), headers(self.other)
        self.worker.operator_id = owner["id"]
        with TestClient(self.app) as client:
            def request(method, path, token, status, body=None):
                response = client.request(method, "/api/v1" + path, headers=token, json=body)
                self.assertEqual(response.status_code, status, response.text)
                if response.headers.get("content-type", "").startswith("application/json"):
                    return response.json()
                return response.text if response.content else None

            team = request("POST", "/teams", admin, 201, {"name": "营销团队"})
            project = request("POST", f"/teams/{team['id']}/projects", admin, 201, {
                "name": "618专项", "bound_group_ids": ["oc_campaign"],
                "new_external_groups": [{"id": "oc_campaign", "groupName": "618群", "platform": "feishu",
                                         "platformLabel": "飞书", "isMultiProject": False}],
            })
            id_ = project["id"]
            with self.assertRaisesRegex(StoreError, "not_found"):
                self.worker.bind_room("unexpected-chat", "其他群", [id_])
            room_id = self.worker.bind_room("oc_campaign", "618群", [id_])
            with self.assertRaisesRegex(StoreError, "feishu_member_not_verified"):
                self.worker.sync_member(room_id, "oc_campaign", "ou_other")
            self.transport.members = ["ou_other"]
            event = self.join_event("before-team", chat="oc_campaign")
            self.assertTrue(self.worker.accept(event))
            self.drain()
            self.assertEqual(request("GET", "/projects", employee, 200), [])
            request("POST", "/teams/join", employee, 200, {"invite_code": team["inviteCode"]})
            seen = request("GET", "/projects", employee, 200)
            self.assertEqual({row["id"] for row in seen}, {team["sharedProjectId"]})
            request("GET", f"/projects/{id_}/sources", employee, 404)
            self.transport.roster_complete = False
            with self.assertRaisesRegex(StoreError, "feishu_member_not_verified"):
                self.worker.sync_member(room_id, "oc_campaign", "ou_other")
            self.transport.roster_complete = True
            self.assertTrue(self.worker.accept(self.join_event("after-team", chat="oc_campaign")))
            self.drain()
            seen = request("GET", "/projects", employee, 200)
            self.assertEqual({row["id"] for row in seen}, {team["sharedProjectId"], id_})
            self.worker.sync_member(room_id, "oc_campaign", "ou_other")
            profile = request("GET", "/teams", employee, 200)[0]
            self.assertEqual(next(row for row in profile["members"] if row["userId"] == self.other["id"])["feishuId"],
                             "ou_other")
            request("POST", f"/projects/{id_}/sources", employee, 202,
                    {"filename": "project-notes.md", "content": "618专项投放说明。"})
            self.index()
            original, = request("GET", f"/projects/{id_}/sources", employee, 200)
            raw_note = "现阶段统一汇总618预算执行率。"

            def ask(session, expected_source):
                complete = self.app.state.qa.model.complete

                def answer_fixture(task, data):
                    if task == "classify_request":
                        return {"action": "work", "work_reason": "team_evidence"}
                    if task == "respond":
                        evidence = next(row for row in data["evidence"] if row["source_id"] == expected_source)
                        return {"status": "answered", "answer": evidence["text"], "citation_ids": [evidence["id"]]}
                    return complete(task, data)

                with patch.object(self.app.state.qa.model, "complete", side_effect=answer_fixture):
                    return request("POST", "/chat/ask", employee, 200, {
                        "team_id": team["id"], "session_id": session, "content": "618专项目前有哪些投放要求？",
                    })

            before = ask("before-event", original["id"])
            self.assertIn("投放说明", before["answer"])
            self.assertNotIn(raw_note, before["answer"])
            self.assertTrue(self.worker.accept(self.event("joined-demo-message", text=raw_note,
                                                          chat="oc_campaign", sender="ou_other")))
            self.drain()
            self.index()
            rows = request("GET", f"/space/items?team_id={team['id']}", employee, 200)
            message = next(row for row in rows if row["type"] == "group_chat")
            self.assertEqual(message["sourceKind"], "external_auto")
            self.assertEqual(message["authorName"], "飞书群同步")
            self.assertIn("飞书群同步", message["sourceDetail"])
            self.assertEqual(message["content"], raw_note)
            after = ask("after-event", message["sourceIds"][0])
            self.assertIn(raw_note, after["answer"])
            self.assertEqual([row["source_id"] for row in after["citations"]], message["sourceIds"])
            self.assertEqual(message["tags"], ["618专项"])
            self.assertEqual(message["originScopeTag"], "618专项")
            self.assertFalse(message["editable"])
            self.assertTrue(message["assignable"])
            self.assertTrue(self.worker.accept(self.event("joined-demo-file", file="专项资料.md",
                                                          chat="oc_campaign", sender="ou_other")))
            self.drain()
            self.index()
            files = request("GET", f"/space/items?team_id={team['id']}", employee, 200)
            attachment = next(row for row in files if row["title"] == "专项资料.md")
            self.assertEqual(attachment["sourceKind"], "external_auto")
            self.assertEqual(attachment["authorName"], "飞书群文件")
            self.assertIn("飞书群文件", attachment["sourceDetail"])
            message_path = f"/space/items/{message['id']}"
            request("PATCH", message_path + "/tags", employee, 204, {"tags": ["618专项", "通用"]})
            shared = request("GET", message_path, employee, 200)
            self.assertEqual(set(shared["tags"]), {"618专项", "通用"})
            self.assertEqual(shared["originScopeTag"], "618专项")
            self.assertEqual(shared["content"], message["content"])
            request("PUT", message_path, employee, 403, {"title": "改写记录", "content": "伪造内容"})
            reader = headers(self.reader)
            request("POST", "/teams/join", reader, 200, {"invite_code": team["inviteCode"]})
            request("GET", message_path, reader, 404)
            meeting = request("POST", "/containers", employee, 202, {
                "filename": "618纪要.json", "kind": "meeting", "project_ids": [id_],
                "reader_ids": [self.other["id"]],
                "content": json.dumps({"minutes": [{"id": "meeting-1", "text": "618专项已整理第一批推广素材。"}]}),
            })
            self.index()
            rows = request("GET", f"/space/items?team_id={team['id']}", employee, 200)
            note = next(row for row in rows if row["type"] == "meeting")
            self.assertEqual(note["originScopeTag"], "618专项")
            note_path = f"/space/items/{note['id']}"
            request("PATCH", note_path + "/tags", employee, 204, {"tags": ["通用"]})
            self.assertEqual(request("GET", note_path, employee, 200)["tags"], ["通用"])
            request("GET", note_path, reader, 404)
            request("GET", f"/containers/{meeting['id']}/raw", employee, 200)
            request("DELETE", f"/teams/{team['id']}/members/{self.other['id']}", admin, 204)
            request("GET", f"/projects/{id_}/sources", employee, 404)
            request("GET", f"/space/items/{message['id']}", employee, 404)

    def test_prebound_newcomer_gains_only_the_main_group_project_after_verified_join(self):
        rival = self.store.create_project(self.admin, "旁项目")["id"]
        shared = self.store.queue_import(self.admin, "shared", "通用制度.txt", "请及时提交报表。", [], "project", "fixture")
        other_file = self.store.queue_import(self.admin, rival, "旁项目.txt", "仅旁项目成员可读。", [], "project", "fixture")
        with self.store.database.connect(write=True) as conn:
            # An explicit shared membership represents a pre-enrolled demo team member.
            conn.execute("INSERT INTO memberships VALUES (?, 'shared', 'member')", (self.other["id"],))
            self.store.database.bump_revision(conn)
        self.worker.accept(self.event("upload", file="报表.md"))
        self.drain()
        self.index()
        file_id = self.store.list_sources(self.reader, self.project)[0]["id"]
        headers = {"Authorization": f"Bearer {self.store.login(self.other['email'], 'sample-password')}"}
        with TestClient(self.app) as client:
            def get(path):
                return client.get(f"/api/v1{path}", headers=headers)

            self.assertEqual([p["id"] for p in get("/projects").json()], ["shared"])
            self.assertEqual(get(f"/sources/{shared['id']}/raw").status_code, 200)
            self.assertEqual(get(f"/sources/{file_id}/raw").status_code, 404)
            self.assertEqual(get(f"/projects/{self.project}/sources").status_code, 404)
            self.assertEqual(get(f"/sources/{other_file['id']}/raw").status_code, 404)
            self.assertTrue(self.worker.accept(self.join_event("joined")))
            self.assertEqual(get(f"/sources/{file_id}/raw").status_code, 404)
            self.transport.members.append("ou_other")
            self.drain()
            self.assertFalse(self.worker.accept(self.join_event("joined")))
            self.assertEqual({(p["id"], p["role"]) for p in get("/projects").json()},
                             {("shared", "member"), (self.project, "member")})
            self.assertEqual([row["id"] for row in get(f"/projects/{self.project}/sources").json()], [file_id])
            self.assertEqual(get(f"/sources/{file_id}/raw").content, self.transport.content)
            self.assertEqual(get(f"/sources/{other_file['id']}/raw").status_code, 404)
            result = client.post("/api/v1/qa/ask", headers=headers, json={
                "question": "报表什么时候提交？", "scope_project_ids": [self.project], "evidence_mode": "records",
            })
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.json()["citations"][0]["source_id"], file_id)
        self.assertEqual(self.transport.sent, [])

    def test_join_requires_confirmed_roster_and_preexisting_team_membership(self):
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT INTO memberships VALUES (?, 'shared', 'member')", (self.other["id"],))
        self.assertTrue(self.worker.accept(self.join_event("stale")))
        self.drain()
        self.assertEqual({row["id"] for row in self.store.list_projects(self.other)}, {"shared"})
        self.transport.members.append("ou_other")
        self.transport.roster_complete = False
        self.assertTrue(self.worker.accept(self.join_event("partial")))
        self.drain()
        self.assertEqual({row["id"] for row in self.store.list_projects(self.other)}, {"shared"})
        self.transport.roster_complete = True
        with self.store.database.connect(write=True) as conn:
            conn.execute("DELETE FROM memberships WHERE user_id=? AND project_id='shared'", (self.other["id"],))
            self.store.database.bump_revision(conn)
        self.assertTrue(self.worker.accept(self.join_event("not-enrolled")))
        self.drain()
        self.assertEqual(self.store.list_projects(self.other), [])
        self.assertFalse(self.worker.accept(self.join_event("unknown-room", chat="unbound")))
        self.assertFalse(self.worker.accept(self.join_event("unknown-user", member="ou_unbound")))
        rival = self.store.create_project(self.admin, "旁项目")["id"]
        self.worker.bind_room("collaboration", "协作群", [self.project, rival])
        self.assertFalse(self.worker.accept(self.join_event("joined-collaboration", chat="collaboration")))

    def test_group_text_is_appended_once_and_never_answers_without_mention(self):
        ordinary = self.event("msg1", text="报表每周四提交。")
        self.assertTrue(self.worker.accept(ordinary))
        self.assertFalse(self.worker.accept(ordinary.model_copy(update={"event_id": "other-receipt"})))
        self.assertFalse(self.worker.accept(self.event("other", text="不采集", chat="unknown")))
        self.drain()
        self.index()
        history = self.app.state.group_answers.messages(self.reader, self.room)
        self.assertEqual([row["event_id"] for row in history["messages"]], ["msg1"])
        self.assertEqual(self.transport.sent, [])

    def test_greeting_uses_the_chat_intake_without_retrieving_group_records(self):
        self.assertTrue(self.worker.accept(self.event("upload-for-greeting", file="报表.md")))
        self.drain()
        self.index()
        model = self.app.state.qa.model
        with patch.object(model, "complete", wraps=model.complete) as complete, \
                patch.object(model, "complete_json", wraps=model.complete_json) as complete_json:
            self.assertTrue(self.worker.accept(self.event("hello", text="你好", ask=True)))
            self.drain()
            self.assertEqual([call.args[0] for call in complete.call_args_list], ["classify_request"])
            complete_json.assert_not_called()
        reply, = self.transport.sent
        self.assertTrue(reply.path.endswith("/hello/reply"))
        self.assertIn("你好，有什么可以帮你？", reply.body["content"])
        self.assertEqual(self.transport.uploaded, [])

    def test_real_index_pending_status_answer_and_original_file_return(self):
        file_event = self.event("upload", file="报表.md")
        self.assertTrue(self.worker.accept(file_event))
        self.assertFalse(self.worker.accept(file_event))
        self.drain()
        self.assertTrue(self.worker.accept(self.event("pending", text="把报表文件发给我", ask=True)))
        self.drain()
        self.assertIn("正在处理", self.transport.sent[-1].body["content"])
        self.assertEqual(self.transport.uploaded, [])
        self.index()
        self.assertTrue(self.worker.accept(self.event("ask", text="报表什么时候提交？", ask=True)))
        self.assertTrue(self.worker.accept(self.event("get", text="把报表文件发给我", ask=True)))
        self.drain()
        sent = self.transport.sent
        self.assertTrue(any("报表每周四提交" in row.body["content"] for row in sent))
        self.assertEqual([(row.path, json.loads(row.body["content"])) for row in sent if row.body["msg_type"] == "file"],
                         [("/open-apis/im/v1/messages/get/reply", {"file_key": "file_uploaded"})])
        self.assertEqual(self.transport.uploaded, [("报表.md", self.transport.content)])
        self.assertEqual(self.transport.downloaded, [("upload", "file_received")])
        with self.store.database.connect() as conn:
            self.assertTrue(all(row["status"] == "sent" and row["receipt"] for row in
                                conn.execute("SELECT status, receipt FROM feishu_deliveries")))

    def test_group_can_answer_and_send_the_file_in_the_same_turn(self):
        outside = self.store.create_project(self.admin, "另一个项目")["id"]
        self.store.set_membership(self.admin, outside, self.reader["id"], "member")
        self.assertTrue(self.worker.accept(self.event("upload-for-both", file="报表.md")))
        self.drain()
        self.index()
        self.assertTrue(self.worker.accept(self.event("ask-and-send", text="报表什么时候提交？也把文件发给我。", ask=True)))
        self.drain()
        replies = [item for item in self.transport.sent if item.path.endswith("/ask-and-send/reply")]
        self.assertEqual({item.body["msg_type"] for item in replies}, {"text", "file"})
        self.assertTrue(any("报表每周四提交" in item.body["content"] for item in replies))
        self.assertEqual(self.transport.uploaded, [("报表.md", self.transport.content)])
        with self.store.database.connect() as conn:
            record = json.loads(conn.execute("SELECT record FROM qa_runs").fetchone()[0])
        self.assertEqual(record["selected_projects"], [self.project])

    def test_no_evidence_is_answered_in_the_original_group(self):
        self.worker.accept(self.event("no-evidence", text="报表什么时候提交？", ask=True))
        self.drain()
        self.assertTrue(self.transport.sent[-1].path.endswith("/no-evidence/reply"))
        self.assertIn("资料不足", self.transport.sent[-1].body["content"])

    def test_dedicated_group_answers_with_unmapped_members_but_collaboration_group_uses_dm(self):
        self.store.queue_import(self.admin, self.project, "项目统一口径.md", self.transport.content.decode(),
                                [], "project", "project-policy")
        self.index()
        other_project = self.store.create_project(self.admin, "协作专项")["id"]
        self.worker.bind_room("mixed", "跨项目协作群", [self.project, other_project])
        self.transport.members.append("ou_unbound")
        self.transport.roster_complete = False
        self.worker.accept(self.event("dedicated", text="报表什么时候提交？", ask=True))
        self.drain()
        # The provider returns the asker and an unmapped member in the collaboration group.
        self.transport.roster_complete = True
        self.worker.accept(self.event("mixed-ask", text="报表什么时候提交？", ask=True, chat="mixed"))
        self.drain()
        dedicated, private = self.transport.sent
        self.assertTrue(dedicated.path.endswith("/dedicated/reply"))
        self.assertIn("报表每周四提交", dedicated.body["content"])
        self.assertEqual(private.query["receive_id_type"], "open_id")
        self.assertEqual(private.body["receive_id"], "ou_reader")
        self.assertIn("报表每周四提交", private.body["content"])

    def test_restricted_answer_goes_to_the_authenticated_asker_in_feishu(self):
        self.worker.accept(self.event("upload-restricted", file="报表.md"))
        self.drain()
        self.index()
        self.worker.accept(self.event("private", text="报表什么时候提交？", ask=True))
        self.worker.process_next()
        self.transport.members.append("ou_other")
        self.drain()
        private = [row for row in self.transport.sent if row.query.get("receive_id_type") == "open_id"]
        self.assertEqual(len(private), 1)
        self.assertEqual(private[0].body["receive_id"], "ou_reader")
        self.assertIn("报表每周四提交", private[0].body["content"])
        self.assertFalse(any(row.path.endswith("/private/reply") for row in self.transport.sent))

    def test_file_delivery_rechecks_group_membership_before_upload(self):
        self.worker.accept(self.event("upload", file="报表.md"))
        self.drain()
        self.index()
        self.worker.accept(self.event("get", text="把报表文件发给我", ask=True))
        self.worker.process_next()
        self.transport.members.append("ou_other")
        self.drain()
        self.assertEqual(self.transport.uploaded, [])
        self.assertFalse(any(row.body["msg_type"] == "file" for row in self.transport.sent))
        with self.store.database.connect() as conn:
            receipt = conn.execute("SELECT status FROM feishu_deliveries WHERE source_id IS NOT NULL").fetchone()
            self.assertEqual(receipt["status"], "failed")

    def test_file_access_requires_current_room_membership_in_addition_to_project_role(self):
        self.store.set_membership(self.admin, self.project, self.other["id"], "member")
        self.worker.accept(self.event("upload", file="报表.md"))
        self.drain()
        self.index()
        self.assertEqual(len(self.store.list_sources(self.reader, self.project)), 1)
        self.assertEqual(self.store.list_sources(self.other, self.project), [])
        evidence, trace = self.app.state.qa.retriever.search(self.other, [self.project], "报表什么时候提交？")
        self.assertEqual(evidence, [])
        self.assertEqual(trace["lexical_ids"], [])
        self.assertEqual(trace["vector_ids"], [])
        # A verified member can read the already-ingested project file after joining.
        self.transport.members.append("ou_other")
        self.worker.accept(self.event("refresh", text="报表口径同步。"))
        self.drain()
        self.assertEqual(len(self.store.list_sources(self.other, self.project)), 1)

    def test_missing_download_scope_surfaces_as_failed_without_repeated_provider_calls(self):
        with patch.object(self.transport, "download", side_effect=PermissionError) as download:
            self.worker.accept(self.event("upload", file="报表.md"))
            self.drain()
        download.assert_called_once()
        self.worker.accept(self.event("get", text="把报表文件发给我", ask=True))
        self.drain()
        self.assertIn("处理失败", self.transport.sent[-1].body["content"])
        with self.store.database.connect() as conn:
            receipt = conn.execute("SELECT error FROM feishu_events WHERE error IS NOT NULL").fetchone()
            self.assertEqual(receipt["error"], "feishu_resource_permission_required")
