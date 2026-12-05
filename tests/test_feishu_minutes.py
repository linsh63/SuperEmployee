from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fastapi.testclient import TestClient

from harness.backend import create_app
from harness.backend.feishu_setup import FeishuSetup
from harness.channels import FeishuAdapter

from tests.test_mixed_ingestion import Embeddings, ModelStub, fragment


TOKEN = "obcnq3b9jl72l83w4f149w9c"
URL = f"https://demo.feishu.cn/minutes/{TOKEN}"
LINE = "618 项目最终验收日期为六月二十日。"
SECOND = "618 项目上线当天安排专项值班。"


class MinutesWire:
    def __init__(self):
        self.requests = []
        self.metadata_code = 0
        self.collaborators_code = 0
        self.owner_id = "ou_owner"
        self.transcript = f"{LINE}\n\n{SECOND}"

    def __call__(self, request):
        self.requests.append(request)
        if request.path.endswith("/members"):
            return {"code": self.collaborators_code, "data": {"items": [
                {"member_id": "ou_reader", "member_type": "openid", "perm": "view"},
                {"member_id": "ou_reader_adjacent", "member_type": "openid", "perm": "view"},
                {"member_id": "ou_unshared", "member_type": "openid", "perm": "view", "external_label": True},
            ]}}
        if request.path.endswith("/artifacts"):
            return {"code": 0, "data": {"summary": "飞书生成的纪要", "transcript": self.transcript}}
        if request.path.endswith("/" + TOKEN):
            return {"code": self.metadata_code, "data": {"minute": {
                "title": "618 项目会", "owner_id": self.owner_id, "create_time": "1796359200000", "url": URL,
            }}}
        raise AssertionError(request.path)


class FeishuMinutesTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(TemporaryDirectory())
        self.model = ModelStub()
        self.wire = MinutesWire()
        setup = FeishuSetup("", FeishuAdapter(workspace_id="tenant", application_id="app", transport=self.wire,
                                             verify_ingress=lambda *_: False))
        self.app = create_app(Path(root), embedder=Embeddings(), qa_model=self.model, feishu_setup=setup)
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)
        self.store = self.app.state.store
        self.owner, self.reader, self.unshared, self.adjacent = [
            self.store.create_user(f"{name}@example.com", "testing-password")
            for name in ("owner", "reader", "unshared", "adjacent")
        ]
        self.team = self.call("POST", "/teams", self.owner, 201, {"name": "电商"})
        setup.team_id = self.team["id"]
        for user in (self.reader, self.unshared, self.adjacent):
            self.call("POST", "/teams/join", user, body={"invite_code": self.team["inviteCode"]})
        self.path = f"/teams/{self.team['id']}/projects"
        self.project = self.call("POST", self.path, self.owner, 201, {
            "name": "618", "bound_group_ids": ["main"], "new_external_groups": [{
                "id": "main", "platform": "internal", "platformLabel": "站内", "groupName": "618", "isMultiProject": False,
            }],
        })["id"]
        self.path += f"/{self.project}"
        self.space = f"/space/items?team_id={self.team['id']}"
        with self.store.database.connect(write=True) as conn:
            for actor, open_id in ((self.owner, "ou_owner"), (self.reader, "ou_reader"),
                                   (self.unshared, "ou_unshared"), (self.adjacent, "ou_reader_adjacent")):
                conn.execute("INSERT INTO team_feishu_identities VALUES (?, ?, ?, ?, ?)",
                             (self.team["id"], actor["id"], "app", "tenant", open_id))
            for actor in (self.owner, self.reader, self.unshared):
                conn.execute("INSERT INTO memberships VALUES (?, ?, 'member')", (actor["id"], self.project))

    def call(self, method, path, actor, status=200, body=None):
        token = self.store.login(actor["email"], "testing-password")
        response = self.client.request(method, "/api/v1" + path, json=body,
                                       headers={"Authorization": "Bearer " + token})
        self.assertEqual(response.status_code, status, response.text)
        return response.json() if response.headers.get("Content-Type", "").startswith("application/json") else response.text

    def bind(self, url=URL, *, actor=None, status=204):
        return self.call("PUT", self.path + "/data-sources", actor or self.owner, status, {"data_sources": [{
            "id": "meeting-1", "kind": "meeting", "provider": "feishu_minutes", "providerLabel": "飞书妙记", "name": url,
        }]})

    def state(self):
        return self.call("GET", self.path + "/feishu-minutes/meeting-1", self.owner)

    def drain(self):
        self.model.script_attribution({
            "u1": [fragment(LINE, "fact", [self.project])], "u2": [fragment(SECOND, "fact", [self.project])],
        })
        while self.app.state.mixed.process_next():
            pass
        while self.store.process_next():
            pass
        while self.app.state.qa.retriever.index_next():
            pass

    def ask(self):
        question = "618 项目的验收日期是哪天？"

        def complete(task, payload):
            if task == "classify_request":
                return {"action": "work", "work_reason": "team_evidence"}
            if task == "contextualize_question":
                return {"action": "continue", "query": question}
            if task == "select_projects":
                return {"action": "select", "project_ids": [self.project], "scope_reference": "specific"}
            if task == "interpret":
                return {"intent": "current"}
            if task == "respond":
                evidence = next(item for item in payload["evidence"] if LINE in item["text"])
                return {"status": "answered", "answer": LINE, "citation_ids": [evidence["id"]]}
            raise AssertionError(task)

        self.model.complete.side_effect = complete
        return self.call("POST", "/chat/ask", self.reader, body={
            "team_id": self.team["id"], "session_id": "minutes-smoke", "content": question,
        })

    def test_binds_imports_and_revokes_space_and_search_access(self):
        self.bind(URL + "?from=share")
        self.call("PUT", self.path + "/data-sources", self.owner, 204, {"data_sources": [
            {"id": "meeting-1", "kind": "meeting", "provider": "feishu_minutes", "providerLabel": "飞书妙记",
             "name": "飞书妙记", "externalRefId": URL},
            {"id": "meeting-duplicate", "kind": "meeting", "provider": "feishu_minutes", "providerLabel": "飞书妙记",
             "name": URL.replace("demo.feishu.cn", "www.feishu.cn")},
        ]})
        self.assertEqual(self.wire.requests, [])
        self.assertEqual(self.state()["status"], "queued")
        self.assertTrue(self.app.state.feishu_minutes.process_next())
        self.assertFalse(self.app.state.feishu_minutes.process_next())
        raw_item, = self.call("GET", self.space, self.reader)
        self.assertIn(LINE, raw_item["content"])
        self.assertEqual((raw_item["ingestState"], raw_item["sourceIds"]), ("processing", []))
        self.drain()
        imported = self.state()
        self.assertEqual(imported["status"], "imported")
        self.assertEqual(len(self.wire.requests), 3)
        items = self.call("GET", self.space, self.reader)
        self.assertEqual(len(items), 1)
        item = items[0]
        self.assertEqual(item["id"], raw_item["id"])
        self.assertEqual((item["type"], item["authorName"]), ("meeting", "飞书妙记"))
        self.assertIn(LINE, item["content"])
        self.assertIn(SECOND, item["content"])
        self.assertIn(URL, item["content"])
        self.assertEqual(len(item["sourceIds"]), 2)
        qa = self.app.state.qa.retriever
        matches, _ = qa.search(self.reader, [self.project], "验收日期")
        self.assertTrue(any(LINE in evidence["text"] for evidence in matches))
        answer = self.ask()
        self.assertEqual((answer["status"], answer["answer"]), ("answered", LINE))
        citation, = answer["citations"]
        self.assertEqual(citation["display"]["title"], "618 项目会")
        self.assertIn(citation["snippet"], item["content"])
        self.assertIn(citation["source_id"], item["sourceIds"])
        for source in item["sourceIds"]:
            self.assertEqual(self.call("GET", f"/space/items/{source}", self.reader)["content"], item["content"])
        for actor in (self.unshared, self.adjacent):
            self.assertEqual(self.call("GET", self.space, actor), [])
            self.call("GET", f"/sources/{citation['source_id']}/raw", actor, 404)
            self.call("GET", f"/space/items/{item['id']}", actor, 404)
        self.assertEqual(qa.search(self.unshared, [self.project], "验收日期")[0], [])
        self.call("PUT", self.path + "/data-sources", self.owner, 204, {"data_sources": []})
        self.assertEqual(self.call("GET", self.space, self.reader), [])
        self.assertEqual(qa.search(self.reader, [self.project], "验收日期")[0], [])
        self.call("GET", f"/containers/{imported['container_id']}/raw", self.reader, 404)

    def test_same_minutes_can_be_imported_into_two_projects_with_separate_access(self):
        paths = f"/teams/{self.team['id']}/projects"
        second = self.call("POST", paths, self.owner, 201, {
            "name": "交付", "bound_group_ids": ["delivery"], "new_external_groups": [{
                "id": "delivery", "platform": "internal", "platformLabel": "站内",
                "groupName": "交付", "isMultiProject": False,
            }],
        })["id"]
        with self.store.database.connect(write=True) as conn:
            conn.executemany("INSERT INTO memberships VALUES (?, ?, 'member')", [
                (self.owner["id"], second), (self.adjacent["id"], second), (self.unshared["id"], second),
            ])
        second_path = f"{paths}/{second}/data-sources"
        self.bind()
        self.call("PUT", second_path, self.owner, 204, {"data_sources": [{
            "id": "meeting-2", "kind": "meeting", "provider": "feishu_minutes", "providerLabel": "飞书妙记",
            "name": "飞书妙记", "externalRefId": URL,
        }]})
        self.assertTrue(self.app.state.feishu_minutes.process_next())
        self.assertTrue(self.app.state.feishu_minutes.process_next())
        self.assertFalse(self.app.state.feishu_minutes.process_next())
        self.assertEqual(len(self.wire.requests), 6)
        self.drain()
        first_item, = self.call("GET", self.space, self.reader)
        second_item, = self.call("GET", self.space, self.adjacent)
        self.assertEqual((first_item["projectId"], second_item["projectId"]), (self.project, second))
        self.call("GET", f"/space/items/{first_item['id']}", self.adjacent, 404)
        self.call("GET", f"/space/items/{second_item['id']}", self.unshared, 404)
        self.call("PUT", self.path + "/data-sources", self.owner, 204, {"data_sources": []})
        self.assertEqual(self.call("GET", self.space, self.reader), [])
        remaining, = self.call("GET", self.space, self.adjacent)
        self.assertEqual(remaining["id"], second_item["id"])

    def test_rejects_non_feishu_url_and_unauthorized_binding(self):
        self.bind(f"https://demo.feishu.cn.example.com/minutes/{TOKEN}", status=422)
        self.assertEqual(self.wire.requests, [])
        self.bind(actor=self.reader, status=403)
        self.assertFalse(self.app.state.feishu_minutes.process_next())
        self.assertFalse(any(request.path.endswith("/artifacts") for request in self.wire.requests))
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM feishu_meeting_imports").fetchone()[0], 0)

    def test_waits_for_artifact_and_fails_closed_on_provider_denial(self):
        self.bind()
        self.wire.metadata_code = 2091003
        self.assertTrue(self.app.state.feishu_minutes.process_next())
        self.assertFalse(self.app.state.feishu_minutes.process_next())
        self.assertEqual(self.state()["status"], "queued")
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE feishu_meeting_imports SET available_at = 0")
        self.wire.metadata_code = 2091005
        self.assertTrue(self.app.state.feishu_minutes.process_next())
        self.assertEqual(self.state()["error"], "feishu_minutes_permission_denied")
        self.assertEqual(self.call("GET", self.space, self.owner), [])

    def test_app_read_permission_alone_does_not_authorize_team_importer(self):
        self.wire.owner_id = "ou_different"
        self.bind()
        self.assertTrue(self.app.state.feishu_minutes.process_next())
        self.assertEqual(self.state()["error"], "feishu_minutes_importer_not_verified")
        self.assertFalse(any(request.path.endswith("/artifacts") for request in self.wire.requests))
        self.assertEqual(self.call("GET", self.space, self.reader), [])

    def test_uses_only_verified_owner_when_feishu_denies_collaborator_listing(self):
        self.wire.collaborators_code = 1063004
        self.bind()
        self.assertTrue(self.app.state.feishu_minutes.process_next())
        self.assertEqual(self.state()["status"], "imported")
        self.drain()
        self.assertEqual(len(self.call("GET", self.space, self.owner)), 1)
        self.assertEqual(self.call("GET", self.space, self.reader), [])
        evidence, _ = self.app.state.qa.retriever.search(self.reader, [self.project], "验收日期")
        self.assertEqual(evidence, [])

    def test_cannot_use_owner_only_import_on_someone_elses_minutes(self):
        self.wire.collaborators_code = 1063004
        self.wire.owner_id = "ou_other_owner"
        self.bind()
        self.assertTrue(self.app.state.feishu_minutes.process_next())
        self.assertEqual(self.state()["error"], "feishu_minutes_acl_unverified")
        self.assertFalse(any(request.path.endswith("/artifacts") for request in self.wire.requests))

    def test_bound_meeting_indexes_original_utterance_without_model_attribution(self):
        self.wire.transcript = f"2026-12-04 22:11:13 CST|41s\n\nKeywords:\n值班\n\n发言人 00:00:04.160\n{LINE}\n{SECOND}\n"
        self.bind()
        self.assertTrue(self.app.state.feishu_minutes.process_next())
        self.assertTrue(self.app.state.mixed.process_next())
        self.model.complete_json.assert_not_called()
        while self.store.process_next():
            pass
        while self.app.state.qa.retriever.index_next():
            pass
        item, = self.call("GET", self.space, self.reader)
        self.assertIn("发言人 00:00:04.160", item["content"])
        self.assertEqual(len(item["sourceIds"]), 1)
        source = self.call("GET", f"/sources/{item['sourceIds'][0]}/raw", self.reader)
        self.assertEqual(source, f"{LINE}\n{SECOND}")
