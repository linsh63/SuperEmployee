from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fastapi.testclient import TestClient

from harness.backend import create_app


class Embeddings:
    name = "space-fixture"

    def embed(self, texts):
        return [[1.0] for _ in texts]


class SpaceTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(TemporaryDirectory())
        self.app = create_app(Path(root), embedder=Embeddings())
        self.client = self.enterContext(TestClient(self.app))
        self.store = self.app.state.store
        self.owner = self.account("owner")
        self.reader = self.account("reader")
        self.other = self.account("other")
        self.team = self.call("POST", "/teams", self.owner, 201, {"name": "营销"})
        self.call("POST", "/teams/join", self.reader, body={"invite_code": self.team["inviteCode"]})
        self.key = self.team["id"]
        self.common = self.team["sharedProjectId"]

    def account(self, name):
        email = f"{name}@example.com"
        self.store.create_user(email, "fixture-password")
        return self.store.login(email, "fixture-password")

    def call(self, method, path, token, expected=200, body=None):
        response = self.client.request(method, "/api/v1" + path, headers={"Authorization": f"Bearer {token}"}, json=body)
        self.assertEqual(response.status_code, expected, response.text)
        if not response.content:
            return None
        return response.json() if "application/json" in response.headers["content-type"] else response.text

    def create(self, title, text, *, tags=None, actor=None):
        return self.call("POST", "/space/documents", actor or self.owner, 201, {
            "team_id": self.key, "title": title, "content": text, "tags": tags or [], "personal_tags": [],
        })

    def drain(self):
        while self.store.process_next():
            pass
        while self.app.state.qa.retriever.index_next():
            pass

    def list(self, actor):
        return self.call("GET", f"/space/items?team_id={self.key}", actor)

    def search(self, query):
        return self.call("GET", f"/projects/{self.common}/search?q={query}", self.reader)

    def test_manual_document_activates_after_index_and_delete_revokes_old_sources(self):
        item = self.create("计划.md", "oldfact", tags=["通用"])
        self.assertEqual(item["ingestState"], "processing")
        self.assertEqual(self.list(self.reader), [])
        self.drain()
        visible = self.list(self.reader)[0]
        self.assertEqual(visible["content"], "oldfact")
        old_source = visible["sourceIds"][0]
        actor = self.store.authenticate(self.reader)
        retriever = self.app.state.qa.retriever
        path = f"/space/items/{item['id']}"
        with self.subTest("edit"):
            self.call("PUT", path, self.other, 404, {"title": "计划.md", "content": "unauthorized"})
            self.call("PUT", path, self.reader, body={"title": "计划.md", "content": "newfact"})
            self.assertEqual(self.call("GET", f"/space/items/{old_source}", self.reader)["content"], "oldfact")
            self.assertEqual(self.call("GET", path, self.reader)["sourceIds"], [])
            while self.store.process_next():
                pass
            self.assertEqual(self.list(self.owner)[0]["content"], "oldfact")
            self.assertEqual(self.search("newfact"), [])
            self.drain()
            self.assertEqual(self.list(self.reader)[0]["content"], "newfact")
            self.assertFalse(self.search("oldfact"))
            self.assertTrue(self.search("newfact"))
            evidence, _ = retriever.search(actor, [self.common], "newfact")
            self.assertEqual(len(evidence), 1)
            self.assertTrue(evidence[0]["text"].endswith("newfact"))
            self.call("GET", f"/sources/{old_source}/raw", self.reader, 404)
        self.call("PUT", path, self.owner, body={"title": "计划.md", "content": "superseded"})
        self.call("PUT", path, self.owner, body={"title": "计划.md", "content": "lastfact"})
        self.drain()
        self.assertFalse(self.search("superseded"))
        self.assertTrue(self.search("lastfact"))
        self.call("DELETE", path, self.owner, 204)
        self.assertEqual(self.list(self.reader), [])
        self.assertFalse(self.search("lastfact"))
        evidence, _ = retriever.search(actor, [self.common], "lastfact")
        self.assertEqual(evidence, [])

    def test_imports_are_read_only_and_personal_tags_are_private(self):
        old = self.call("POST", f"/projects/{self.common}/sources", self.owner, 202, {
            "filename": "旧会议.md", "content": "以前的协作记录。", "governed": True,
        })
        self.drain()
        item = self.list(self.reader)[0]
        self.assertEqual(item["id"], old["id"])
        self.assertFalse(item["editable"])
        path = f"/space/items/{item['id']}"
        self.call("GET", path + "/team", self.other, 404)
        self.call("PATCH", path + "/tags", self.reader, 204, {"personal_tags": ["跟进"]})
        self.assertEqual(self.list(self.reader)[0]["personalTags"], ["跟进"])
        self.assertEqual(self.list(self.owner)[0]["personalTags"], [])
        self.call("PATCH", path + "/rename", self.owner, 403, {"title": "改写外部事实"})
        self.call("PATCH", f"/space/tags/跟进?team_id={self.key}", self.reader, 204,
                  {"tag": "已读", "scope": "personal"})
        self.assertEqual(self.list(self.reader)[0]["personalTags"], ["已读"])

    def test_private_draft_and_upload_polling(self):
        draft = self.create("未命名.md", "", actor=self.reader)
        self.assertEqual(draft["content"], "")
        self.assertEqual(self.list(self.owner), [])
        self.call("GET", f"/space/items/{draft['id']}/team", self.owner, 404)
        upload = self.call("POST", "/space/upload", self.owner, 202, {
            "team_id": self.key, "file_name": "upload.txt", "content": "index me",
            "size_bytes": 8, "tags": ["通用"], "personal_tags": [],
        })
        path = f"/space/tasks/{upload['task_id']}"
        self.call("GET", path, self.other, 404)
        self.call("GET", path, self.owner, 202)
        self.drain()
        self.assertEqual(self.call("GET", path, self.owner)["ingestState"], "ready")

    def test_removing_scope_hides_current_and_pending_versions(self):
        item = self.create("共享材料.md", "before", tags=["通用"])
        self.drain()
        source = self.list(self.reader)[0]["sourceIds"][0]
        self.call("PUT", f"/space/items/{item['id']}", self.owner, body={
            "title": "共享材料.md", "content": "queuedchange",
        })
        self.call("PATCH", f"/space/items/{item['id']}/tags", self.owner, 204, {"tags": []})
        self.assertEqual(self.list(self.reader), [])
        self.call("GET", f"/sources/{source}/raw", self.reader, 404)
        self.drain()
        self.assertEqual(self.list(self.owner)[0]["content"], "queuedchange")
        self.assertEqual(self.search("queuedchange"), [])

    def test_member_can_adopt_edit_publish_and_delete_visible_work_document(self):
        old = self.call("POST", f"/projects/{self.common}/sources", self.owner, 202, {
            "filename": "旧协作文档.md", "content": "original",
        })
        self.drain()
        path = f"/space/items/{old['id']}"
        self.assertTrue(self.list(self.reader)[0]["editable"])
        self.call("PATCH", path + "/rename", self.reader, 204, {"title": "成员维护.md"})
        self.drain()
        self.assertEqual(self.list(self.owner)[0]["title"], "成员维护.md")
        self.call("DELETE", path, self.reader, 204)
        self.assertEqual(self.list(self.owner), [])
        draft = self.create("新员工指引.md", "collaboration", actor=self.reader)
        self.call("PATCH", f"/space/items/{draft['id']}/tags", self.reader, 204, {"tags": ["通用"]})
        self.drain()
        self.assertEqual(self.list(self.owner)[0]["content"], "collaboration")
        actor_id = self.store.authenticate(self.reader)["id"]
        with self.store.database.connect() as conn:
            audit = conn.execute("SELECT action, actor_id FROM space_edits WHERE item_id = ? ORDER BY occurred_at",
                                 (old["id"],)).fetchall()
        self.assertEqual([tuple(row) for row in audit], [("rename", actor_id), ("delete", actor_id)])

    def test_member_can_expand_visible_project_to_common_but_not_unjoined_project(self):
        def project(name, group):
            return self.call("POST", f"/teams/{self.key}/projects", self.owner, 201, {
                "name": name, "bound_group_ids": [group],
                "new_external_groups": [{"id": group, "platform": "feishu", "platformLabel": "飞书",
                                         "groupName": name, "isMultiProject": False}],
            })["id"]

        target = project("618专项", "collab-618")
        project("旁项目", "collab-adjacent")
        new_member = self.account("new-member")
        self.call("POST", "/teams/join", new_member, body={"invite_code": self.team["inviteCode"]})
        reader_id = self.store.authenticate(self.reader)["id"]
        with self.store.database.connect(write=True) as conn:
            # The fixture reader has already joined the dedicated group.
            conn.execute("INSERT INTO memberships VALUES (?, ?, 'member')", (reader_id, target))
            self.store.database.bump_revision(conn)
        item = self.create("协作方案.md", "collaborative plan", tags=["618专项"], actor=self.reader)
        self.drain()
        self.assertEqual(self.list(new_member), [])
        path = f"/space/items/{item['id']}/tags"
        self.call("PATCH", path, self.reader, 404, {"tags": ["618专项", "旁项目"]})
        self.call("PATCH", path, self.reader, 204, {"tags": ["618专项", "通用"]})
        self.drain()
        self.assertEqual(self.list(new_member)[0]["tags"], ["通用"])
