from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fastapi.testclient import TestClient

from harness.backend import create_app


class TeamTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.app = create_app(Path(tmp.name))
        self.client = self.enterContext(TestClient(self.app))
        self.store = self.app.state.store

    def call(self, method, path, token=None, status=200, **kwargs):
        headers = {"Authorization": "Bearer " + token} if token else {}
        response = self.client.request(method, "/api/v1" + path, headers=headers, **kwargs)
        self.assertEqual(response.status_code, status, response.text)
        if response.headers.get("content-type", "").startswith("application/json"):
            return response.json()
        return response.text if response.content else None

    def account(self, name, *, admin=False):
        email = f"{name}@example.com"
        create = self.store.bootstrap_admin if admin else self.store.create_user
        user = create(email, "test-password")
        return user["id"], self.store.login(email, "test-password")

    def team(self, token, name="营销"):
        return self.call("POST", "/teams", token, 201, json={"name": name})

    def project(self, team, token, *, group="oc_main", shared=False, status=201):
        return self.call("POST", f"/teams/{team['id']}/projects", token, status, json={
            "name": "618", "bound_group_ids": [group],
            "new_external_groups": [{"id": group, "platform": "feishu", "platformLabel": "飞书",
                                     "groupName": "项目群", "isMultiProject": shared}],
        })

    def test_team_common_projects_and_member_admin_boundaries(self):
        _, root = self.account("root", admin=True)
        owner_id, owner = self.account("owner")
        new_id, new = self.account("new")
        _, another = self.account("another")
        legacy = self.call("POST", "/projects/shared/sources", root, 202,
                           json={"filename": "global.md", "content": "legacy"})
        team, different = self.team(owner), self.team(another, "另一个团队")
        self.assertNotEqual(team["sharedProjectId"], different["sharedProjectId"])
        common = self.call("POST", f"/projects/{team['sharedProjectId']}/sources", owner, 202,
                           json={"filename": "team.md", "content": "团队统一报销说明。"})
        while self.store.process_next():
            pass
        self.assertEqual(self.call("GET", f"/sources/{legacy['id']}/raw", root), "legacy")
        joined = self.call("POST", "/teams/join", new, json={"invite_code": team["inviteCode"]})
        self.assertEqual(joined["id"], team["id"])
        self.assertEqual(joined["inviteCode"], "")
        self.assertEqual({row["id"] for row in self.call("GET", "/projects", new)}, {team["sharedProjectId"]})
        self.assertEqual(self.call("GET", f"/sources/{common['id']}/raw", new), "团队统一报销说明。")
        self.call("GET", f"/sources/{legacy['id']}/raw", new, 404)
        self.call("GET", f"/projects/{different['sharedProjectId']}/sources", new, 404)
        self.call("POST", f"/projects/{team['sharedProjectId']}/sources", new, 403,
                  json={"filename": "common.md", "content": "pending"})
        self.call("POST", "/containers", new, 404, json={
            "filename": "common.md", "kind": "document", "content": "pending",
            "project_ids": [team["sharedProjectId"]],
        })
        self.project(team, new, status=403)
        project = self.project(team, owner)
        self.call("PUT", f"/projects/{project['id']}/members/{new_id}", root, 403, json={"role": "member"})
        self.call("GET", f"/projects/{project['id']}/sources", new, 404)
        self.call("PATCH", f"/teams/{team['id']}/members/{new_id}", owner, 204, json={"role": "admin"})
        self.assertEqual([row["id"] for row in self.call("GET", "/teams", new)[0]["projects"]], [project["id"]])
        self.call("GET", f"/projects/{project['id']}/sources", new, 404)
        self.call("DELETE", f"/teams/{team['id']}/members/{owner_id}", new, 403)
        self.call("DELETE", f"/teams/{team['id']}/members/{new_id}", owner, 204)
        self.assertEqual(self.call("GET", "/teams", new), [])
        self.call("GET", f"/projects/{team['sharedProjectId']}/sources", new, 404)

    def test_one_dedicated_group_and_collaboration_metadata(self):
        _, owner = self.account("owner")
        team = self.team(owner)
        self.project(team, owner, group="oc_shared", shared=True, status=422)
        project = self.project(team, owner)
        self.project(team, owner, status=409)
        path = f"/teams/{team['id']}/projects/{project['id']}"
        self.call("PUT", path + "/data-sources", owner, 204, json={
            "new_external_groups": [{"id": "collab", "platform": "feishu", "platformLabel": "飞书",
                                     "groupName": "协作群", "isMultiProject": True}],
            "data_sources": [{"id": "record", "kind": "group_chat", "provider": "feishu",
                              "providerLabel": "飞书", "name": "协作群", "externalRefId": "collab"}],
        })
        persisted = self.call("GET", "/teams", owner)[0]
        self.assertEqual(persisted["projects"][0]["dataSources"][0]["externalRefId"], "collab")
        self.assertTrue(next(row for row in persisted["externalGroups"] if row["id"] == "collab")["isMultiProject"])
        self.call("DELETE", path, owner, 204)
        self.call("GET", f"/projects/{project['id']}/sources", owner, 404)
