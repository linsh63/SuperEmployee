import base64
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from harness.backend import create_app


PREFIX = "/api/v1"
PASSWORD = "test-password-only"


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.app = create_app(self.root, rate_limit=60)
        self.app.state.store.bootstrap_admin("admin@example.com", PASSWORD)
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)
        self.admin = self.login("admin@example.com")

    def login(self, email):
        reply = self.client.post(f"{PREFIX}/auth/login", json={"email": email, "password": PASSWORD})
        self.assertEqual(reply.status_code, 200, reply.text)
        return {"Authorization": "Bearer " + reply.json()["access_token"]}

    def member(self):
        reply = self.client.post(f"{PREFIX}/auth/register", json={
            "email": "member@example.com", "password": PASSWORD,
        })
        self.assertEqual(reply.status_code, 201, reply.text)
        return reply.json()["id"], self.login("member@example.com")

    def project(self, name):
        reply = self.client.post(f"{PREFIX}/projects", headers=self.admin, json={"name": name})
        self.assertEqual(reply.status_code, 201, reply.text)
        return reply.json()["id"]

    def grant(self, project, user, headers=None):
        reply = self.client.put(
            f"{PREFIX}/projects/{project}/members/{user}", headers=headers or self.admin,
            json={"role": "member"},
        )
        self.assertEqual(reply.status_code, 200, reply.text)

    def upload(self, project, filename, body, headers=None, **kwargs):
        reply = self.client.post(
            f"{PREFIX}/projects/{project}/sources", headers=headers or self.admin,
            json={"filename": filename, "content": body, **kwargs},
        )
        self.assertEqual(reply.status_code, 202, reply.text)
        return reply.json()

    def test_independent_sessions_and_registration_does_not_grant_access(self):
        _, first = self.member()
        second = self.login("member@example.com")
        self.assertNotEqual(first, second)
        self.assertEqual(self.client.get(f"{PREFIX}/auth/me").status_code, 401)
        self.assertEqual(self.client.get(f"{PREFIX}/projects", headers=first).json(), [])
        self.assertEqual(self.client.post(f"{PREFIX}/projects", headers=first, json={"name": "B"}).status_code, 403)
        self.assertEqual(self.client.post(f"{PREFIX}/auth/logout", headers=first).status_code, 204)
        self.assertEqual(self.client.get(f"{PREFIX}/auth/me", headers=first).status_code, 401)
        self.assertEqual(self.client.get(f"{PREFIX}/auth/me", headers=second).status_code, 200)

    def test_import_retrieve_and_search_enforce_project_and_document_access(self):
        user, member = self.member()
        project_a = self.project("A")
        project_b = self.project("B")
        self.grant(project_a, user)
        first = self.upload(project_a, "plan.md", "# alpha policy\n![diagram](diagram.png)", attachments=[
            {"name": "diagram.png", "content_base64": base64.b64encode(b"test bytes").decode()}
        ])
        second = self.upload(project_b, "plan.json", '{"text": "beta policy"}')
        restricted = self.upload(project_a, "owners.txt", "owner policy", visibility="owners")
        self.assertEqual(self.client.get(f"{PREFIX}/sources/{first['id']}/raw", headers=member).status_code, 409)
        self.assertTrue(self.app.state.store.process_next())
        self.assertTrue(self.app.state.store.process_next())
        self.assertTrue(self.app.state.store.process_next())
        self.assertFalse(self.app.state.store.process_next())

        path = f"{PREFIX}/sources/{first['id']}"
        read = self.client.get(f"{path}/raw", headers=member)
        self.assertEqual(read.status_code, 200)
        self.assertIn("alpha", read.text)
        identity = self.client.get(path, headers=member).json()
        document_id = identity["attachments"][0]["id"]
        attachment = self.client.get(f"{path}/attachments/{document_id}", headers=member)
        self.assertEqual(attachment.content, b"test bytes")
        self.assertIn("attachment", attachment.headers["content-disposition"])
        for source in (second, restricted):
            self.assertEqual(self.client.get(f"{PREFIX}/sources/{source['id']}/raw", headers=member).status_code, 404)
            self.assertEqual(self.client.get(f"{PREFIX}/jobs/{source['job_id']}", headers=member).status_code, 404)
        forbidden = self.client.put(
            f"{PREFIX}/projects/{project_b}/members/{user}", headers=member, json={"role": "owner"}
        )
        self.assertEqual((forbidden.status_code, forbidden.json()["code"]), (404, "not_found"))
        results = self.client.get(f"{PREFIX}/projects/{project_a}/search", headers=member, params={"q": "policy"})
        self.assertEqual(results.status_code, 200, results.text)
        self.assertEqual([record["id"] for record in results.json()], [first["id"]])
        self.assertIn("x-request-id", results.headers)
        self.assertIn("fts;dur=", results.headers["server-timing"])

    def test_revocation_invalidates_a_second_process_cache_and_a_queued_import(self):
        user, member = self.member()
        project = self.project("A")
        self.grant(project, user)
        queued = self.upload(project, "notes.txt", "pending notes", headers=member)
        with TestClient(create_app(self.root)) as second:
            self.assertIn(project, [r["id"] for r in second.get(f"{PREFIX}/projects", headers=member).json()])
            reply = self.client.delete(f"{PREFIX}/projects/{project}/members/{user}", headers=self.admin)
            self.assertEqual(reply.status_code, 204)
            self.assertEqual(second.get(f"{PREFIX}/projects", headers=member).json(), [])
        self.assertTrue(self.app.state.store.process_next())
        reply = self.client.get(f"{PREFIX}/jobs/{queued['job_id']}", headers=self.admin)
        self.assertEqual(reply.json()["status"], "failed")
        self.assertEqual(reply.json()["error"], "access_revoked")
        self.grant(project, user)
        repeat = self.upload(project, "notes.txt", "pending notes", headers=member)
        self.assertEqual(repeat, {**queued, "status": "queued"})
        self.assertTrue(self.app.state.store.process_next())
        self.assertEqual(self.client.get(
            f"{PREFIX}/sources/{queued['id']}/raw", headers=member
        ).text, "pending notes")

    def test_retry_import_is_idempotent_and_expired_lease_is_recovered(self):
        project = self.project("A")
        source = self.upload(project, "note.txt", "restorable text")
        self.assertEqual(self.upload(project, "note.txt", "restorable text")["id"], source["id"])
        store = self.app.state.store
        first = store.jobs.claim()
        self.assertEqual(first["id"], source["job_id"])
        with store.database.connect() as connection:
            connection.execute("UPDATE jobs SET lease_until = 0 WHERE id = ?", (first["id"],))
        self.assertTrue(store.process_next())
        self.assertFalse(store.process_next())
        job = self.client.get(f"{PREFIX}/jobs/{first['id']}", headers=self.admin).json()
        self.assertEqual(job["status"], "succeeded")
        self.assertEqual(job["attempts"], 2)

    def test_shared_sources_are_available_to_team_members_and_health_tracks_worker(self):
        user, member = self.member()
        project = self.project("A")
        shared = self.upload("shared", "rules.txt", "shared policy")
        self.assertEqual(self.client.get(f"/healthz").json()["worker"], "idle_or_offline")
        self.app.state.store.process_next()
        self.assertEqual(self.client.get(f"/healthz").json()["worker"], "ready")
        path = f"{PREFIX}/sources/{shared['id']}/raw"
        self.assertEqual(self.client.get(path, headers=member).status_code, 404)
        self.grant(project, user)
        self.assertEqual(self.client.get(path, headers=member).status_code, 200)
        response = self.client.get(
            f"{PREFIX}/projects/{project}/search", headers=member, params={"q": "policy"}
        )
        self.assertEqual([record["id"] for record in response.json()], [shared["id"]])

    def test_invalid_json_job_fails_without_publishing_a_search_record(self):
        project = self.project("A")
        source = self.upload(project, "bad.json", '{"text": "policy"')
        self.assertTrue(self.app.state.store.process_next())
        job = self.client.get(f"{PREFIX}/jobs/{source['job_id']}", headers=self.admin).json()
        self.assertEqual((job["status"], job["error"]), ("failed", "source_parse_failed"))
        response = self.client.get(f"{PREFIX}/projects/{project}/search", headers=self.admin, params={"q": "policy"})
        self.assertEqual(response.json(), [])

    def test_repeated_failed_logins_are_rate_limited(self):
        with (
            TestClient(create_app(self.root, rate_limit=1)) as client,
            patch("harness.backend.runtime.monotonic", return_value=120),
        ):
            credentials = {"email": "member@example.com", "password": PASSWORD}
            self.assertEqual(client.post(f"{PREFIX}/auth/login", json=credentials).status_code, 401)
            self.assertEqual(client.post(f"{PREFIX}/auth/login", json=credentials).status_code, 429)
