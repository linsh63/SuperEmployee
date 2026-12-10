"""Source readiness is derived from the real intake/index pipeline, never binding success."""

import json
from time import time
import unittest

from harness.backend import create_app
from tests import test_feishu_minutes as minutes
from tests import test_feishu_live_meetings as live


class MinutesSourceStateTests(unittest.TestCase):
    setUp = minutes.FeishuMinutesTests.setUp
    call = minutes.FeishuMinutesTests.call
    bind = minutes.FeishuMinutesTests.bind
    drain = minutes.FeishuMinutesTests.drain

    def states(self, actor=None):
        return self.call("GET", self.path + "/meeting-sources", actor or self.owner)

    def retry(self, actor=None, status=200):
        return self.call("POST", self.path + "/meeting-sources/meeting-1/retry", actor or self.owner, status)

    def container(self):
        with self.store.database.connect() as conn:
            return conn.execute("SELECT * FROM feishu_meeting_imports WHERE active=1").fetchone()["container_id"]

    def test_binding_raw_and_index_are_distinct_stages(self):
        self.bind()
        self.assertEqual(self.states()["meeting-1"]["status"], "processing")
        self.assertEqual(self.wire.requests, [], "Reading status cannot call Feishu")
        self.app.state.feishu_minutes.process_next()
        self.assertEqual(self.states()["meeting-1"]["status"], "processing")
        self.app.state.mixed.process_next()
        self.assertEqual(self.states()["meeting-1"]["status"], "indexing")
        while self.store.process_next():
            pass
        self.app.state.qa.retriever.index_next()
        self.assertEqual(self.states()["meeting-1"]["status"], "indexing", "Every fragment must be indexed")
        while self.app.state.qa.retriever.index_next():
            pass
        self.assertEqual(self.states()["meeting-1"]["status"], "ready")
        team, = self.call("GET", "/teams", self.owner)
        project = next(p for p in team["projects"] if p["id"] == self.project)
        self.assertEqual(project["meetingSourceStates"], self.states())

    def test_container_failure_and_empty_result_are_not_ready(self):
        self.bind(); self.app.state.feishu_minutes.process_next()
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE containers SET status='failed',error='source_file_unavailable'")
        self.assertEqual(self.states()["meeting-1"]["status"], "failed")
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE containers SET status='classified',error=NULL")
        self.assertEqual(self.states()["meeting-1"]["reason"], "meeting_no_evidence")

    def test_projection_failure_is_visible_and_retry_keeps_source_ids(self):
        self.bind(); self.app.state.feishu_minutes.process_next(); self.drain()
        with self.store.database.connect(write=True) as conn:
            source = conn.execute("SELECT id FROM sources WHERE project_id=? LIMIT 1", (self.project,)).fetchone()[0]
            conn.execute("UPDATE sources SET status='failed' WHERE id=?", (source,))
            conn.execute("UPDATE jobs SET status='failed',error='access_revoked' WHERE source_id=?", (source,))
            before = [r[0] for r in conn.execute("SELECT id FROM sources ORDER BY id")]
        self.assertEqual(self.states()["meeting-1"]["status"], "failed")
        self.retry(); self.drain()
        self.assertEqual(self.states()["meeting-1"]["status"], "ready")
        with self.store.database.connect() as conn:
            self.assertEqual(before, [r[0] for r in conn.execute("SELECT id FROM sources ORDER BY id")])

    def test_pending_artifact_and_restart_resume_same_import(self):
        self.bind(); self.wire.transcript = ""
        self.app.state.feishu_minutes.process_next()
        self.assertEqual(self.states()["meeting-1"], {"status":"waiting", "reason":"feishu_minutes_not_ready"})
        with self.store.database.connect(write=True) as conn:
            original = conn.execute("SELECT id FROM feishu_meeting_imports").fetchone()[0]
            conn.execute("UPDATE feishu_meeting_imports SET available_at=0")
        self.wire.transcript = minutes.LINE
        restarted = create_app(self.store.database.path.parent, embedder=minutes.Embeddings(),
                               qa_model=self.model, feishu_setup=self.app.state.feishu_minutes.setup)
        self.assertTrue(restarted.state.feishu_minutes.process_next())
        self.assertFalse(restarted.state.feishu_minutes.process_next())
        with self.store.database.connect() as conn:
            rows = conn.execute("SELECT id,status FROM feishu_meeting_imports").fetchall()
            self.assertEqual([(r[0],r[1]) for r in rows], [(original,"imported")])

    def test_readding_same_minutes_preserves_archive_and_citations(self):
        self.bind(); self.app.state.feishu_minutes.process_next(); self.drain()
        original = self.container()
        self.call("PUT", self.path + "/data-sources", self.owner, 204, {"data_sources":[]})
        self.bind(); self.app.state.feishu_minutes.process_next(); self.drain()
        self.assertEqual(self.container(), original)
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM containers").fetchone()[0], 1)

    def test_changed_transcript_keeps_old_archive_inactive(self):
        self.bind(); self.app.state.feishu_minutes.process_next(); self.drain()
        original = self.container()
        self.call("PUT", self.path + "/data-sources", self.owner, 204, {"data_sources":[]})
        self.wire.transcript = "618 项目改为六月二十二日验收。"
        self.bind(); self.app.state.feishu_minutes.process_next(); self.drain()
        self.assertNotEqual(self.container(), original)
        self.call("GET", f"/containers/{original}/raw", self.owner, 404)

    def test_rebinding_does_not_restore_raw_until_platform_verification(self):
        self.bind(); self.app.state.feishu_minutes.process_next(); self.drain()
        original=self.container()
        self.call("PUT",self.path+"/data-sources",self.owner,204,{"data_sources":[]})
        self.bind()
        self.call("GET",f"/containers/{original}/raw",self.reader,404)
        self.wire.metadata_code=99991672
        self.app.state.feishu_minutes.process_next()
        self.call("GET",f"/containers/{original}/raw",self.reader,404)

    def test_explicit_permission_denial_during_retry_suspends_old_archive(self):
        self.bind(); self.app.state.feishu_minutes.process_next(); self.drain()
        original=self.container()
        before=self.call("GET","/auth/access-revision",self.reader)["revision"]
        self.wire.metadata_code=99991672
        self.retry(status=403)
        self.call("GET",f"/containers/{original}/raw",self.reader,404)
        self.assertGreater(self.call("GET","/auth/access-revision",self.reader)["revision"],before)

    def test_late_failed_verification_cannot_suspend_a_new_rebinding(self):
        from harness.channels.feishu_minutes import MinutesError
        self.bind(); self.app.state.feishu_minutes.process_next(); self.drain()
        original=self.container()
        worker=self.app.state.feishu_minutes
        verify=worker.client.verify_access
        def stale_denial(*_):
            worker.client.verify_access=verify
            self.call("PUT",self.path+"/data-sources",self.owner,204,{"data_sources":[]})
            self.bind(); worker.process_next()
            raise MinutesError("feishu_minutes_permission_denied")
        worker.client.verify_access=stale_denial
        self.retry(status=403)
        self.call("GET",f"/containers/{original}/raw",self.reader)

    def test_failed_status_cannot_be_cleared_by_unrelated_updates(self):
        self.bind(); self.wire.metadata_code=99991672
        self.app.state.feishu_minutes.process_next()
        self.bind()
        self.assertFalse(self.app.state.feishu_minutes.process_next())

    def test_expired_import_is_bounded_and_other_team_lease_is_untouched(self):
        self.bind()
        other=self.call("POST","/teams",self.owner,201,{"name":"另一个团队"})
        project=self.call("POST",f"/teams/{other['id']}/projects",self.owner,201,{
            "name":"其他项目","bound_group_ids":["other-main"],"new_external_groups":[{
                "id":"other-main","platform":"internal","platformLabel":"站内",
                "groupName":"其他项目","isMultiProject":False}]})["id"]
        with self.store.database.connect(write=True) as conn:
            conn.execute("""INSERT INTO feishu_meeting_imports
                (id,project_id,source_id,url,minute_token,actor_id,available_at,status,attempts,lease_token)
                VALUES ('foreign',?,'source',?,?,?,0,'running',20,'other-lease')""",
                (project,minutes.URL,minutes.TOKEN,self.owner["id"]))
            conn.execute("UPDATE feishu_meeting_imports SET status='running',attempts=20,available_at=0 WHERE id!='foreign'")
        self.assertFalse(self.app.state.feishu_minutes.process_next())
        self.assertEqual(self.states()["meeting-1"]["reason"],"feishu_minutes_import_timeout")
        with self.store.database.connect() as conn:
            row=conn.execute("SELECT status,lease_token FROM feishu_meeting_imports WHERE id='foreign'").fetchone()
            self.assertEqual(tuple(row),("running","other-lease"))

    def test_retry_does_not_replace_an_active_lease(self):
        self.bind()
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE feishu_meeting_imports SET status='running',lease_token='in-flight',available_at=?",(time()+90,))
        self.retry()
        with self.store.database.connect() as conn:
            self.assertEqual(tuple(conn.execute("SELECT status,lease_token FROM feishu_meeting_imports").fetchone()),
                             ("running","in-flight"))

    def test_retry_after_unbind_is_rejected_without_creating_a_job(self):
        self.bind()
        self.call("PUT",self.path+"/data-sources",self.owner,204,{"data_sources":[]})
        self.retry(status=404)
        self.assertFalse(self.app.state.feishu_minutes.process_next())

    def test_shared_source_unbinding_keeps_other_project_ready(self):
        self.bind(); self.app.state.feishu_minutes.process_next(); self.drain()
        path=f"/teams/{self.team['id']}/projects"
        second=self.call("POST",path,self.owner,201,{
            "name":"交付","bound_group_ids":["delivery"],"new_external_groups":[{
                "id":"delivery","platform":"internal","platformLabel":"站内","groupName":"交付","isMultiProject":False}]})["id"]
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT INTO memberships VALUES (?,?,'member')",(self.owner["id"],second))
        second_path=f"{path}/{second}"
        self.call("PUT",second_path+"/data-sources",self.owner,204,{"data_sources":[{
            "id":"meeting-2","kind":"meeting","provider":"feishu_minutes","providerLabel":"飞书妙记","name":minutes.URL}]})
        self.app.state.feishu_minutes.process_next(); self.drain()
        self.call("PUT",self.path+"/data-sources",self.owner,204,{"data_sources":[]})
        self.assertEqual(self.states(),{})
        self.assertEqual(self.call("GET",second_path+"/meeting-sources",self.owner)["meeting-2"]["status"],"ready")

    def test_unbind_during_fetch_cannot_save_a_late_artifact(self):
        self.bind()
        worker = self.app.state.feishu_minutes
        read = worker.client.read
        def unbinding(*args):
            artifact = read(*args)
            self.call("PUT", self.path + "/data-sources", self.owner, 204, {"data_sources":[]})
            return artifact
        worker.client.read = unbinding
        worker.process_next()
        self.assertEqual(self.states(), {})
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM containers").fetchone()[0], 0)

    def test_unbinding_invalidates_browser_authority_and_preserves_history(self):
        self.bind(); self.app.state.feishu_minutes.process_next(); self.drain()
        original = self.container()
        before = self.call("GET", "/auth/access-revision", self.reader)["revision"]
        self.call("PUT", self.path + "/data-sources", self.owner, 204, {"data_sources":[]})
        self.assertGreater(self.call("GET", "/auth/access-revision", self.reader)["revision"], before)
        self.call("GET", f"/containers/{original}/raw", self.reader, 404)
        with self.store.database.connect() as conn:
            self.assertTrue(conn.execute("SELECT 1 FROM containers WHERE id=?", (original,)).fetchone())

    def test_unrelated_source_save_does_not_reset_a_failed_import(self):
        self.bind(); self.wire.metadata_code = 99991672
        self.app.state.feishu_minutes.process_next()
        self.assertEqual(self.states()["meeting-1"]["status"], "failed")
        self.bind()
        self.assertEqual(self.states()["meeting-1"]["status"], "failed")

    def test_retry_rechecks_platform_and_project_permissions(self):
        self.bind(); self.wire.metadata_code = 99991672; self.app.state.feishu_minutes.process_next()
        self.retry(status=403)
        self.wire.metadata_code = 0
        self.retry(actor=self.unshared, status=403)
        self.retry(); self.app.state.feishu_minutes.process_next(); self.drain()
        self.assertEqual(self.states()["meeting-1"]["status"], "ready")

    def test_retry_is_idempotent_and_cannot_requeue_running_import(self):
        self.bind()
        self.retry(); self.retry()
        self.app.state.feishu_minutes.process_next(); self.drain()
        original = self.container()
        self.retry()
        self.assertFalse(self.app.state.feishu_minutes.process_next())
        self.assertEqual(self.container(), original)

    def test_status_does_not_expose_another_readers_private_intake(self):
        self.bind(); self.app.state.feishu_minutes.process_next(); self.drain()
        self.assertEqual(self.states(self.unshared)["meeting-1"],
                         {"status":"unavailable","reason":"meeting_reader_unverified"})
        self.call("GET", self.path + "/meeting-sources", self.adjacent, 404)
        self.assertNotIn("container_id", json.dumps(self.states(self.reader)))


class LiveSourceStateTests(unittest.TestCase):
    setUp = live.LiveMeetingsTests.setUp
    account = live.LiveMeetingsTests.account
    request = live.LiveMeetingsTests.request
    binding = live.LiveMeetingsTests.binding
    payload = live.LiveMeetingsTests.payload
    invite = live.LiveMeetingsTests.invite
    captions = live.LiveMeetingsTests.captions
    end = live.LiveMeetingsTests.end

    def state(self):
        return self.request("GET", f"{self.project_path}/{self.project_id}/meeting-sources")["upcoming"]

    def test_live_states_do_not_claim_archiving_means_search_ready(self):
        self.binding()
        self.assertEqual(self.state()["status"], "waiting")
        self.worker.accept(self.invite())
        self.assertEqual(self.state()["status"], "joining")
        self.worker.process_next()
        self.assertEqual(self.state()["status"], "recording")
        self.worker.accept(self.captions("项目周五交接。")); self.worker.accept(self.end())
        self.assertEqual(self.state()["status"], "processing")
        self.now += 10; self.worker.process_next()
        self.assertEqual(self.state()["status"], "processing")
        self.app.state.mixed.process_next()
        self.assertEqual(self.state()["status"], "indexing")
        while self.store.process_next(): pass
        while self.app.state.qa.retriever.index_next(): pass
        self.assertEqual(self.state()["status"], "ready")

    def test_failed_join_is_visible_without_sending_another_join(self):
        self.binding(); self.transport.return_value = {"code":121027}
        self.worker.accept(self.invite()); self.worker.process_next()
        self.assertEqual(self.state(), {"status":"failed","reason":"meeting_ai_summary_required"})
        self.assertEqual(self.transport.call_count,1)

    def test_new_instance_does_not_reuse_old_instances_ready_status(self):
        self.binding(); self.worker.accept(self.invite()); self.worker.process_next()
        self.worker.accept(self.captions("项目周五交接。")); self.worker.accept(self.end())
        self.now += 10; self.worker.process_next()
        self.app.state.mixed.process_next()
        while self.store.process_next(): pass
        while self.app.state.qa.retriever.index_next(): pass
        self.assertEqual(self.state()["status"], "ready")
        self.now += 10
        self.worker.accept(self.invite(meeting=live.MEETING+1,event_id="next-instance"))
        self.assertEqual(self.state()["status"], "joining")
