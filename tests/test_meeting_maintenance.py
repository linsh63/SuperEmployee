"""Durable external lifecycle and verified cross-channel identity, without live Feishu."""

import json
from time import time
import unittest

from harness.backend.feishu_setup import FeishuSetup
from harness.backend.teams import TeamService
from harness.channels import FeishuAdapter
from tests import test_feishu_minutes as minutes
from tests import test_feishu_live_meetings as live


class MutableWire(minutes.MinutesWire):
    def __init__(self):
        super().__init__()
        self.readers=["ou_reader","ou_reader_adjacent"]
        self.offline=False
        self.calendar_role="reader"
        self.event_status="confirmed"
        self.start=int(time())
        self.end=self.start+3600
        self.title="项目周会"
        self.recording_url=minutes.URL
        self.event_code=0
        self.artifact_code=0
        self.number=live.NUMBER

    def __call__(self,request):
        if self.offline:raise OSError("controlled offline")
        if "/calendar/v4/" in request.path:
            self.requests.append(request)
            if request.path.endswith("/events/instance_view"):
                return {"code":0,"data":{"items":[self.event()]}}
            if "/events/" in request.path:return {"code":self.event_code,"data":{"event":self.event()}}
            return {"code":0,"data":{"calendar_id":"shared","type":"shared","role":self.calendar_role}}
        if request.path.endswith("/recording"):
            self.requests.append(request)
            return {"code":0,"data":{"recording":{"url":self.recording_url}}}
        if request.path.endswith("/artifacts") and self.artifact_code:
            self.requests.append(request)
            return {"code":self.artifact_code}
        if request.path.endswith("/members"):
            self.requests.append(request)
            return {"code":self.collaborators_code,"data":{"items":[
                {"member_id":key,"member_type":"openid","perm":"view"} for key in self.readers]}}
        return super().__call__(request)

    def event(self):
        return {"event_id":"event-1","summary":self.title,"status":self.event_status,
                "start_time":{"timestamp":str(self.start)},"end_time":{"timestamp":str(self.end)},
                "vchat":{"vc_type":"vc","meeting_url":f"https://vc.feishu.cn/j/{self.number}"}}


class MinutesMaintenanceTests(unittest.TestCase):
    call=minutes.FeishuMinutesTests.call
    bind=minutes.FeishuMinutesTests.bind
    drain=minutes.FeishuMinutesTests.drain
    def setUp(self):
        minutes.FeishuMinutesTests.setUp(self)
        self.wire=MutableWire()
        self.worker=self.app.state.feishu_minutes
        self.worker.client.transport=self.wire
        self.worker.setup.adapter.transport=self.wire
        self.worker.setup.calendar.transport=self.wire
        self.bind();self.worker.process_next();self.drain()
        with self.store.database.connect() as conn:
            self.import_id,self.container=conn.execute("SELECT id,container_id FROM feishu_meeting_imports WHERE active=1").fetchone()

    def check(self):
        method=getattr(self.worker,"reconcile_next",None)
        self.assertTrue(callable(method),"Completed minutes need a durable periodic verifier")
        return method(force=True)

    def test_completed_acl_revocation_reaches_raw_space_search_and_revision(self):
        before=self.call("GET","/auth/access-revision",self.reader)["revision"]
        self.wire.readers=[];self.check()
        self.call("GET",f"/containers/{self.container}/raw",self.reader,404)
        self.assertEqual(self.call("GET",self.space,self.reader),[])
        self.assertEqual(self.app.state.qa.retriever.search(self.reader,[self.project],"验收日期")[0],[])
        self.assertGreater(self.call("GET","/auth/access-revision",self.reader)["revision"],before)

    def test_restored_reader_returns_without_widening_the_original_grant(self):
        self.wire.readers=[];self.check()
        self.wire.readers=["ou_reader","ou_unshared"];self.check()
        self.call("GET",f"/containers/{self.container}/raw",self.reader)
        self.call("GET",f"/containers/{self.container}/raw",self.unshared,404)

    def test_platform_denial_suspends_and_verified_recovery_reuses_original(self):
        self.wire.metadata_code=99991672;self.check()
        self.call("GET",f"/containers/{self.container}/raw",self.owner,404)
        self.wire.metadata_code=0;self.check()
        self.call("GET",f"/containers/{self.container}/raw",self.reader)
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM containers").fetchone()[0],1)

    def test_offline_observation_cannot_restore_a_known_denial(self):
        self.wire.metadata_code=99991672;self.check()
        self.wire.offline=True;self.check()
        self.call("GET",f"/containers/{self.container}/raw",self.owner,404)

    def test_confirmed_acl_removal_applies_even_when_transcript_is_not_ready(self):
        self.wire.readers=[];self.wire.transcript="";self.check()
        self.call("GET",f"/containers/{self.container}/raw",self.reader,404)

    def test_incomplete_artifact_cannot_restore_a_known_denial(self):
        self.wire.metadata_code=99991672;self.check()
        self.wire.metadata_code=0;self.wire.transcript="";self.check()
        self.call("GET",f"/containers/{self.container}/raw",self.reader,404)

    def test_artifact_permission_denial_invalidates_browser_authority(self):
        before=self.call("GET","/auth/access-revision",self.reader)["revision"]
        self.wire.artifact_code=99991672;self.check()
        self.call("GET",f"/containers/{self.container}/raw",self.reader,404)
        self.assertGreater(self.call("GET","/auth/access-revision",self.reader)["revision"],before)

    def test_body_update_keeps_old_snapshot_revoked_and_indexes_new_snapshot(self):
        self.wire.transcript="618 验收改为六月二十二日。";self.check();self.drain()
        self.call("GET",f"/containers/{self.container}/raw",self.reader,404)
        item,=self.call("GET",self.space,self.reader)
        self.assertIn("六月二十二日",item["content"])
        self.assertNotEqual(item["id"],self.container)

    def test_repeated_healthy_checks_do_not_churn_permissions_or_duplicate_sources(self):
        self.check()
        before=self.call("GET","/auth/access-revision",self.reader)["revision"]
        for _ in range(3):self.check()
        self.assertEqual(self.call("GET","/auth/access-revision",self.reader)["revision"],before)
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM containers").fetchone()[0],1)

    def test_explicit_retry_can_recover_a_periodically_suspended_archive(self):
        self.wire.metadata_code=99991672;self.check();self.wire.metadata_code=0
        self.call("POST",self.path+"/meeting-sources/meeting-1/retry",self.owner)
        self.call("GET",f"/containers/{self.container}/raw",self.reader)

    def test_verified_rebinding_can_recover_a_periodically_suspended_archive(self):
        self.wire.metadata_code=99991672;self.check();self.wire.metadata_code=0
        self.call("PUT",self.path+"/data-sources",self.owner,204,{"data_sources":[]})
        self.bind();self.worker.process_next()
        self.call("GET",f"/containers/{self.container}/raw",self.reader)

    def test_background_verification_does_not_retry_unrelated_parser_failures(self):
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE sources SET status='failed' WHERE project_id=?",(self.project,))
            conn.execute("UPDATE jobs SET status='failed',error='source_parse_failed'")
        self.check()
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute("SELECT DISTINCT status FROM jobs").fetchone()[0],"failed")

    def test_new_body_invalidates_cached_answers_without_widening_readers(self):
        before=self.call("GET","/auth/access-revision",self.reader)["revision"]
        self.wire.readers.append("ou_unshared");self.wire.transcript="六月二十二日再验收。"
        self.check();self.drain();self.check()
        self.assertGreater(self.call("GET","/auth/access-revision",self.reader)["revision"],before)
        self.assertEqual(self.call("GET",self.space,self.unshared),[])

    def test_late_success_cannot_restore_an_unbound_source(self):
        original=self.worker.client.read
        def read_then_unbind(*args,**kwargs):
            artifact=original(*args,**kwargs)
            self.call("PUT",self.path+"/data-sources",self.owner,204,{"data_sources":[]})
            return artifact
        self.worker.client.read=read_then_unbind
        self.check()
        self.call("GET",f"/containers/{self.container}/raw",self.reader,404)

    def test_lease_survives_restarting_the_application(self):
        from harness.backend import create_app
        restarted=create_app(self.store.database.path.parent,qa_model=self.model,embedder=minutes.Embeddings(),feishu_setup=self.worker.setup)
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE feishu_minutes_checks SET lease_token='another-worker',lease_until=?",(time()+60,))
        self.assertFalse(restarted.state.feishu_minutes.reconcile_next(force=True))
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE feishu_minutes_checks SET lease_until=0")
        self.assertTrue(restarted.state.feishu_minutes.reconcile_next(force=True))

    def test_older_background_snapshot_cannot_override_a_new_explicit_acl_check(self):
        save=self.worker._save
        def save_after_newer_check(*args,**kwargs):
            self.worker._save=save
            self.wire.readers=[]
            self.worker.retry(self.owner,self.team["id"],self.project,"meeting-1")
            return save(*args,**kwargs)
        self.worker._save=save_after_newer_check
        self.check()
        self.call("GET",f"/containers/{self.container}/raw",self.reader,404)


class CalendarMaintenanceTests(unittest.TestCase):
    setUp=live.LiveMeetingsTests.setUp
    account=live.LiveMeetingsTests.account
    request=live.LiveMeetingsTests.request
    binding=live.LiveMeetingsTests.binding
    payload=live.LiveMeetingsTests.payload
    invite=live.LiveMeetingsTests.invite
    captions=live.LiveMeetingsTests.captions
    enterprise=live.LiveMeetingsTests.enterprise
    end=live.LiveMeetingsTests.end

    def calendar(self):
        self.now=int(time())
        self.wire=MutableWire()
        setup=FeishuSetup(self.team_id,FeishuAdapter(workspace_id=live.TENANT,application_id=live.APP,
            transport=self.wire,verify_ingress=lambda *_:False),calendar_ids=("shared",))
        self.teams=TeamService(self.store,setup)
        self.manager=getattr(self.teams,"meeting_calendar",None)
        self.assertIsNotNone(self.manager,"Calendar observations must drive persisted bound-session state")
        self.binding()
        self.teams.feishu_calendar_meetings(self.owner,self.team_id)
        with self.store.database.connect() as conn:
            self.assertTrue(conn.execute("SELECT 1 FROM feishu_calendar_events").fetchone())
        self.worker.auto_join_bound_meetings=True

    def test_cancel_after_queue_prevents_join_without_deleting_binding(self):
        self.calendar();self.assertTrue(self.worker.accept(self.enterprise()))
        self.wire.event_status="cancelled";self.manager.reconcile(force=True)
        self.worker.process_next()
        self.transport.assert_not_called()
        with self.store.database.connect() as conn:
            self.assertTrue(conn.execute("SELECT 1 FROM team_feishu_meeting_bindings WHERE project_id=?",(self.project_id,)).fetchone())

    def test_reschedule_blocks_old_start_but_accepts_fresh_instance(self):
        self.calendar();self.assertTrue(self.worker.accept(self.enterprise()))
        self.wire.start+=86400;self.wire.end+=86400;self.manager.reconcile(force=True)
        self.worker.process_next();self.transport.assert_not_called()
        self.assertFalse(self.worker.accept(self.enterprise(meeting=live.MEETING+1)))
        self.now=self.wire.start
        self.assertTrue(self.worker.accept(self.enterprise(meeting=live.MEETING+2)))

    def test_calendar_access_revocation_blocks_new_join_and_recovers_after_verification(self):
        self.calendar();self.wire.calendar_role="free_busy_reader";self.manager.reconcile(force=True)
        self.assertFalse(self.worker.accept(self.enterprise()))
        self.wire.calendar_role="reader";self.manager.reconcile(force=True)
        self.assertTrue(self.worker.accept(self.enterprise(meeting=live.MEETING+1)))

    def test_empty_future_window_is_not_evidence_of_cancellation(self):
        self.calendar();self.wire.start+=60*86400;self.wire.end+=60*86400
        self.manager.reconcile(force=True)
        with self.store.database.connect() as conn:
            status=conn.execute("SELECT status FROM feishu_calendar_events").fetchone()[0]
            self.assertEqual(status,"active")

    def test_cancelled_current_instance_does_not_cancel_the_next_recurring_instance(self):
        self.calendar();self.wire.event_status="cancelled";self.manager.reconcile(force=True)
        self.assertFalse(self.worker.accept(self.enterprise()))
        # The provider confirms the same source's next occurrence with a new time.
        self.wire.event_status="confirmed";self.wire.start+=86400;self.wire.end+=86400
        self.manager.reconcile(force=True);self.now=self.wire.start
        self.assertTrue(self.worker.accept(self.enterprise(meeting=live.MEETING+1)))

    def test_rename_updates_metadata_without_canceling_queued_admission(self):
        self.calendar();self.assertTrue(self.worker.accept(self.enterprise()))
        self.wire.title="新项目周会";self.manager.reconcile(force=True)
        self.worker.process_next();self.transport.assert_called_once()

    def test_offline_and_malformed_metadata_do_not_invent_cancellation(self):
        self.calendar();self.wire.offline=True;self.manager.reconcile(force=True)
        self.manager.setup.calendar.transport=lambda request:{"code":0,"data":{}}
        self.manager.reconcile(force=True)
        self.assertTrue(self.worker.accept(self.enterprise()))

    def test_old_directory_snapshot_cannot_overwrite_a_new_cancellation(self):
        self.calendar();original=self.wire.event();started=time()-10
        self.wire.event_status="cancelled";self.manager.reconcile(force=True)
        self.manager.observe([{"_calendar":"shared","_event":"event-1","_raw":original}],started)
        self.assertFalse(self.worker.accept(self.enterprise()))

    def test_cancel_event_without_title_or_meeting_url_still_stops_pending_join(self):
        self.calendar();self.worker.accept(self.enterprise())
        self.wire.event=lambda:{"event_id":"event-1","status":"cancelled"}
        self.manager.reconcile(force=True);self.worker.process_next()
        self.transport.assert_not_called()

    def test_cancelled_live_capture_rejects_late_captions_and_preserves_old_captions(self):
        self.calendar();self.worker.poll_invites=False
        self.worker.accept(self.invite());self.worker.process_next()
        self.worker.accept(self.captions("已合法收录的发言。"))
        self.wire.event_status="cancelled";self.manager.reconcile(force=True)
        self.assertFalse(self.worker.accept(self.captions("取消后的迟到发言。",sentence="late",event_id="late")))
        with self.store.database.connect() as conn:
            self.assertEqual([r[0] for r in conn.execute("SELECT text FROM feishu_live_captions")],["已合法收录的发言。"])

    def test_replacing_video_meeting_number_requires_explicit_project_rebinding(self):
        self.calendar();self.wire.number="987654321";self.manager.reconcile(force=True)
        self.assertFalse(self.worker.accept(self.enterprise()))
        event=self.enterprise(meeting=live.MEETING+1)
        event["event"]["meeting"]["meeting_no"]=self.wire.number
        self.assertFalse(self.worker.accept(event),"A replacement conference cannot inherit the old project's binding")


class CrossChannelTests(unittest.TestCase):
    setUp=live.LiveMeetingsTests.setUp
    account=live.LiveMeetingsTests.account
    request=live.LiveMeetingsTests.request
    binding=live.LiveMeetingsTests.binding
    payload=live.LiveMeetingsTests.payload
    invite=live.LiveMeetingsTests.invite
    captions=live.LiveMeetingsTests.captions
    end=live.LiveMeetingsTests.end

    def archives(self):
        from fastapi.testclient import TestClient
        from harness.backend import create_app
        self.wire=MutableWire();self.wire.owner_id=live.HOST
        setup=FeishuSetup(self.team_id,FeishuAdapter(application_id=live.APP,workspace_id=live.TENANT,
            transport=self.wire,verify_ingress=lambda *_:False))
        self.app=create_app(self.store.database.path.parent,qa_model=self.model,embedder=minutes.Embeddings(),feishu_setup=setup)
        self.client=TestClient(self.app);self.addCleanup(self.client.close)
        self.binding()
        self.request("PUT",self.source_path,204,{"data_sources":[
            {"id":"live-source","kind":"meeting","provider":"feishu_meeting","providerLabel":"飞书会议","name":"项目周会","externalRefId":live.NUMBER},
            {"id":"minute-source","kind":"meeting","provider":"feishu_minutes","providerLabel":"飞书妙记","name":minutes.URL}]})
        self.app.state.feishu_minutes.process_next()
        self.worker.accept(self.invite());self.worker.process_next()
        for index,line in enumerate((minutes.LINE,minutes.SECOND)):
            body=self.captions(line,sentence=f"s{index}",event_id=f"c{index}")
            body["event"]["meeting_activity_items"][0]["transcript_received_items"][0]["speaker"]["name"]=""
            self.worker.accept(body)
        self.worker.accept(self.end());self.now+=10;self.worker.process_next()
        while self.app.state.mixed.process_next():pass
        while self.store.process_next():pass
        while self.app.state.qa.retriever.index_next():pass
        self.teams=TeamService(self.store,setup,self.app.state.feishu_minutes)
        self.manager=getattr(self.teams,"meeting_artifacts",None)
        self.assertIsNotNone(self.manager,"Recording identity should connect a meeting to its Minutes")

    def items(self):return self.request("GET",f"/space/items?team_id={self.team_id}")

    def test_verified_identical_artifacts_show_once_keep_old_citations_and_search_once(self):
        self.archives();before=self.items();self.assertEqual(len(before),2)
        old=next(item for item in before if item["authorName"]=="飞书会议")
        self.manager.reconcile(force=True)
        after=self.items();self.assertEqual(len(after),1)
        self.assertEqual(after[0]["authorName"],"飞书妙记")
        self.request("GET",f"/space/items/{old['id']}")
        for source in old["sourceIds"]:
            response=self.client.get(f"/api/v1/sources/{source}/raw",headers=self.owner_headers)
            self.assertEqual(response.status_code,200)
        matches,_=self.app.state.qa.retriever.search(self.owner,[self.project_id],"618 验收日期",limit=8)
        self.assertEqual(len(matches),2)

    def test_same_text_without_provider_identity_is_not_merged(self):
        self.archives();self.wire.recording_url="https://demo.feishu.cn/minutes/obcnanotherrecording"
        self.manager.reconcile(force=True);self.assertEqual(len(self.items()),2)
    def test_unbinding_canonical_minutes_reveals_the_still_authorized_live_archive(self):
        self.archives();self.manager.reconcile(force=True);self.assertEqual(len(self.items()),1)
        self.request("PUT",self.source_path,204,{"data_sources":[
            {"id":"live-source","kind":"meeting","provider":"feishu_meeting","providerLabel":"飞书会议","name":"项目周会","externalRefId":live.NUMBER}]})
        item,=self.items();self.assertEqual(item["authorName"],"飞书会议")

    def test_different_original_content_is_linked_but_never_hidden(self):
        self.archives()
        with self.store.database.connect(write=True) as conn:
            job=conn.execute("SELECT container_id FROM feishu_meeting_imports WHERE active=1").fetchone()
            original=json.loads(self.store.blobs.path(conn.execute("SELECT digest FROM containers WHERE id=?",(job[0],)).fetchone()[0]).read_text())
            original["minutes"][0]["text"]="另一个确认结论，不能丢失。"
            digest=self.store.blobs.put(json.dumps(original,ensure_ascii=False).encode())
            conn.execute("UPDATE containers SET digest=? WHERE id=?",(digest,job[0]))
        self.manager.reconcile(force=True);self.assertEqual(len(self.items()),2)
