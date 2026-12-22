"""K3 API integration: real SQLite and Space indexing, injected offline compiler."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
import unittest
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

from fastapi.testclient import TestClient
from harness.backend import create_app
from harness.backend.store import StoreError


class Embedding:
    name = 'k3-fixture'
    def embed(self, texts):
        return [[1., 1.] for _ in texts]


class Compiler:
    name = 'k3-offline'
    def __init__(self):
        self.calls = []
        self.handler = None
    def complete_json(self, task, prompt, payload, **kwargs):
        assert task == 'compile_space_revision', task
        self.calls.append(payload)
        if self.handler:
            return self.handler(payload), {}
        return {'summary': '同步现行归档规则', 'proposed_content': payload['original_content'].replace('7天', '14天'),
                'applied_edge_ids': [c['edge_id'] for c in payload['updates']]}, {}


class LiveDocGovernanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(TemporaryDirectory())
        self.model = Compiler()
        self.app = create_app(Path(self.temp), qa_model=self.model, embedder=Embedding(), rate_limit=10000)
        self.client = self.enterContext(TestClient(self.app))
        self.store = self.app.state.store
        self.owner, self.member, self.other = [self.store.create_user(x+'@k3.test', 'fixture-password') for x in ('owner','member','other')]
        self.tokens = {u['id']: self.store.login(u['email'], 'fixture-password') for u in (self.owner,self.member,self.other)}
        team = self.call('POST', '/teams', self.owner, {'name':'离线治理团队'}, 201)
        self.team, self.project = team['id'], team['sharedProjectId']
        self.call('POST','/teams/join',self.member,{'invite_code':team['inviteCode']})
        self.mem = self.app.state.operating_memory
        self.service = self.app.state.live_docs
        self.base = '档案保留7天。\n\n设备检查每3天一次。'

    def call(self, method, path, actor=None, body=None, expected=200, request_id=None):
        headers={'Authorization':'Bearer '+self.tokens[(actor or self.owner)['id']]}
        if request_id: headers['Idempotency-Key']=request_id
        response=self.client.request(method,'/api/v1'+path,headers=headers,json=body)
        self.assertEqual(response.status_code,expected,response.text)
        return response.json() if response.content else None

    def drain(self):
        while self.store.process_next(): pass
        while self.app.state.qa.retriever.index_next(): pass

    def setup_document(self):
        item=self.call('POST','/space/documents',body={'team_id':self.team,'title':'归档规范','content':self.base,'tags':['通用']},expected=201)
        self.item=item['id'];self.drain()
        self.old=self.call('GET','/space/items/'+self.item)['sourceIds'][0]
        self.mem.record_assertions(self.owner,self.project,self.old,[{'subject':'档案保留','relation':'retention','value':'7天','quote':'档案保留7天。'}])
        self.new=self.source('档案保留14天。')
        self.changed=self.mem.record_assertions(self.owner,self.project,self.new,[{'subject':'档案保留','relation':'retention','value':'14天','quote':'档案保留14天。'}])
        return item

    def source(self, text, visibility='project'):
        source=self.store.queue_import(self.owner,self.project,uuid4().hex+'.md',text,[],visibility,uuid4().hex)['id']
        self.drain();return source

    def draft(self):
        return self.call('POST',f'/space/items/{self.item}/revision-drafts',expected=201)

    def test_compile_apply_index_and_exact_rollback(self):
        self.setup_document()
        queue=self.call('GET',f'/space/governance/queue?team_id={self.team}')
        self.assertEqual(queue['doc_count'],1)
        self.assertEqual(queue['docs'][0]['superseded'][0]['replacement']['value'],'14天')
        draft=self.draft()
        self.assertIn('---',draft['diff_text']);self.assertIn('+档案保留14天',draft['diff_text'])
        applied=self.call('POST',f"/space/revision-drafts/{draft['id']}/apply",body={'expected_base_version':1},request_id='apply-1')
        again=self.call('POST',f"/space/revision-drafts/{draft['id']}/apply",body={'expected_base_version':1},request_id='apply-1')
        self.assertEqual(applied,again)
        self.drain()
        self.assertEqual(self.call('GET','/space/items/'+self.item)['content'],self.base.replace('7天','14天'))
        self.assertEqual(self.call('GET',f'/space/governance/queue?team_id={self.team}')['doc_count'],0)
        self.assertEqual(self.app.state.qa.retriever.search(self.member,[self.project],'档案7天')[1]['lexical_ids'].count(self.old+':1'),0)
        detail=self.call('GET',f'/space/items/{self.item}/governance')
        self.assertEqual([r['version'] for r in detail['versions']],[2,1])
        rollback=self.call('POST',f'/space/items/{self.item}/rollback',body={'target_version':1,'expected_revision':2},request_id='rollback-1')
        self.assertEqual(rollback['version'],3);self.drain()
        self.assertEqual(self.call('GET','/space/items/'+self.item)['content'],self.base)
        with self.store.database.connect() as c:
            self.assertEqual(c.execute("SELECT action FROM space_edits WHERE item_id=? AND version=3",(self.item,)).fetchone()[0],'rollback')
            self.assertEqual(c.execute('SELECT title FROM space_item_revisions WHERE item_id=? AND version=1',(self.item,)).fetchone()[0],'归档规范')

    def test_no_updates_invalid_output_and_model_failure_leave_no_draft(self):
        item=self.call('POST','/space/documents',body={'team_id':self.team,'title':'普通','content':'无变更','tags':['通用']},expected=201)
        self.drain();self.call('POST',f"/space/items/{item['id']}/revision-drafts",expected=422)
        self.assertEqual(self.model.calls,[])
        self.setup_document()
        for bad in ({'summary':'x','proposed_content':self.base,'applied_edge_ids':[]},
                    {'summary':'x','proposed_content':'new\x00text','applied_edge_ids':['x']},
                    {'summary':'x','proposed_content':'new','applied_edge_ids':['fabricated']},
                    {'summary':'x','proposed_content':'new','applied_edge_ids':[]},'invalid-json'):
            self.model.handler=lambda _,b=bad:b
            self.call('POST',f'/space/items/{self.item}/revision-drafts',expected=502)
        def fail(_):raise RuntimeError('no model')
        self.model.handler=fail
        self.call('POST',f'/space/items/{self.item}/revision-drafts',expected=503)
        with self.store.database.connect() as c:self.assertEqual(c.execute('SELECT count(*) FROM space_revision_drafts').fetchone()[0],0)

    def test_proof_recall_digest_and_space_cas(self):
        self.setup_document();draft=self.draft()
        from evaluation.operating_memory.pilot import _recall_source
        _recall_source(self.store,self.owner['id'],self.new)
        self.call('POST',f"/space/revision-drafts/{draft['id']}/apply",body={'expected_base_version':1},expected=409)
        with self.store.database.connect(write=True) as c:c.execute('DELETE FROM feishu_message_recalls')
        self.call('PUT','/space/items/'+self.item,body={'title':'新标题','content':'并发编辑'},expected=200)
        self.call('POST',f"/space/revision-drafts/{draft['id']}/apply",body={'expected_base_version':1},expected=409)
        self.assertEqual(self.call('GET','/space/items/'+self.item)['content'],'并发编辑')

    def test_compile_rechecks_context_changed_while_model_runs(self):
        self.setup_document()
        def edit(payload):
            with self.store.database.connect(write=True) as c:c.execute('UPDATE sources SET digest=? WHERE id=?',('changed',self.new))
            return {'summary':'x','proposed_content':'changed','applied_edge_ids':[u['edge_id'] for u in payload['updates']]}
        self.model.handler=edit
        self.call('POST',f'/space/items/{self.item}/revision-drafts',expected=409)
        with self.store.database.connect() as c:self.assertEqual(c.execute('SELECT count(*) FROM space_revision_drafts').fetchone()[0],0)

    def test_draft_replacement_dismiss_and_default_off(self):
        self.setup_document();first=self.draft();second=self.draft()
        with self.store.database.connect() as c:self.assertEqual(c.execute('SELECT status FROM space_revision_drafts WHERE id=?',(first['id'],)).fetchone()[0],'superseded_by_newer_version')
        self.call('POST',f"/space/revision-drafts/{second['id']}/dismiss")
        self.assertFalse(self.service.process_idle_next())

    def test_autonomy_manual_auto_and_full_access_fallback(self):
        self.setup_document()
        flags={'HARNESS_BOT_AUTOMATION_ENABLED':'1','HARNESS_LIVE_DOC_AUTO_ENABLED':'1'}
        with patch.dict(os.environ,flags):
            self.assertFalse(self.service.process_idle_next())
            self.app.state.bot_settings.update(self.owner,self.team,autonomy_level='auto')
            self.assertTrue(self.service.process_idle_next())
            detail=self.call('GET',f'/space/items/{self.item}/governance')
            self.assertEqual(detail['drafts'][0]['origin_mode'],'auto_draft')
            pending=self.call('GET',f"/space/revision-drafts/{detail['drafts'][0]['id']}",self.member)
            self.assertIn('+档案保留14天',pending['diff_text'])
            self.assertFalse(self.service.process_idle_next())

    def test_full_access_clean_applies_and_open_conflict_falls_back(self):
        self.setup_document()
        unrelated_old=self.source('设备借用上限2天。')
        self.mem.record_assertions(self.owner,self.project,unrelated_old,[{'subject':'设备借用','relation':'duration',
            'value':'2天','quote':'设备借用上限2天。'}])
        unrelated_new=self.source('设备借用上限5天。')
        self.mem.record_assertions(self.owner,self.project,unrelated_new,[{'subject':'设备借用','relation':'duration',
            'value':'5天','quote':'设备借用上限5天。'}])
        self.app.state.bot_settings.update(self.owner,self.team,autonomy_level='full_access')
        with self.store.database.connect() as c:
            conflicts=c.execute("SELECT * FROM memory_conflicts WHERE status='open'").fetchall()
            self.assertTrue(any(r['affected_source_id']==self.old and r['conflict_kind']=='direct_override' for r in conflicts))
            self.assertTrue(any(r['affected_source_id']==unrelated_old for r in conflicts))
        with patch.dict(os.environ,{'HARNESS_BOT_AUTOMATION_ENABLED':'1','HARNESS_LIVE_DOC_AUTO_ENABLED':'1'}):
            self.assertTrue(self.service.process_idle_next())
        with self.store.database.connect() as c:
            draft=c.execute('SELECT * FROM space_revision_drafts').fetchone()
            self.assertEqual((draft['origin_mode'],draft['status'],draft['applied_version']),('auto_applied','applied',2))
        self.drain()
        self.call('POST',f'/space/items/{self.item}/rollback',body={'target_version':1,'expected_revision':2})
        self.drain()

    def test_uploaded_txt_retains_file_name_when_display_title_has_no_extension(self):
        uploaded=self.call('POST','/space/upload',body={'team_id':self.team,'file_name':'archive.txt',
            'content':self.base,'size_bytes':len(self.base.encode('utf-8')),'tags':['通用']},expected=202)
        self.item=uploaded['item']['id'];self.drain()
        self.old=self.call('GET','/space/items/'+self.item)['sourceIds'][0]
        # Existing metadata may use an independent display title; the immutable
        # upload filename and content remain unchanged in this fixture.
        with self.store.database.connect(write=True) as c:
            c.execute('UPDATE space_items SET title=? WHERE id=?',('归档规范',self.item))
            c.execute('UPDATE space_item_revisions SET title=? WHERE item_id=? AND version=1',('归档规范',self.item))
        self.mem.record_assertions(self.owner,self.project,self.old,[{'subject':'档案保留','relation':'retention',
            'value':'7天','quote':'档案保留7天。'}])
        newer=self.source('档案保留14天。')
        self.mem.record_assertions(self.owner,self.project,newer,[{'subject':'档案保留','relation':'retention',
            'value':'14天','quote':'档案保留14天。'}])
        draft=self.draft()
        self.call('POST',f"/space/revision-drafts/{draft['id']}/apply",body={'expected_base_version':1})
        self.drain()
        with self.store.database.connect() as c:
            item=c.execute('SELECT * FROM space_items WHERE id=?',(self.item,)).fetchone()
            revision=c.execute('SELECT * FROM space_item_revisions WHERE item_id=? AND version=2',(self.item,)).fetchone()
            sources=c.execute('SELECT s.name FROM sources s JOIN space_sources x ON x.source_id=s.id WHERE x.item_id=? AND x.version=2',(self.item,)).fetchall()
            self.assertEqual(item['file_name'],'archive.txt')
            self.assertEqual(revision['file_name'],'archive.txt')
            self.assertEqual([s['name'] for s in sources],['archive.txt'])
        self.assertEqual(self.call('GET','/space/items/'+self.item)['content'],self.base.replace('7天','14天'))

    def test_owners_and_cross_team_are_invisible(self):
        self.setup_document()
        secret=self.source('PRIVATE_SECRET 财务限额9000元。','owners')
        self.mem.record_assertions(self.owner,self.project,secret,[{'subject':'私密限额','relation':'limit','value':'9000元','quote':'PRIVATE_SECRET 财务限额9000元。'}],visibility='owners')
        for path in (f'/space/governance/queue?team_id={self.team}',f'/space/items/{self.item}/governance'):
            result=self.call('GET',path,self.member)
            self.assertNotIn('PRIVATE_SECRET',json.dumps(result));self.assertNotIn('9000',json.dumps(result))
            self.call('GET',path,self.other,expected=404)
        self.call('POST',f'/space/items/{self.item}/revision-drafts',self.other,expected=404)
        entity=self.changed['created_edge_ids'][0]
        with self.store.database.connect() as c:eid=c.execute('SELECT subject_entity_id FROM memory_edges WHERE id=?',(entity,)).fetchone()[0]
        path=f'/projects/{self.project}/operating-memory/entities/{eid}/lifecycle'
        self.call('PATCH',path,self.member,{'lifecycle_status':'verified'},404)
        self.assertEqual(self.call('PATCH',path,body={'lifecycle_status':'deprecated'})['lifecycle_status'],'deprecated')

    def test_gaps_are_private_project_scoped_and_dismissible(self):
        # In absence of an explicit run sharing ACL only the current actor's runs qualify.
        def record(actor,question,projects,status='insufficient_evidence'):
            value={'status':status,'question':question,'selected_projects':projects,'projects':projects,'citations':[],
                   'context_refs':[],'retrieval':[],'scope_issue':None}
            with self.store.database.connect(write=True) as c:c.execute('INSERT INTO qa_runs VALUES (?,?,?,?,?)',(uuid4().hex,'fixture',actor['id'],time(),json.dumps(value)))
        for q in ('设备预约流程？','设备 预约 流程!'):record(self.member,q,[self.project])
        record(self.owner,'OWNER_PRIVATE_QUESTION',[self.project]);record(self.member,'no scope',[])
        result=self.call('GET',f'/space/governance/queue?team_id={self.team}&kind=gaps',self.member)
        self.assertEqual(result['gap_count'],1);gap=result['gaps'][0];self.assertEqual(gap['count'],2)
        self.call('POST',f"/space/governance/gaps/{gap['gap_key']}/state",self.member,{'team_id':self.team,'project_id':self.project,'status':'dismissed'})
        self.assertEqual(self.call('GET',f'/space/governance/queue?team_id={self.team}',self.member)['gap_count'],0)
        self.assertEqual(self.call('GET',f'/space/governance/queue?team_id={self.team}',self.owner)['gap_count'],1)

    def test_governance_writes_advance_space_revision_for_polling(self):
        self.setup_document()
        def revision():return self.call('GET',f'/space/revision?team_id={self.team}')['revision']
        before=revision();draft=self.draft()
        self.assertGreater(revision(),before)
        before=revision()
        self.call('POST',f"/space/revision-drafts/{draft['id']}/dismiss")
        self.assertGreater(revision(),before)
        run={'status':'insufficient_evidence','question':'设备预约的证据在哪里？','selected_projects':[self.project],
             'projects':[self.project],'citations':[],'context_refs':[],'retrieval':[],'scope_issue':None}
        with self.store.database.connect(write=True) as c:
            c.execute('INSERT INTO qa_runs VALUES (?,?,?,?,?)',(uuid4().hex,'poll-fixture',self.owner['id'],time(),json.dumps(run)))
        gap=self.call('GET',f'/space/governance/queue?team_id={self.team}&kind=gaps')['gaps'][0]
        before=revision()
        self.call('POST',f"/space/governance/gaps/{gap['gap_key']}/state",body={'team_id':self.team,'project_id':self.project,'status':'dismissed'})
        self.assertGreater(revision(),before)
        # A new base version can be drafted by the idle worker after dismissal.
        self.call('PUT',f'/space/items/{self.item}',body={'title':'二版','content':self.base})
        self.drain()
        current=self.call('GET',f'/space/items/{self.item}')['sourceIds'][0]
        self.mem.record_assertions(self.owner,self.project,current,[{'subject':'设备检查','relation':'interval',
            'value':'3天','quote':'设备检查每3天一次。'}])
        changed=self.source('设备检查每5天一次。')
        self.mem.record_assertions(self.owner,self.project,changed,[{'subject':'设备检查','relation':'interval',
            'value':'5天','quote':'设备检查每5天一次。'}])
        self.app.state.bot_settings.update(self.owner,self.team,autonomy_level='auto')
        self.model.handler=lambda payload:{'summary':'同步设备检查周期','proposed_content':payload['original_content'].replace('3天','5天'),
            'applied_edge_ids':[u['edge_id'] for u in payload['updates']]}
        before=revision()
        with patch.dict(os.environ,{'HARNESS_BOT_AUTOMATION_ENABLED':'1','HARNESS_LIVE_DOC_AUTO_ENABLED':'1'}):
            self.assertTrue(self.service.process_idle_next())
        self.assertGreater(revision(),before)




class LiveDocAdversarialTests(unittest.TestCase):
    setUp=LiveDocGovernanceTests.setUp
    call=LiveDocGovernanceTests.call
    drain=LiveDocGovernanceTests.drain
    setup_document=LiveDocGovernanceTests.setup_document
    source=LiveDocGovernanceTests.source
    draft=LiveDocGovernanceTests.draft

    def test_pending_open_conflict_always_downgrades_full_access(self):
        self.setup_document()
        self.mem.record_assertions(self.owner,self.project,self.old,[{'subject':'设备检查','relation':'interval',
            'value':'3天','quote':'设备检查每3天一次。'}])
        proposal=self.source('建议设备检查改成每5天一次，尚未确定。')
        self.mem.record_assertions(self.owner,self.project,proposal,[{'subject':'设备检查','relation':'interval',
            'value':'5天','quote':'建议设备检查改成每5天一次，尚未确定。','authority_status':'proposed'}])
        with self.store.database.connect() as c:
            self.assertIsNotNone(c.execute("SELECT 1 FROM memory_conflicts WHERE affected_source_id=? AND conflict_kind='pending_contradiction' AND status='open'",(self.old,)).fetchone())
        self.app.state.bot_settings.update(self.owner,self.team,autonomy_level='full_access')
        with patch.dict(os.environ,{'HARNESS_BOT_AUTOMATION_ENABLED':'1','HARNESS_LIVE_DOC_AUTO_ENABLED':'1'}):
            self.assertTrue(self.service.process_idle_next())
        with self.store.database.connect() as c:
            row=c.execute('SELECT * FROM space_revision_drafts').fetchone()
            self.assertEqual((row['status'],row['origin_mode']),('draft','auto_draft'))
            self.assertEqual(c.execute('SELECT version FROM space_items WHERE id=?',(self.item,)).fetchone()[0],1)

    def test_two_workers_cannot_compile_the_same_document_and_expired_lease_is_fenced(self):
        self.setup_document()
        self.app.state.bot_settings.update(self.owner,self.team,autonomy_level='auto')
        import threading
        entered=threading.Event();release=threading.Event()
        def wait(payload):
            entered.set();release.wait(10)
            return {'summary':'同步','proposed_content':self.base.replace('7天','14天'),
                    'applied_edge_ids':[u['edge_id'] for u in payload['updates']]}
        self.model.handler=wait
        with patch.dict(os.environ,{'HARNESS_BOT_AUTOMATION_ENABLED':'1','HARNESS_LIVE_DOC_AUTO_ENABLED':'1'}):
            with ThreadPoolExecutor(max_workers=2) as pool:
                first=pool.submit(self.service.process_idle_next)
                self.assertTrue(entered.wait(5))
                self.assertFalse(self.service.process_idle_next())
                with self.store.database.connect(write=True) as c:
                    c.execute("UPDATE governance_doc_leases SET lease_token='new-worker',lease_until=?",(time()+300,))
                release.set();self.assertFalse(first.result())
        with self.store.database.connect() as c:
            self.assertEqual(c.execute('SELECT count(*) FROM space_revision_drafts').fetchone()[0],0)
        self.assertEqual(len(self.model.calls),1)

    def test_hidden_pending_conflict_on_current_document_still_blocks(self):
        self.setup_document()
        self.mem.record_assertions(self.owner,self.project,self.old,[{'subject':'设备检查','relation':'interval',
            'value':'3天','quote':'设备检查每3天一次。'}],visibility='owners')
        proposal=self.source('SECRET_PENDING 建议设备检查改成每5天一次，尚未确定。','owners')
        self.mem.record_assertions(self.owner,self.project,proposal,[{'subject':'设备检查','relation':'interval',
            'value':'5天','quote':'SECRET_PENDING 建议设备检查改成每5天一次，尚未确定。',
            'authority_status':'proposed'}],visibility='owners')
        with self.store.database.connect() as c:
            doc,_,context=self.service._context(c,self.member,self.item)
            self.assertTrue(all(r['conflict_kind']=='direct_override' for r in doc['conflicts']))
            self.assertNotIn('SECRET_PENDING',json.dumps(doc))
            self.assertFalse(self.service._can_auto_apply(c,self.member,doc,context))
        self.app.state.bot_settings.update(self.owner,self.team,autonomy_level='full_access')
        with patch.dict(os.environ,{'HARNESS_BOT_AUTOMATION_ENABLED':'1','HARNESS_LIVE_DOC_AUTO_ENABLED':'1'}):
            self.assertTrue(self.service.process_idle_next())
        with self.store.database.connect() as c:
            row=c.execute('SELECT * FROM space_revision_drafts WHERE item_id=?',(self.item,)).fetchone()
            self.assertEqual((row['status'],row['origin_mode']),('draft','auto_draft'))
        self.assertNotIn('SECRET_PENDING',json.dumps(self.model.calls))

    def test_unmatched_direct_override_pair_on_current_document_still_blocks(self):
        self.setup_document()
        with self.store.database.connect() as c:
            doc,_,context=self.service._context(c,self.owner,self.item)
            self.assertTrue(self.service._can_auto_apply(c,self.owner,doc,context))
            # A context carrying the approved replacement but omitting the exact
            # affected edge cannot close the existing override conflict.
            change=doc['superseded'][0]
            mismatched={**doc,'superseded':[{**change,'edge_id':change['replacement']['id']}]}
            self.assertFalse(self.service._can_auto_apply(c,self.owner,mismatched,context))

    def test_concurrent_applies_publish_once(self):
        self.setup_document();draft=self.draft()
        def apply(_):
            try:return self.service.apply_draft(self.owner,draft['id'],expected_base_version=1,request_id='same-id')
            except StoreError as error:return error.code
        with ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(apply,range(2)))
        self.assertEqual(results[0],results[1])
        with self.store.database.connect() as c:
            self.assertEqual(c.execute("SELECT count(*) FROM space_edits WHERE item_id=? AND action='governance_apply'",(self.item,)).fetchone()[0],1)
        self.call('POST',f"/space/revision-drafts/{draft['id']}/apply",body={'expected_base_version':2},request_id='same-id',expected=409)

    def test_gap_only_full_access_never_creates_a_document(self):
        self.app.state.bot_settings.update(self.owner,self.team,autonomy_level='full_access')
        with patch.dict(os.environ,{'HARNESS_BOT_AUTOMATION_ENABLED':'1','HARNESS_LIVE_DOC_AUTO_ENABLED':'1'}):
            self.assertFalse(self.service.process_idle_next())
        self.assertEqual(self.model.calls,[])
        with self.store.database.connect() as c:self.assertEqual(c.execute('SELECT count(*) FROM space_items').fetchone()[0],0)

    def test_collaborative_source_adopt_and_model_uses_only_active_version(self):
        self.item=self.source(self.base);self.old=self.item
        self.mem.record_assertions(self.owner,self.project,self.old,[{'subject':'档案保留','relation':'retention','value':'7天','quote':'档案保留7天。'}])
        self.new=self.source('档案保留14天。')
        self.mem.record_assertions(self.owner,self.project,self.new,[{'subject':'档案保留','relation':'retention','value':'14天','quote':'档案保留14天。'}])
        self.draft()
        self.assertEqual(self.model.calls[-1]['original_content'],self.base)
        with self.store.database.connect() as c:
            self.assertEqual(c.execute('SELECT active_version FROM space_items WHERE id=?',(self.item,)).fetchone()[0],1)
            self.assertEqual(c.execute('SELECT count(*) FROM space_item_revisions WHERE item_id=?',(self.item,)).fetchone()[0],1)

    def test_proof_digest_change_and_deletion_hide_drafts_and_refuse_apply(self):
        self.setup_document();draft=self.draft()
        with self.store.database.connect(write=True) as c:
            c.execute('UPDATE sources SET digest=? WHERE id=?',(self.store.blobs.put(b'changed'),self.new))
        detail=self.call('GET',f'/space/items/{self.item}/governance')
        self.assertEqual(detail['drafts'],[])
        response=self.call('POST',f"/space/revision-drafts/{draft['id']}/apply",body={'expected_base_version':1},expected=409)
        self.assertEqual(response['code'],'governance_proof_stale')
        self.call('DELETE',f'/space/items/{self.item}',expected=204)
        self.call('POST',f"/space/revision-drafts/{draft['id']}/apply",body={'expected_base_version':1},expected=404)

    def test_owners_proof_cannot_enter_public_compiler_or_auto_apply(self):
        self.setup_document();edge=self.changed['created_edge_ids'][0]
        private=self.source('SECRET_APPROVAL 私有口径。','owners')
        with self.store.database.connect(write=True) as c:
            digest=c.execute('SELECT digest FROM sources WHERE id=?',(private,)).fetchone()[0]
            c.execute('INSERT INTO memory_edge_sources(edge_id,source_id,source_digest,quote,recorded_at) VALUES (?,?,?,?,?)',
                      (edge,private,digest,'SECRET_APPROVAL 私有口径。',time()))
        self.call('POST',f'/space/items/{self.item}/revision-drafts',expected=422)
        self.assertEqual(self.model.calls,[])
        result=self.call('GET',f'/space/items/{self.item}/governance',self.member)
        self.assertEqual(result['superseded'],[]);self.assertEqual(result['open_conflict_count'],0)
        self.assertNotIn('SECRET_APPROVAL',json.dumps(result))
        self.app.state.bot_settings.update(self.owner,self.team,autonomy_level='full_access')
        with patch.dict(os.environ,{'HARNESS_BOT_AUTOMATION_ENABLED':'1','HARNESS_LIVE_DOC_AUTO_ENABLED':'1'}):
            self.assertFalse(self.service.process_idle_next())
        self.assertEqual(self.model.calls,[])

    def test_partial_multi_project_editor_must_not_overwrite_shared_document(self):
        other=self.call('POST',f'/teams/{self.team}/projects',body={'name':'独立项目','bound_group_ids':['second'],
            'new_external_groups':[{'id':'second','platform':'internal','platformLabel':'内部','groupName':'独立项目','isMultiProject':False}]},expected=201)['id']
        with self.store.database.connect(write=True) as c:
            c.execute("INSERT INTO memberships VALUES (?,?,'owner')",(self.owner['id'],other))
        item=self.call('POST','/space/documents',body={'team_id':self.team,'title':'跨项目文档','content':self.base,'tags':['通用','独立项目']},expected=201)
        self.drain()
        self.call('POST',f"/space/items/{item['id']}/revision-drafts",self.member,expected=403)
        self.call('POST',f"/space/items/{item['id']}/rollback",self.member,{'target_version':1,'expected_revision':1},expected=403)
        self.assertEqual(self.model.calls,[])
        self.assertNotIn(other,self.call('GET',f"/space/items/{item['id']}/governance",self.member)['project_ids'])

    def test_old_database_snapshot_migration_is_idempotent(self):
        self.setup_document()
        self.call('PUT',f'/space/items/{self.item}',body={'title':'二版标题','content':'二版正文'})
        self.drain()
        with self.store.database.connect(write=True) as c:c.execute('DELETE FROM space_item_revisions')
        from harness.backend.store import BackendStore
        reopened=BackendStore(Path(self.temp))
        again=BackendStore(Path(self.temp))
        with again.database.connect() as c:
            rows=c.execute('SELECT * FROM space_item_revisions WHERE item_id=? ORDER BY version',(self.item,)).fetchall()
            self.assertEqual(len(rows),2);self.assertEqual(rows[1]['title'],'二版标题')
            self.assertEqual(rows[0]['title_recovered'],1)
            self.assertEqual(self.store.blobs.path(rows[0]['digest']).read_text(),self.base)

    def test_stale_dependency_and_expired_ttl_are_visible_but_never_auto_applied(self):
        self.setup_document()
        downstream=self.call('POST','/space/documents',body={'team_id':self.team,'title':'下游指南',
            'content':'收件指南依赖档案保留期限。','tags':['通用']},expected=201)['id']
        self.drain()
        source=self.call('GET',f'/space/items/{downstream}')['sourceIds'][0]
        self.mem.record_assertions(self.owner,self.project,source,[{'subject':'收件指南','relation':'depends_on','object':'档案保留',
            'value':'遵循上游','quote':'收件指南依赖档案保留期限。'}])
        newer=self.source('档案保留21天。')
        self.mem.record_assertions(self.owner,self.project,newer,[{'subject':'档案保留','relation':'retention','value':'21天','quote':'档案保留21天。'}])
        detail=self.call('GET',f'/space/items/{downstream}/governance')
        self.assertEqual(len(detail['stale_recheck']),1)
        self.assertEqual(detail['stale_recheck'][0]['stale_by']['value'],'21天')
        exp=self.call('POST','/space/documents',body={'team_id':self.team,'title':'临时指引','content':'临时补贴20元。','tags':['通用']},expected=201)['id']
        self.drain();src=self.call('GET',f'/space/items/{exp}')['sourceIds'][0]
        self.mem.record_assertions(self.owner,self.project,src,[{'subject':'临时补贴','relation':'amount','value':'20元','quote':'临时补贴20元。',
            'valid_until':time()-1}],valid_at=time()-100)
        self.assertEqual(len(self.call('GET',f'/space/items/{exp}/governance')['expired_ttl']),1)
        self.app.state.bot_settings.update(self.owner,self.team,autonomy_level='full_access')
        # Avoid processing the earlier old source first, so this gate checks a
        # high-impact dependency rather than merely observing another draft.
        self.call('POST',f'/space/items/{self.item}/revision-drafts',expected=201)
        self.model.handler=lambda payload:{'summary':'上游发生变化，待核对','proposed_content':payload['original_content']+'\n上游已更新，需要核对。',
            'applied_edge_ids':[u['edge_id'] for u in payload['updates']]}
        with patch.dict(os.environ,{'HARNESS_BOT_AUTOMATION_ENABLED':'1','HARNESS_LIVE_DOC_AUTO_ENABLED':'1'}):
            self.assertTrue(self.service.process_idle_next())
        with self.store.database.connect() as c:
            rows=c.execute('SELECT * FROM space_revision_drafts WHERE item_id=?',(downstream,)).fetchall()
            self.assertEqual(len(rows),1)
            self.assertEqual((rows[0]['origin_mode'],rows[0]['status']),('auto_draft','draft'))

    def test_lease_expiry_allows_restart_and_setting_change_during_model_blocks_commit(self):
        self.setup_document();self.app.state.bot_settings.update(self.owner,self.team,autonomy_level='auto')
        with self.store.database.connect(write=True) as c:
            c.execute('INSERT INTO governance_doc_leases VALUES (?,?,?)',(self.item,'expired',time()-1))
        def disable(payload):
            self.app.state.bot_settings.update(self.owner,self.team,autonomy_level='manual')
            return {'summary':'同步','proposed_content':self.base.replace('7天','14天'),
                    'applied_edge_ids':[u['edge_id'] for u in payload['updates']]}
        self.model.handler=disable
        with patch.dict(os.environ,{'HARNESS_BOT_AUTOMATION_ENABLED':'1','HARNESS_LIVE_DOC_AUTO_ENABLED':'1'}):
            self.assertFalse(self.service.process_idle_next())
        with self.store.database.connect() as c:self.assertEqual(c.execute('SELECT count(*) FROM space_revision_drafts').fetchone()[0],0)
        self.assertEqual(len(self.model.calls),1)

    def test_personal_document_history_rollback_remains_author_private(self):
        item=self.call('POST','/space/documents',body={'team_id':self.team,'title':'私人草稿','content':'私人原文','tags':[]},expected=201)['id']
        self.call('PUT',f'/space/items/{item}',body={'title':'私人二版','content':'私人修改'})
        self.call('GET',f'/space/items/{item}/governance',self.member,expected=404)
        self.call('POST',f'/space/items/{item}/rollback',self.member,{'target_version':1,'expected_revision':2},expected=404)
        result=self.call('POST',f'/space/items/{item}/rollback',body={'target_version':1,'expected_revision':2})
        self.assertEqual(result['version'],3)
        self.assertEqual(self.call('GET',f"/space/tasks/{result['task_id']}")['content'],'私人原文')
        self.call('GET',f'/space/items/{item}',self.member,expected=404)

    def test_expired_unapproved_proposal_is_not_a_compilable_ttl_rule(self):
        item=self.call('POST','/space/documents',body={'team_id':self.team,'title':'提议而已','content':'临时补贴20元。','tags':['通用']},expected=201)['id']
        self.drain();src=self.call('GET',f'/space/items/{item}')['sourceIds'][0]
        result=self.mem.record_assertions(self.owner,self.project,src,[{'subject':'临时补贴','relation':'amount','value':'20元','quote':'临时补贴20元。',
            'valid_until':time()-1}],valid_at=time()-100)
        with self.store.database.connect(write=True) as c:
            c.execute("UPDATE memory_edges SET authority_status='proposed' WHERE id=?",(result['created_edge_ids'][0],))
        detail=self.call('GET',f'/space/items/{item}/governance')
        self.assertEqual(detail['expired_ttl'],[])
        self.call('POST',f'/space/items/{item}/revision-drafts',expected=422)
        self.assertEqual(self.model.calls,[])


if __name__ == '__main__':unittest.main()
