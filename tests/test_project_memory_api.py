"""API, worker and QA reuse the same project-memory service and current authorization."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from harness.backend import create_app
from harness.backend.store import BackendStore, StoreError
from harness.memory.worker import MemoryWorker
from harness.memory.service import ProjectMemory
from tests.test_project_memory import MemoryClient


class Embeddings:
    name = 'fixture'
    def embed(self, texts):
        return [[1., 0.] for _ in texts]


class Model:
    name = 'fixture'
    def __init__(self):
        self.target, self.inputs = [], []
    def complete(self, task, data):
        self.inputs.append((task, data))
        if task == 'route':
            return {'action':'search','project_ids':self.target,'query':'release window'}
        return {'status':data.get('required_status') or 'answered','answer':'The original source says 09:40 UTC.',
                'citation_ids':[item['id'] for item in data.get('evidence',[])]}


class ProjectMemoryAPITests(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.store=BackendStore(self.root)
        self.owner=self.store.bootstrap_admin('owner@example.com','fixture-password')
        self.member=self.store.create_user('member@example.com','fixture-password')
        self.a=self.store.create_project(self.owner,'Cedar')['id']
        self.b=self.store.create_project(self.owner,'Maple')['id']
        self.store.set_membership(self.owner,self.a,self.member['id'],'member')
        self.sdk=MemoryClient()
        self.memory=ProjectMemory(self.store,self.sdk)
        self.model=Model()
        self.model.target=[self.a]
        self.app=create_app(self.root,qa_model=self.model,embedder=Embeddings(),project_memory=self.memory)
        self.client=TestClient(self.app)
        self.addCleanup(self.client.close)
        token=self.store.login('member@example.com','fixture-password')
        self.member_headers={'Authorization':'Bearer '+token}
        token=self.store.login('owner@example.com','fixture-password')
        self.owner_headers={'Authorization':'Bearer '+token}

    def source(self, project=None):
        row=self.store.queue_import(self.owner,project or self.a,'release.md',
                                     'Release window is 09:40 UTC.',[],'project','source-fixture')
        self.store.process_next()
        while self.app.state.qa.retriever.index_next():
            pass
        return row['id']

    def test_authenticated_routes_enforce_current_roles_and_owner_withdrawal(self):
        source=self.source()
        path='/api/v1/sources/'+source+'/memory'
        self.assertEqual(self.client.post(path).status_code,401)
        self.assertEqual(self.client.post(path,headers=self.member_headers).status_code,202)
        self.memory.process_next()
        self.assertEqual(self.client.get(path,headers=self.member_headers).json()['state'],'ready')
        self.assertEqual(self.client.delete(path,headers=self.member_headers).status_code,403)
        self.assertEqual(self.client.post('/api/v1/projects/'+self.b+'/memory/recall',
            headers=self.member_headers,json={'query':'release'}).status_code,404)
        self.store.set_membership(self.owner,self.a,self.member['id'],None)
        self.assertEqual(self.client.get(path,headers=self.member_headers).status_code,404)
        self.assertEqual(self.client.delete(path,headers=self.owner_headers).status_code,200)

    def test_disabled_routes_do_not_import_or_call_sdk(self):
        with patch.dict(os.environ,{'HARNESS_PROJECT_MEMORY_ENABLED':'0'}):
            app=create_app(self.root,qa_model=self.model,embedder=Embeddings())
        client=TestClient(app)
        self.addCleanup(client.close)
        self.assertEqual(client.get('/api/v1/sources/not-there/memory',headers=self.owner_headers).status_code,404)
        self.assertIsNone(app.state.project_memory)

    def test_read_only_flag_without_memory_service_fails_instead_of_silently_ignoring_config(self):
        with patch.dict(os.environ,{'HARNESS_PROJECT_MEMORY_ENABLED':'0',
                                    'HARNESS_PROJECT_MEMORY_READ_ENABLED':'1'}):
            with self.assertRaises(ValueError):
                create_app(self.root,qa_model=self.model,embedder=Embeddings())

    def test_memory_worker_picks_up_project_sources_without_a_chat_turn(self):
        source=self.source()
        worker=MemoryWorker(self.memory)
        self.assertTrue(worker.process_next())
        self.assertEqual(self.memory.status(self.owner,source)['state'],'ready')
        self.assertFalse(self.model.inputs)

    def test_memory_shortlist_is_intersected_with_existing_retrieval_acl(self):
        public=self.source()
        foreign=self.source(self.b)
        retriever=self.app.state.qa.retriever
        evidence,_=retriever.search(self.member,[self.a],'release window',source_ids=[public,foreign])
        self.assertEqual({r['source_id'] for r in evidence},{public})
        empty,_=retriever.search(self.member,[self.a],'release window',source_ids=[])
        self.assertEqual(empty,[])

    def test_qa_consumes_original_chunks_and_never_treats_derived_text_as_citable_fact(self):
        source=self.source()
        self.memory.enqueue(self.owner,source)
        self.memory.process_next()
        self.app.state.qa.project_memory=self.memory
        original=self.sdk.recall
        def recall(**kw):
            result=original(**kw)
            result.results[0].text='UNTRUSTED_DERIVED_FACT_DO_NOT_CITE'
            return result
        self.sdk.recall=recall
        response=self.client.post('/api/v1/answers',headers=self.member_headers,
            json={'question':'What is the Cedar release window?',
                  'scope':{'kind':'projects','project_ids':[self.a]}})
        self.assertEqual(response.status_code,200,response.text)
        result=response.json()
        self.assertEqual({c['source_id'] for c in result['citations']},{source})
        self.assertNotIn('UNTRUSTED_DERIVED_FACT_DO_NOT_CITE',str(self.model.inputs))
        trace=self.app.state.qa.run(self.member,result['run_id'])
        memory_trace=[x for x in trace['retrieval'] if x.get('stage')=='project_memory']
        self.assertEqual(memory_trace[0]['memory_status'],'used')
        self.assertTrue(any('09:40' in item['text'] for task,data in self.model.inputs
                            for item in data.get('evidence',[])))

    def test_memory_failure_is_explicit_and_ordinary_qa_remains_available(self):
        self.source()
        self.app.state.qa.project_memory=self.memory
        with patch.object(self.memory,'retrieve',side_effect=StoreError(503,'memory_service_unavailable')):
            result=self.app.state.qa.answer(self.member,'Cedar release?',{'kind':'projects','project_ids':[self.a]})
        trace=self.app.state.qa.run(self.member,result['run_id'])
        self.assertTrue(any(x.get('memory_status')=='unavailable' for x in trace['retrieval']))
        self.assertTrue(result['citations'])

    def test_enabling_project_memory_does_not_break_shared_knowledge_qa(self):
        self.app.state.qa.project_memory=self.memory
        row=self.store.queue_import(self.owner,'shared','onboarding.md','Shared release window is 09:40 UTC.',
                                     [],'project','common-source')
        self.store.process_next()
        while self.app.state.qa.retriever.index_next():
            pass
        self.model.target=['shared']
        self.sdk.calls.clear()
        result=self.app.state.qa.answer(self.member,'Shared release window?',{'kind':'team_shared'})
        self.assertEqual(result['status'],'answered')
        self.assertEqual({c['source_id'] for c in result['citations']},{row['id']})
        self.assertFalse(self.sdk.calls)

    def test_saved_memory_source_metadata_is_rechecked_even_without_qa_chunks(self):
        row=self.store.queue_import(self.owner,self.a,'restricted.md','owner only',[],'owners','restricted')
        self.store.process_next()
        record={'scope_issue':None,'selected_projects':[self.a],'projects':[self.a],
                'context_refs':[],'retrieval':[{'project_ids':[self.a],'memory_sources':[row['id']]}]}
        with self.store.database.connect() as conn:
            with self.assertRaises(StoreError):
                self.app.state.qa._validate_record(conn,self.member,record)


if __name__=='__main__':
    unittest.main()
