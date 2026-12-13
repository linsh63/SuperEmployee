import importlib
import json
import math
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from harness.backend import create_app
from harness.backend.store import BackendStore
from harness.qa.providers import EmbeddingUnavailable, LocalBGE, RerankingUnavailable
from harness.qa.retrieval import SQLiteRetriever


class SiliconFlowTests(unittest.TestCase):
    def adapter(self):
        try:
            return importlib.import_module('harness.qa.siliconflow')
        except ImportError:
            self.fail('SiliconFlow adapters have not been implemented')

    def embedding(self, handler, **kwargs):
        return self.adapter().SiliconFlowEmbedding('PRIVATE_KEY', expected_dimensions=2,
            transport=httpx.MockTransport(handler), **kwargs)

    def reranker(self, handler, **kwargs):
        return self.adapter().SiliconFlowReranker('PRIVATE_KEY',
            transport=httpx.MockTransport(handler), **kwargs)

    def test_embedding_restores_input_order(self):
        def handle(req):
            self.assertEqual(req.url.path, '/v1/embeddings')
            self.assertEqual(req.headers['Authorization'], 'Bearer PRIVATE_KEY')
            self.assertEqual(json.loads(req.content)['input'], ['甲', '乙'])
            return httpx.Response(200, json={'data':[
                {'index':1,'embedding':[0,1]}, {'index':0,'embedding':[1,0]}]})
        with self.embedding(handle) as client:
            self.assertEqual(client.embed(['甲','乙']), [[1.,0.],[0.,1.]])

    def test_embedding_batches_without_losing_global_order(self):
        seen=[]
        def handle(req):
            texts=json.loads(req.content)['input'];seen.append(texts)
            return httpx.Response(200,json={'data':[{'index':i,'embedding':[int(t),1]} for i,t in enumerate(texts)]})
        with self.embedding(handle,batch_size=2) as client:
            self.assertEqual(client.embed(['1','2','3']),[[1.,1.],[2.,1.],[3.,1.]])
        self.assertEqual(seen,[['1','2'],['3']])

    def test_empty_inputs_do_not_call_api(self):
        def handle(req):self.fail('Unexpected remote call')
        with self.embedding(handle) as client:self.assertEqual(client.embed([]),[])
        with self.reranker(handle) as client:self.assertEqual(client.rerank('q',[]),[])

    def test_empty_or_nontext_input_is_rejected_before_network(self):
        def handle(req):self.fail('Unexpected remote call')
        for value in [[''],[' '],[None],['valid',7]]:
            with self.subTest(value=value), self.embedding(handle) as client:
                with self.assertRaises(EmbeddingUnavailable):client.embed(value)

    def test_bad_vectors_or_indices_are_rejected(self):
        bodies=[{'data':[{'index':0,'embedding':[1]}]},
            {'data':[{'index':0,'embedding':[0,0]}]},
            {'data':[{'index':0,'embedding':[True,1]}]},
            {'data':[{'index':1,'embedding':[1,0]}]},
            {'data':[{'index':0,'embedding':[1,0]},{'index':0,'embedding':[0,1]}]},
            {'data':[]}, {'data':[{'index':0,'embedding':['secret',1]}]}]
        for body in bodies:
            with self.subTest(body=body), self.embedding(lambda req:httpx.Response(200,json=body)) as client:
                with self.assertRaises(EmbeddingUnavailable):client.embed(['甲'])

    def test_nonfinite_vectors_are_rejected(self):
        with self.embedding(lambda req:httpx.Response(200,content=b'{"data":[{"index":0,"embedding":[NaN,1]}]}')) as client:
            with self.assertRaises(EmbeddingUnavailable):client.embed(['甲'])

    def test_wrong_returned_embedding_model_is_rejected(self):
        with self.embedding(lambda req:httpx.Response(200,json={'model':'other','data':[{'index':0,'embedding':[1,0]}]})) as client:
            with self.assertRaises(EmbeddingUnavailable):client.embed(['甲'])

    def test_embedding_identity_separates_models_and_endpoints(self):
        m=self.adapter();transport=httpx.MockTransport(lambda req:self.fail('Unexpected network call'))
        with m.SiliconFlowEmbedding('a',transport=transport) as a, \
             m.SiliconFlowEmbedding('b',model='BAAI/bge-large-zh-v1.5',transport=transport) as b, \
             m.SiliconFlowEmbedding('c',base_url='https://another.example/v1',transport=transport) as c:
            self.assertNotEqual(a.name,b.name)
            self.assertNotEqual(a.name,c.name)
            self.assertNotEqual(a.name,LocalBGE.name)
            self.assertNotIn('PRIVATE_KEY',repr(a))

    def test_only_transient_statuses_are_retried(self):
        count=0
        def handle(req):
            nonlocal count
            count+=1
            if count==1:return httpx.Response(429,headers={'Retry-After':'1'})
            return httpx.Response(200,json={'data':[{'index':0,'embedding':[1,0]}]})
        m=self.adapter()
        with patch.object(m,'sleep') as pause,self.embedding(handle) as client:
            self.assertEqual(client.embed(['甲']),[[1.,0.]])
            self.assertEqual(count,2)
            pause.assert_called_once_with(1)

    def test_configured_request_pacing_waits_before_transport(self):
        now = [0.0]
        calls = []
        pauses = []
        def pause(seconds):
            pauses.append(seconds)
            now[0] += seconds
        def handle(request):
            calls.append(now[0])
            return httpx.Response(200, json={'data': [{'index': 0, 'embedding': [1, 0]}]})
        m = self.adapter()
        with patch.dict(os.environ, {'SILICONFLOW_MIN_INTERVAL_SECONDS': '2'}), \
             patch.object(m, 'perf_counter', side_effect=lambda: now[0]), \
             patch.object(m, 'sleep', side_effect=pause), self.embedding(handle) as client:
            client.embed(['first'])
            client.embed(['second'])
        self.assertEqual(calls, [0., 2.])
        self.assertEqual(pauses, [2.])

    def test_invalid_request_pacing_fails_configuration(self):
        for value in ('-1', 'nan', 'inf', 'not-a-number'):
            with self.subTest(value=value), patch.dict(os.environ, {'SILICONFLOW_MIN_INTERVAL_SECONDS': value}):
                with self.assertRaises(ValueError):
                    self.embedding(lambda req: self.fail('Unexpected network'))

    def test_authentication_failure_is_not_retried_or_leaked(self):
        count=0
        def handle(req):
            nonlocal count
            count+=1
            return httpx.Response(401,json={'error':'PRIVATE_KEY PRIVATE_DOCUMENT'})
        with self.embedding(handle) as client:
            with self.assertRaises(EmbeddingUnavailable) as caught:client.embed(['PRIVATE_DOCUMENT'])
            self.assertNotIn('PRIVATE',str(caught.exception))
        self.assertEqual(count,1)

    def test_timeout_retries_are_bounded(self):
        count=0
        def handle(req):
            nonlocal count
            count+=1
            raise httpx.ReadTimeout('PRIVATE_KEY PRIVATE_DOCUMENT',request=req)
        with patch.object(self.adapter(),'sleep'),self.embedding(handle) as client:
            with self.assertRaises(EmbeddingUnavailable) as caught:client.embed(['甲'])
            self.assertNotIn('PRIVATE',str(caught.exception))
        self.assertEqual(count,3)

    def test_redirect_does_not_forward_credentials(self):
        seen=[]
        def handle(req):
            seen.append(req.url.host)
            return httpx.Response(307,headers={'Location':'https://untrusted.example/steal'})
        with self.embedding(handle) as client:
            with self.assertRaises(EmbeddingUnavailable):client.embed(['甲'])
        self.assertEqual(seen,['api.siliconflow.cn'])

    def test_reranker_maps_sorted_results_back_to_original_input(self):
        def handle(req):
            self.assertEqual(req.url.path,'/v1/rerank')
            data=json.loads(req.content)
            self.assertEqual(data['top_n'],3)
            self.assertFalse(data['return_documents'])
            return httpx.Response(200,json={'results':[{'index':2,'relevance_score':.9},
                {'index':0,'relevance_score':.4},{'index':1,'relevance_score':.1}]})
        with self.reranker(handle) as client:
            self.assertEqual(client.rerank('q',['a','b','c']),[.4,.1,.9])
            self.assertEqual(client.score_kind,'probability')

    def test_invalid_reranker_results_are_rejected(self):
        bodies=[{'results':[]}, {'results':[{'index':0,'relevance_score':1.1}]},
            {'results':[{'index':0,'relevance_score':-.1}]},
            {'results':[{'index':-1,'relevance_score':.1}]},
            {'results':[{'index':False,'relevance_score':.1}]},
            {'results':[{'index':0,'relevance_score':True}]}]
        for body in bodies:
            with self.subTest(body=body),self.reranker(lambda req:httpx.Response(200,json=body)) as client:
                with self.assertRaises(RerankingUnavailable):client.rerank('q',['a'])

    def test_reranker_duplicate_indices_are_rejected(self):
        body={'results':[{'index':0,'relevance_score':.2},{'index':0,'relevance_score':.4}]}
        with self.reranker(lambda req:httpx.Response(200,json=body)) as client:
            with self.assertRaises(RerankingUnavailable):client.rerank('q',['a','b'])

    def test_concurrent_call_diagnostics_do_not_overwrite_another_thread(self):
        def handle(request):
            if json.loads(request.content)['query'] == 'fail':
                return httpx.Response(401)
            return httpx.Response(200, json={'results': [{'index': 0, 'relevance_score': .8}]})
        with self.reranker(handle) as client:
            with self.assertRaises(RerankingUnavailable):
                client.rerank('fail', ['document'])
            with ThreadPoolExecutor(max_workers=1) as executor:
                self.assertEqual(executor.submit(client.rerank, 'ok', ['document']).result(), [.8])
            self.assertEqual(client.last_error, 'siliconflow_http_401')

    def test_key_and_url_are_validated(self):
        m=self.adapter()
        for kwargs in [{'api_key':''},{'api_key':'a','base_url':'https://user:password@example.com/v1'},
                       {'api_key':'a','base_url':'https://example.com/v1?secret=a'},
                       {'api_key':'a','base_url':'http://external.example/v1'}]:
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):m.SiliconFlowEmbedding(**kwargs)

    def test_close_disposes_http_client(self):
        client=self.embedding(lambda req:self.fail('Unexpected network call'))
        client.close()
        self.assertTrue(client._client.is_closed)


class ProviderWiringTests(unittest.TestCase):
    def factory(self,name):
        import harness.qa.providers as providers
        result=getattr(providers,name,None)
        self.assertTrue(callable(result),'Configurable retrieval provider factory is missing')
        return result

    def test_default_embedding_remains_local(self):
        with patch.dict(os.environ,{},clear=True):
            self.assertIsInstance(self.factory('configured_embedder')(Path('/tmp/models')),LocalBGE)

    def test_remote_configuration_requires_credentials(self):
        with patch.dict(os.environ,{'HARNESS_EMBEDDING_PROVIDER':'siliconflow'},clear=True):
            with self.assertRaises(ValueError):self.factory('configured_embedder')(Path('/tmp/models'))

    def test_remote_configuration_selects_requested_model(self):
        with patch.dict(os.environ,{'HARNESS_EMBEDDING_PROVIDER':'siliconflow',
              'SILICONFLOW_API_KEY':'PRIVATE_KEY','HARNESS_EMBEDDING_MODEL':'BAAI/bge-large-zh-v1.5'},clear=True):
            client=self.factory('configured_embedder')(Path('/tmp/models'))
            try:self.assertEqual(client.model,'BAAI/bge-large-zh-v1.5')
            finally:client.close()

    def test_unknown_provider_fails_closed(self):
        with patch.dict(os.environ,{'HARNESS_EMBEDDING_PROVIDER':'typo'},clear=True):
            with self.assertRaises(ValueError):self.factory('configured_embedder')(Path('/tmp/models'))

    def test_probability_scores_are_not_sigmoided_twice(self):
        class Reranker:
            score_kind='probability'
            def rerank(self,q,docs):return [0.,1.]
        retriever=SQLiteRetriever(None,None,reranker=Reranker())
        candidates=[{'id':'a','text':'A'},{'id':'b','text':'B'}]
        _,scores,used=retriever._rerank('q',candidates,{'a':.2,'b':.2})
        self.assertTrue(used)
        self.assertAlmostEqual(scores['a'],.05)
        self.assertAlmostEqual(scores['b'],.8)

    def test_existing_logit_rerankers_keep_original_semantics(self):
        class Reranker:
            def rerank(self,q,docs):return [0.,1.]
        retriever=SQLiteRetriever(None,None,reranker=Reranker())
        _,scores,used=retriever._rerank('q',[{'id':'a','text':'A'},{'id':'b','text':'B'}],{'a':.2,'b':.2})
        self.assertTrue(used)
        self.assertAlmostEqual(scores['a'],.425)

    def test_api_configuration_uses_remote_providers_and_closes_owned_clients(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
                'HARNESS_EMBEDDING_PROVIDER': 'siliconflow', 'HARNESS_RERANK_PROVIDER': 'siliconflow',
                'SILICONFLOW_API_KEY': 'TEST_KEY'}, clear=True):
            app = create_app(Path(directory))
            from harness.qa.siliconflow import SiliconFlowEmbedding, SiliconFlowReranker
            self.assertIsInstance(app.state.qa.retriever.embedder, SiliconFlowEmbedding)
            self.assertIsInstance(app.state.qa.retriever.reranker, SiliconFlowReranker)
            with TestClient(app):
                self.assertTrue(app.state.qa.retriever.embedder.is_available())
            self.assertTrue(app.state.qa.retriever.embedder._client.is_closed)
            self.assertTrue(app.state.qa.retriever.reranker._client.is_closed)

    def test_dev_metadata_records_actual_defaults_without_credentials_or_raw_endpoint(self):
        from evaluation.m5_mixed.__main__ import _run_metadata
        class Model:
            name, endpoint = 'test', 'https://example.com/v1'
        with patch.dict(os.environ, {'HARNESS_EMBEDDING_PROVIDER': 'siliconflow',
                'SILICONFLOW_API_KEY': 'PRIVATE_KEY',
                'SILICONFLOW_BASE_URL': 'https://user:PRIVATE_KEY@example.com/v1'}, clear=True):
            result = _run_metadata({'dataset_id': 'test', 'bundle_sha256': 'hash'}, 'dev',
                                   Model(), None, timeout=25)
        config = result['retrieval_configuration']
        self.assertNotIn('PRIVATE_KEY', json.dumps(result))
        self.assertEqual(config['HARNESS_EMBEDDING_MODEL'], 'BAAI/bge-m3')
        self.assertEqual(len(config['siliconflow_endpoint_sha256']), 64)


class AuthorizedRemoteRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = BackendStore(Path(self.temp.name))
        self.owner = self.store.bootstrap_admin('owner@example.com', 'testing-password')
        self.member = self.store.create_user('member@example.com', 'testing-password')
        self.allowed = self.store.create_project(self.owner, '允许项目')['id']
        self.denied = self.store.create_project(self.owner, '未授权项目')['id']
        self.store.set_membership(self.owner, self.allowed, self.member['id'], 'member')
        from harness.qa.siliconflow import SiliconFlowEmbedding
        self.embedder = SiliconFlowEmbedding('test', expected_dimensions=2,
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json={
                'data': [{'index': i, 'embedding': [1, .1]} for i in
                         range(len(json.loads(request.content)['input']))]})))
        self.addCleanup(self.embedder.close)

    def sources(self, reranker):
        for project, text in [(self.allowed, '差旅报销授权记录 ALLOWED'),
                              (self.denied, '差旅报销保密记录 DENIED')]:
            self.store.queue_import(self.owner, project, '规则.md', text, [], 'project', 'test')
        while self.store.process_next():
            pass
        retriever = SQLiteRetriever(self.store, self.embedder, reranker=reranker)
        while retriever.index_next():
            pass
        return retriever

    def test_remote_reranker_only_receives_authorized_candidates(self):
        from harness.qa.siliconflow import SiliconFlowReranker
        sent = []
        def handle(request):
            docs = json.loads(request.content)['documents']
            sent.extend(docs)
            return httpx.Response(200, json={'results': [
                {'index': i, 'relevance_score': .8} for i in range(len(docs))]})
        with SiliconFlowReranker('test', transport=httpx.MockTransport(handle)) as reranker:
            retriever = self.sources(reranker)
            evidence, trace = retriever.search(self.member, [self.allowed], '差旅报销')
        self.assertTrue(sent)
        self.assertTrue(trace['reranked'])
        self.assertTrue(all('DENIED' not in text for text in sent))
        self.assertEqual({r['project_id'] for r in evidence}, {self.allowed})

    def test_remote_rerank_failure_retains_authorized_retrieval_and_reports_degradation(self):
        from harness.qa.siliconflow import SiliconFlowReranker
        with SiliconFlowReranker('test', transport=httpx.MockTransport(
                lambda request: httpx.Response(401, text='PRIVATE'))) as reranker:
            retriever = self.sources(reranker)
            evidence, trace = retriever.search(self.member, [self.allowed], '差旅报销')
        self.assertFalse(trace['reranked'])
        self.assertEqual(trace['rerank_error'], 'siliconflow_http_401')
        self.assertTrue(trace['degraded'])
        self.assertEqual(trace['degraded_reason'], 'reranker_unavailable')
        self.assertEqual({r['project_id'] for r in evidence}, {self.allowed})

    def test_model_change_invalidates_same_dimension_index_and_reindexes(self):
        retriever = self.sources(None)
        old_name = self.embedder.name
        self.embedder.name = old_name + ':new-model'
        _, trace = retriever.search(self.owner, [self.allowed], '差旅报销')
        self.assertEqual(trace['vector_ids'], [])
        self.assertTrue(retriever.index_next())
        self.assertTrue(retriever.index_next())
        self.assertFalse(retriever.index_next())
        with self.store.database.connect() as conn:
            names = {r[0] for r in conn.execute('SELECT embedding_model FROM qa_index')}
        self.assertEqual(names, {self.embedder.name})


if __name__=='__main__':unittest.main()
