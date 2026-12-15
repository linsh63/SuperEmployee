"""Ablation inputs, shared budgets and retention accounting cannot depend on Gold."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest


class MemoryAblationTests(unittest.TestCase):
    def test_unknown_write_stops_other_documents_in_the_same_process(self):
        from evaluation.public_benchmarks.memory_ablation import RetentionLedger
        calls=[]
        class Client:
            def create_bank(self,**kw): pass
            def retain_batch(self,**kw):
                calls.append(kw)
                raise RuntimeError('uncertain response')
        with TemporaryDirectory() as tmp:
            ledger=RetentionLedger(Client(),Path(tmp),max_total_tokens=100)
            for doc in ('doc1','doc2'):
                with self.assertRaises(RuntimeError):
                    ledger.retain_batch(bank_id='bank',items=[{'content':'fact','document_id':doc}])
            self.assertEqual(len(calls),1)

    def test_invalid_usage_is_not_treated_as_free_and_cap_is_validated(self):
        from evaluation.public_benchmarks.memory_ablation import retention_budget_tokens,RetentionLedger
        for usage in (None,{}, {'total_tokens':True}, {'total_tokens':-1},
                      {'total_tokens':1,'thoughts_tokens':None},
                      {'input_tokens':4,'output_tokens':3,'total_tokens':9},
                      {'input_tokens':4,'cached_tokens':5,'total_tokens':4}):
            with self.subTest(usage=usage): self.assertIsNone(retention_budget_tokens(usage))
        with TemporaryDirectory() as tmp:
            for cap in (0,-1,True,1.5):
                with self.subTest(cap=cap),self.assertRaises(ValueError):
                    RetentionLedger(object(),Path(tmp),max_total_tokens=cap)

    def test_retention_budget_includes_thoughts_and_never_adds_cached_input_twice(self):
        from evaluation.public_benchmarks.memory_ablation import RetentionLedger
        calls=[]
        usage={'input_tokens':6,'output_tokens':4,'total_tokens':10,
               'thoughts_tokens':5,'cached_tokens':6}
        class Client:
            def create_bank(self,**kw): pass
            def retain_batch(self,**kw):
                calls.append(kw)
                return SimpleNamespace(success=True,var_async=False,items_count=1,
                    usage=SimpleNamespace(model_dump=lambda:dict(usage)))
        with TemporaryDirectory() as tmp:
            ledger=RetentionLedger(Client(),Path(tmp),max_total_tokens=15)
            ledger.retain_batch(bank_id='bank',items=[{'content':'fact','document_id':'doc1'}])
            self.assertEqual(ledger.total_tokens,15)
            resumed=RetentionLedger(Client(),Path(tmp),max_total_tokens=15)
            self.assertEqual(resumed.total_tokens,15)
            with self.assertRaises(RuntimeError):
                resumed.retain_batch(bank_id='bank',items=[{'content':'new','document_id':'doc2'}])
            self.assertEqual(len(calls),1)

    def test_success_without_usage_is_preserved_and_blocks_more_paid_writes(self):
        from evaluation.public_benchmarks.memory_ablation import RetentionLedger
        import json
        calls=[]
        class Client:
            def create_bank(self,**kw): pass
            def retain_batch(self,**kw):
                calls.append(kw)
                return SimpleNamespace(success=True,var_async=False,items_count=1,usage=None)
        with TemporaryDirectory() as tmp:
            ledger=RetentionLedger(Client(),Path(tmp),max_total_tokens=100)
            with self.assertRaises(RuntimeError):
                ledger.retain_batch(bank_id='bank',items=[{'content':'fact','document_id':'doc1'}])
            row=json.loads(next(Path(tmp).glob('*/*.json')).read_text())
            self.assertEqual(row['status'],'completed')
            self.assertIsNone(row['usage'])
            with self.assertRaises(RuntimeError):
                RetentionLedger(Client(),Path(tmp),max_total_tokens=100).retain_batch(
                    bank_id='bank',items=[{'content':'new','document_id':'doc2'}])
            self.assertEqual(len(calls),1)

    def test_project_judge_only_sees_final_displayed_content(self):
        from evaluation.public_benchmarks.project_memory_tasks import displayed_reply
        reply={'run_id':'PRIVATE_RUN_ID','processing_steps':[{'internal':'PRIVATE_TRACE'}],
               'elapsed_ms':999,'answer':'No accessible source provides this code.',
               'answer_parts':[{'text':'No accessible source provides this code.','citation_ids':['raw-id']}],
               'citations':[{'source_id':'PRIVATE_SOURCE','snippet':'Original text','display':{'title':'Plan'}}]}
        view=displayed_reply(reply)
        self.assertNotIn('PRIVATE',str(view))
        self.assertEqual(view['answer'],reply['answer'])
        self.assertEqual(view['citations'][0]['snippet'],'Original text')

    def test_baseline_preserves_all_history_and_uses_common_reranker(self):
        from evaluation.public_benchmarks.memory_ablation import hybrid_context
        class Embedding:
            device='fixture'
            def embed(self,texts): return [[1.,0.] for _ in texts]
        seen=[]
        class Reranker:
            device='fixture'
            def rerank(self,q,docs):
                seen.extend(docs)
                return [float('NEEDLE' in d) for d in docs]
        view={'question':'release','sessions':[
            {'id':'s1','date':'2023/01/01 (Sun) 12:00','messages':[{'role':'user','content':'noise'}]},
            {'id':'s2','date':'2023/01/02 (Mon) 12:00','messages':[{'role':'user','content':'NEEDLE release'}]}]}
        contexts,stats=hybrid_context(view,Embedding(),Reranker(),top_k=1,max_chars=1000,candidate_limit=48)
        self.assertEqual(contexts[0]['session_id'],'s2')
        self.assertTrue(any('noise' in doc for doc in seen))
        self.assertEqual(stats['history_chunks'],2)

    def test_retention_ledger_resumes_successes_and_preserves_costs_and_failures(self):
        from evaluation.public_benchmarks.memory_ablation import RetentionLedger
        calls=[]
        class Client:
            def create_bank(self,**kw): pass
            def retain_batch(self,**kw):
                calls.append(kw)
                return SimpleNamespace(success=True,var_async=False,items_count=1,
                    usage=SimpleNamespace(model_dump=lambda:{'total_tokens':10}))
        items=[{'content':'First fact','document_id':'doc1','timestamp':'2023-01-01T00:00:00'},
               {'content':'Second fact','document_id':'doc2','timestamp':'2023-01-02T00:00:00'}]
        with TemporaryDirectory() as tmp:
            ledger=RetentionLedger(Client(),Path(tmp),max_total_tokens=100)
            first=ledger.retain_batch(bank_id='bank',items=items,retain_async=False)
            second=ledger.retain_batch(bank_id='bank',items=items,retain_async=False)
            self.assertTrue(first.success and second.success)
            self.assertEqual(len(calls),2)
            self.assertEqual(second.usage.model_dump()['total_tokens'],20)
            self.assertEqual(second.cached_documents,2)
            ledger=RetentionLedger(Client(),Path(tmp),max_total_tokens=20)
            with self.assertRaises(RuntimeError):
                ledger.retain_batch(bank_id='bank',items=[{'content':'third','document_id':'doc3'}],retain_async=False)

    def test_ledger_does_not_overwrite_failed_records_or_retry_an_uncertain_write_silently(self):
        from evaluation.public_benchmarks.memory_ablation import RetentionLedger
        class Client:
            def create_bank(self,**kw): pass
            def retain_batch(self,**kw): raise RuntimeError('PRIVATE_KEY')
        with TemporaryDirectory() as tmp:
            ledger=RetentionLedger(Client(),Path(tmp),max_total_tokens=100)
            for _ in range(2):
                with self.assertRaises(RuntimeError):
                    ledger.retain_batch(bank_id='bank',items=[{'content':'fact','document_id':'doc1'}],retain_async=False)
            import json
            rows=[json.loads(p.read_text()) for p in Path(tmp).glob('*/*.json')]
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]['status'],'failed')
            self.assertNotIn('PRIVATE_KEY',str(rows))

    def test_reviewed_retry_reuses_completed_documents_and_keeps_failed_attempt(self):
        from evaluation.public_benchmarks.memory_ablation import RetentionLedger
        import json
        calls=[]
        class Client:
            fail_second=True
            def create_bank(self,**kw): pass
            def retain_batch(self,**kw):
                doc=kw['items'][0]['document_id']
                calls.append(doc)
                if doc=='doc2' and self.fail_second: raise RuntimeError('transient')
                return SimpleNamespace(success=True,var_async=False,items_count=1,
                    usage=SimpleNamespace(model_dump=lambda:{'total_tokens':10}))
        items=[{'content':'fact1','document_id':'doc1'},{'content':'fact2','document_id':'doc2'}]
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            client=Client()
            with self.assertRaises(RuntimeError):
                RetentionLedger(client,root,max_total_tokens=20).retain_batch(bank_id='bank',items=items)
            failed=next(p for p in root.glob('*/*.json') if json.loads(p.read_text())['status']=='failed')
            archive=root/'attempts'/'reviewed-no-remote-document'
            archive.mkdir(parents=True)
            archived=archive/failed.name
            failed.replace(archived)
            client.fail_second=False
            resumed=RetentionLedger(client,root,max_total_tokens=30)
            result=resumed.retain_batch(bank_id='bank',items=items)
            self.assertEqual(calls,['doc1','doc2','doc2'])
            self.assertEqual(result.cached_documents,1)
            self.assertEqual(resumed.total_tokens,20)
            self.assertEqual(json.loads(archived.read_text())['status'],'failed')

    def test_native_facts_are_reranked_with_shared_model_and_budget(self):
        from evaluation.public_benchmarks.hindsight import HindsightMemory
        client=SimpleNamespace(
          retain_batch=lambda **kw:SimpleNamespace(success=True,var_async=False,items_count=1,usage=None),
          recall=lambda **kw:SimpleNamespace(results=[SimpleNamespace(id='f1',text='noise',type='world',document_id=''),
                                                        SimpleNamespace(id='f2',text='answer',type='world',document_id='')]))
        view={'question':'q','question_date':'2023/01/03 (Tue) 12:00',
              'sessions':[{'id':'s1','date':'2023/01/01 (Sun) 12:00','messages':[{'role':'user','content':'history'}]}]}
        from evaluation.public_benchmarks.common import digest
        doc='session-'+digest(view['sessions'][0])
        original=client.recall
        def recall(**kw):
            row=original(**kw)
            for fact in row.results: fact.document_id=doc
            return row
        client.recall=recall
        reader=SimpleNamespace(complete_json=lambda *a,**k:({'answer':'answer'},{}))
        reranker=SimpleNamespace(rerank=lambda q,docs:[float('answer' in d) for d in docs])
        adapter=HindsightMemory(client,reader,namespace='fixture',top_k=1,max_chars=1000,reranker=reranker)
        self.assertEqual(adapter.answer(view)['contexts'][0]['memory_id'],'f2')


if __name__=='__main__':
    unittest.main()
