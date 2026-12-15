"""Boundary tests for the official SDK adapter; no model or Hindsight server needed."""

from types import SimpleNamespace
import unittest


class HindsightAdapterTests(unittest.TestCase):
    def view(self):
        return {'question': 'Where does Alice work?', 'question_date': '2023/05/10 (Wed) 12:00',
                'sessions': [{'id': 's-a', 'date': '2023/05/08 (Mon) 12:00',
                              'messages': [{'role': 'user', 'content': 'I work at Acme.'}]}]}

    def client(self):
        calls = []
        def retain_batch(**kwargs):
            calls.append(('retain', kwargs))
            return SimpleNamespace(success=True, var_async=False, items_count=1, usage=None)
        def recall(**kwargs):
            calls.append(('recall', kwargs))
            doc = calls[0][1]['items'][0]['document_id']
            return SimpleNamespace(results=[SimpleNamespace(id='f1', text='Alice works at Acme.',
                type='world', document_id=doc)], chunks={}, trace=None)
        return SimpleNamespace(retain_batch=retain_batch, recall=recall, close=lambda: None), calls

    def adapter(self, client):
        from evaluation.public_benchmarks.hindsight import HindsightMemory
        reader = SimpleNamespace(complete_json=lambda *a, **k: ({'answer': 'Acme'}, {'total_tokens': 12}))
        return HindsightMemory(client, reader, namespace='trial-a', top_k=16, max_chars=24000,
                               reader_profile='v0.1')

    def test_calls_native_retain_recall_and_common_reader_with_source_ids(self):
        client, calls = self.client()
        result = self.adapter(client).answer(self.view())
        self.assertEqual(result['hypothesis'], 'Acme')
        self.assertEqual([name for name, _ in calls], ['retain', 'recall'])
        self.assertEqual(calls[0][1]['bank_id'], calls[1][1]['bank_id'])
        self.assertFalse(calls[0][1]['retain_async'])
        self.assertEqual(calls[1][1]['types'], ['world', 'experience'])
        self.assertEqual(calls[0][1]['items'][0]['update_mode'], 'replace')
        self.assertIn('user: I work at Acme.', calls[0][1]['items'][0]['content'])
        self.assertEqual(result['contexts'][0]['session_id'], 's-a')
        self.assertIn('retain_seconds', result['performance'])

    def test_bank_identity_excludes_question_but_includes_namespace_and_complete_history(self):
        from evaluation.public_benchmarks.hindsight import bank_id
        view = self.view()
        before = bank_id('trial-a', view)
        view['question'] = 'A different question'
        self.assertEqual(before, bank_id('trial-a', view))
        self.assertNotEqual(before, bank_id('trial-b', view))
        view['sessions'][0]['messages'][0]['content'] = 'Different facts'
        self.assertNotEqual(before, bank_id('trial-a', view))
        with self.assertRaises(ValueError):
            bank_id('', view)

    def test_wrong_document_and_failed_retain_never_reach_reader(self):
        client, _ = self.client()
        client.recall = lambda **k: SimpleNamespace(results=[SimpleNamespace(id='foreign', text='secret',
                                                      type='world', document_id='foreign')])
        with self.assertRaises(ValueError):
            self.adapter(client).answer(self.view())
        client, calls = self.client()
        client.retain_batch = lambda **k: SimpleNamespace(success=False, var_async=False)
        with self.assertRaises(ValueError):
            self.adapter(client).answer(self.view())
        self.assertEqual(calls, [])

    def test_no_history_questions_or_gold_are_retained_and_dates_are_enforced(self):
        client, calls = self.client()
        self.adapter(client).answer(self.view())
        self.assertNotIn('Where does Alice work?', str(calls[0]))
        future = self.view()
        future['sessions'][0]['date'] = '2023/05/11 (Thu) 12:00'
        client, calls = self.client()
        with self.assertRaises(ValueError):
            self.adapter(client).answer(future)
        self.assertEqual(calls, [])

    def test_official_history_policy_is_explicit_and_keeps_later_records_without_changing_product_guard(self):
        client,calls=self.client()
        future=self.view()
        future['sessions'][0]['date']='2023/05/11 (Thu) 12:00'
        from evaluation.public_benchmarks.hindsight import HindsightMemory
        reader=SimpleNamespace(complete_json=lambda *a,**k:({'answer':'Acme'},{}))
        result=HindsightMemory(client,reader,namespace='fixture',future_policy='official-history').answer(future)
        self.assertEqual(result['status'],'completed')
        self.assertEqual(calls[0][1]['items'][0]['timestamp'],'2023-05-11T12:00:00')
        client,_=self.client()
        with self.assertRaises(ValueError):
            HindsightMemory(client,reader,namespace='fixture').answer(future)


if __name__ == '__main__':
    unittest.main()
