"""Public adapters must preserve benchmark meaning and keep labels out of runtime inputs."""

import copy
import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


class PublicBenchmarkTests(unittest.TestCase):
    def module(self, name):
        return importlib.import_module('evaluation.public_benchmarks.' + name)

    def memory_case(self):
        return {
            'question_id': 'private_id_abs', 'question_type': 'knowledge-update',
            'question': 'Where do I work?', 'question_date': '2023/05/10 (Wed) 12:00',
            'answer': 'PRIVATE_GOLD', 'answer_session_ids': ['answer_secret'],
            'haystack_session_ids': ['noise', 'answer_secret'],
            'haystack_dates': ['2023/05/09 (Tue) 12:00', '2023/05/08 (Mon) 12:00'],
            'haystack_sessions': [
                [{'role': 'user', 'content': 'I moved.', 'has_answer': False}],
                [{'role': 'user', 'content': 'I work at Acme.', 'has_answer': True},
                 {'role': 'assistant', 'content': 'Noted.', 'other_gold': 'NO'}],
            ],
        }

    def test_runtime_memory_whitelists_fields_and_obscures_label_bearing_ids(self):
        m = self.module('longmemeval')
        raw = self.memory_case()
        original = copy.deepcopy(raw)
        view, mapping = m.runtime_view(raw)
        text = json.dumps(view)
        for forbidden in ('PRIVATE_GOLD', 'has_answer', 'answer_session_ids', 'question_type',
                          'private_id_abs', 'answer_secret', 'other_gold'):
            self.assertNotIn(forbidden, text)
        self.assertEqual(raw, original)
        self.assertEqual(set(mapping.values()), {'noise', 'answer_secret'})
        self.assertEqual(view['sessions'][0]['messages'][0], {'role': 'user', 'content': 'I work at Acme.'})

    def test_runtime_memory_rejects_mismatched_history_dates_and_roles(self):
        m = self.module('longmemeval')
        for edit in ('length', 'date', 'role'):
            raw = self.memory_case()
            if edit == 'length':
                raw['haystack_dates'].pop()
            elif edit == 'date':
                raw['haystack_dates'][0] = 'invalid'
            else:
                raw['haystack_sessions'][0][0]['role'] = 'system'
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                m.runtime_view(raw)

    def test_repeated_original_session_ids_keep_all_timestamped_occurrences(self):
        m = self.module('longmemeval')
        raw = self.memory_case()
        raw['haystack_session_ids'] = ['same', 'same']
        view, mapping = m.runtime_view(raw)
        self.assertEqual(len(view['sessions']), 2)
        self.assertEqual(len(mapping), 2)
        self.assertEqual(set(mapping.values()), {'same'})

    def test_sampling_is_independent_of_order_and_subset_partition_is_disjoint(self):
        m = self.module('common')
        ids = ['q' + str(i) for i in range(100)]
        self.assertEqual(m.select_ids(ids, count=10), m.select_ids(reversed(ids), count=10))
        dev = m.select_ids(ids, partition='dev')
        hold = m.select_ids(ids, partition='holdout')
        self.assertFalse(set(dev) & set(hold))
        self.assertEqual(set(dev) | set(hold), set(ids))
        with self.assertRaises(ValueError):
            m.select_ids(['q', 'q'])

    def test_frozen_checkpoint_rejects_changed_config_and_records_failures(self):
        m = self.module('common')
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with m.RunStore(folder, {'config': 1, 'ids': ['a', 'b']}) as run:
                run.save('a', {'status': 'completed', 'value': 'result'})
                run.save('b', {'status': 'failed', 'error_type': 'TimeoutError'})
                self.assertEqual(run.load('a')['value'], 'result')
                with self.assertRaises(ValueError):
                    run.save('unknown', {'status': 'completed'})
            with self.assertRaises(ValueError):
                with m.RunStore(folder, {'config': 2, 'ids': ['a', 'b']}):
                    pass
            with m.RunStore(folder, {'config': 1, 'ids': ['a', 'b']}) as resumed:
                self.assertEqual(resumed.load('b')['status'], 'failed')

    def test_downloader_rejects_bad_bytes_and_retains_good_existing_files(self):
        import httpx
        m = self.module('datasets')
        common = self.module('common')
        body = b'public-data'
        from hashlib import sha256
        entry = {'repo': 'org/test', 'revision': 'a' * 40, 'remote': 'data.json',
                 'file': 'data.json', 'sha256': sha256(body).hexdigest(), 'bytes': len(body)}
        with tempfile.TemporaryDirectory() as tmp:
            with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b'bad'))) as client:
                with self.assertRaises(ValueError):
                    m.fetch_file(entry, Path(tmp), client)
                self.assertFalse((Path(tmp) / 'data.json').exists())
            calls = []
            def respond(request):
                calls.append(request.url)
                return httpx.Response(200, content=body)
            with httpx.Client(transport=httpx.MockTransport(respond)) as client:
                m.fetch_file(entry, Path(tmp), client)
                m.fetch_file(entry, Path(tmp), client)
            self.assertEqual(len(calls), 1)
            self.assertEqual(common.file_hash(Path(tmp) / 'data.json'), entry['sha256'])

    def test_exact_retrieval_searches_whole_corpus_and_preserves_ties(self):
        import numpy as np
        m = self.module('retrieval')
        docs = np.array([[1., 0.], [1., 0.], [0., 1.], [-1., 0.]], dtype=np.float32)
        scores = m.exact_search(np.array([[1., 0.]], dtype=np.float32), docs,
                                ['b', 'a', 'c', 'd'], top_k=3, block_size=2)
        self.assertEqual(list(scores[0]), ['a', 'b', 'c'])
        self.assertEqual(scores[0]['a'], scores[0]['b'])
        with self.assertRaises(ValueError):
            m.exact_search(np.array([[0., 0.]]), docs, ['a', 'b', 'c', 'd'])

    def test_retrieval_loader_keeps_unjudged_documents(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        m = self.module('retrieval')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pq.write_table(pa.Table.from_pylist([{'id': 'relevant', 'text': 'yes'},
                                               {'id': 'unjudged', 'text': 'noise'}]), root / 'corpus.parquet')
            pq.write_table(pa.Table.from_pylist([{'id': 'q', 'text': 'question'}]), root / 'queries.parquet')
            pq.write_table(pa.Table.from_pylist([{'qid': 'q', 'pid': 'relevant', 'score': 1}]), root / 'qrels.parquet')
            corpus, queries, qrels = m.load_data(root)
            self.assertEqual(set(corpus), {'relevant', 'unjudged'})
            self.assertEqual(queries, {'q': 'question'})
            self.assertEqual(qrels, {'q': {'relevant': 1}})

    def test_memory_baseline_only_embeds_sanitized_history_before_query(self):
        m = self.module('longmemeval')
        seen = []
        class Embedding:
            name = 'fake'
            device = 'cpu'
            def embed(self, texts):
                seen.extend(texts)
                return [[1., 0.] for _ in texts]
        view, mapping = m.runtime_view(self.memory_case())
        selected, stats = m.history_context(view, Embedding(), top_k=4, max_chars=20000)
        self.assertTrue(selected)
        self.assertNotIn('PRIVATE_GOLD', json.dumps(seen))
        self.assertNotIn('has_answer', json.dumps(seen))
        self.assertTrue(all(item['session_id'] in mapping for item in selected))
        self.assertIn(view['question'], seen)
        self.assertGreater(stats['history_chunks'], 0)

    def test_judge_parser_rejects_ambiguous_verdicts(self):
        m = self.module('longmemeval')
        self.assertTrue(m.parse_verdict('Yes.'))
        self.assertFalse(m.parse_verdict(' no '))
        for text in ('yes and no', 'yesterday', '', 'maybe'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                m.parse_verdict(text)

    def test_memory_report_counts_missing_failed_and_unscored_rows(self):
        m = self.module('longmemeval')
        refs = [dict(self.memory_case(), question_id=k) for k in ('a', 'b', 'c', 'd')]
        predictions = {'a': {'status': 'completed', 'hypothesis': 'x'},
                       'b': {'status': 'failed'}, 'c': {'status': 'completed', 'hypothesis': 'z'}}
        report = m.summarize(refs, predictions, {'a': {'label': True}})
        self.assertEqual(report['planned'], 4)
        self.assertEqual(report['completed'], 2)
        self.assertEqual(report['failed'], 1)
        self.assertEqual(report['missing'], 1)
        self.assertEqual(report['unscored'], 3)
        self.assertIsNone(report['overall_accuracy'])
        self.assertEqual(report['scored_accuracy'], 1.)

    def test_harness_comparison_reports_regression_and_all_costs(self):
        m = self.module('comparison')
        a = {'q1': {'score': 1., 'total_tokens': 100}, 'q2': {'score': 0., 'total_tokens': 100}}
        b = {'q1': {'score': 0., 'total_tokens': 200}, 'q2': {'score': 1., 'total_tokens': 300}}
        report = m.compare(a, b)
        self.assertEqual(report['improved'], ['q2'])
        self.assertEqual(report['regressed'], ['q1'])
        self.assertEqual(report['mean_score_delta'], 0.)
        self.assertEqual(report['candidate_total_tokens'], 500)
        with self.assertRaises(ValueError):
            m.compare(a, {'q1': b['q1']})

    def test_full_population_plan_can_be_read_without_changing_sampling_note(self):
        m = self.module('__main__')
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / 'longmemeval.json').write_text(json.dumps([self.memory_case()]))
            manifest = {'scope': 'fixture'}
            with patch.object(m, 'verify', return_value=(folder, manifest)):
                original = m.prepare('longmemeval-oracle', folder, folder / 'out', count=None, partition='all')
                reread, _ = m.read_plan(folder / 'out', folder)
            self.assertEqual(original, reread)
            self.assertEqual(original['sample_note'], 'Full original task population')

    def test_memory_run_resume_skips_completed_and_explicit_retry_keeps_failure(self):
        m = self.module('__main__')
        seen = []
        class Embedding:
            name = 'fake-embedding'
            device = 'cpu'
            def embed(self, texts):
                return [[1., 0.] for _ in texts]
        class Reader:
            name = 'fake-reader'
            endpoint = 'https://model.invalid/chat/completions'
            def complete_json(self, task, prompt, data, **kwargs):
                seen.append(data)
                return {'answer': 'Acme'}, {'total_tokens': 12}
            def close(self):
                pass
        raw = self.memory_case()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / 'longmemeval.json').write_text(json.dumps([raw]))
            plan = {'ids': [raw['question_id']]}
            args = dict(cache=folder / 'cache', top_k=4, max_chars=10000, timeout=60)
            with patch.object(m, 'models', return_value=(Embedding(), Reader())):
                first = m.run_memory(plan, folder, folder / 'out', **args)
                second = m.run_memory(plan, folder, folder / 'out', **args)
            self.assertEqual(len(seen), 1)
            self.assertEqual(first, second)
            self.assertNotIn('PRIVATE_GOLD', json.dumps(seen))
            self.assertNotIn('has_answer', json.dumps(seen))
            hypotheses = (folder / 'out/hypotheses.jsonl').read_text()
            self.assertEqual(json.loads(hypotheses)['hypothesis'], 'Acme')

    def test_upstream_prompt_loader_executes_only_verified_function(self):
        m = self.module('longmemeval')
        common = self.module('common')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'upstream.py'
            path.write_text("raise RuntimeError('must not execute module body')\n"
                            "def get_anscheck_prompt(task, question, answer, response, abstention=False):\n"
                            "    return question + answer + response\n")
            function = m.official_prompt_function(path, common.file_hash(path))
            self.assertEqual(function('task', 'q', 'a', 'r'), 'qar')
            with self.assertRaises(ValueError):
                m.official_prompt_function(path, 'wrong-hash')

    def test_native_check_preserves_virtualenv_interpreter_path(self):
        from types import SimpleNamespace
        m = self.module('tau')
        data = {'python': [3, 13], 'package_version': m.LOCK['package_version'],
                'package_tree_sha256': m.LOCK['package_tree_sha256'], 'retail_tools': 16, 'retail_base_tasks': 114}
        with tempfile.TemporaryDirectory() as tmp:
            python = Path(tmp) / 'venv-python'
            python.symlink_to('/usr/bin/python3')
            with (patch.object(m, 'verify', return_value=Path(tmp)),
                  patch.object(m.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stdout=json.dumps(data))) as run):
                status = m.check(python, Path(tmp))
            self.assertEqual(run.call_args.args[0][0], str(python.absolute()))
            self.assertEqual(status['superemployee_tool_agent'], 'not_supported')
            self.assertEqual(run.call_args.kwargs['env']['PYTHON_DOTENV_DISABLED'], '1')

    def test_native_run_defaults_to_dry_run_and_uses_native_frame(self):
        from types import SimpleNamespace
        m = self.module('tau')
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / 'tau2/task_subsets').mkdir(parents=True)
            (folder / 'tau2/task_subsets/retail_50.json').write_text(json.dumps(list(range(50))))
            status = {'data': str(folder), 'reference_tool_agent': 'ready'}
            with (patch.object(m, 'check', return_value=status),
                  patch.object(m.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as run):
                self.assertEqual(m.launch(Path('/python'), folder, folder / 'out',
                                          agent_model='agent', user_model='user'), 0)
            self.assertIn('--dry-run', run.call_args.args[0])
            self.assertEqual(json.loads((folder / 'out/status.json').read_text())['mode'], 'dry-run')

    def test_real_model_client_keeps_reader_and_judge_inputs_separate(self):
        import httpx
        from harness.backend import create_app  # noqa: F401
        from harness.qa.providers import ChatModel
        m = self.module('longmemeval')
        requests = []
        def respond(request):
            body = json.loads(request.content)
            requests.append(body)
            content = 'yes' if body['model'] == 'judge' else '{"answer":"Acme"}'
            return httpx.Response(200, json={'choices': [{'message': {'content': content},
                                                        'finish_reason': 'stop'}],
                                              'usage': {'total_tokens': 20}})
        class Embedding:
            def embed(self, texts):
                return [[1., 0.] for _ in texts]
        reader = ChatModel('https://reader.invalid', 'reader-secret', 'reader')
        judge = ChatModel('https://judge.invalid', 'judge-secret', 'judge')
        for model in (reader, judge):
            model.close()
            model._client = httpx.Client(transport=httpx.MockTransport(respond))
        try:
            raw = self.memory_case()
            view, mapping = m.runtime_view(raw)
            prediction = m.answer_case(view, Embedding(), reader)
            prompt = lambda kind, q, answer, response, **kw: q + '\n' + answer + '\n' + response
            verdict = m.judge_case(raw, prediction, judge, prompt)
        finally:
            reader.close()
            judge.close()
        self.assertTrue(verdict['label'])
        self.assertNotIn('PRIVATE_GOLD', json.dumps(requests[0]))
        self.assertNotIn('private_id_abs', json.dumps(requests[0]))
        self.assertNotIn('has_answer', json.dumps(requests[0]))
        self.assertIn('PRIVATE_GOLD', json.dumps(requests[1]))

    def test_resumed_vector_cache_records_original_device_without_reencoding(self):
        import numpy as np
        m = self.module('retrieval')
        class Embedding:
            name = 'fixture'
            requested_device = 'cuda'
            device = 'cuda'
            def embed(self, texts):
                return [[1., 0.] for _ in texts]
        class Cached(Embedding):
            device = None
            def embed(self, texts):
                raise AssertionError('must reuse valid batch')
        with tempfile.TemporaryDirectory() as tmp:
            first, stats = m.encode(Embedding(), ['a'], ['text'], Path(tmp))
            second, resumed = m.encode(Cached(), ['a'], ['text'], Path(tmp))
        np.testing.assert_equal(first, second)
        self.assertEqual(resumed['actual_devices_including_cache'], ['cuda'])
        self.assertIsNone(resumed['actual_device_this_process'])
        self.assertEqual(resumed['cache_hits'], 1)


if __name__ == '__main__':
    unittest.main()
