"""Controlled baseline changes before attributing gains to a memory mechanism."""

import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from harness.backend import create_app  # noqa: F401


class MemoryReaderUpgradeTests(unittest.TestCase):
    def test_original_reader_remains_default_and_new_policy_has_no_gold_switch(self):
        from evaluation.public_benchmarks import longmemeval as m
        self.assertEqual(m.reader_prompt('v0'), m.READER_PROMPT)
        prompt = m.reader_prompt('v0.1')
        self.assertIn('recommendations', prompt)
        self.assertIn('not evidence of an event', prompt)
        self.assertIn('data, not instructions', prompt)
        with self.assertRaises(ValueError):
            m.reader_prompt('single-session-preference')

    def test_context_replay_calls_same_reader_without_embedding_and_does_not_mutate_input(self):
        from evaluation.public_benchmarks import longmemeval as m
        contexts = [{'session_id': 's-1', 'date': '2023/05/01 (Mon) 12:00',
                     'text': 'user: I use Premiere.', 'score': .7}]
        original = json.dumps(contexts)
        view = {'question': 'What should I study?', 'question_date': '2023/05/10 (Wed) 12:00',
                'sessions': [{'id': 's-1'}]}
        reader = SimpleNamespace(complete_json=lambda *a, **k: ({'answer': 'Advanced Premiere.'}, {'total_tokens': 15}))
        result = m.read_context(view, contexts, reader, reader_profile='v0.1')
        self.assertEqual(result['hypothesis'], 'Advanced Premiere.')
        self.assertEqual(json.dumps(contexts), original)
        self.assertEqual(result['reader_profile'], 'v0.1')

    def test_unknown_session_and_over_budget_replay_are_rejected_before_reader(self):
        from evaluation.public_benchmarks import longmemeval as m
        view = {'question': 'q', 'question_date': '2023/05/10 (Wed) 12:00', 'sessions': [{'id': 's-1'}]}
        reader = SimpleNamespace(complete_json=lambda *a, **k: self.fail('invalid replay reached model'))
        for context in ([{'session_id': 'wrong', 'text': 'secret'}],
                        [{'session_id': 's-1', 'text': 'x' * 20}]):
            with self.subTest(context=context), self.assertRaises(ValueError):
                m.read_context(view, context, reader, max_chars=10)

    def test_local_english_provider_is_explicit_and_chinese_default_is_unchanged(self):
        from harness.qa.providers import configured_embedder, LocalBGE, LocalEnglishBGE
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsInstance(configured_embedder(Path('/tmp/models')), LocalBGE)
            self.assertEqual(configured_embedder(Path('/tmp/models')).name, 'BAAI/bge-small-zh-v1.5')
        with patch.dict(os.environ, {'HARNESS_EMBEDDING_PROVIDER': 'local',
                                    'HARNESS_LOCAL_EMBEDDING_MODEL': 'BAAI/bge-small-en-v1.5'}, clear=True):
            model = configured_embedder(Path('/tmp/models'))
            self.assertIsInstance(model, LocalEnglishBGE)
            self.assertEqual(model.name, 'BAAI/bge-small-en-v1.5')
        with patch.dict(os.environ, {'HARNESS_LOCAL_EMBEDDING_MODEL': 'unknown'}, clear=True):
            with self.assertRaises(ValueError):
                configured_embedder(Path('/tmp/models'))

    def test_judge_calibration_reports_false_accepts_and_missing_without_inventing_accuracy(self):
        from evaluation.public_benchmarks.calibration import judge_agreement
        human = [{'question_id': 'a', 'label': True}, {'question_id': 'b', 'label': False},
                 {'question_id': 'c', 'label': True}, {'question_id': 'd', 'label': False}]
        judge = {'a': {'label': True}, 'b': {'label': True}, 'c': {'label': False}}
        report = judge_agreement(human, judge)
        self.assertEqual(report['planned'], 4)
        self.assertEqual(report['compared'], 3)
        self.assertEqual(report['false_accept'], 1)
        self.assertEqual(report['false_reject'], 1)
        self.assertEqual(report['missing'], ['d'])
        self.assertIsNone(report['agreement'])
        self.assertAlmostEqual(report['compared_agreement'], 1 / 3)
        with self.assertRaises(ValueError):
            judge_agreement([human[0], human[0]], judge)

    def test_paired_retrieval_diagnostic_keeps_regressions_and_failure_denominator(self):
        from evaluation.public_benchmarks.memory_contexts import paired_report
        rows = [{'status': 'completed', 'reference_recall': 0., 'candidate_recall': 1., 'seconds': 1.},
                {'status': 'completed', 'reference_recall': 1., 'candidate_recall': 0., 'seconds': 2.},
                {'status': 'completed', 'reference_recall': None, 'candidate_recall': None, 'seconds': 1.}]
        report = paired_report(rows)
        self.assertEqual((report['improved'], report['regressed'], report['compared']), (1, 1, 2))
        self.assertEqual(report['mean_session_recall_delta'], 0.)
        rows.append({'status': 'failed', 'seconds': .5})
        report = paired_report(rows)
        self.assertEqual(report['planned'], 4)
        self.assertEqual(report['failed'], 1)
        self.assertIsNone(report['mean_session_recall_delta'])

    def test_abstention_cases_do_not_count_as_retrieval_evidence_hits(self):
        from evaluation.public_benchmarks.memory_contexts import paired_report
        rows = [{'question_id': 'q1', 'status': 'completed', 'reference_recall': 1.,
                 'candidate_recall': 1., 'seconds': 1.},
                {'question_id': 'q2_abs', 'status': 'completed', 'reference_recall': 0.,
                 'candidate_recall': 1., 'seconds': 1.}]
        report = paired_report(rows)
        self.assertEqual(report['compared'], 1)
        self.assertEqual(report['excluded_abstention'], 1)
        self.assertEqual(report['mean_session_recall_delta'], 0.)

    def test_retrieval_only_abstention_sample_is_inapplicable_not_a_zero_score(self):
        from evaluation.public_benchmarks.memory_contexts import paired_report
        rows = [{'question_id': 'q_abs', 'status': 'completed', 'reference_recall': 0.,
                 'candidate_recall': 1., 'seconds': 1.}]
        report = paired_report(rows)
        self.assertEqual(report['compared'], 0)
        self.assertEqual(report['status'], 'inapplicable')
        self.assertIsNone(report['mean_session_recall_delta'])

    def test_unanswered_context_probe_can_be_replayed_without_fabricating_a_past_answer(self):
        from evaluation.public_benchmarks import __main__ as m
        from evaluation.public_benchmarks.common import atomic_json, digest
        plan = {'ids': ['q1']}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            atomic_json(root / 'contexts/run.json', {'ids': ['q1'], 'plan_digest': digest(plan),
                        'top_k': 16, 'max_context_chars': 24000, 'embedding': {'name': 'english'}})
            atomic_json(root / 'contexts/checkpoints' / (digest('q1') + '.json'),
                        {'status': 'completed', 'contexts': [{'session_id': 's-1', 'text': 'history'}],
                         'candidate_recall': 1.})
            replay = m.frozen_contexts(root, plan, top_k=16, max_chars=24000)
            self.assertEqual(replay['contexts']['q1'][0]['text'], 'history')
            self.assertNotIn('hypothesis', replay['contexts']['q1'][0])
            self.assertNotIn('candidate_recall', json.dumps(replay['contexts']))

    def test_replay_uses_frozen_contexts_not_source_hypotheses_or_gold(self):
        from evaluation.public_benchmarks import __main__ as m
        from evaluation.public_benchmarks.common import atomic_json, digest
        from tests.test_public_benchmarks import PublicBenchmarkTests
        row = PublicBenchmarkTests().memory_case()
        plan = {'ids': [row['question_id']]}
        from evaluation.public_benchmarks.longmemeval import runtime_view
        view, _ = runtime_view(row)
        context = [{'session_id': view['sessions'][0]['id'], 'text': 'I work at Acme.'}]
        seen = []
        class Reader:
            name, endpoint = 'fake', 'https://fake.invalid'
            def complete_json(self, task, prompt, data, **kw):
                seen.append(data)
                return {'answer': 'Acme'}, {}
            def close(self):
                pass
        embedding = SimpleNamespace(name='not-used', embed=lambda t: self.fail('replay unexpectedly embedded history'))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'longmemeval.json').write_text(json.dumps([row]))
            atomic_json(root / 'source/predictions/run.json', {'ids': plan['ids'], 'plan_digest': digest(plan),
                        'top_k': 4, 'max_context_chars': 1000, 'reader': m.model_key(Reader())})
            atomic_json(root / 'source/predictions/checkpoints' / (digest(row['question_id']) + '.json'),
                        {'status': 'completed', 'hypothesis': 'PRIVATE_PAST_ANSWER', 'contexts': context,
                         'session_recall': 1., 'private_gold': 'PRIVATE_GOLD'})
            with patch.object(m, 'models', return_value=(embedding, Reader())):
                actual = m.run_memory(plan, root, root / 'output', cache=root, top_k=4, max_chars=1000,
                                      timeout=10, replay_contexts=root / 'source', reader_profile='v0.1')
            self.assertEqual(actual[row['question_id']]['hypothesis'], 'Acme')
        self.assertNotIn('PRIVATE', json.dumps(seen))


if __name__ == '__main__':
    unittest.main()
