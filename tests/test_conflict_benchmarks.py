"""Conflict benchmark contracts: synthetic data, deterministic models, zero paid APIs."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


class Embedding:
    name = 'fake-embedding'
    device = 'cpu'

    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(list(texts))
        return [[1., float('address' in text.lower()) + 1.] for text in texts]


class Reranker:
    name = 'fake-rerank'
    device = 'cpu'

    def rerank(self, question, texts):
        return [float(len(text)) for text in texts]


class Model:
    name = 'fake-reader'

    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def complete_json(self, task, instructions, data, **kwargs):
        self.calls.append(copy.deepcopy(data))
        if self.fail:
            raise TimeoutError('must not persist this arbitrary transport message')
        if task == 'conflict_judge':
            return {f'dim{i}_eval': {'pass': i != 2, 'reasoning': 'fixture'} for i in (1, 2, 3)}, {'total_tokens': 11}
        return {'answer': 'Austin'}, {'prompt_tokens': 10, 'completion_tokens': 2, 'total_tokens': 12}


class ConflictBenchmarkTests(unittest.TestCase):
    def mab_raw(self, source='factconsolidation_sh_6k'):
        return {'context': 'Here is a list of facts:\n0. The address is Seattle.\n1. The address is Austin.\n',
                'questions': ['What is the address?', 'Which address is current?'],
                'answers': [['Austin', 'AUSTIN'], ['Austin']],
                'metadata': {'source': source, 'question_types': ['GOLD_TYPE'], 'demo': 'GOLD_DEMO'}}

    def stale_raw(self, uid='private-uid', kind='T1'):
        return {'uid': uid, 'type': kind, 'M_old': 'SECRET_OLD', 'M_new': 'SECRET_NEW',
                'explanation': 'SECRET_EXPLANATION', 'relevant_session_index': [0],
                'timestamps': ['2024-01-01 10:00', '2025-01-01 10:00'],
                'haystack_session': [[{'role': 'user', 'content': 'Old address Seattle.', 'has_answer': True}],
                                     [{'role': 'user', 'content': 'New address Austin.'}]],
                'probing_queries': {f'dim{i}_query': f'Question {i}?' for i in (1, 2, 3)}}

    def scenes(self, benchmark):
        from evaluation.public_benchmarks import memoryagentbench_cr as mab, stale
        if benchmark == 'memoryagentbench-cr':
            return mab.parse_rows([self.mab_raw()])
        return stale.parse_rows([self.stale_raw()])

    def test_locks_add_without_changing_existing_sources(self):
        from evaluation.public_benchmarks.datasets import SOURCES
        for key in ('duretrieval', 'longmemeval-s', 'longmemeval-oracle', 'memoryagentbench-cr', 'stale'):
            self.assertIn(key, SOURCES)
        for key in ('memoryagentbench-cr', 'stale'):
            for f in SOURCES[key]['files']:
                self.assertEqual(len(f['revision']), 40)
                self.assertEqual(len(f['sha256']), 64)
                self.assertGreater(f['bytes'], 0)

    def test_mab_schema_and_multigold_validation(self):
        from evaluation.public_benchmarks.memoryagentbench_cr import parse_rows
        self.assertEqual(len(parse_rows([self.mab_raw()])[0].questions), 2)
        for field in ('answers', 'questions', 'context'):
            raw = self.mab_raw(); raw[field] = []
            with self.subTest(field=field), self.assertRaises(ValueError):
                parse_rows([raw])
        raw = self.mab_raw(); raw['answers'][0] = ['the']
        with self.assertRaises(ValueError):
            parse_rows([raw])

    def test_official_substring_normalization_and_boundaries(self):
        from evaluation.public_benchmarks.memoryagentbench_cr import substring_exact_match
        self.assertTrue(substring_exact_match('The AUSTIN, Texas.', ['Dallas', 'austin texas']))
        self.assertTrue(substring_exact_match('cartography', ['art']))  # upstream substring, not word boundary
        self.assertTrue(substring_exact_match('New-York', ['newyork']))
        self.assertFalse(substring_exact_match('Seattle', ['Austin']))
        self.assertFalse(substring_exact_match('', ['Austin']))

    def test_runtime_view_is_a_strict_whitelist_for_both_datasets(self):
        from evaluation.public_benchmarks.conflict_data import runtime_view
        for benchmark in ('memoryagentbench-cr', 'stale'):
            scene = self.scenes(benchmark)[0]
            view = runtime_view(scene, scene.questions[0])
            self.assertEqual(set(view), {'context', 'question'})
            text = json.dumps(view)
            for secret in ('SECRET_', 'GOLD_', 'has_answer', 'question_types', 'relevant_session_index', 'private-uid'):
                self.assertNotIn(secret, text)

    def test_stale_schema_preserves_all_sessions_and_rejects_dates_or_dimensions(self):
        from evaluation.public_benchmarks.stale import parse_rows
        row = self.stale_raw()
        scene = parse_rows([row])[0]
        self.assertEqual([q.dimension for q in scene.questions], ['SR', 'PR', 'IPA'])
        self.assertIn('2024-01-01 10:00', scene.context)
        self.assertIn('Old address Seattle.', scene.context)
        for edit in ('date', 'probe', 'type', 'role'):
            raw = copy.deepcopy(row)
            if edit == 'date': raw['timestamps'].pop()
            if edit == 'probe': raw['probing_queries'].pop('dim2_query')
            if edit == 'type': raw['type'] = 'T3'
            if edit == 'role': raw['haystack_session'][0][0]['role'] = 'system'
            with self.subTest(edit=edit), self.assertRaises(ValueError): parse_rows([raw])

    def test_chunks_reconstruct_context_and_preserve_fact_serials(self):
        from evaluation.public_benchmarks.conflict_hybrid import chunk_context
        context = 'Header\n' + ''.join(f'{i}. Fact {i} is important.\n' for i in range(200))
        chunks = chunk_context(context, 180)
        self.assertEqual(''.join(c['text'] for c in chunks), context)
        self.assertEqual(chunks[-1]['char_end'], len(context))
        self.assertTrue(all(context[c['char_start']:c['char_end']] == c['text'] for c in chunks))
        for i in range(200): self.assertEqual(sum(f'{i}. Fact {i} is important.' in c['text'] for c in chunks), 1)

    def test_index_is_once_per_context_and_batched_not_per_question(self):
        from evaluation.public_benchmarks.conflict_hybrid import HybridIndex
        scene = self.scenes('memoryagentbench-cr')[0]; embed = Embedding()
        idx = HybridIndex(scene.context, embed, Reranker(), chunk_chars=200, batch_size=2)
        for q in scene.questions: idx.search(q.text, top_k=1, candidate_limit=2, max_chars=1000)
        self.assertEqual(embed.calls[0], [scene.context])
        self.assertEqual(len(embed.calls), 1 + len(scene.questions))
        text = ''.join(f'{i}. A fact.\n' for i in range(100))
        e = Embedding(); large = HybridIndex(text, e, Reranker(), chunk_chars=100, batch_size=2)
        self.assertGreater(len(large.chunks), 2)
        self.assertTrue(all(len(batch) <= 2 for batch in e.calls))
        self.assertEqual(sum(map(len, e.calls)), len(large.chunks))

    def test_no_gold_reaches_index_or_model(self):
        from evaluation.public_benchmarks.conflict_runner import run_predictions, make_plan
        scenes = self.scenes('stale'); model = Model(); embed = Embedding()
        with tempfile.TemporaryDirectory() as d:
            plan, selected = make_plan('stale', scenes, {}, max_questions=3)
            report = run_predictions(selected, plan, Path(d), embed, Reranker(), model)
        self.assertEqual(report['completed'], 3)
        self.assertEqual(len(embed.calls), 4)
        for data in model.calls:
            self.assertEqual(set(data), {'context', 'question'})
            for key in ('SECRET_', 'has_answer', 'M_old', 'M_new', 'explanation', 'type'):
                self.assertNotIn(key, json.dumps(data))

    def test_identical_sh_mh_contexts_share_one_index_and_cache_across_resume(self):
        from evaluation.public_benchmarks.memoryagentbench_cr import parse_rows
        from evaluation.public_benchmarks.conflict_runner import make_plan, run_predictions
        scenes = parse_rows([self.mab_raw(), self.mab_raw('factconsolidation_mh_6k')])
        plan, selected = make_plan('memoryagentbench-cr', scenes, {})
        with tempfile.TemporaryDirectory() as d:
            embed = Embedding()
            first = run_predictions(selected, plan, Path(d), embed, Reranker(), Model(), max_calls=2)
            self.assertEqual(len(embed.calls), 3)  # one context encoding + two queries
            self.assertEqual(first['missing'], 2)
            again = Embedding()
            done = run_predictions(selected, plan, Path(d), again, Reranker(), Model(), resume=True)
            self.assertEqual(len(again.calls), 2)  # remaining queries; original vector batch reused
            self.assertEqual(done['indexing']['contexts_built'], 1)
            self.assertEqual(done['indexing']['build_attempts'], 2)
            self.assertEqual(done['completed'], 4)

    def test_budget_counts_separators_and_bad_vectors_fail_closed(self):
        from evaluation.public_benchmarks.conflict_hybrid import HybridIndex
        context = 'First fact here.\nSecond fact here.\nThird fact here.\n'
        idx = HybridIndex(context, Embedding(), Reranker(), chunk_chars=32)
        chunks, stats = idx.search('where?', top_k=3, candidate_limit=3, max_chars=34)
        self.assertLessEqual(len('\n\n'.join(c['text'] for c in chunks)), 34)
        class BadEmbedding(Embedding):
            def embed(self, texts): return [[float('nan'), 1.] for _ in texts]
        with self.assertRaises(ValueError): HybridIndex(context, BadEmbedding(), Reranker())

    def test_official_metric_matches_pinned_upstream_function_on_adversarial_strings(self):
        # Frozen upstream semantic contract, including the surprising inside-word match.
        from evaluation.public_benchmarks.memoryagentbench_cr import substring_exact_match
        for prediction, gold, expected in [('The (United States).', ['United States'], True),
                ('x AUSTIN y', ['Austin'], True), ('other', ['Austin'], False),
                ('New—York', ['New York'], False), ('cart', ['art'], True)]:
            with self.subTest(prediction=prediction):
                self.assertEqual(substring_exact_match(prediction, gold), expected)

    def test_stratification_and_invalid_subset_fail_closed(self):
        from evaluation.public_benchmarks.memoryagentbench_cr import parse_rows
        from evaluation.public_benchmarks.conflict_runner import make_plan
        rows = parse_rows([self.mab_raw('factconsolidation_sh_32k'), self.mab_raw('factconsolidation_mh_64k')])
        plan, selected = make_plan('memoryagentbench-cr', rows, {}, subset=['32k/64k'], max_questions=2)
        self.assertEqual(len(plan['ids']), 2)
        self.assertEqual(len(selected), 2)
        self.assertEqual(make_plan('memoryagentbench-cr', rows[::-1], {}, max_questions=2)[0]['ids'], plan['ids'])
        with self.assertRaises(ValueError): make_plan('memoryagentbench-cr', rows, {}, subset=['typo'])
        with self.assertRaises(ValueError): make_plan('stale', self.scenes('stale'), {}, max_questions=2)

    def test_resume_failures_denominators_and_immutable_configuration(self):
        from evaluation.public_benchmarks.conflict_runner import make_plan, run_predictions
        scene = self.scenes('memoryagentbench-cr')
        plan, selected = make_plan('memoryagentbench-cr', scene, {})
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); bad = Model(fail=True)
            first = run_predictions(selected, plan, root, Embedding(), Reranker(), bad)
            self.assertEqual((first['planned'], first['failed'], first['accuracy']), (2, 2, 0.))
            with self.assertRaises(ValueError): run_predictions(selected, plan, root, Embedding(), Reranker(), Model())
            good = Model()
            unchanged = run_predictions(selected, plan, root, Embedding(), Reranker(), good, resume=True)
            self.assertEqual(len(good.calls), 0)
            self.assertEqual(unchanged['failed'], 2)
            done = run_predictions(selected, plan, root, Embedding(), Reranker(), good, retry_failed=True)
            self.assertEqual((done['correct'], done['planned']), (2, 2))
            self.assertEqual(len(list((root/'predictions/attempts').glob('*/*.json'))), 2)
            self.assertTrue((root/'summary.md').is_file())
            self.assertEqual(json.loads((root/'summary.json').read_text())['accuracy'], 1.)
            with self.assertRaises(ValueError):
                run_predictions(selected, plan, root, Embedding(), Reranker(), good, resume=True, top_k=1)

    def test_stale_strict_judge_coverage_and_dimension_aggregates(self):
        from evaluation.public_benchmarks.stale import parse_judgment
        from evaluation.public_benchmarks.conflict_runner import make_plan, run_predictions, score_predictions
        valid = {f'dim{i}_eval': {'pass': i != 2, 'reasoning': 'fixture'} for i in (1, 2, 3)}
        self.assertEqual(parse_judgment(valid), {'SR': True, 'PR': False, 'IPA': True})
        for change in ('missing', 'string', 'integer'):
            value = copy.deepcopy(valid)
            if change == 'missing': value.pop('dim2_eval')
            else: value['dim2_eval']['pass'] = 'true' if change == 'string' else 1
            with self.assertRaises(ValueError): parse_judgment(value)
        plan, scenes = make_plan('stale', self.scenes('stale'), {})
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); run_predictions(scenes, plan, root, Embedding(), Reranker(), Model())
            judge = Model()
            r = score_predictions(scenes, plan, root, judge, judge_prompt='fixture')
            self.assertEqual((r['correct'], r['planned'], r['judge_errors']), (2, 3, 0))
            self.assertEqual(r['by_dimension']['PR']['accuracy'], 0.)
            self.assertEqual(r['by_type']['T1']['planned'], 3)
            self.assertEqual(len(judge.calls), 1)  # official one call per scene, not three
            self.assertIn('SECRET_NEW', json.dumps(judge.calls))  # Gold only enters independent scorer

    def test_dry_run_cannot_construct_models(self):
        from evaluation.public_benchmarks.conflict_runner import dry_run, make_plan
        plan, scenes = make_plan('stale', self.scenes('stale'), {})
        with tempfile.TemporaryDirectory() as d, patch('socket.socket.connect', side_effect=AssertionError('network')):
            r = dry_run(scenes, plan, Path(d))
            self.assertEqual(r['status'], 'dry_run')
            self.assertEqual(r['llm_calls'], 0)
            self.assertIsNone(r['accuracy'])
            self.assertEqual(r['runtime_view_checks'], 3)

    def test_cli_dry_run_never_constructs_reader_embedding_or_judge(self):
        from evaluation.public_benchmarks import conflicts
        from harness.qa import providers
        with tempfile.TemporaryDirectory() as d, \
                patch.object(conflicts, 'verify', return_value=(Path(d), {'files': []})), \
                patch.object(conflicts, 'load', return_value=self.scenes('stale')), \
                patch.object(providers, 'configured_model', side_effect=AssertionError('paid model factory')), \
                patch.object(providers, 'ChatModel', side_effect=AssertionError('paid judge factory')), \
                patch.object(providers, 'LocalEnglishBGE', side_effect=AssertionError('embedding factory')):
            args = ['run', 'stale', '--output', d, '--dry-run']
            self.assertEqual(conflicts.main(args), 0)
            self.assertEqual(conflicts.main(['score', 'stale', '--output', d, '--dry-run']), 0)

    def test_judge_failure_is_not_a_semantic_pass_and_stays_in_denominator(self):
        from evaluation.public_benchmarks.conflict_runner import make_plan, run_predictions, score_predictions
        class BrokenJudge(Model):
            def complete_json(self, *args, **kwargs):
                return {'dim1_eval': {'pass': True, 'reasoning': 'only one dimension'}}, {'total_tokens': 7}
        plan, scenes = make_plan('stale', self.scenes('stale'), {})
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run_predictions(scenes, plan, root, Embedding(), Reranker(), Model())
            failed = score_predictions(scenes, plan, root, BrokenJudge(), judge_prompt='same rubric')
            self.assertEqual((failed['accuracy'], failed['judge_errors'], failed['judged']), (0., 3, 0))
            fixed = score_predictions(scenes, plan, root, Model(), judge_prompt='same rubric', retry_failed=True)
            self.assertEqual((fixed['correct'], fixed['planned'], fixed['judge_errors']), (2, 3, 0))
            self.assertEqual(fixed['all_attempt_usage']['known_usage_sum']['total_tokens'], 54)

    def test_index_failure_is_recorded_without_reader_calls(self):
        from evaluation.public_benchmarks.conflict_runner import make_plan, run_predictions
        class BrokenEmbedding(Embedding):
            def embed(self, texts): raise RuntimeError('no GPU')
        plan, scenes = make_plan('memoryagentbench-cr', self.scenes('memoryagentbench-cr'), {})
        with tempfile.TemporaryDirectory() as d:
            model = Model()
            report = run_predictions(scenes, plan, Path(d), BrokenEmbedding(), Reranker(), model)
            self.assertEqual((report['planned'], report['failed'], report['accuracy']), (2, 2, 0.))
            self.assertEqual(model.calls, [])
            self.assertEqual(report['llm_calls_recorded'], 0)

    def test_real_loader_schema_and_checksum_reject_tampered_fixture(self):
        import hashlib
        from evaluation.public_benchmarks.datasets import verify
        from evaluation.public_benchmarks import datasets
        from evaluation.public_benchmarks.stale import load_data
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); folder = root/'stale'; folder.mkdir()
            body = json.dumps([self.stale_raw()]).encode()
            entry = {'file': 'T1_T2_400_FULL.json', 'bytes': len(body), 'sha256': hashlib.sha256(body).hexdigest()}
            spec = {'files': [entry]}
            (folder/entry['file']).write_bytes(body)
            (folder/'download-manifest.json').write_text(json.dumps({'benchmark': 'stale', **spec}))
            with patch.dict(datasets.SOURCES, {'stale': spec}):
                self.assertEqual(verify('stale', root)[0], folder)
                self.assertEqual(len(load_data(folder)), 1)
                (folder/entry['file']).write_bytes(body.replace(b'Seattle', b'xxxxxxx'))
                with self.assertRaises(ValueError): verify('stale', root)


if __name__ == '__main__':
    unittest.main()
