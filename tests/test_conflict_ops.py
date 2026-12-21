"""K0-2 execution gates and offline evidence diagnostics; no external models."""

import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation.public_benchmarks.common import atomic_json, digest
import test_conflict_benchmarks as fixtures
from test_conflict_benchmarks import Embedding, Model, Reranker


class ConflictOpsTests(unittest.TestCase):
    def fixture(self):
        return fixtures.ConflictBenchmarkTests()

    def test_judge_payload_uses_official_dim_numbers_without_changing_labels(self):
        from evaluation.public_benchmarks.stale import judge_payload
        scene = self.fixture().scenes('stale')[0]
        predictions = {q.key: {'status': 'completed', 'hypothesis': 'response-'+q.dimension} for q in scene.questions}
        data = judge_payload(scene, predictions)
        self.assertEqual(list(data['responses']), ['dim1', 'dim2', 'dim3'])
        self.assertEqual(data['responses']['dim2']['response'], 'response-PR')
        self.assertEqual(data['ground_truth_context'], scene.gold)
        self.assertEqual(data['responses']['dim3']['question'], scene.questions[2].text)
        self.assertNotIn('SR', data['responses'])

    def test_cuda_wrapper_fails_on_runtime_fallback(self):
        from evaluation.public_benchmarks.conflict_runtime import RequireCuda
        e = Embedding(); wrapped = RequireCuda(e)
        with self.assertRaises(RuntimeError): wrapped.embed(['probe'])
        e.device = 'cuda'
        self.assertEqual(wrapped.embed(['probe']), [[1., 1.]])
        r = Reranker(); r.device = 'cuda'; guarded = RequireCuda(r)
        self.assertEqual(guarded.rerank('q', ['text']), [4.])
        r.device = 'cpu'
        with self.assertRaises(RuntimeError): guarded.rerank('q', ['text'])

    def test_missing_credentials_are_named_without_printing_values(self):
        from evaluation.public_benchmarks.conflict_workflow import check_credentials
        env = {'DEEPSEEK_BASE_URL': 'https://secret.example/token', 'DEEPSEEK_MODEL': 'reader',
               'DEEPSEEK_API_KEY': 'TOP_SECRET', 'JUDGE_BASE_URL': 'https://judge.example/v1', 'JUDGE_MODEL': 'judge'}
        output = io.StringIO()
        with contextlib.redirect_stdout(output): missing = check_credentials(env)
        self.assertEqual(missing, ['JUDGE_API_KEY'])
        self.assertNotIn('TOP_SECRET', output.getvalue())
        self.assertNotIn('secret.example', output.getvalue())
        self.assertIn('reader', output.getvalue())

    def test_auth_and_format_failures_are_not_retried_as_network_flakes(self):
        import httpx
        from evaluation.public_benchmarks.conflict_runtime import failure_metadata
        for code in (401, 403, 400, 503, 429):
            request = httpx.Request('GET', 'https://secret.example/TOP_SECRET')
            cause = httpx.HTTPStatusError('TOP_SECRET', request=request, response=httpx.Response(code))
            wrapper = RuntimeError('TOP_SECRET'); wrapper.__cause__ = cause
            metadata = failure_metadata(wrapper)
            self.assertEqual(metadata['transient'], code in (429,503))
            self.assertNotIn('TOP_SECRET', json.dumps(metadata))
        self.assertFalse(failure_metadata(ValueError('bad judge JSON'))['transient'])
        self.assertTrue(failure_metadata(TimeoutError())['transient'])

    def test_gpu_selection_and_library_environment_preserve_parent(self):
        from evaluation.public_benchmarks.conflict_workflow import gpu_environment
        rows = [{'index': 0, 'free_mib': 24000}, {'index': 6, 'free_mib': 23000}]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); (root/'cudnn/lib').mkdir(parents=True); (root/'cublas/lib').mkdir(parents=True)
            env = {'LD_LIBRARY_PATH': '/old', 'PYTHONPATH': '/previous'}
            with patch('evaluation.public_benchmarks.conflict_workflow.gpu_inventory', return_value=rows):
                actual = gpu_environment(env, libraries=root)
            self.assertEqual(actual['CUDA_VISIBLE_DEVICES'], '6')
            self.assertIn(str(root/'cudnn/lib'), actual['LD_LIBRARY_PATH'])
            self.assertIn(str(root/'cublas/lib'), actual['LD_LIBRARY_PATH'])
            self.assertTrue(actual['LD_LIBRARY_PATH'].endswith('/old'))
            self.assertEqual(env['PYTHONPATH'], '/previous')

    def _smoke_run(self, root, benchmark):
        from evaluation.public_benchmarks.conflict_runner import make_plan, run_predictions, score_predictions
        scenes = self.fixture().scenes(benchmark)
        plan, scenes = make_plan(benchmark, scenes, {})
        e, r = Embedding(), Reranker(); e.device = r.device = 'cuda'
        run_predictions(scenes, plan, root, e, r, Model())
        if benchmark == 'stale': score_predictions(scenes, plan, root, Model(), judge_prompt='fixture')
        return root

    def test_smoke_gate_checks_devices_missing_and_judge_counts(self):
        from evaluation.public_benchmarks.conflict_workflow import validate_run
        with tempfile.TemporaryDirectory() as d:
            root = self._smoke_run(Path(d), 'stale')
            result = validate_run(root, 'stale', 3)
            self.assertEqual(result['embedding_devices'], ['cuda'])
            self.assertEqual(result['rerank_devices'], ['cuda'])
            checkpoint = next((root/'predictions/checkpoints').glob('*.json'))
            old = json.loads(checkpoint.read_text()); broken = {**old, 'retrieval': {**old['retrieval'], 'rerank_device': 'cpu'}}
            atomic_json(checkpoint, broken)
            with self.assertRaises(ValueError): validate_run(root, 'stale', 3)
            atomic_json(checkpoint, old); checkpoint.unlink()
            with self.assertRaises(ValueError): validate_run(root, 'stale', 3)

    def test_retry_budget_counts_records_once_not_three_judge_dimensions(self):
        from evaluation.public_benchmarks.conflict_workflow import retry_count, reserve_retry
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); atomic_json(root/'predictions/run.json', {'ids': ['q1', 'q2']})
            atomic_json(root/'predictions/checkpoints'/f'{digest("q1")}.json', {'status': 'failed'})
            self.assertEqual(retry_count(root, 'run'), 2)
            atomic_json(root/'judgments/run.json', {'ids': ['scene']})
            atomic_json(root/'judgments/checkpoints'/f'{digest("scene")}.json', {'status': 'failed'})
            self.assertEqual(retry_count(root, 'score'), 1)
            state = {}
            reserve_retry(state, 'score', root/'state.json')
            with self.assertRaises(ValueError): reserve_retry(state, 'score', root/'state.json')

    def test_premise_and_mh_diagnostics_do_not_claim_causal_proof(self):
        from evaluation.public_benchmarks.conflict_badcases import cr_diagnostic, stale_diagnostic
        fixture = self.fixture(); scene = fixture.scenes('memoryagentbench-cr')[0]; q = scene.questions[0]
        p = {'status': 'completed', 'hypothesis': 'Seattle', 'contexts': [{'id': 'c-00000000', 'text': scene.context,
             'char_start': 0, 'char_end': len(scene.context), 'score': 1.}], 'retrieval': {'rrf_top_ids': ['c-00000000']}}
        row = cr_diagnostic(scene, q, p, chunk_chars=1200)
        self.assertTrue(row['gold_string_in_top16'])
        self.assertFalse(row['complete_support_verified'])
        self.assertNotIn('reader_reasoning_error_confirmed', row['signals'])
        stale_scene = fixture.scenes('stale')[0]
        stale_p = {**p, 'contexts': [{'id': 'c-00000000', 'text': stale_scene.context,
                    'char_start': 0, 'char_end': len(stale_scene.context), 'score': 1.}]}
        row = stale_diagnostic(stale_scene, stale_scene.questions[1], stale_p, False, chunk_chars=1200)
        self.assertIn('premise_acceptance_candidate', row['signals'])
        self.assertFalse(row['causal_attribution_verified'])

    def test_offline_report_accepts_failed_denominators_and_writes_real_cases(self):
        from evaluation.public_benchmarks.conflict_badcases import build_report
        from evaluation.public_benchmarks.conflict_runner import make_plan, run_predictions, score_predictions
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); cr, stale = root/'cr', root/'stale'
            cs = self.fixture().scenes('memoryagentbench-cr'); cp, cs = make_plan('memoryagentbench-cr', cs, {})
            run_predictions(cs, cp, cr, Embedding(), Reranker(), Model(fail=True))
            ss = self.fixture().scenes('stale'); sp, ss = make_plan('stale', ss, {})
            run_predictions(ss, sp, stale, Embedding(), Reranker(), Model())
            score_predictions(ss, sp, stale, Model(), judge_prompt='fixture')
            result = build_report(cs, cp, cr, ss, sp, stale, root/'badcases.md')
            self.assertEqual(result['cr']['planned'], 2)
            self.assertEqual(result['cr']['failed'], 2)
            self.assertEqual(result['stale']['correct'], 2)
            self.assertTrue((root/'badcases.md').is_file())
            self.assertIn('Question 2?', (root/'badcases.md').read_text())
            self.assertTrue((root/'badcases.json').is_file())

    def test_failed_smoke_blocks_all_core_stages(self):
        from evaluation.public_benchmarks import conflict_workflow as flow
        from types import SimpleNamespace
        env = {k: 'fixture' for k in flow.VARIABLES}
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, env), \
                patch.object(flow, 'ROOT', Path(d)), \
                patch.object(flow, 'gpu_environment', return_value={**env, 'CUDA_VISIBLE_DEVICES': '6'}), \
                patch.object(flow.subprocess, 'run', return_value=SimpleNamespace(returncode=0)), \
                patch.object(flow.subprocess, 'check_output', return_value='abc123\n'), \
                patch.object(flow, '_stage', return_value=1) as stage:
            self.assertEqual(flow.main(['all', '--no-proxy']), 1)
            self.assertEqual(stage.call_count, 1)
            self.assertEqual(stage.call_args.args[0], 'cr-quick')

    def test_core_without_existing_smoke_gate_makes_no_paid_stage_call(self):
        from evaluation.public_benchmarks import conflict_workflow as flow
        from types import SimpleNamespace
        env = {k: 'fixture' for k in flow.VARIABLES}
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, env), \
                patch.object(flow, 'ROOT', Path(d)), \
                patch.object(flow, 'gpu_environment', return_value={**env, 'CUDA_VISIBLE_DEVICES': '6'}), \
                patch.object(flow.subprocess, 'run', return_value=SimpleNamespace(returncode=0)), \
                patch.object(flow.subprocess, 'check_output', return_value='abc123\n'), \
                patch.object(flow, '_stage') as stage:
            self.assertEqual(flow.main(['core', '--no-proxy']), 1)
            stage.assert_not_called()


if __name__ == '__main__':
    unittest.main()
