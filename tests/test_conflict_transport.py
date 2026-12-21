"""Only metadata survives model-output failure; frozen prompts and providers stay intact."""

import json
import unittest
from unittest.mock import patch

import httpx


class ConflictTransportTests(unittest.TestCase):
    def invoke(self, body, *, responses=False, max_tokens=512):
        from evaluation.public_benchmarks.conflict_transport import DiagnosticChatModel
        requests = []
        def serve(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json=body)
        model = DiagnosticChatModel('https://fixture.test/v1/responses' if responses else 'https://fixture.test/v1',
                                    'SECRET_CREDENTIAL', 'fixture-model')
        model._client.close()
        model._client = httpx.Client(transport=httpx.MockTransport(serve))
        try:
            result = model.complete_json('conflict_reader', 'frozen prompt', {'context': 'text', 'question': 'q'}, max_tokens=max_tokens)
            return result, requests
        finally:
            model.close()

    def test_truncated_output_has_finish_reason_usage_without_raw_content(self):
        from evaluation.public_benchmarks.conflict_runtime import failure_metadata
        body = {'choices': [{'finish_reason': 'length', 'message': {'content': '{"answer":"SECRET_CREDENTIAL'}}],
                'usage': {'prompt_tokens': 30, 'completion_tokens': 512, 'total_tokens': 542, 'malicious': 'SECRET_CREDENTIAL'}}
        try:
            self.invoke(body)
            self.fail('truncation must remain a failure')
        except Exception as error:
            info = failure_metadata(error)
        self.assertEqual(info['diagnostic']['finish_reason'], 'length')
        self.assertEqual(info['diagnostic']['classification'], 'truncated')
        self.assertEqual(info['diagnostic']['completion_tokens'], 512)
        self.assertEqual(info['usage']['total_tokens'], 542)
        self.assertNotIn('SECRET_CREDENTIAL', json.dumps(info))

    def test_non_json_is_classified_without_relaxing_the_parser(self):
        from evaluation.public_benchmarks.conflict_runtime import failure_metadata
        try:
            self.invoke({'choices': [{'finish_reason': 'stop', 'message': {'content': 'Plain answer SECRET_CREDENTIAL'}}]})
            self.fail('not JSON')
        except Exception as error:
            d = failure_metadata(error)['diagnostic']
        self.assertEqual(d['classification'], 'non_json')
        self.assertEqual(d['finish_reason'], 'stop')
        self.assertNotIn('SECRET_CREDENTIAL', json.dumps(d))

    def test_success_has_identical_payload_and_output(self):
        answer = {'answer': 'Austin'}
        usage = {'prompt_tokens': 1, 'completion_tokens': 2, 'total_tokens': 3}
        result, requests = self.invoke({'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(answer)}}], 'usage': usage})
        self.assertEqual(result, (answer, usage))
        self.assertEqual(requests[0]['max_tokens'], 512)
        self.assertEqual(requests[0]['messages'][0]['content'], 'frozen prompt')
        self.assertEqual(requests[0]['response_format'], {'type': 'json_object'})

    def test_responses_api_incomplete_is_classified_as_truncation(self):
        from evaluation.public_benchmarks.conflict_runtime import failure_metadata
        body = {'status': 'incomplete', 'incomplete_details': {'reason': 'max_output_tokens'},
                'output': [], 'usage': {'input_tokens': 10, 'output_tokens': 2400, 'total_tokens': 2410}}
        try:
            self.invoke(body, responses=True)
            self.fail('incomplete response')
        except Exception as error:
            d = failure_metadata(error)
        self.assertEqual(d['diagnostic']['classification'], 'truncated')
        self.assertEqual(d['diagnostic']['completion_tokens'], 2400)

    def test_untrusted_finish_reason_is_not_persisted(self):
        from evaluation.public_benchmarks.conflict_runtime import failure_metadata
        try:
            self.invoke({'choices': [{'finish_reason': 'SECRET_CREDENTIAL', 'message': {'content': 'invalid'}}]})
        except Exception as error:
            d = failure_metadata(error)
        self.assertEqual(d['diagnostic']['finish_reason'], 'other')
        self.assertNotIn('SECRET_CREDENTIAL', json.dumps(d))

    def test_workflow_stale_budget_changes_only_stale_reader(self):
        from evaluation.public_benchmarks import conflict_workflow as flow
        from pathlib import Path
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for benchmark in ('stale', 'memoryagentbench-cr'):
                output = root/benchmark
                output.mkdir()
                (output/'summary.json').write_text('{}')
                with patch.object(flow, '_invoke', return_value=0) as invoke:
                    flow._stage(benchmark, benchmark, 'run', 12, [], env={}, output=output, work=root, state={}, resume=False)
                args = invoke.call_args.args[0]
                if benchmark == 'stale':
                    i = args.index('--max-output-tokens')
                    self.assertEqual(args[i+1], '1536')
                else:
                    self.assertNotIn('--max-output-tokens', args)

    def test_failed_checkpoint_preserves_safe_diagnostic_and_known_token_cost(self):
        import tempfile
        from pathlib import Path
        import test_conflict_benchmarks as fixtures
        from evaluation.public_benchmarks.conflict_transport import DiagnosticChatModel
        from evaluation.public_benchmarks.conflict_runner import make_plan, run_predictions
        model = DiagnosticChatModel('https://fixture.test/v1', 'SECRET_CREDENTIAL', 'fixture-model')
        model._client.close()
        body = {'choices': [{'finish_reason': 'length', 'message': {'content': '{"answer":"SECRET_CREDENTIAL'}}],
                'usage': {'prompt_tokens': 10, 'completion_tokens': 512, 'total_tokens': 522}}
        model._client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body)))
        scenes = fixtures.ConflictBenchmarkTests().scenes('memoryagentbench-cr')
        plan, selected = make_plan('memoryagentbench-cr', scenes, {})
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                report = run_predictions(selected, plan, root, fixtures.Embedding(), fixtures.Reranker(), model)
                records = [json.loads(p.read_text()) for p in (root/'predictions/checkpoints').glob('*.json')]
                self.assertEqual(len(records), 2)
                for row in records:
                    self.assertEqual(row['diagnostic'], {'finish_reason': 'length', 'classification': 'truncated', 'completion_tokens': 512})
                    self.assertEqual(row['usage']['total_tokens'], 522)
                    self.assertNotIn('SECRET_CREDENTIAL', json.dumps(row))
                self.assertEqual(report['all_attempt_usage']['known_usage_sum']['total_tokens'], 1044)
                self.assertEqual(report['all_attempt_usage']['unknown_usage_attempts'], 0)
        finally:
            model.close()


if __name__ == '__main__':
    unittest.main()
