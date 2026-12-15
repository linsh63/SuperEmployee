"""Ablations must compare matching task/model/judge inputs, and retain failed tasks."""

import unittest


class UpgradeReportTests(unittest.TestCase):
    def test_paired_outcomes_report_both_directions_and_all_planned_tasks(self):
        from evaluation.public_benchmarks.upgrade_report import outcomes
        reference = {'a': True, 'b': False, 'c': True}
        candidate = {'a': False, 'b': True, 'c': True}
        result = outcomes(reference, candidate)
        self.assertEqual(result['reference_correct'], 2)
        self.assertEqual(result['candidate_correct'], 2)
        self.assertEqual(result['improved'], ['b'])
        self.assertEqual(result['regressed'], ['a'])
        self.assertEqual(result['accuracy_delta'], 0.)
        with self.assertRaises(ValueError):
            outcomes(reference, {'a': True, 'b': False})
        with self.assertRaises(ValueError):
            outcomes(reference, {**candidate, 'c': None})

    def test_reader_ablation_cannot_claim_matched_inputs_if_context_changed(self):
        from evaluation.public_benchmarks.upgrade_report import verify_comparison
        base = {'ids': ['a'], 'reader': {'name': 'model'}, 'judge': {'name': 'judge'},
                'top_k': 16, 'max_context_chars': 24000, 'reader_prompt': 'old',
                'contexts': {'a': [{'text': 'same'}]}}
        new = {**base, 'reader_prompt': 'new'}
        verify_comparison(base, new, kind='reader-policy')
        with self.assertRaises(ValueError):
            verify_comparison(base, {**new, 'contexts': {'a': [{'text': 'different'}]}}, kind='reader-policy')
        with self.assertRaises(ValueError):
            verify_comparison(base, {**new, 'judge': {'name': 'other'}}, kind='reader-policy')
        with self.assertRaises(ValueError):
            verify_comparison(base, new, kind='retrieval')


if __name__ == '__main__':
    unittest.main()
