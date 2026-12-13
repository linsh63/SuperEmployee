import importlib
import tempfile
import unittest
from pathlib import Path


class ComponentEvaluationTests(unittest.TestCase):
    def module(self):
        try:
            return importlib.import_module('evaluation.retrieval_components.protocol')
        except ImportError:
            self.fail('Independent component evaluation protocol is missing')

    def test_sampling_is_order_independent_and_does_not_use_labels(self):
        m = self.module()
        ids = [str(i) for i in range(100)]
        self.assertEqual(m.select_queries(ids, 12), m.select_queries(reversed(ids), 12))
        self.assertEqual(len(set(m.select_queries(ids, 12))), 12)
        with self.assertRaises(ValueError):
            m.select_queries(ids, 101)

    def test_ranking_breaks_ties_deterministically_and_rejects_bad_scores(self):
        m = self.module()
        self.assertEqual(list(m.ranking(['b', 'a'], [1, 1])), ['a', 'b'])
        for ids, scores in [(['a'], []), (['a'], [float('nan')]), (['a', 'a'], [1, 2])]:
            with self.subTest(ids=ids, scores=scores), self.assertRaises(ValueError):
                m.ranking(ids, scores)

    def test_frozen_plan_rejects_changes(self):
        m = self.module()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'plan.json'
            m.freeze(path, {'seed': 'a', 'query_ids': ['1']})
            m.freeze(path, {'seed': 'a', 'query_ids': ['1']})
            with self.assertRaises(ValueError):
                m.freeze(path, {'seed': 'a', 'query_ids': ['2']})

    def test_metrics_use_all_queries_and_fail_for_missing_predictions(self):
        m = self.module()
        qrels = {'q1': {'yes': 1, 'no': 0}, 'q2': {'yes': 1, 'no': 0}}
        # A dependency injection spy verifies the official evaluator receives all labels.
        class Evaluator:
            def __init__(self, actual, measures):
                self.measures = measures
                if actual != qrels:
                    raise AssertionError('Changed ground truth')
            def evaluate(self, runs):
                return {'q1': {'recip_rank': 1.}, 'q2': {'recip_rank': .5}}
        result = m.evaluate(qrels, {'q1': {'yes': 2., 'no': 1.},
                                    'q2': {'yes': 1., 'no': 2.}}, evaluator=Evaluator)
        self.assertEqual(result['mean']['recip_rank'], .75)
        self.assertEqual(result['queries'], 2)
        with self.assertRaises(ValueError):
            m.evaluate(qrels, {'q1': {'yes': 1.}}, evaluator=Evaluator)


if __name__ == '__main__':
    unittest.main()
