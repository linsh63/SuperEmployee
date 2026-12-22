"""The reusable scale-check entry point builds real fixtures with zero live calls."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluation.operating_memory.k1_alignment_check import ENTITY_CASES, WRITE_CASES, Budget, run_check


class K1AlignmentCheckTests(unittest.TestCase):
    def test_dry_run_builds_full_catalog_without_constructing_a_paid_model(self):
        with TemporaryDirectory() as tmp, patch('evaluation.operating_memory.k1_alignment_check.configured_model',
                                              side_effect=AssertionError('paid model forbidden')):
            path=Path(tmp)/'alignment'
            report=run_check(path,live_model=False)
            self.assertEqual(report['status'],'dry_run')
            self.assertEqual(report['seed'],{'entities':250,'published_rules':60})
            self.assertEqual(report['calls'],0)
            self.assertEqual(report['planned_cases'],10)
            self.assertEqual(len({r[0] for r in ENTITY_CASES+WRITE_CASES}),10)
            self.assertTrue(path.with_suffix('.md').exists())
            self.assertEqual(json.loads((path/'summary.json').read_text())['cases'],[])

    def test_budget_counts_failures_and_stops_at_hard_call_limit(self):
        class Failed:
            name='fixture'
            def complete_json(self,*args,**kwargs):raise TimeoutError('no transport details persisted')
        model=Budget(Failed(),1)
        with self.assertRaises(TimeoutError):model.complete_json('task','instructions',{},max_tokens=1)
        with self.assertRaises(RuntimeError):model.complete_json('task','instructions',{},max_tokens=1)
        self.assertEqual(len(model.calls),1)
        self.assertEqual(model.calls[0]['status'],'failed')
        self.assertNotIn('transport details',json.dumps(model.calls))


if __name__=='__main__':unittest.main()
