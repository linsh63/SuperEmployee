"""The reusable scale-check entry point builds real fixtures with zero live calls."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluation.operating_memory.k1_alignment_check import ENTITY_CASES, WRITE_CASES, TARGET, Budget, Workspace, DryEmbedding, NoModel, run_check


class K1AlignmentCheckTests(unittest.TestCase):
    def test_dry_run_builds_full_catalog_without_constructing_a_paid_model(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ,{'HARNESS_RERANK_PROVIDER':'local'}), \
                patch('evaluation.operating_memory.k1_alignment_check.configured_model',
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
            with patch.dict(os.environ,{'HARNESS_RERANK_PROVIDER':'none'}):
                restored=Workspace.resume(path/'workspace',NoModel(),DryEmbedding())
            try:
                with restored.store.database.connect() as conn:
                    self.assertEqual(conn.execute('SELECT count(*) FROM memory_entities').fetchone()[0],250)
                self.assertEqual(restored.early_rule['subject'],TARGET)
            finally:restored.close()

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

    def test_unprojected_message_is_not_an_evaluation_failure(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        ws=Workspace.__new__(Workspace);ws.now=0;ws.drain=lambda:None
        conn=MagicMock();conn.execute.return_value.fetchone.return_value=None
        ws.store=SimpleNamespace(database=SimpleNamespace(connect=lambda **kw:MagicMock(__enter__=lambda s:conn,__exit__=lambda *a:None)))
        ws.app=SimpleNamespace(state=SimpleNamespace(group_answers=SimpleNamespace(post_message=lambda *a,**kw:{'id':'container'}),
            mixed=SimpleNamespace(process_next=lambda:False)))
        self.assertIsNone(ws.room_message('room',{'id':'actor'},'generic confirmation'))


if __name__=='__main__':unittest.main()
