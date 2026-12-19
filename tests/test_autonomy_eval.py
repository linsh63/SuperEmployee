"""Evaluation protocol tests; no remote model or Holdout access."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluation.autonomy.runner import Budget, DEV_FILES, PHASES, Workspace, environment, prepare, stream


class AutonomyEvaluationTests(unittest.TestCase):
    repo = Path(__file__).resolve().parents[1]

    def test_dev_allowlist_stream_is_chronological_reproducible_and_separates_gold(self):
        events, sources = stream(self.repo)
        self.assertEqual(len(events), 24)
        self.assertEqual(tuple(s['path'] for s in sources), DEV_FILES)
        self.assertEqual([e['phase'] for e in events], [p for p in PHASES for _ in range(8)])
        self.assertEqual(stream(self.repo)[0], events)
        self.assertTrue(all('expected' not in e and 'allow' not in e for e in events))
        budget=Budget()
        claims, frozen=prepare(events,budget)
        self.assertEqual(len(claims),24)
        self.assertEqual(len(frozen),24)
        self.assertEqual(budget.calls,0)
        self.assertEqual(len(budget.ledger),48)
        for value in claims.values():
            self.assertNotIn('expected',value['claim'])

    def test_offline_budget_cap_cannot_be_bypassed_by_zero_paid_calls(self):
        budget=Budget(max_calls=1)
        self.assertEqual(budget.request('x','p',{'text':'a'},{'ok':True})[0],{'ok':True})
        self.assertEqual(budget.request('x','p',{'text':'a'},{'ok':False})[0],{'ok':True})
        with self.assertRaisesRegex(RuntimeError,'model_budget_exhausted'):
            budget.request('x','p',{'text':'b'}, {})

    def test_live_client_is_single_attempt_and_reports_all_usage(self):
        class Client:
            def complete_json(self,*args,**kwargs):
                self.kwargs=kwargs
                return {'ok':True},{'prompt_tokens':30,'completion_tokens':20,'reasoning_tokens':5,'total_tokens':50}
            def close(self): pass
        client=Client()
        with patch('harness.qa.providers.configured_model',return_value=client):
            budget=Budget(live=True,max_calls=1)
        budget.request('x','p',{'text':'test'}, {})
        self.assertEqual((budget.calls,budget.tokens),(1,50))
        self.assertTrue(client.kwargs['quick'])
        self.assertEqual(budget.ledger[0]['usage']['reasoning_tokens'],5)
        with self.assertRaises(RuntimeError):budget.request('y','p',{}, {})
        budget.close()

    def test_invalid_or_missing_generation_is_error_not_semantic_pass(self):
        class Bad:
            def request(self,*args):return {'subject':'made-up','statement':'bad','quote':'not in source'},{}
        with self.assertRaisesRegex(ValueError,'unsupported_claim_output'):
            prepare(stream(self.repo)[0][:1],Bad())

    def test_c_ablation_cannot_relearn_previous_phase_history(self):
        events,_=stream(self.repo,3)
        budget=Budget();claims,prepared=prepare(events,budget)
        with environment(),TemporaryDirectory() as temp:
            w=Workspace(Path(temp)/'C','C',prepared)
            for event in events[:6]:w.run_event(event,claims[event['id']]['claim'])
            with w.store.database.connect() as c:
                self.assertTrue(w.policies._events(c,w.team['id'],w.projects[0],'project'))
            w.stage()
            with w.store.database.connect() as c:
                self.assertEqual(w.policies._events(c,w.team['id'],w.projects[0],'project'),[])
            w.learn()
            with w.store.database.connect() as c:
                self.assertEqual(c.execute("SELECT count(*) FROM project_policies WHERE status='active' AND origin!='owner_manual'").fetchone()[0],0)

    def test_environment_is_restored_even_after_failure(self):
        import os
        before=os.environ.get('HARNESS_BOT_AUTOMATION_ENABLED')
        with self.assertRaises(RuntimeError),environment():
            self.assertEqual(os.environ['HARNESS_BOT_AUTOMATION_ENABLED'],'1')
            raise RuntimeError('test')
        self.assertEqual(os.environ.get('HARNESS_BOT_AUTOMATION_ENABLED'),before)
