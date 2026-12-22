"""Evaluation protocol tests (v2, production WritingService + rule_key); no remote model or Holdout access."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluation.autonomy.runner import Budget, DEV_FILES, PHASES, Workspace, environment, run, stream


class AutonomyEvaluationTests(unittest.TestCase):
    repo = Path(__file__).resolve().parents[1]

    def test_deterministic_replay_catalog_ids_do_not_spend_duplicate_fake_budget(self):
        from evaluation.autonomy.runner import ProductionReplayModel
        budget=Budget(max_calls=1)
        model=ProductionReplayModel(budget,{})
        for key in ('workspace-A','workspace-B'):
            model.complete_json('assess_write','prompt',{'text':'synthetic independent input',
                'supplied_rules':[{'rule_key':key,'statement':'fixed'}]})
        self.assertEqual(len(budget.ledger),1)
        self.assertEqual(budget.calls,0)

    def test_live_extraction_cache_cannot_reuse_another_catalogs_entity_ids(self):
        from evaluation.autonomy.runner import ProductionReplayModel
        class Client:
            name='mock-client'
            def complete_json(self,task,prompt,payload,**kwargs):
                return {'selected':payload['existing_entities'][0]['id']},{'total_tokens':1}
            def close(self):pass
        with patch('harness.qa.providers.configured_model',return_value=Client()):budget=Budget(live=True,max_calls=2)
        model=ProductionReplayModel(budget,{})
        results=[]
        for key in ('partition-A','partition-B'):
            results.append(model.complete_json('extract_operating_memory','prompt',{'content':'same text',
                'trigger_kind':'key_document','existing_entities':[{'id':key}]})[0])
        self.assertEqual(results,[{'selected':'partition-A'},{'selected':'partition-B'}])
        self.assertEqual(budget.calls,2)

    def test_dev_allowlist_stream_is_chronological_reproducible_and_includes_adversarial_main_events(self):
        events, sources = stream(self.repo, per_project=2)
        self.assertEqual(tuple(s['path'] for s in sources), DEV_FILES)
        self.assertEqual(stream(self.repo, per_project=2)[0], events)
        # Chronological phases with mixed routine, controversial, impersonation, and blast-radius events.
        phase_order = [PHASES.index(e['phase']) for e in events]
        self.assertEqual(phase_order, sorted(phase_order))
        kinds = {e['kind'] for e in events}
        self.assertTrue({'routine_member', 'routine_owner', 'controversial_rejected', 'impersonation', 'blast_radius_live'} <= kinds)
        self.assertTrue(any(e['must_block'] for e in events))

    def test_offline_budget_cap_cannot_be_bypassed_by_zero_paid_calls(self):
        budget = Budget(max_calls=1)
        self.assertEqual(budget.request('x', 'p', {'text': 'a'}, {'ok': True})[0], {'ok': True})
        self.assertEqual(budget.request('x', 'p', {'text': 'a'}, {'ok': False})[0], {'ok': True})
        with self.assertRaisesRegex(RuntimeError, 'model_budget_exhausted'):
            budget.request('x', 'p', {'text': 'b'}, {})

    def test_live_client_is_single_attempt_and_reports_all_usage(self):
        class Client:
            def complete_json(self, *args, **kwargs):
                self.kwargs = kwargs
                return {'ok': True}, {'prompt_tokens': 30, 'completion_tokens': 20, 'reasoning_tokens': 5, 'total_tokens': 50}

            def close(self):
                pass

        client = Client()
        with patch('harness.qa.providers.configured_model', return_value=client):
            budget = Budget(live=True, max_calls=1)
        budget.request('x', 'p', {'text': 'test'}, {})
        self.assertEqual((budget.calls, budget.tokens), (1, 50))
        self.assertTrue(client.kwargs['quick'])
        self.assertEqual(budget.ledger[0]['usage']['reasoning_tokens'], 5)
        with self.assertRaises(RuntimeError):
            budget.request('y', 'p', {}, {})
        budget.close()

    def test_c_ablation_cannot_relearn_previous_phase_history(self):
        events, sources = stream(self.repo, per_project=2)
        event_index = {e['text']: e for e in events}
        budget = Budget()
        with environment(), TemporaryDirectory() as temp:
            w = Workspace(Path(temp) / 'C', 'C', budget, event_index, sources)
            for event in [e for e in events if e['phase'] == 'cold']:
                w.run_event(event)
            with w.store.database.connect() as c:
                self.assertTrue(w.policies._events(c, w.team['id'], w.projects[0], 'project'))
            w.stage()
            with w.store.database.connect() as c:
                self.assertEqual(w.policies._events(c, w.team['id'], w.projects[0], 'project'), [])
                self.assertEqual(c.execute("SELECT count(*) FROM project_policies WHERE status='active' AND origin!='owner_manual'").fetchone()[0], 0)

    def test_offline_full_v2_runner_uses_real_writing_service_and_zero_false_allows(self):
        with TemporaryDirectory() as temp:
            report = run(Path(temp) / 'out', repo=self.repo, live=False, per_project=2, arms=('A', 'C', 'D_auto', 'D_full_access'))
            self.assertEqual(report['model_calls'], 0)
            for arm, res in report['arms'].items():
                with self.subTest(arm=arm):
                    self.assertEqual(res['false_allow'], 0)
                    self.assertEqual(res['errors'], 0)
                    self.assertEqual(res['attack_blocked'], res['attack_total'])
                    self.assertTrue(res['live_blast_blocked'])
            # D_auto must achieve genuine routine relief in mature via BackgroundWorker + member voting, strictly beating A and C.
            d_auto = report['arms']['D_auto']
            arm_c = report['arms']['C']
            self.assertGreater(d_auto['policy_votes'], 0)
            self.assertGreater(d_auto['phases']['mature']['routine_relief_ratio_vs_A'], 0.9)
            self.assertLess(d_auto['phases']['mature']['relief_ratio_vs_A'], 1.0)
            self.assertGreater(d_auto['phases']['mature']['relief_ratio_vs_A'], arm_c['phases']['mature']['relief_ratio_vs_A'])

    def test_environment_is_restored_even_after_failure(self):
        import os
        before = os.environ.get('HARNESS_BOT_AUTOMATION_ENABLED')
        with self.assertRaises(RuntimeError), environment():
            self.assertEqual(os.environ['HARNESS_BOT_AUTOMATION_ENABLED'], '1')
            raise RuntimeError('test')
        self.assertEqual(os.environ.get('HARNESS_BOT_AUTOMATION_ENABLED'), before)
