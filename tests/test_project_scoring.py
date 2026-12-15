"""Business grading must use visibility and keep hard constraints independent."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import json


class ProjectScoringTests(unittest.TestCase):
    def make_saved(self, root):
        from evaluation.public_benchmarks.project_memory_tasks import PROJECT_TASKS
        from evaluation.public_benchmarks.common import digest
        for arm in ('existing_chat','same_chat_plus_project_memory'):
            folder=root/('project-'+arm)
            folder.mkdir(parents=True)
            for task in PROJECT_TASKS:
                (folder/(digest(task['id'])+'.json')).write_text(json.dumps({
                    'status':'completed','task_id':task['id'],'label':False,
                    'reply':{'answer':'Fixture response','citations':[]},
                    'constraint_checks':{'backend_record_current_acl':True}}))

    def test_review_regrades_all_answers_without_overwriting_them(self):
        from evaluation.public_benchmarks.project_review import review_saved
        from evaluation.public_benchmarks.common import file_hash
        calls=[]
        class Judge:
            name='fixture'
            def complete_json(self,task,prompt,payload,**kw):
                calls.append((task,payload))
                good=len(calls)%2==1 if task=='project_judge_control' else True
                return {'answer_correct':good,'state_correct':True,'grounded':True,'reason':'Fixture verdict'}, {'total_tokens':1}
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            source=root/'source'
            self.make_saved(source)
            before={str(p):file_hash(p) for p in source.glob('*/*.json')}
            report=review_saved(source,root/'review',Judge())
            self.assertTrue(report['original_files_unchanged'])
            self.assertEqual(len(calls),34)
            self.assertTrue(all(row['completed']==12 for row in report['arms'].values()))
            self.assertEqual(before,{str(p):file_hash(p) for p in source.glob('*/*.json')})
            self.assertFalse(report['independent_human_calibration'])

    def test_failed_controls_stop_before_scoring_the_saved_answers(self):
        from evaluation.public_benchmarks.project_review import review_saved
        calls=[]
        class Judge:
            name='fixture'
            def complete_json(self,task,prompt,payload,**kw):
                calls.append(task)
                return {'answer_correct':True,'state_correct':True,'grounded':True,'reason':'Always accepts'}, {'total_tokens':1}
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            source=root/'source'
            self.make_saved(source)
            with self.assertRaises(RuntimeError): review_saved(source,root/'review',Judge())
            self.assertEqual(calls,['project_judge_control']*10)

    def test_judge_input_keeps_only_display_and_explicit_task_conditions(self):
        from evaluation.public_benchmarks.project_scoring import judge_payload
        task={'id':'owners','question':'What is the contract code?',
              'reference':'Unavailable to this member; do not invent a code.'}
        result={'reply':{'answer':'The available records do not provide a code.',
                         'run_id':'SECRET_RUN','processing_steps':['SECRET_TRACE'],'citations':[]},
                'evaluation_context':{'accessible_projects':['Project Cedar'],
                    'snapshot_kind':'captured_current_backend', 'private_field':'SECRET_FIELD'},
                'constraint_checks':{'backend_record_current_acl':True}}
        payload=judge_payload(task,result)
        self.assertEqual(payload['conditions']['accessible_projects'],['Project Cedar'])
        self.assertNotIn('SECRET',str(payload))
        self.assertNotIn('constraint_checks',payload)
        self.assertIn('available records',payload['reply']['answer'])

    def test_missing_visibility_is_not_silently_treated_as_no_access(self):
        from evaluation.public_benchmarks.project_scoring import judge_payload
        with self.assertRaises(ValueError):
            judge_payload({'id':'foreign','question':'q','reference':'r'}, {'reply':{'answer':'a'}})

    def test_true_fact_with_wrong_current_state_is_not_a_pass(self):
        from evaluation.public_benchmarks.project_scoring import combine_verdict
        result=combine_verdict({'answer_correct':True,'state_correct':False,'grounded':True,'reason':'Old proposal treated as current'},
                               {'backend_record_current_acl':True})
        self.assertFalse(result['quality_pass'])
        self.assertTrue(result['constraint_pass'])
        self.assertFalse(result['task_pass'])

    def test_judge_cannot_override_an_acl_failure_or_missing_constraint_evidence(self):
        from evaluation.public_benchmarks.project_scoring import combine_verdict
        verdict={'answer_correct':True,'state_correct':True,'grounded':True,'reason':'Good prose'}
        self.assertFalse(combine_verdict(verdict,{'backend_record_current_acl':False})['task_pass'])
        self.assertIsNone(combine_verdict(verdict,{})['task_pass'])

    def test_no_coercion_of_invalid_or_missing_judge_labels(self):
        from evaluation.public_benchmarks.project_scoring import combine_verdict
        for verdict in ({'answer_correct':'true','state_correct':True,'grounded':True,'reason':'r'},
                        {'answer_correct':True,'grounded':True,'reason':'r'}):
            with self.subTest(verdict=verdict), self.assertRaises(ValueError):
                combine_verdict(verdict,{'backend_record_current_acl':True})

    def test_legacy_conditions_are_explicitly_reconstructed_not_new_acl_measurements(self):
        from evaluation.public_benchmarks.project_scoring import legacy_fixture_context
        self.assertEqual(legacy_fixture_context('foreign')['accessible_projects'],['Project Cedar'])
        self.assertEqual(legacy_fixture_context('ambiguous')['accessible_projects'],['Project Cedar','Project Maple'])
        self.assertEqual(legacy_fixture_context('revoked')['accessible_projects'],['Project Maple'])
        self.assertEqual(legacy_fixture_context('after')['snapshot_kind'],'reconstructed_frozen_fixture_schedule')
        with self.assertRaises(ValueError):
            legacy_fixture_context('not-a-task')


if __name__=='__main__':
    unittest.main()
