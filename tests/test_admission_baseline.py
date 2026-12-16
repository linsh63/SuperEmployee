"""Stage-one default policy restoration, without real model calls."""
import os
import json
import unittest
from unittest.mock import patch

from test_schedule_reviews import ScheduleFixture


class BaselineWritingTests(ScheduleFixture):
    def setUp(self):
        super().setUp()
        self.app.state.writing.admission_mode='baseline'

    def analyze(self,text,raw):
        source=self.source(text)
        with patch.object(self.model,'complete_json',return_value=(raw,{'total_tokens':5})) as model:
            self.assertTrue(self.app.state.writing.process_next())
        return source,self.call('GET',f'/sources/{source}/writing'),model.call_args

    def test_default_service_uses_the_original_single_record_contract(self):
        from harness.schedule.writing import WritingService
        from evaluation.review_admission.legacy import WRITE_PROMPT
        with patch.dict(os.environ,{},clear=True):
            service=WritingService(self.store,self.model)
        self.assertEqual(service.admission_mode,'baseline')
        source=self.source('仅同步现有安排。')
        with patch.object(self.model,'complete_json',return_value=({'claims':[]},{})) as model:
            self.assertTrue(service.process_next())
        args=model.call_args
        self.assertEqual(args.args,('assess_write',WRITE_PROMPT,{'text':'仅同步现有安排。','supplied_rules':[]}))
        self.assertEqual(args.kwargs['max_tokens'],1800)
        state=self.call('GET',f'/sources/{source}/writing')
        self.assertEqual((state['admission_mode'],state['admission']),('baseline','no_review'))

    def test_baseline_review_still_requires_two_members_and_keeps_raw_source(self):
        text='提议将预算执行率考核权重改为20%。'
        source,state,_=self.analyze(text,{'claims':[{'statement':'预算执行率考核权重调整为20%。',
                     'quote':text,'subject':'预算执行率考核权重','rule_key':None}]})
        self.assertEqual(state['admission'],'review')
        while self.store.process_next():
            pass
        while self.app.state.qa.retriever.index_next():
            pass
        item=self.call('GET',f'/teams/{self.team}/schedule/reviews')['items'][0]
        self.assertEqual(self.vote(item,self.users[1])['status'],'pending')
        self.assertEqual(self.vote(item,self.users[2])['status'],'approved')
        self.assertEqual(self.store.source_file(self.users[1],source)[1].read_text(),text)

    def test_literal_source_validation_remains_active(self):
        _,state,_=self.analyze('当前原文。',{'claims':[{'statement':'不同安排。','quote':'并非当前原文',
                                            'subject':'安排','rule_key':None}]})
        self.assertEqual(state['status'],'failed')
        self.assertEqual(self.call('GET',f'/teams/{self.team}/schedule/reviews')['items'],[])

    def test_baseline_does_not_apply_full_message_coverage_guard(self):
        _,state,_=self.analyze('张三补充：提议调整审批流程。',{'claims':[{'statement':'调整审批流程。',
            'quote':'提议调整审批流程。','subject':'审批流程','rule_key':None}]})
        self.assertEqual((state['status'],state['admission']),('completed','review'))

    def test_explicit_three_way_mode_and_old_context_rechecks_remain_three_way(self):
        from test_write_admission import unit
        self.app.state.writing.admission_mode='three_way'
        text='撤回先前的草案。'
        source,state,_=self.analyze(text,{'units':[unit(text,'needs_context',kind='draft_withdrawal',
            missing_context=['withdrawal_authority'])]})
        self.assertEqual(state['admission_mode'],'three_way')
        # Original v2 records predate the explicit mode field.
        with self.store.database.connect(write=True) as connection:
            row=connection.execute('SELECT result FROM write_intakes WHERE source_id=?',(source,)).fetchone()
            saved=json.loads(row['result']);saved.pop('admission_mode')
            connection.execute('UPDATE write_intakes SET result=? WHERE source_id=?',(json.dumps(saved),source))
        self.app.state.writing.admission_mode='baseline'
        self.call('POST',f'/sources/{source}/writing/recheck',status=202)
        raw={'units':[unit(text,'needs_context',kind='draft_withdrawal',missing_context=['withdrawal_authority'])]}
        with patch.object(self.model,'complete_json',return_value=(raw,{})) as model:
            self.assertTrue(self.app.state.writing.process_next())
        from harness.schedule.admission import WRITE_PROMPT
        self.assertEqual(model.call_args.args[1],WRITE_PROMPT)
        state=self.call('GET',f'/sources/{source}/writing')
        self.assertEqual((state['admission_mode'],state['admission']),('three_way','needs_context'))


class BaselineContractTests(unittest.TestCase):
    def test_shared_baseline_snapshot_matches_frozen_evaluation_contract(self):
        from harness.schedule import baseline
        from evaluation.review_admission import legacy
        self.assertEqual(baseline.WRITE_PROMPT,legacy.WRITE_PROMPT)
        self.assertIs(baseline.Assessment,legacy.Assessment)

    def test_unknown_mode_is_rejected(self):
        from harness.schedule.writing import WritingService
        with self.assertRaises(ValueError):WritingService(None,None,admission_mode='typo')
