"""Candidate extraction and authoritative disposition are separate contracts."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from test_schedule_reviews import ScheduleFixture


class LayeredAdmissionTests(ScheduleFixture):
    def setUp(self):
        super().setUp()
        self.app.state.writing.admission_mode='layered'

    def analyze(self,text,raw):
        source=self.source(text)
        while self.store.process_next():pass
        with patch.object(self.model,'complete_json',return_value=(raw,{})):
            self.assertTrue(self.app.state.writing.process_next())
        return source,self.call('GET',f'/sources/{source}/writing')

    def claim(self,text):
        return {'statement':'预算执行率考核权重调整为20%。','quote':text,'subject':'预算执行率考核权重','rule_key':None}

    def test_unapproved_direction_is_a_candidate_even_when_details_are_pending(self):
        text='提议将预算执行率考核权重改为20%。'
        _,state=self.analyze(text,{'claims':[self.claim(text)],'state_requests':[]})
        self.assertEqual((state['admission_mode'],state['admission']),('layered','review'))
        self.assertEqual(len(state['review_ids']),1)

    def test_lifecycle_request_waits_for_authority_without_creating_another_vote(self):
        text='撤回先前尚未通过的预算提议。'
        _,state=self.analyze(text,{'claims':[],'state_requests':[{'kind':'withdraw_candidate',
            'quote':text,'subject':'预算执行率考核权重','reason':'需要旧候选状态和撤回依据'}]})
        self.assertEqual(state['admission'],'needs_context')
        self.assertEqual(state['review_ids'],[])
        self.assertIn('withdrawal_authority',state['missing_context'])
        self.assertFalse(self.app.state.writing.process_next())

    def test_known_pending_identity_is_returned_but_no_automatic_closure_occurs(self):
        text='提议将预算执行率考核权重改为20%。'
        _,state=self.analyze(text,{'claims':[self.claim(text)],'state_requests':[]})
        key=state['review_ids'][0]
        text='撤回先前尚未通过的预算提议。'
        _,state=self.analyze(text,{'claims':[],'state_requests':[{'kind':'withdraw_candidate',
            'quote':text,'subject':'预算执行率考核权重','reason':'撤回候选'}]})
        request=next(u for u in state['units'] if u.get('state_request'))
        self.assertEqual(request['matched_review_ids'],[key])
        self.assertEqual(self.call('GET',f'/schedule/reviews/{key}')['status'],'pending')

    def test_exact_restatement_requires_a_current_member_approved_publication(self):
        text='提议将预算执行率考核权重改为20%。'
        _,state=self.analyze(text,{'claims':[self.claim(text)],'state_requests':[]})
        while self.store.process_next():pass
        while self.app.state.qa.retriever.index_next():pass
        review=self.call('GET',f"/schedule/reviews/{state['review_ids'][0]}")
        self.vote(review,self.users[1]);self.vote(review,self.users[2])
        statement=review['statement']
        _,state=self.analyze(statement,{'claims':[],'state_requests':[{'kind':'verify_existing',
            'quote':statement,'subject':'预算执行率考核权重','reason':'核实当前口径'}]})
        self.assertEqual(state['admission'],'no_review')
        self.assertEqual(state['missing_context'],[])
        self.assertEqual(state['units'][0]['action'],'record_verified')

    def test_owner_only_state_does_not_leak_to_a_public_source(self):
        text='提议将预算执行率考核权重改为20%。'
        source=self.source(text,visibility='owners')
        with patch.object(self.model,'complete_json',return_value=({'claims':[self.claim(text)],'state_requests':[]},{})):
            self.assertTrue(self.app.state.writing.process_next())
        hidden=self.call('GET',f'/teams/{self.team}/schedule/reviews')['items'][0]
        text='撤回先前尚未通过的预算提议。'
        _,state=self.analyze(text,{'claims':[],'state_requests':[{'kind':'withdraw_candidate',
            'quote':text,'subject':'预算执行率考核权重','reason':'核实旧项'}]})
        self.assertEqual(state['units'][0]['matched_review_ids'],[])
        self.assertNotIn(hidden['id'],str(self.call('GET',f'/sources/{state["source_id"]}/writing',self.users[1])))

    def test_one_message_can_propose_a_rule_and_request_state_independently(self):
        text='提议将预算执行率考核权重改为20%，同时撤回先前未通过的预算提议。'
        _,state=self.analyze(text,{'claims':[self.claim(text)],'state_requests':[{'kind':'withdraw_candidate',
            'quote':text,'subject':'旧预算提议','reason':'需核实旧候选'}]})
        self.assertEqual(state['admission'],'review')
        self.assertEqual(state['context_state'],'waiting')
        self.assertEqual(len(state['review_ids']),1)


class LayeredContractTests(unittest.TestCase):
    def test_frozen_capsule_alias_paths_have_the_same_fingerprint(self):
        from evaluation.review_admission import layered_check
        expected=layered_check.implementation()
        with TemporaryDirectory() as directory:
            alias=Path(directory)/'alias.py';alias.symlink_to(Path(layered_check.__file__).resolve())
            with patch.object(layered_check,'__file__',str(alias)):
                self.assertEqual(layered_check.implementation(),expected)

    def test_state_evidence_must_still_come_from_the_current_target(self):
        from harness.backend import create_app
        from harness.schedule.layered import validate_assessment
        with self.assertRaises(ValueError):validate_assessment({'claims':[],'state_requests':[
            {'kind':'withdraw_candidate','quote':'其他消息','subject':'预算','reason':'查证'}]}, {'text':'当前消息'})

    def test_candidate_reference_projection_keeps_dependent_cases_visible(self):
        from evaluation.review_admission.layered_check import project_reference
        with self.assertRaises(ValueError):project_reference({'rows':[{'record_id':'unknown','admission':'review'}]})
