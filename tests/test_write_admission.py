"""Three-way admission contracts; all model responses are deterministic fixtures."""
import json
import unittest
from unittest.mock import patch

from test_schedule_reviews import ScheduleFixture


def unit(text, decision='review', **changes):
    return {'admission':decision,'kind':'rule_change' if decision=='review' else 'fact',
            'quote':text,'reason':'业务变更需审核' if decision=='review' else '普通记录',
            'claim':{'statement':'预算执行率考核权重调整为20%。','subject':'预算执行率考核权重',
                     'rule_key':None,'condition_quotes':[]} if decision=='review' else None,
            'missing_context':[],'existing_review_id':None,**changes}


class WriteAdmissionTests(ScheduleFixture):
    def process(self, source, units):
        with patch.object(self.model,'complete_json',return_value=({'units':units},{'total_tokens':10})):
            self.assertTrue(self.app.state.writing.process_next())
        return self.call('GET',f'/sources/{source}/writing')

    def test_no_review_is_explicit_and_does_not_fail_a_previously_classified_change(self):
        source=self.source('材料初稿提交时间调整到明日上午。')
        state=self.process(source,[unit('材料初稿提交时间调整到明日上午。','no_review',kind='coordination')])
        self.assertEqual((state['status'],state['admission']),('completed','no_review'))
        self.assertEqual(self.call('GET',f'/teams/{self.team}/schedule/reviews')['items'],[])

    def test_missing_context_waits_without_hot_loop_and_has_an_explicit_recheck(self):
        text='撤回先前那个尚未通过的提议。';source=self.source(text)
        state=self.process(source,[unit(text,'needs_context',kind='draft_withdrawal',
            missing_context=['candidate_identity','withdrawal_authority'])])
        self.assertEqual(state['admission'],'needs_context')
        self.assertTrue(state['missing_context'])
        self.assertFalse(self.app.state.writing.process_next())
        self.call('POST',f'/sources/{source}/writing/recheck',status=202)
        state=self.process(source,[unit(text,'no_review',kind='fact')])
        self.assertEqual(state['admission'],'no_review')
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM write_admission_runs WHERE source_id=?',(source,)).fetchone()[0],2)

    def test_unsettled_withdrawal_rights_cannot_be_waived_by_the_model(self):
        text='取消我之前的未通过草案。';source=self.source(text)
        state=self.process(source,[unit(text,'no_review',kind='draft_withdrawal')])
        self.assertEqual(state['admission'],'needs_context')
        self.assertIn('withdrawal_authority',state['missing_context'])

    def test_other_context_cannot_be_used_as_new_target_evidence(self):
        text='提议调整本项目预算口径。';source=self.source(text)
        bad=unit(text);bad['quote']='旁边另一条记录的原文'
        state=self.process(source,[bad])
        self.assertEqual(state['status'],'failed')
        self.assertEqual(self.call('GET',f'/teams/{self.team}/schedule/reviews')['items'],[])

    def test_condition_quotes_are_preserved_in_the_review_statement(self):
        text='提议将预算执行率考核权重改为20%，具体生效日期待确认，确认前仍按原口径执行。'
        source=self.source(text);item=unit(text)
        item['claim']['condition_quotes']=['具体生效日期待确认','确认前仍按原口径执行']
        state=self.process(source,[item])
        self.assertEqual(state['admission'],'review')
        review=self.call('GET',f'/teams/{self.team}/schedule/reviews')['items'][0]
        self.assertIn('具体生效日期待确认',review['statement'])
        self.assertIn('确认前仍按原口径执行',review['statement'])

    def test_invented_number_or_missing_source_qualifier_does_not_publish(self):
        for claim_change in ('number','condition'):
            text='提议将预算执行率考核权重改为20%，生效日期待确认。';source=self.source(text)
            item=unit(text)
            if claim_change=='number':item['claim']['statement']='预算执行率考核权重调整为25%。'
            state=self.process(source,[item])
            self.assertEqual(state['admission'],'needs_context')
        self.assertEqual(self.call('GET',f'/teams/{self.team}/schedule/reviews')['items'],[])

    def test_same_pending_statement_appends_evidence_without_resetting_votes(self):
        first=self.review();self.vote(first,self.users[1])
        text='再次提议将预算执行率考核权重改为20%。';source=self.source(text)
        self.process(source,[unit(text)])
        rows=self.call('GET',f'/teams/{self.team}/schedule/reviews')['items']
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['net_votes'],1)
        self.assertEqual(rows[0]['evidence_count'],2)

    def test_different_value_is_not_merged_by_subject_or_model_selected_id(self):
        first=self.review();text='提议将预算执行率考核权重改为25%。';source=self.source(text)
        item=unit(text,existing_review_id=first['id']);item['claim']['statement']='预算执行率考核权重调整为25%。'
        self.process(source,[item])
        self.assertEqual(len(self.call('GET',f'/teams/{self.team}/schedule/reviews')['items']),2)

    def test_context_is_project_scoped_and_owner_only_content_is_excluded_from_public_input(self):
        secret_text='预算执行率考核权重的秘密预算资料。'
        secret=self.source(secret_text,visibility='owners')
        self.process(secret,[unit(secret_text,'no_review')])
        text='提议将预算执行率考核权重改为20%。';source=self.source(text)
        seen=[]
        def assess(task,prompt,payload,**kw):
            seen.append(payload)
            return {'units':[unit(text)]},{'total_tokens':10}
        with patch.object(self.model,'complete_json',side_effect=assess):
            self.assertTrue(self.app.state.writing.process_next())
        self.assertNotIn('秘密预算',json.dumps(seen,ensure_ascii=False))

    def test_context_retirement_hides_the_derived_review_but_preserves_the_raw_source(self):
        text='预算执行率考核权重当前为10%。';context=self.source(text)
        self.process(context,[unit(text,'no_review')])
        review=self.review()
        with self.store.database.connect() as connection:
            self.assertIsNotNone(connection.execute('SELECT 1 FROM schedule_review_dependencies WHERE review_id=? AND source_id=?',
                                                    (review['id'],context)).fetchone())
        self.vote(review,self.users[1]);published=self.vote(review,self.users[2])
        with self.store.database.connect(write=True) as connection:
            connection.execute("UPDATE sources SET status='failed' WHERE id=?",(context,))
        self.call('GET',f"/schedule/reviews/{review['id']}",self.users[1],status=404)
        self.store.source_file(self.users[1],review['source_id'])
        self.call('GET',f"/sources/{published['published_source_id']}/raw",self.users[1],status=404)
        rows,_=self.app.state.qa.retriever.search(self.users[1],[self.project],'预算执行率考核权重')
        self.assertNotIn(published['published_source_id'],{r['source_id'] for r in rows})
        for row in rows:
            if row['source_id']==review['source_id']:
                self.assertNotIn('team_reviews',row)

    def test_model_time_source_retirement_does_not_commit_candidates(self):
        text='预算执行率考核权重为10%。';context=self.source(text)
        self.process(context,[unit(text,'no_review')])
        target='提议将预算执行率考核权重改为20%。';source=self.source(target)
        def assess(*args,**kw):
            with self.store.database.connect(write=True) as connection:
                connection.execute("UPDATE sources SET status='failed' WHERE id=?",(context,))
            return {'units':[unit(target)]},{}
        with patch.object(self.model,'complete_json',side_effect=assess):
            self.assertTrue(self.app.state.writing.process_next())
        state=self.call('GET',f'/sources/{source}/writing')
        self.assertEqual(state['status'],'failed')
        self.assertEqual(state['units'],[])
        self.assertEqual(self.call('GET',f'/teams/{self.team}/schedule/reviews')['items'],[])

    def test_legacy_empty_claims_does_not_silently_mean_no_review(self):
        source=self.source()
        with patch.object(self.model,'complete_json',return_value=({'claims':[]},{})):
            self.assertTrue(self.app.state.writing.process_next())
        self.assertEqual(self.call('GET',f'/sources/{source}/writing')['status'],'failed')

    def test_mixed_review_and_context_units_do_not_push_the_unknown_item_to_votes(self):
        first='提议将预算执行率考核权重改为20%。';second='另一个未通过的方案先取消。'
        source=self.source(first+second)
        state=self.process(source,[unit(first),unit(second,'needs_context',kind='draft_withdrawal',
                            missing_context=['candidate_identity','withdrawal_authority'])])
        self.assertEqual(state['admission'],'review')
        self.assertEqual(state['context_state'],'waiting')
        self.assertEqual(len(self.call('GET',f'/teams/{self.team}/schedule/reviews')['items']),1)
        with self.store.database.connect(write=True) as connection:
            connection.execute('DELETE FROM memberships WHERE user_id=? AND project_id=?',(self.users[1]['id'],self.project))
        self.call('POST',f'/sources/{source}/writing/recheck',self.users[1],status=404)


class AdmissionContractTests(unittest.TestCase):
    def test_a_reference_quote_must_not_omit_target_qualifications(self):
        from harness.schedule.admission import build_payload,validate_assessment
        text='提议将预算执行率考核权重改为20%。生效日期待确认。'
        with self.assertRaisesRegex(ValueError,'write_target_incomplete'):
            validate_assessment({'units':[unit('提议将预算执行率考核权重改为20%。')]},build_payload(text))

    def test_invented_rule_and_review_ids_require_context_instead_of_execution(self):
        from harness.schedule.admission import build_payload,validate_assessment
        text='提议将预算执行率考核权重改为20%。';item=unit(text)
        item['claim']['rule_key']='invented-rule'
        result=validate_assessment({'units':[item]},build_payload(text))
        self.assertEqual(result[0]['admission'],'needs_context')
        self.assertIn('rule_identity',result[0]['missing_context'])
        item=unit(text,'no_review',kind='duplicate',existing_review_id='invented-review',claim=item['claim'])
        result=validate_assessment({'units':[item]},build_payload(text))
        self.assertIn('review_identity',result[0]['missing_context'])
