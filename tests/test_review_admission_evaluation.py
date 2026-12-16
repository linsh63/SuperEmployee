"""Evaluation reproducibility, failure denominators and annotation isolation."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from contextlib import redirect_stdout
from io import StringIO

from harness.backend import create_app  # noqa: F401


class AdmissionEvaluationTests(unittest.TestCase):
    def test_metrics_keep_failed_and_needs_context_records(self):
        from evaluation.review_admission.metrics import record_metrics
        result=record_metrics({'a':'review','b':'no_review','c':'needs_context','d':'review'},
                              {'a':'review','b':'review','c':'no_review','d':'failed'})
        self.assertEqual(result['planned'],4)
        self.assertEqual(result['review_recall'],.5)
        self.assertEqual(result['review_precision'],.5)
        self.assertEqual(result['needs_context']['missed'],1)
        self.assertEqual(result['failed'],1)

    def test_current_input_is_bounded_and_does_not_contain_reference_fields(self):
        from evaluation.review_admission.protocol import current_payload
        case={'record_id':'x','text':'调整预算执行率考核权重。','bound_project_ids':['p'],
              'context':[{'id':str(i),'text':'预算执行率考核权重相关记录。'*20} for i in range(30)]}
        value=current_payload(case)
        self.assertLessEqual(len(value['context']),8)
        self.assertLessEqual(sum(len(json.dumps(r,ensure_ascii=False)) for r in value['context']),5200)
        self.assertNotIn('admission',value)
        self.assertFalse(value['registry_available'])

    def test_frozen_preparation_rejects_changed_inputs(self):
        from evaluation.review_admission.protocol import prepare,verify
        with TemporaryDirectory() as directory:
            root=Path(directory);inputs=root/'i.json';reference=root/'r.json';out=root/'out'
            inputs.write_text(json.dumps([{'record_id':'x','text':'普通记录','bound_project_ids':[], 'context':[]}]))
            reference.write_text(json.dumps({'rows':[{'record_id':'x','admission':'no_review','units':[]}]}))
            prepare(inputs,reference,out)
            verify(out)
            (out/'inputs.json').write_text('[]')
            with self.assertRaises(ValueError):verify(out)

    def test_empty_old_style_output_cannot_pass_the_new_arm(self):
        from evaluation.review_admission.protocol import parse_current,current_payload
        with self.assertRaises(ValueError):
            parse_current({'claims':[]},current_payload({'text':'普通记录','context':[],'bound_project_ids':[]}))

    def test_quality_unit_ids_are_explicit_and_cannot_cover_nonreview_units(self):
        from evaluation.review_admission.metrics import quality_units
        reference={'units':[{'unit_id':'x:0','admission':'review'},{'unit_id':'x:1','admission':'no_review'}]}
        self.assertEqual(quality_units(['x:0'],reference),[0])
        self.assertEqual(quality_units([0],reference),[0])
        with self.assertRaises(ValueError):quality_units(['x:1'],reference)

    def test_full_mock_run_and_resume_do_not_repeat_completed_model_calls(self):
        from evaluation.review_admission.protocol import prepare
        from evaluation.review_admission.runtime import run
        class Model:
            name='fixed-reader';endpoint='http://fixture.invalid/chat/completions'
            def __init__(self):self.calls=0
            def complete_json(self,task,prompt,data,**kw):
                self.calls+=1
                if task=='admission_claim_quality':
                    arms={arm:{'covered_units':['x:u0'] if claims else [],'claims':[
                        {'index':i,'supported':True,'conditions_preserved':True,'duplicate':False,'reason':'固定裁判'}
                        for i in range(len(claims))]} for arm,claims in data['outputs'].items()}
                    return {'record_id':'x','arms':arms},{'total_tokens':3}
                from evaluation.review_admission import legacy
                if prompt==legacy.WRITE_PROMPT:
                    return {'claims':[{'statement':data['text'],'quote':data['text'],'subject':'预算','rule_key':None}]},{}
                return {'units':[{'admission':'review','kind':'rule_change','quote':data['text'],'reason':'新增规则',
                    'claim':{'statement':data['text'],'subject':'预算','rule_key':None,'condition_quotes':[]},
                    'missing_context':[],'existing_review_id':None}]},{}
        with TemporaryDirectory() as directory:
            root=Path(directory);inputs=root/'i.json';reference=root/'r.json';out=root/'out'
            inputs.write_text(json.dumps([{'record_id':'x','text':'预算安排调整。','bound_project_ids':['p'],'context':[]}]))
            reference.write_text(json.dumps({'rows':[{'record_id':'x','admission':'review','units':[{'unit_id':'x:u0','admission':'review'}]}]}))
            prepare(inputs,reference,out);reader,judge=Model(),Model()
            with redirect_stdout(StringIO()):first=run(out,reader,judge)
            self.assertEqual((reader.calls,judge.calls),(2,1))
            self.assertEqual(first['metrics']['current']['review_recall'],1)
            self.assertEqual(first['metrics']['current']['claim_quality']['coverage'],1)
            with redirect_stdout(StringIO()):run(out,reader,judge)
            self.assertEqual((reader.calls,judge.calls),(2,1))


if __name__=='__main__':unittest.main()
