"""Single-arm baseline checking uses no judge and preserves frozen inputs."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


class BaselineCheckTests(unittest.TestCase):
    def test_single_arm_counts_and_resume_without_repeating_completed_calls(self):
        from evaluation.review_admission.baseline_check import prepare,run
        class Reader:
            name='fixed';endpoint='http://fixture.invalid/chat/completions'
            def __init__(self):self.calls=[]
            def complete_json(self,task,prompt,data,**kwargs):
                self.calls.append(data)
                if data['text']=='普通记录':return {'claims':[]},{'total_tokens':5}
                return {'claims':[{'statement':'新增审批环节。','subject':'审批流程','quote':data['text'],'rule_key':None}]},{'total_tokens':5}
        with TemporaryDirectory() as directory:
            root=Path(directory);inputs=root/'i.json';reference=root/'r.json';output=root/'out'
            inputs.write_text(json.dumps([{'record_id':'a','text':'提议新增审批环节。'},{'record_id':'b','text':'普通记录'}]))
            reference.write_text(json.dumps({'rows':[{'record_id':'a','admission':'review'},{'record_id':'b','admission':'no_review'}]}))
            prepare(inputs,reference,output,model='fixed',endpoint='http://fixture.invalid',token_cap=200000)
            reader=Reader()
            with redirect_stdout(StringIO()):report=run(output,reader)
            self.assertEqual((len(reader.calls),report['metrics']['correct']),(2,2))
            self.assertEqual(reader.calls[0],{'text':'提议新增审批环节。','supplied_rules':[]})
            with redirect_stdout(StringIO()):run(output,reader)
            self.assertEqual(len(reader.calls),2)

    def test_changed_frozen_data_is_rejected(self):
        from evaluation.review_admission.baseline_check import prepare,verify
        with TemporaryDirectory() as directory:
            root=Path(directory);inputs=root/'i.json';reference=root/'r.json';output=root/'out'
            inputs.write_text(json.dumps([{'record_id':'x','text':'原文'}]))
            reference.write_text(json.dumps({'rows':[{'record_id':'x','admission':'no_review'}]}))
            prepare(inputs,reference,output,model='fixed',endpoint='http://fixture.invalid',token_cap=200000)
            (output/'inputs.json').write_text('[]')
            with self.assertRaises(ValueError):verify(output)


if __name__=='__main__':unittest.main()
