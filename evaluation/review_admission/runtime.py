"""Resumable model comparison; no product database or memory extraction."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from contextlib import ExitStack
import json
from pathlib import Path
from threading import Event,Lock
from time import perf_counter

from harness.backend import create_app  # noqa: F401
from harness.qa.providers import ChatModel
from harness.schedule.admission import WRITE_PROMPT
from harness.ingestion.classifier import PROPOSAL,DECISION,IN_RECORD_APPROVAL,SCHEDULE_CHANGE,CANCELLATION,RULE_CONTEXT,UNRESOLVED
from evaluation.public_benchmarks.common import RunStore,atomic_json,digest,freeze
from . import legacy
from .metrics import record_metrics,quality_units
from .protocol import current_payload,parse_current,verify

QUALITY_PROMPT='''按冻结reference评价已保存的outputs，不能改标签或重写答案。case提供当时合法材料。
只评价目标text所支持的主张，其他上下文只用于解释。匹配reference单位时使用其精确unit_id。
逐个claim判断：语义是否有目标原文支持，是否完整保留限制条件、未定细则、时间和过渡安排，以及是否重复。
covered_units只列完整覆盖的review单位；no_review和needs_context单位不得算覆盖。
每个原claim必须且仅能有一项评分。空候选返回空数组。简短说明依据，不输出隐含思考过程。
输出JSON {"record_id":"...","arms":{"legacy":{"covered_units":["实际unit_id"],"claims":[
{"index":0,"supported":true,"conditions_preserved":true,"duplicate":false,"reason":"依据"}]},
"current":{"covered_units":[],"claims":[]}}}。'''


def keyword(text):
    return any(p.search(text) for p in (PROPOSAL,DECISION,IN_RECORD_APPROVAL,SCHEDULE_CHANGE,CANCELLATION)) or bool(RULE_CONTEXT.search(text) and UNRESOLVED.search(text))


def parallel_values(function,arguments,workers):
    """Cancel queued calls on interruption, while persisting in-flight outcomes."""
    stopped=Event();pool=ThreadPoolExecutor(max_workers=workers)
    def invoke(args):
        return None if stopped.is_set() else function(*args)
    futures=[pool.submit(invoke,args) for args in arguments]
    try:
        for future in as_completed(futures):yield future.result()
    except BaseException:
        stopped.set()
        for future in futures:future.cancel()
        print('停止派发新请求，等待在途请求保存后退出。',flush=True)
        raise
    finally:
        pool.shutdown(wait=True,cancel_futures=True)


class BudgetModel:
    def __init__(self,model,path,*,token_cap,call_cap,retry_failed=False):
        self.model,self.path=model,Path(path)
        self.name,self.endpoint=model.name,model.endpoint
        self.token_cap,self.call_cap=token_cap,call_cap
        self.lock=Lock()
        self.ledger=json.loads(self.path.read_text()) if self.path.exists() else {'tokens':0,'started':0,'calls':[],'unreported_failure_count':0}
        if self.ledger['unreported_failure_count'] and not retry_failed:
            raise ValueError('Previous request failures require explicit --retry-failed')
        self.stopped=False
        original=model._request
        def request(task,payload,**kwargs):
            with self.lock:
                if self.stopped or self.ledger['tokens']>=token_cap or self.ledger['started']>=call_cap:
                    raise RuntimeError('Frozen model budget reached')
                self.ledger['started']+=1
                atomic_json(self.path,self.ledger)
            start=perf_counter()
            try:
                response=original(task,payload,**kwargs)
            except Exception:
                with self.lock:
                    self.stopped=True;self.ledger['unreported_failure_count']+=1
                    atomic_json(self.path,self.ledger)
                raise
            usage=response.json().get('usage') or {};total=usage.get('total_tokens')
            if total is None and type(usage.get('input_tokens')) is int and type(usage.get('output_tokens')) is int:
                total=usage['input_tokens']+usage['output_tokens']
            with self.lock:
                if type(total) is not int or total<0:
                    self.stopped=True;self.ledger['unreported_failure_count']+=1
                else:self.ledger['tokens']+=total
                self.ledger['calls'].append({'task':task,'usage':usage,'seconds':perf_counter()-start})
                atomic_json(self.path,self.ledger)
            return response
        model._request=request

    def complete_json(self,*args,**kwargs):return self.model.complete_json(*args,**kwargs)
    def close(self):self.model.close()


def run(output,reader,judge,*,parallel=2,retry_failed=False,skip_quality=False,token_cap=1200000):
    output=Path(output);plan=verify(output)
    cases=json.loads((output/'inputs.json').read_text())
    metadata={'plan_sha256':digest(plan),'reader':reader.name,'reader_endpoint_sha256':digest(reader.endpoint),
              'judge':judge.name if judge else None,'judge_endpoint_sha256':digest(judge.endpoint) if judge else None,
              'parallel':parallel,'token_cap_per_model':token_cap,'quality_requested':not skip_quality,
              'legacy_prompt':legacy.WRITE_PROMPT,'current_prompt':WRITE_PROMPT,'quality_prompt':QUALITY_PROMPT}
    freeze(output/'experiment.json',metadata)
    begin=perf_counter()
    with ExitStack() as stack:
        runs={arm:stack.enter_context(RunStore(output/arm,{'ids':plan['ids'],'experiment':metadata,'arm':arm})) for arm in ('legacy','current')}
        def predict(case,arm):
            key=case['record_id'];previous=runs[arm].load(key)
            if previous and not (retry_failed and previous['status']=='failed'):return previous
            data={'text':case['text'],'supplied_rules':[]} if arm=='legacy' else current_payload(case)
            start=perf_counter()
            try:
                raw,usage=reader.complete_json('assess_write',legacy.WRITE_PROMPT if arm=='legacy' else WRITE_PROMPT,
                                                data,max_tokens=1800 if arm=='legacy' else 2800)
                directory=output/'raw'/arm/digest(key);directory.mkdir(parents=True,exist_ok=True)
                atomic_json(directory/(str(len(list(directory.glob('*.json'))))+'.json'),{'output':raw,'usage':usage})
                try:
                    if arm=='legacy':
                        claims=[c.model_dump() for c in legacy.Assessment.model_validate(raw).claims]
                        valid=all(c['quote'].strip() in case['text'] and not c['statement'].strip().endswith(('?','？')) for c in claims)
                        result={'prediction':('review' if claims else 'no_review') if valid else 'invalid','claims':claims,'units':[]}
                    else:result=parse_current(raw,data)
                    row={'status':'completed',**result,'usage':usage}
                except (ValueError,TypeError,KeyError) as error:
                    row={'status':'completed','prediction':'invalid','claims':[],'units':[],
                         'parse_error_type':type(error).__name__,'usage':usage}
            except Exception as error:
                row={'status':'failed','prediction':'failed','claims':[],'units':[],
                     'error_type':type(error).__name__}
            row.update(record_id=key,input_sha256=digest(data),seconds=perf_counter()-start)
            runs[arm].save(key,row)
            return row
        arguments=[(case,arm) for case in cases for arm in ('legacy','current')]
        for number,row in enumerate(parallel_values(predict,arguments,parallel),1):
            atomic_json(output/'status.json',{'state':'predicting','completed':number,'planned':len(arguments)})
            print(f'admission predictions {number}/{len(arguments)} {row["prediction"]}',flush=True)
        predictions={arm:{case['record_id']:runs[arm].load(case['record_id']) for case in cases} for arm in runs}
    references=json.loads((output/'reference.json').read_text())
    refs={r['record_id']:r for r in references['rows']}
    labels={k:v['admission'] for k,v in refs.items()}
    scores={'keyword':record_metrics(labels,{c['record_id']:'review' if keyword(c['text']) else 'no_review' for c in cases})}
    for arm in ('legacy','current'):
        scores[arm]=record_metrics(labels,{key:row['prediction'] for key,row in predictions[arm].items()})
    if not skip_quality:
        if judge is None:raise ValueError('Independent judge is required')
        with RunStore(output/'quality',{'ids':plan['ids'],'experiment':metadata}) as quality:
            def grade(case):
                key=case['record_id'];previous=quality.load(key)
                if previous and not(retry_failed and previous['status']=='failed'):return previous
                arms={arm:predictions[arm][key]['claims'] for arm in ('legacy','current')}
                data={'case':case,'reference':refs[key],'outputs':arms}
                try:
                    if not any(arms.values()):
                        raw,usage={'record_id':key,'arms':{arm:{'covered_units':[],'claims':[]} for arm in arms}},{}
                    else:
                        raw,usage=judge.complete_json('admission_claim_quality',QUALITY_PROMPT,data,max_tokens=2400)
                        directory=output/'raw/quality'/digest(key);directory.mkdir(parents=True,exist_ok=True)
                        atomic_json(directory/(str(len(list(directory.glob('*.json'))))+'.json'),{'output':raw,'usage':usage})
                    if raw['record_id']!=key:raise ValueError('Judge record mismatch')
                    for arm,claims in arms.items():
                        verdict=raw['arms'][arm]
                        verdict['covered_units']=quality_units(verdict['covered_units'],refs[key])
                        if sorted(c['index'] for c in verdict['claims'])!=list(range(len(claims))):
                            raise ValueError('Judge did not cover exactly the claims')
                        if any(type(c[field]) is not bool for c in verdict['claims'] for field in ('supported','conditions_preserved','duplicate')):
                            raise ValueError('Malformed claim verdict')
                    result={'status':'completed','score':raw,'usage':usage}
                except Exception as error:
                    result={'status':'failed','error_type':type(error).__name__}
                result['record_id']=key;result['input_sha256']=digest(data)
                quality.save(key,result);return result
            for number,row in enumerate(parallel_values(grade,[(c,) for c in cases],parallel),1):
                atomic_json(output/'status.json',{'state':'judging','completed':number,'planned':len(cases)})
                print(f'admission quality {number}/{len(cases)} {row["status"]}',flush=True)
            quality_rows={key:quality.load(key) for key in plan['ids']}
        denominator=sum(u['admission']=='review' for row in refs.values() for u in row['units'])
        for arm in ('legacy','current'):
            accepted=[row['score']['arms'][arm] for key,row in quality_rows.items()
                      if row['status']=='completed' and predictions[arm][key]['prediction']!='invalid']
            claims=[c for verdict in accepted for c in verdict['claims']]
            covered=sum(len(verdict['covered_units']) for verdict in accepted)
            scores[arm]['claim_quality']={'reference_review_units':denominator,'covered_units':covered,
                'coverage':covered/denominator if denominator else None,'graded_claims':len(claims),
                'supported':sum(c['supported'] for c in claims),'conditions_preserved':sum(c['conditions_preserved'] for c in claims),
                'duplicates':sum(c['duplicate'] for c in claims),
                'failed_quality_records':sum(r['status']=='failed' for r in quality_rows.values()),
                'scope':'Validated outputs only; rejected output records stay invalid in record-level denominators.'}
    verify(output)
    failures=sum(scores[a]['failed'] for a in ('legacy','current'))
    quality_failures=scores['current'].get('claim_quality',{}).get('failed_quality_records',0)
    usage={role:{'returned_tokens':m.ledger['tokens'],'started_calls':m.ledger['started'],
                 'returned_calls':len(m.ledger['calls']),'unreported_failure_count':m.ledger['unreported_failure_count'],
                 'request_seconds':sum(c['seconds'] for c in m.ledger['calls'])}
           for role,m in [('reader',reader),('judge',judge)] if m is not None and hasattr(m,'ledger')}
    report={'state':'completed_with_failures' if failures or quality_failures else 'completed','plan':plan,'metrics':scores,'wall_seconds':perf_counter()-begin,
            'usage':usage,'cost_note':'Returned tokens include provider-reported reasoning; unreported transport retries may have extra cost.',
            'quality_requested':not skip_quality,'note':'Component comparison, not whole-system or memory uplift. Historical 66.7% uses different reference labels.'}
    atomic_json(output/'summary.json',report)
    lines=['# 三态准入评测结果','','本轮使用冻结参考；不与旧类型映射66.7%直接比较。',
           '','| 方案 | 精确率 | 召回率 | 补证正确 | 无效输出 | 请求失败 |','| --- | ---: | ---: | ---: | ---: | ---: |']
    def percent(value):return f'{value:.1%}' if value is not None else '—'
    for arm in ('keyword','legacy','current'):
        row=scores[arm];nc=row['needs_context']
        lines.append(f'| {arm} | {percent(row["review_precision"])} | {percent(row["review_recall"])} | {nc["correct"]}/{nc["count"]} | {row["invalid"]} | {row["failed"]} |')
    lines+=['','完整分母、混淆矩阵、陈述质量见 summary.json；逐条回包与重试历史分别保存。',
            '当前方案共用产品分诊与上下文选择，但原题未提供真实审核登记；状态生命周期、投票和权限另以数据库集成测试核验。']
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    atomic_json(output/'status.json',{'state':report['state'],'records':len(cases),
        'prediction_failures':failures,'quality_failures':quality_failures})
    print('\n'.join(lines),flush=True)
    return report
