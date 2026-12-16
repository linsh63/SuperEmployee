"""Matched frozen comparison of candidate extraction and provisional disposition."""
import argparse
from contextlib import ExitStack
from getpass import getpass
import json
import os
from pathlib import Path
from time import perf_counter

from harness.backend import create_app  # noqa: F401
from harness.qa.providers import ChatModel
from harness.schedule import baseline,layered
from harness.schedule.admission import aggregate
from evaluation.public_benchmarks.common import RunStore,atomic_json,digest,file_hash,freeze
from .metrics import record_metrics
from .runtime import BudgetModel,parallel_values
from .baseline_check import endpoint_url

REFERENCE_VIEW=Path(__file__).with_name('layered_reference.json')


def project_reference(reference):
    view=json.loads(REFERENCE_VIEW.read_text())
    original={r['record_id']:r['admission'] for r in reference['rows']}
    if original!={r['record_id']:r['original_admission'] for r in view['rows']}:
        raise ValueError('Reference differs from the declared fixed projection')
    return {r['record_id']:r['candidate_reference'] for r in view['rows']}


def implementation():
    source=Path(__file__).resolve();root=source.parents[2]
    paths=[source,REFERENCE_VIEW,root/'harness/schedule/layered.py',root/'harness/schedule/baseline.py',
        root/'harness/schedule/admission.py',root/'harness/schedule/writing.py',root/'harness/qa/providers.py',
        source.with_name('metrics.py'),source.with_name('runtime.py')]
    return {str(p.resolve().relative_to(root)):file_hash(p) for p in paths}


def prepare(inputs,reference,output,*,model,endpoint,repeats=2):
    inputs,reference,output=Path(inputs),Path(reference),Path(output)
    cases=json.loads(inputs.read_text());refs=json.loads(reference.read_text());projection=project_reference(refs)
    view=json.loads(REFERENCE_VIEW.read_text())
    if file_hash(reference)!=view['original_reference_sha256']:raise ValueError('Original annotations changed')
    original=json.loads((inputs.parent/'reference-manifest.json').read_text())['files']
    if file_hash(inputs)!=original['inputs.json']:raise ValueError('Original runtime inputs changed')
    if {c['record_id'] for c in cases}!=set(projection):raise ValueError('Input IDs differ')
    freeze(output/'inputs.json',cases);freeze(output/'reference.json',refs);freeze(output/'candidate-reference.json',view)
    plan={'scope':'Original 60-record Dev, text-only matched input. Candidate diagnostic separated from provisional action; not full stateful or public evaluation.',
          'ids':[c['record_id'] for c in cases],'repeats':repeats,'model':model,'endpoint_sha256':digest(endpoint_url(endpoint)),
          'data':{name:file_hash(output/name) for name in ['inputs.json','reference.json','candidate-reference.json']},
          'implementation':implementation(),'prompt_baseline':baseline.WRITE_PROMPT,'prompt_layered':layered.WRITE_PROMPT,
          'token_cap':500000,'call_cap':256,'parallel':2,
          'registry':'Not provided; original Owner events do not imply member approval. State requests remain unresolved, with no auto closure.',
          'candidate_denominators':{'all':60,'text_sufficient':50,'positive':17,'negative':33,'context_dependent':10},
          'stopping_rule':'Run the declared two repeats, then freeze. No post-result prompt edits or resampling; leave baseline as default pending review.'}
    freeze(output/'plan.json',plan)
    return plan


def verify(output):
    output=Path(output);plan=json.loads((output/'plan.json').read_text())
    if plan['implementation']!=implementation():raise ValueError('Implementation changed; use a new output folder')
    for name,expected in plan['data'].items():
        if file_hash(output/name)!=expected:raise ValueError('Frozen data changed')
    return plan


def summarize(output,results):
    output=Path(output);refs=json.loads((output/'reference.json').read_text());labels={r['record_id']:r['admission'] for r in refs['rows']}
    projection=project_reference(refs);supported={k:v for k,v in projection.items() if v!='context_dependent'}
    summary={}
    for key,rows in results.items():
        summary[key]={'actions_all60':record_metrics(labels,{rid:r['prediction'] for rid,r in rows.items()})}
        candidates={rid:('review' if rows[rid].get('candidate_present') else 'no_review')
            if rows[rid]['prediction'] not in {'failed','invalid'} else rows[rid]['prediction'] for rid in supported}
        summary[key]['candidate_diagnostic50']=record_metrics({rid:'review' if value=='present' else 'no_review' for rid,value in supported.items()},candidates)
        summary[key]['context_dependent10']={
            'count':10,'candidate_present':sum(rows[rid].get('candidate_present',False) for rid,v in projection.items() if v=='context_dependent'),
            'state_request_present':sum(bool(rows[rid].get('state_requests')) for rid,v in projection.items() if v=='context_dependent'),
            'invalid_or_failed':sum(rows[rid]['prediction'] in {'invalid','failed'} for rid,v in projection.items() if v=='context_dependent')}
    return summary


def run(output,reader,*,retry_failed=False):
    output=Path(output);plan=verify(output);cases=json.loads((output/'inputs.json').read_text())
    if reader.name!=plan['model'] or digest(reader.endpoint)!=plan['endpoint_sha256']:raise ValueError('Wrong reader configuration')
    start=perf_counter();results={}
    with ExitStack() as stack:
        runs={f'{arm}-{repeat}':stack.enter_context(RunStore(output/f'{arm}-{repeat}',{'ids':plan['ids'],'plan_sha256':digest(plan)}))
              for repeat in range(1,plan['repeats']+1) for arm in ['baseline','layered']}
        def one(case,arm,repeat):
            key=f'{arm}-{repeat}';rid=case['record_id'];old=runs[key].load(rid)
            if old and not(retry_failed and old['status']=='failed'):return old
            policy=baseline if arm=='baseline' else layered;payload=policy.payload(case['text']);begin=perf_counter()
            try:
                raw,usage=reader.complete_json('assess_write',policy.WRITE_PROMPT,payload,max_tokens=1800 if arm=='baseline' else 2400)
                raw_dir=output/'raw'/key/digest(rid);raw_dir.mkdir(parents=True,exist_ok=True)
                atomic_json(raw_dir/(str(len(list(raw_dir.glob('*.json'))))+'.json'),{'output':raw,'usage':usage})
                try:
                    units=policy.validate_assessment(raw,payload)
                    row={'status':'completed','prediction':aggregate(units),'units':units,
                         'candidate_present':any(u['claim'] is not None for u in units),
                         'state_requests':[u['state_request'] for u in units if u.get('state_request')],'usage':usage}
                except ValueError as error:
                    row={'status':'completed','prediction':'invalid','error_type':type(error).__name__}
            except Exception as error:
                row={'status':'failed','prediction':'failed','error_type':type(error).__name__}
            row.update(record_id=rid,input_sha256=digest(payload),seconds=perf_counter()-begin)
            runs[key].save(rid,row);return row
        jobs=[(c,arm,repeat) for repeat in range(1,plan['repeats']+1) for c in cases for arm in ['baseline','layered']]
        for number,row in enumerate(parallel_values(one,jobs,2),1):
            atomic_json(output/'status.json',{'state':'running','completed':number,'planned':len(jobs)})
            print(f'layered frozen comparison {number}/{len(jobs)} {row["prediction"]}',flush=True)
        for key,saved in runs.items():results[key]={rid:saved.load(rid) for rid in plan['ids']}
    verify(output)
    failures=sum(r['prediction']=='failed' for rows in results.values() for r in rows.values())
    report={'state':'completed_with_failures' if failures else 'completed','metrics':summarize(output,results),
            'wall_seconds':perf_counter()-start,'usage':getattr(reader,'ledger',None),'plan':plan,
            'default_policy':'baseline','interpretation':'Each repeat retained. Full original action scoring and text-sufficient candidate diagnostic are separate; candidate scores are not new independent Gold.'}
    atomic_json(output/'summary.json',report);atomic_json(output/'status.json',{'state':report['state'],'prediction_failures':failures})
    lines=['# 分层冻结对照','','| 方案 | 全60精确率 | 全60召回率 | 补证正确 | 候选50精确率 | 候选50召回率 | 无效 |','| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    pct=lambda v:'—' if v is None else f'{v:.1%}'
    for key,score in report['metrics'].items():
        a=score['actions_all60'];c=score['candidate_diagnostic50'];nc=a['needs_context']
        lines.append(f'| {key} | {pct(a["review_precision"])} | {pct(a["review_recall"])} | {nc["correct"]}/{nc["count"]} | {pct(c["review_precision"])} | {pct(c["review_recall"])} | {a["invalid"]} |')
    lines+=['','候选50为开发诊断投影，10条上下文依赖记录仍保留在全60动作指标中。原题没有真实审核登记，不代表端到端状态正确率。']
    (output/'report.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines),flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--inputs',type=Path,default=Path('.local/unified-writing-20261216/readmission-v1/inputs.json'))
    parser.add_argument('--reference',type=Path,default=Path('.local/unified-writing-20261216/readmission-v1/reference.json'))
    parser.add_argument('--model',default=os.environ.get('DEEPSEEK_MODEL','deepseek-flash'))
    parser.add_argument('--url',default=os.environ.get('DEEPSEEK_BASE_URL','https://api.deepseek.com'))
    parser.add_argument('--prepare-only',action='store_true');parser.add_argument('--retry-failed',action='store_true')
    args=parser.parse_args();reader=None;os.umask(0o077)
    try:
        plan=prepare(args.inputs,args.reference,args.output,model=args.model,endpoint=args.url)
        if args.prepare_only:print('Prepared 60 unchanged records; no API calls.');return 0
        key=os.environ.get('DEEPSEEK_API_KEY') or getpass('DeepSeek API Key（输入不回显）: ')
        if not key:raise ValueError('Missing API key')
        reader=BudgetModel(ChatModel(args.url,key,args.model,timeout=100),args.output/'usage.json',
                           token_cap=plan['token_cap'],call_cap=plan['call_cap'],retry_failed=args.retry_failed)
        report=run(args.output,reader,retry_failed=args.retry_failed)
        return 0 if report['state']=='completed' else 1
    finally:
        if reader:reader.close()


if __name__=='__main__':raise SystemExit(main())
