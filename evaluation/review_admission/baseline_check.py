"""Check only the restored single-record baseline, with programmatic scoring."""
import argparse
from getpass import getpass
import json
import os
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

from harness.backend import create_app  # noqa: F401
from harness.qa.providers import ChatModel
from harness.schedule import baseline
from evaluation.public_benchmarks.common import RunStore,atomic_json,digest,file_hash,freeze
from .metrics import record_metrics
from .runtime import BudgetModel


def implementation():
    root=Path(__file__).resolve().parents[2]
    return {str(p.relative_to(root)):file_hash(p) for p in [Path(__file__),root/'harness/schedule/baseline.py',
        root/'harness/qa/providers.py',Path(__file__).with_name('metrics.py'),Path(__file__).with_name('runtime.py')]}


def endpoint_url(endpoint):
    parsed=urlsplit(endpoint)
    if parsed.scheme not in {'http','https'} or not parsed.hostname or parsed.username or parsed.query or parsed.fragment:
        raise ValueError('Use an endpoint without embedded credentials or query tokens')
    base=endpoint.rstrip('/')
    return base if base.endswith(('/responses','/chat/completions')) else base+'/chat/completions'


def prepare(inputs,reference,output,*,model,endpoint,token_cap):
    inputs,reference,output=Path(inputs),Path(reference),Path(output)
    cases=json.loads(inputs.read_text());refs=json.loads(reference.read_text())
    ids=[c['record_id'] for c in cases]
    if not ids or len(set(ids))!=len(ids) or set(ids)!={r['record_id'] for r in refs['rows']}:
        raise ValueError('Reference must cover exactly the runtime records')
    if any(not isinstance(c['text'],str) or not c['text'].strip() for c in cases):raise ValueError('Empty input')
    if any(r['admission'] not in {'review','no_review','needs_context'} for r in refs['rows']):raise ValueError('Invalid reference')
    previous=inputs.parent/'reference-manifest.json'
    if previous.exists():
        hashes=json.loads(previous.read_text())['files']
        if file_hash(inputs)!=hashes['inputs.json'] or file_hash(reference)!=hashes['reference.json']:
            raise ValueError('Original frozen inputs/reference changed')
    freeze(output/'inputs.json',cases);freeze(output/'reference.json',refs)
    freeze(output/'plan.json',{'scope':'Restored baseline only; original Dev component, no judge or three-way arm.',
        'ids':ids,'model':model,'endpoint_sha256':digest(endpoint_url(endpoint)),
        'input_sha256':file_hash(output/'inputs.json'),'reference_sha256':file_hash(output/'reference.json'),
        'implementation':implementation(),'prompt':baseline.WRITE_PROMPT,'max_tokens':1800,
        'returned_token_cap':token_cap,'call_cap':len(ids)+6,
        'reference_note':'Model-assisted Dev reference; not human Gold. No candidate semantic quality score.'})


def verify(output):
    output=Path(output);plan=json.loads((output/'plan.json').read_text())
    if plan['implementation']!=implementation():raise ValueError('Implementation changed; use a new output directory')
    for name,key in [('inputs.json','input_sha256'),('reference.json','reference_sha256')]:
        if file_hash(output/name)!=plan[key]:raise ValueError('Frozen evaluation data changed')
    return plan


def run(output,reader,*,retry_failed=False):
    output=Path(output);plan=verify(output)
    if reader.name!=plan['model'] or digest(reader.endpoint)!=plan['endpoint_sha256']:
        raise ValueError('Reader differs from the frozen model configuration')
    cases=json.loads((output/'inputs.json').read_text());started=perf_counter();interrupted=False
    with RunStore(output/'predictions',{'ids':plan['ids'],'plan_sha256':digest(plan)}) as saved:
        try:
            for number,case in enumerate(cases,1):
                key=case['record_id'];previous=saved.load(key)
                if previous and not (retry_failed and previous['status']=='failed'):continue
                payload=baseline.payload(case['text']);begin=perf_counter()
                try:
                    raw,usage=reader.complete_json('assess_write',baseline.WRITE_PROMPT,payload,max_tokens=1800)
                    folder=output/'raw'/digest(key);folder.mkdir(parents=True,exist_ok=True)
                    atomic_json(folder/(str(len(list(folder.glob('*.json'))))+'.json'),{'output':raw,'usage':usage})
                    try:
                        units=baseline.validate_assessment(raw,payload)
                        prediction='review' if any(u['admission']=='review' for u in units) else 'no_review'
                        row={'status':'completed','prediction':prediction,'units':units,'usage':usage}
                    except ValueError as error:
                        row={'status':'completed','prediction':'invalid','error_type':type(error).__name__,'usage':usage}
                except Exception as error:
                    row={'status':'failed','prediction':'failed','error_type':type(error).__name__}
                row.update(record_id=key,input_sha256=digest(payload),seconds=perf_counter()-begin)
                saved.save(key,row)
                atomic_json(output/'status.json',{'state':'running','position':number,'planned':len(cases)})
                print(f'baseline {number}/{len(cases)} {row["prediction"]}',flush=True)
                if row['status']=='failed':break
        except KeyboardInterrupt:
            interrupted=True
        rows={key:saved.load(key) for key in plan['ids']}
    refs=json.loads((output/'reference.json').read_text())
    labels={r['record_id']:r['admission'] for r in refs['rows']}
    metrics=record_metrics(labels,{key:row['prediction'] if row else 'failed' for key,row in rows.items()})
    unattempted=sum(row is None for row in rows.values());failures=sum(row is not None and row['status']=='failed' for row in rows.values())
    state='interrupted' if interrupted else 'incomplete' if unattempted or failures else 'completed'
    verify(output)
    report={'state':state,'metrics':metrics,'unattempted':unattempted,'request_failures':failures,
        'wall_seconds':perf_counter()-started,'usage':getattr(reader,'ledger',None),
        'note':'Single baseline, no judge or memory extraction. Quality of candidate meaning is not assessed; unattempted records remain in the denominator.'}
    atomic_json(output/'summary.json',report);atomic_json(output/'status.json',{'state':state,'planned':len(cases),'unattempted':unattempted,'request_failures':failures})
    def percent(value):return f'{value:.1%}' if value is not None else '—'
    text=f'''# 默认单条基线确认

状态：{state}；正确 {metrics['correct']}/{metrics['planned']}。

- 送审精确率：{percent(metrics['review_precision'])}
- 送审召回率：{percent(metrics['review_recall'])}
- 需补证识别：{metrics['needs_context']['correct']}/{metrics['needs_context']['count']}（该基线不支持三态补证）
- 无效输出：{metrics['invalid']}；请求失败：{failures}；未运行：{unattempted}

只验证默认基线分类表现，不包含候选语义质量或完整业务链路。参考为开发集标注；旧类型映射66.7%不直接比较。
'''
    (output/'report.md').write_text(text);print(text,flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--inputs',type=Path,default=Path('.local/unified-writing-20261216/readmission-v1/inputs.json'))
    parser.add_argument('--reference',type=Path,default=Path('.local/unified-writing-20261216/readmission-v1/reference.json'))
    parser.add_argument('--model',default='deepseek-flash');parser.add_argument('--url',default='https://api.deepseek.com')
    parser.add_argument('--token-cap',type=int,default=200000)
    parser.add_argument('--retry-failed',action='store_true');parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args();reader=None;os.umask(0o077)
    try:
        if args.token_cap<1000:raise ValueError('Token cap is too small')
        prepare(args.inputs,args.reference,args.output,model=args.model,endpoint=args.url,token_cap=args.token_cap)
        plan=verify(args.output)
        if args.prepare_only:
            print(f'Frozen {len(plan["ids"])} records; no API calls.');return 0
        key=os.environ.get('DEEPSEEK_API_KEY') or getpass('DeepSeek API Key（输入不回显）: ')
        if not key:raise ValueError('Missing DeepSeek API key')
        client=ChatModel(args.url,key,args.model,timeout=100)
        reader=BudgetModel(client,args.output/'usage.json',token_cap=args.token_cap,
                           call_cap=plan['call_cap'],retry_failed=args.retry_failed)
        result=run(args.output,reader,retry_failed=args.retry_failed)
        return 0 if result['state']=='completed' else 130 if result['state']=='interrupted' else 1
    except KeyboardInterrupt:
        print('已中断；原目录可续跑。');return 130
    except Exception as error:
        print('停止：'+(str(error) if type(error) is ValueError else type(error).__name__));return 1
    finally:
        if reader:reader.close()


if __name__=='__main__':raise SystemExit(main())
