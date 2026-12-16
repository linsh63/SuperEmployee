"""Interactive credentials stay in memory; a resumable, local-only evaluation."""
import argparse
from getpass import getpass
import json
import os
from pathlib import Path
from urllib.parse import urlsplit
import re

from harness.backend import create_app  # noqa: F401
from harness.qa.providers import ChatModel
from .protocol import prepare,verify
from .runtime import BudgetModel,run
from evaluation.public_benchmarks.common import digest


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('prepare','run'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--inputs',type=Path,default=Path('.local/unified-writing-20261216/readmission-v1/inputs.json'))
    parser.add_argument('--reference',type=Path,default=Path('.local/unified-writing-20261216/readmission-v1/reference.json'))
    parser.add_argument('--reader-url',default=os.environ.get('DEEPSEEK_BASE_URL','https://api.deepseek.com'))
    parser.add_argument('--reader-model',default=os.environ.get('DEEPSEEK_MODEL','deepseek-flash'))
    parser.add_argument('--judge-url',default=os.environ.get('JUDGE_BASE_URL','https://api.v3.cm/v1/responses'))
    parser.add_argument('--judge-model',default=os.environ.get('JUDGE_MODEL','gpt-5.6-terra'))
    parser.add_argument('--parallel',type=int,choices=(1,2),default=2)
    parser.add_argument('--token-cap',type=int,default=1200000,help='Returned-token cap per model, checked between requests')
    parser.add_argument('--retry-failed',action='store_true')
    parser.add_argument('--skip-quality',action='store_true')
    args=parser.parse_args(argv)
    if args.token_cap<1000:parser.error('--token-cap must be at least 1000')
    os.umask(0o077)
    reader=judge=None
    try:
        if args.command=='prepare':
            plan=prepare(args.inputs,args.reference,args.output)
            print(f'Frozen {plan["records"]} records. No API calls.',flush=True)
            return 0
        if not (args.output/'plan.json').exists():prepare(args.inputs,args.reference,args.output)
        plan=verify(args.output)
        for endpoint in [args.reader_url,*([] if args.skip_quality else [args.judge_url])]:
            parsed=urlsplit(endpoint)
            if parsed.scheme not in {'http','https'} or not parsed.hostname or parsed.username or parsed.query or parsed.fragment:
                raise ValueError('Use an HTTP endpoint without embedded credentials or query tokens')
        existing=args.output/'experiment.json'
        if existing.exists():
            saved=json.loads(existing.read_text())
            def normalized(endpoint):
                base=endpoint.rstrip('/')
                return base if base.endswith(('/responses','/chat/completions')) else base+'/chat/completions'
            expected={'reader':args.reader_model,'reader_endpoint_sha256':digest(normalized(args.reader_url)),
                      'judge':None if args.skip_quality else args.judge_model,
                      'judge_endpoint_sha256':None if args.skip_quality else digest(normalized(args.judge_url)),
                      'parallel':args.parallel,'token_cap_per_model':args.token_cap,'quality_requested':not args.skip_quality}
            if any(saved.get(k)!=v for k,v in expected.items()):
                raise ValueError('Frozen run configuration changed; use a new output directory')
        settings={'reader':(args.reader_url,args.reader_model,'DEEPSEEK_API_KEY'),
                  'judge':(args.judge_url,args.judge_model,'JUDGE_API_KEY')}
        models={}
        for role in ('reader',) if args.skip_quality else ('reader','judge'):
            endpoint,name,key_variable=settings[role]
            key=os.environ.get(key_variable) or getpass(('DeepSeek' if role=='reader' else '独立裁判')+' API Key（输入不回显）: ')
            if not key:raise ValueError('Missing model credential')
            model=ChatModel(endpoint,key,name,timeout=100)
            models[role]=BudgetModel(model,args.output/'usage'/(role+'.json'),token_cap=args.token_cap,
                                     call_cap=len(plan['ids'])*3+8,retry_failed=args.retry_failed)
            if role=='reader':reader=models[role]
            else:judge=models[role]
            probe,_=models[role].complete_json('admission_preflight','Return JSON {"ready":true}.',{},max_tokens=100)
            if probe.get('ready') is not True:raise ValueError('Model preflight format failed')
            print(role+' 连通检查通过。',flush=True)
        result=run(args.output,reader,judge,parallel=args.parallel,retry_failed=args.retry_failed,
            skip_quality=args.skip_quality,token_cap=args.token_cap)
        return 0 if result['state']=='completed' else 1
    except KeyboardInterrupt:
        print('已中断，已保存的记录可续跑；内存凭据随进程释放。',flush=True)
        return 130
    except Exception as error:
        status=re.search(r'HTTP\s+\d{3}',str(getattr(error,'detail','')))
        hint=' / '+status.group() if status else '；'+str(error) if type(error) is ValueError else ''
        print('评测停止：'+str(getattr(error,'code',type(error).__name__))+hint+'。凭据未写入文件；检查配置后使用原目录续跑。',flush=True)
        return 1
    finally:
        if reader:reader.close()
        if judge:judge.close()


if __name__=='__main__':raise SystemExit(main())
