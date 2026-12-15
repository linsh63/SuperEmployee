"""Regrade immutable project outputs with versioned conditions and controls.

This does not generate answers, alter LongMemEval grading or certify a semantic
judge against human labels. Original outputs and earlier scores stay untouched.
"""

from pathlib import Path
import json
from time import perf_counter

from .common import atomic_json, digest, file_hash, freeze
from .project_memory_tasks import PROJECT_TASKS
from .project_scoring import (
    PROJECT_JUDGE_PROMPT, PROJECT_SCORER_VERSION,
    combine_verdict, judge_payload, legacy_fixture_context,
)
from .project_scoring_controls import controls


def check_judge(judge, output):
    folder=Path(output)
    cases=controls()
    freeze(folder/'protocol.json',{'version':PROJECT_SCORER_VERSION,'prompt':PROJECT_JUDGE_PROMPT,
        'controls_sha256':digest(cases),'judge':judge.name,
        'scope':'Scripted positive/negative business controls, not independent human calibration'})
    rows=[]
    for case in cases:
        path=folder/(case['id']+'.json')
        if path.exists():
            row=json.loads(path.read_text())
        else:
            began=perf_counter()
            verdict,usage=judge.complete_json('project_judge_control',PROJECT_JUDGE_PROMPT,
                judge_payload(case['task'],case['result']),max_tokens=500)
            score=combine_verdict(verdict,{'scripted_constraint':True})
            row={'id':case['id'],'expected':case['expected'],'score':score,'usage':usage,
                 'seconds':perf_counter()-began,'matches':score['quality_pass']==case['expected']}
            atomic_json(path,row)
        rows.append(row)
    report={'planned':len(cases),'matched':sum(row['matches'] for row in rows),
            'disagreements':[row['id'] for row in rows if not row['matches']],
            'independent_human_calibration':False}
    atomic_json(folder/'summary.json',report)
    return report


def review_saved(source,output,judge):
    source,output=Path(source),Path(output)
    tasks={row['id']:row for row in PROJECT_TASKS}
    arms=('existing_chat','same_chat_plus_project_memory')
    originals={}
    fingerprints={}
    for arm in arms:
        rows={}
        for path in sorted((source/('project-'+arm)).glob('*.json')):
            row=json.loads(path.read_text())
            key=row.get('task_id')
            if key not in tasks or key in rows or row.get('status')!='completed':
                raise ValueError('Require unique completed project task outputs')
            rows[key]=row
            fingerprints[str(path.relative_to(source))]=file_hash(path)
        if set(rows)!=set(tasks):
            raise ValueError('Require all 12 original outputs per arm, not selected examples')
        originals[arm]=rows
    freeze(output/'protocol.json',{'version':PROJECT_SCORER_VERSION,'prompt':PROJECT_JUDGE_PROMPT,
        'references_sha256':digest(PROJECT_TASKS),'original_files':fingerprints,'judge':judge.name,
        'task_ids':list(tasks),'answers_regenerated':False,
        'scope':'Unified regrading of all 24 saved synthetic project answers; no public-benchmark score',
        'visibility_note':'Legacy access conditions reconstructed from frozen fixture order; original recorded backend ACL checks reused, not re-measured',
        'human_calibration':'pending'})
    control=check_judge(judge,output/'controls')
    if control['matched']!=control['planned']:
        raise RuntimeError('Judge controls failed; saved-output scoring not started')
    scored={arm:{} for arm in arms}
    for key,task in tasks.items():
        for arm in arms:
            path=output/arm/(digest(key)+'.json')
            if path.exists():
                scored[arm][key]=json.loads(path.read_text())
                continue
            row=originals[arm][key]
            condition=row.get('evaluation_context') or legacy_fixture_context(key)
            payload=judge_payload(task,{**row,'evaluation_context':condition})
            began=perf_counter()
            verdict,usage=judge.complete_json('project_task_v2',PROJECT_JUDGE_PROMPT,payload,max_tokens=500)
            score=combine_verdict(verdict,row.get('constraint_checks',{}))
            result={'status':'completed','task_id':key,'score':score,'usage':usage,
                    'seconds':perf_counter()-began,'evaluation_context':condition,
                    'original_label':row.get('label'),'displayed_input_sha256':digest(payload),
                    'answers_regenerated':False}
            atomic_json(path,result)
            scored[arm][key]=result
            print('project review '+key+' '+arm,flush=True)
    for relative,expected in fingerprints.items():
        if file_hash(source/relative)!=expected:
            raise ValueError('Original saved outputs changed during review')
    report={'scope':'Synthetic project scoring diagnostic, not validated memory uplift',
            'version':PROJECT_SCORER_VERSION,'arms':{},'controls':control,
            'original_files_unchanged':True,'answers_regenerated':False,
            'independent_human_calibration':False,'no_memory_uplift_claim':True}
    for arm,rows in scored.items():
        scores=[row['score'] for row in rows.values()]
        report['arms'][arm]={'planned':12,'completed':len(rows),
            'quality_pass':sum(row['quality_pass'] for row in scores),
            'constraint_pass':sum(row['constraint_pass'] is True for row in scores),
            'task_pass':sum(row['task_pass'] is True for row in scores),
            'failures':{key:row['score'] for key,row in rows.items() if row['score']['task_pass'] is not True}}
    atomic_json(output/'summary.json',report)
    return report


def main(argv=None):
    import argparse
    import os
    from harness.backend import create_app  # noqa: F401
    from harness.qa.providers import ChatModel
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    if not all(os.environ.get(key) for key in ('JUDGE_BASE_URL','JUDGE_API_KEY','JUDGE_MODEL')):
        parser.error('Set JUDGE_BASE_URL, JUDGE_API_KEY and JUDGE_MODEL in the process environment')
    judge=ChatModel(os.environ['JUDGE_BASE_URL'],os.environ['JUDGE_API_KEY'],os.environ['JUDGE_MODEL'],timeout=60)
    try:
        report=review_saved(args.source,args.output,judge)
        print(json.dumps(report,ensure_ascii=False,indent=2))
    finally:
        judge.close()
    return 0


if __name__=='__main__':
    raise SystemExit(main())
