"""Model-free selection for a larger original LongMemEval Dev comparison."""

from .common import digest


QUESTION_TYPES = (
    'knowledge-update', 'multi-session', 'single-session-assistant',
    'single-session-preference', 'single-session-user', 'temporal-reasoning',
)


def select_stratified_dev(rows, dev_ids, previous_ids, *, per_type=4, abstention_count=4,
                          seed='memory-dev-v2-before-results'):
    """Read only IDs/types for selection. Keep previous tasks; never mine scores."""
    if any(type(n) is not int or n<1 for n in (per_type,abstention_count)):
        raise ValueError('Positive integer stratum sizes required')
    dev=set(dev_ids)
    previous=set(previous_ids)
    if len(dev)!=len(dev_ids) or not previous<=dev:
        raise ValueError('Prior sample must lie wholly in the frozen unique Dev partition')
    pool={}
    for row in rows:
        key=row['question_id']
        if key in dev:
            if key in pool:
                raise ValueError('Duplicate Dev task')
            pool[key]=row['question_type']
    if set(pool)!=dev or any(kind not in QUESTION_TYPES for kind in pool.values()):
        raise ValueError('Missing or unsupported frozen Dev tasks')
    selected=[]
    strata=[(kind,[key for key,value in pool.items() if value==kind and not key.endswith('_abs')],per_type)
            for kind in QUESTION_TYPES]
    strata.append(('abstention',[key for key in pool if key.endswith('_abs')],abstention_count))
    for name,ids,count in strata:
        kept=sorted(previous.intersection(ids))
        if len(kept)>count or len(ids)<count:
            raise ValueError('Insufficient Dev stratum or too many prior tasks')
        remaining=sorted(set(ids)-set(kept),key=lambda key:digest([seed,name,key]))
        selected.extend(kept+remaining[:count-len(kept)])
    return selected


def main(argv=None):
    import argparse
    import json
    from pathlib import Path
    from .common import file_hash,freeze
    from .datasets import SOURCES
    from .longmemeval import runtime_view,reader_prompt
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--previous-plan',type=Path,required=True)
    parser.add_argument('--previous-result',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    expected=next(asset['sha256'] for asset in SOURCES['longmemeval-s']['files']
                  if asset['file']=='longmemeval.json')
    if file_hash(args.dataset)!=expected:
        raise ValueError('Expected the unchanged pinned LongMemEval-S dataset')
    old=json.loads(args.previous_plan.read_text())
    result=json.loads(args.previous_result.read_text())
    rows=json.loads(args.dataset.read_text())
    ids=select_stratified_dev(rows,old['dev_ids'],old['public_ids'])
    chosen={row['question_id']:row for row in rows if row['question_id'] in ids}
    cases=[]
    for key in ids:
        view,_=runtime_view(chosen[key])
        cases.append({'id':key,'type':chosen[key]['question_type'],'abstention':key.endswith('_abs'),
            'input_sha256':digest(view),'sessions':len(view['sessions']),
            'history_text_chars':sum(len(message['content']) for session in view['sessions'] for message in session['messages'])})
    previous_chars=sum(c['history_text_chars'] for c in cases if c['id'] in old['public_ids'])
    new_chars=sum(c['history_text_chars'] for c in cases if c['id'] not in old['public_ids'])
    ratio=result['retention']['known_tokens_including_thoughts']/previous_chars
    plan={'protocol':'memory-dev-v2-preselected-not-started','dataset_sha256':file_hash(args.dataset),
        'selection':'Six non-abstention strata of four plus four abstentions; preserve all prior eight; fixed digest seed, no score-based sampling',
        'cases':cases,'questions':len(cases),'new_questions':len(ids)-len(old['public_ids']),
        'history_policy':'Complete original histories/timestamps, no rewriting; label/reference fields excluded by runtime_view',
        'reader':old['reader'],'judge':old['judge'],'reader_prompt_sha256':digest(reader_prompt('v0.1')),
        'context_budget':{'candidates':48,'top_k':16,'max_text_chars':24000},
        'native_observations':False,'native_reflect':False,
        'repeat_policy':'If executed: three predetermined repeats per original question; repeats measure stability/cost, not extra independent questions',
        'cache_policy':'Same history, isolated task bank; reuse only verified same-content/weights native records. Cache original-history index in both repeated-query cost comparisons, not answers.',
        'previous_successful_retention_known_tokens':result['retention']['known_tokens_including_thoughts'],
        'rough_additional_retention_tokens_from_char_ratio':round(new_chars*ratio),
        'estimate_note':'Planning estimate only from the first eight; not a quote, billing total, budget or permission to spend',
        'retention_token_cap_including_thoughts':None,'execution_ready':False,
        'gates':['Resolve project scoring/state review','Choose explicit incremental and cumulative budgets before new native ingestion','Freeze executable source, weights, cache behavior and repeat order'],
        'quality_denominator':'28 original Dev questions per arm; paired per-question results; repeats and categories reported separately',
        'holdout_run':False,'calls_made_by_planner':0}
    freeze(args.output,plan)
    print(json.dumps({key:plan[key] for key in ('questions','new_questions','rough_additional_retention_tokens_from_char_ratio','execution_ready','calls_made_by_planner')},indent=2))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
