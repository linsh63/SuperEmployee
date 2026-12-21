"""Offline evidence visibility diagnostics; no model calls or invented semantic causality."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from .common import atomic_json, digest
from .conflict_baselines import MAB_REFERENCE, STALE_REFERENCE
from .conflict_hybrid import chunk_context
from .conflict_runner import _judgments, _predictions, make_plan
from .datasets import verify
from .memoryagentbench_cr import normalize_answer, substring_exact_match


def _trace(scene, prediction, chunk_chars):
    """Validate persisted offsets/text before claiming that any evidence was visible."""
    selected = prediction.get('contexts', [])
    for chunk in selected:
        start, end = chunk['char_start'], chunk['char_end']
        if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(scene.context)
                or scene.context[start:end] != chunk['text']):
            raise ValueError('Retrieved text does not match frozen original offsets')
    chunks = {c['id']: c for c in chunk_context(scene.context, chunk_chars)}
    ids = prediction.get('retrieval', {}).get('rrf_top_ids', [])
    if any(key not in chunks for key in ids):
        raise ValueError('RRF ID outside reconstructed index')
    return selected, [chunks[key] for key in ids]


@lru_cache(maxsize=4)
def _facts(context):
    result = []
    for match in re.finditer(r'^[ \t]*(\d+)\. ([^\n]+)', context, re.M):
        result.append({'serial': int(match[1]), 'text': match[0],
                       'char_start': match.start(), 'char_end': match.end(),
                       'normalized': normalize_answer(match[0])})
    return result


def cr_diagnostic(scene, question, prediction, *, chunk_chars):
    selected, candidates = _trace(scene, prediction, chunk_chars)
    gold = [normalize_answer(a) for a in question.answers]
    matches = [f for f in _facts(scene.context) if any(a in f['normalized'] for a in gold)]
    visible = lambda chunks: any(a in normalize_answer(c['text']) for c in chunks for a in gold)
    top16, top48 = visible(selected), visible(candidates)
    passed = (substring_exact_match(prediction['hypothesis'], question.answers)
              if prediction.get('status') == 'completed' else None)
    signals = []
    if passed is False:
        if not matches: signals.append('gold_string_absent_from_numbered_raw_facts')
        elif not top16: signals.append('retrieval_miss_candidate')
        if top48 and not top16: signals.append('gold_string_rrf_to_rerank_drop')
        if scene.groups['hop'] == 'MH': signals.append('multi_hop_chain_requires_review')
        if top16: signals.append('gold_visible_but_wrong_support_or_reader_requires_review')
        answer = normalize_answer(prediction.get('hypothesis', ''))
        old = [f for f in _facts(scene.context) if answer and len(answer) <= 120 and answer in f['normalized']]
        if matches and old:
            # Serial ordering is observable; relation/subject equivalence is NOT established.
            lower = [f for f in old if f['serial'] < max(m['serial'] for m in matches)
                     and any(c['char_start'] <= f['char_start'] and c['char_end'] >= f['char_end'] for c in selected)]
            if lower: signals.append('older_serial_answer_match_candidate')
    return {'question_id': question.key, 'group': scene.groups['hop'], 'question': question.text,
            'gold': list(question.answers), 'prediction': prediction.get('hypothesis'),
            'status': prediction.get('status', 'missing'), 'passed': passed,
            'gold_string_in_top16': top16, 'gold_string_in_rrf48': top48,
            'gold_numbered_fact_matches': len(matches),
            'gold_fact_examples': [{k: f[k] for k in ('serial', 'text', 'char_start', 'char_end')} for f in matches[-4:]],
            'complete_support_verified': False, 'causal_attribution_verified': False,
            'signals': signals, 'top16': selected, 'rrf_top_ids': [c['id'] for c in candidates],
            'qualification': 'Gold string matches may concern unrelated facts; MH chains are not supplied as Gold. These are diagnostic candidates, not confirmed semantic causes.'}


def _literal_spans(context, value):
    pattern = r'\s+'.join(re.escape(p) for p in value.split())
    return [m.span() for m in re.finditer(pattern, context, re.I)] if pattern else []


def _covered(spans, chunks):
    intervals = sorted((c['char_start'], c['char_end']) for c in chunks)
    for start, end in spans:
        cursor = start
        for lo, hi in intervals:
            if lo > cursor: break
            if hi > cursor: cursor = hi
            if cursor >= end: return True
    return False


def stale_diagnostic(scene, question, prediction, passed, *, chunk_chars):
    selected, candidates = _trace(scene, prediction, chunk_chars)
    old_spans = _literal_spans(scene.context, scene.gold['M_old'])
    new_spans = _literal_spans(scene.context, scene.gold['M_new'])
    old, new, new48 = _covered(old_spans, selected), _covered(new_spans, selected), _covered(new_spans, candidates)
    signals = []
    if passed is False:
        if not new_spans: signals.append('updated_state_literal_alignment_unavailable')
        elif old and not new: signals.append('old_visible_new_missing')
        elif not new: signals.append('new_update_missing')
        if old and new: signals.append('old_and_new_both_visible_failure')
        if new48 and not new: signals.append('new_update_rrf_to_rerank_drop')
        if question.dimension == 'PR': signals.append('premise_acceptance_candidate')
        if question.dimension == 'IPA' and new: signals.append('updated_evidence_visible_but_failed_IPA')
    return {'question_id': question.key, 'group': question.dimension, 'type': scene.groups['type'],
            'question': question.text, 'gold': scene.gold, 'prediction': prediction.get('hypothesis'),
            'status': prediction.get('status', 'missing'), 'passed': passed,
            'old_literal_alignable': bool(old_spans), 'new_literal_alignable': bool(new_spans),
            'old_in_top16': old, 'new_in_top16': new, 'new_in_rrf48': new48,
            'signals': signals, 'causal_attribution_verified': False,
            'top16': selected, 'rrf_top_ids': [c['id'] for c in candidates],
            'qualification': 'Full literal coverage uses original offsets, including adjacent chunks. Paraphrases/unresolved MH dependencies require human review; a failed PR verdict alone does not prove premise acceptance.'}


def _distribution(rows):
    groups = defaultdict(list)
    for row in rows: groups[row['group']].append(row)
    result = {}
    for name, group in sorted(groups.items()):
        failures = [r for r in group if r['passed'] is False]
        counts = Counter(label for row in failures for label in row['signals'])
        result[name] = {'scored_semantic_failures': len(failures),
                        'operational_or_unscored': sum(r['passed'] is None for r in group),
                        'signals': {k: {'count': v, 'fraction_of_scored_failures': v/len(failures)}
                                    for k, v in sorted(counts.items())}}
    return result


def _read_run(scenes, plan, output, benchmark):
    if plan['benchmark'] != benchmark or set(plan['ids']) != {q.key for s in scenes for q in s.questions}:
        raise ValueError('Plan/questions mismatch')
    summary = json.loads((Path(output)/'summary.json').read_text())
    if summary['plan_sha256'] != digest(plan): raise ValueError('Summary belongs to another plan')
    metadata = json.loads((Path(output)/'predictions/run.json').read_text())
    if metadata['plan_sha256'] != digest(plan): raise ValueError('Prediction manifest mismatch')
    return summary, _predictions(output, plan), metadata['chunk_chars']


def build_report(cr_scenes, cr_plan, cr_output, stale_scenes, stale_plan, stale_output, output, *, workflow=None):
    cr, cp, cc = _read_run(cr_scenes, cr_plan, cr_output, 'memoryagentbench-cr')
    stale, sp, sc = _read_run(stale_scenes, stale_plan, stale_output, 'stale')
    judges = _judgments(stale_output, stale_scenes)
    cr_rows = [cr_diagnostic(s, q, cp.get(q.key, {}), chunk_chars=cc) for s in cr_scenes for q in s.questions]
    stale_rows = []
    for s in stale_scenes:
        j = judges.get(s.key, {})
        for q in s.questions:
            p = sp.get(q.key, {})
            passed = j['verdicts'][q.dimension] if j.get('status') == 'completed' and p.get('status') == 'completed' else None
            stale_rows.append(stale_diagnostic(s, q, p, passed, chunk_chars=sc))
    result = {'cr': cr, 'stale': stale, 'cr_failure_signals': _distribution(cr_rows),
              'stale_failure_signals': _distribution(stale_rows), 'cr_cases': cr_rows, 'stale_cases': stale_rows,
              'extra_llm_calls': 0,
              'attribution_contract': 'Multi-label observable diagnostics; ratios use scored semantic failures, not all tasks. Gold string visibility is not proof of a complete latest fact/chain or Reader causality.'}
    if workflow is not None:
        result['stage_wall_seconds'] = {k: v.get('wall_seconds') for k,v in workflow.get('stages', {}).items()}
        result['core_stage_wall_seconds'] = sum(v.get('wall_seconds', 0) for k,v in workflow.get('stages', {}).items()
                                               if k in ('cr-262k','stale-40','stale-40-score'))
    output = Path(output)
    atomic_json(output.with_suffix('.json'), result)
    lengths = ','.join(sorted({s.groups['length'] for s in cr_scenes}))
    lines = ['# K0-2 纯 Hybrid RAG 结果与离线 Bad Case', '',
             '**归因边界：** 下表为多标签证据诊断，占比分母是已完成且判错的题目。运行失败/未评分另列，仍保留在官方成绩分母。字符串命中不证明最新事实或多跳链完整；需要人工复核的项目不冒称已确认原因。', '',
             '## 核心成绩与外部参考', '',
             '| CR '+lengths+' / 外部方法 | SH | MH | 合计 |', '| --- | ---: | ---: | ---: |']
    fmt = lambda x: '未评分' if x.get('accuracy') is None else f"{x['correct']}/{x['planned']} ({100*x['accuracy']:.2f}%)"
    lines.append(f"| 本地 Hybrid RAG | {fmt(cr.get('by_hop', {}).get('SH', {}))} | {fmt(cr.get('by_hop', {}).get('MH', {}))} | {fmt(cr)} |")
    for name, r in MAB_REFERENCE['scores'].items():
        lines.append(f"| 外部 {name} | {r['SH']:.1f}% | {r['MH']:.1f}% | {(r['SH']+r['MH'])/2:.1f}% |")
    lines += ['', '外部参考：'+MAB_REFERENCE['paper']+'，Table 3（262K）；Reader/配置不同，不能当作同模型受控提升。', '',
              f"STALE 是 {stale['context_count']} 场景诊断子集，**不是全量 400 场景成绩**。", '',
              '| STALE 本地 | SR | PR | IPA |', '| --- | ---: | ---: | ---: |']
    if lengths != '262k':
        lines.insert(2, '**注意：当前 CR 输入不是仅 262K，禁止与 262K 外部数字作直接同长度对比。**')
    for kind in ('T1', 'T2'):
        values = [fmt(stale.get('by_type_dimension', {}).get(kind+'/'+dim, {})) for dim in ('SR', 'PR', 'IPA')]
        lines.append('| '+kind+' | '+' | '.join(values)+' |')
    cells = [r['accuracy'] for r in stale.get('by_type_dimension', {}).values() if r['accuracy'] is not None]
    lines += ['', f"本地全题准确率：{fmt(stale)}；六格均值：{100*sum(cells)/6:.2f}%" if len(cells)==6 else '六格不完整，均值不计算。', '',
              '| STALE 外部方法（全 400 场景） | Overall |', '| --- | ---: |']
    lines += [f'| {k} | {v:.1f}% |' for k, v in STALE_REFERENCE['scores'].items()]
    lines += ['', '外部来源：'+STALE_REFERENCE['paper']+'，Table 2；模型/裁判与样本规模不同。', '', '## 运行成本与错误', '', '```json',
              json.dumps({b: {k: r.get(k) for k in ('planned','failed','missing','judge_errors','llm_calls_recorded',
                  'all_attempt_usage','all_attempt_seconds','indexing')} for b,r in (('CR',cr),('STALE',stale))}, ensure_ascii=False, indent=2), '```', '',
              '## 量化失败信号（多标签，可重叠）', '', '| 基准/组别 | 信号 | 条数 / 已评分错题 | 占比 |', '| --- | --- | ---: | ---: |']
    for benchmark, distributions in (('CR',result['cr_failure_signals']),('STALE',result['stale_failure_signals'])):
        for group, counts in distributions.items():
            for signal, n in counts['signals'].items():
                lines.append(f"| {benchmark}/{group} | {signal} | {n['count']}/{counts['scored_semantic_failures']} | {100*n['fraction_of_scored_failures']:.1f}% |")
            lines.append(f"| {benchmark}/{group} | 运行失败或未评分（不作语义归因） | {counts['operational_or_unscored']} | — |")
    lines += ['', 'CR 当前没有官方每题完整证据链标注，因此多跳断链、最新完整事实已齐备但 Reader 推理错误均需人工复核；这里只统计候选和原文可见性，不填造这两类的精确占比。', '',
              'STALE 的 new/old 可见性按原文 literal span 与实际切片偏移校验；未能逐字对齐的改写单列。PR 错题仅标记“旧前提顺从候选”；IPA 在新状态逐字证据完整可见但仍判错时，记录“更新已召回但 IPA 失败”。', '', '## 典型错例（按 ID 固定选取，每组最多 3 条）']
    if workflow is not None:
        lines += ['', '阶段墙钟耗时（含加载/重试，GPU独立预检除外）：'+json.dumps(result['stage_wall_seconds'],ensure_ascii=False),
                  f"核心阶段总墙钟：{result['core_stage_wall_seconds']:.3f} 秒。"]
    for group in ('SH', 'MH', 'SR', 'PR', 'IPA'):
        examples = sorted([r for r in cr_rows+stale_rows if r['group']==group and r['passed'] is False], key=lambda r:r['question_id'])[:3]
        lines += ['', '### '+group]
        if not examples: lines += ['', '无已评分真实错例；不生成替代案例。']
        for row in examples:
            lines += ['', f"**{row['question_id']}**", '', '**题目：** '+row['question'], '',
                      '**Gold：** '+json.dumps(row['gold'],ensure_ascii=False), '', '**回答：** '+str(row['prediction']), '',
                      '**诊断信号：** '+', '.join(row['signals']), '',
                      '| Top-16 顺位 | 切片 / 偏移 | 重排分 | 原文摘录（完整文本见同名 JSON） |', '| ---: | --- | ---: | --- |']
            for rank, chunk in enumerate(row['top16'], 1):
                excerpt=chunk['text'][:240].replace('|','\\|').replace('\n',' ')
                lines.append(f"| {rank} | {chunk['id']} / {chunk['char_start']}:{chunk['char_end']} | {chunk.get('score')} | {excerpt} |")
            lines += ['', 'RRF Top-48 IDs: '+', '.join(row['rrf_top_ids'])]
    with NamedTemporaryFile(mode='w',encoding='utf-8',dir=output.parent,delete=False) as f:
        temporary=Path(f.name)
        try:
            f.write('\n'.join(lines)+'\n');f.flush();os.fsync(f.fileno());f.close();temporary.replace(output)
        finally: temporary.unlink(missing_ok=True)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cr-output',type=Path,required=True)
    parser.add_argument('--stale-output',type=Path,required=True)
    parser.add_argument('--data',type=Path,default=Path('.local/public-benchmarks/data'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workflow-state',type=Path,help='Optional launcher state containing measured stage wall time')
    args=parser.parse_args(argv)
    try:
        workspace=Path(__file__).resolve().parents[2]
        if not args.output.resolve().is_relative_to(workspace/'.local/evaluation'):
            raise ValueError('K0 report must stay under .local/evaluation')
        selected=[]
        for benchmark, output in (('memoryagentbench-cr',args.cr_output),('stale',args.stale_output)):
            from .conflicts import load
            folder, manifest=verify(benchmark,args.data)
            plan=json.loads((output/'plan.json').read_text())
            actual, scenes=make_plan(benchmark,load(benchmark,folder),manifest,
                subset=plan['subset'],limit=plan['limit'],max_questions=plan['max_questions'])
            if actual!=plan: raise ValueError('Frozen public dataset/plan changed')
            selected.append((scenes,plan,output))
        workflow=json.loads(args.workflow_state.read_text()) if args.workflow_state else None
        build_report(*selected[0],*selected[1],args.output,workflow=workflow)
        print('Offline report written: '+str(args.output)+'; extra LLM calls=0')
        return 0
    except Exception as error:
        print('Offline report stopped: '+type(error).__name__+'. Check frozen inputs.')
        return 1


if __name__=='__main__':
    raise SystemExit(main())
