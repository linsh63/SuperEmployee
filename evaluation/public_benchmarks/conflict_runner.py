"""Frozen conflict-benchmark plans, resumable inference and independent scoring.

Reader inputs are strictly context/question. Gold is only consumed after prediction
checkpointing (CR) or by the separately invoked STALE scorer.
"""

from collections import Counter, defaultdict
from dataclasses import replace
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from time import perf_counter

from .common import RunStore, atomic_json, digest, environment, freeze
from .conflict_baselines import MAB_REFERENCE, STALE_REFERENCE
from .conflict_data import runtime_view
from .conflict_hybrid import HybridIndex, chunk_context
from .conflict_runtime import failure_metadata
from .memoryagentbench_cr import substring_exact_match
from .stale import DIMENSIONS, READER_PROMPT, judge_payload, parse_judgment


PROTOCOL = 'conflict-hybrid-v1'
ARMS = ('hybrid', 'k2_governance')
FALLBACK_CR_PROMPT = ('Answer only from the supplied numbered facts. A larger serial number denotes a newer '
                      'fact and takes precedence when facts conflict. Give a concise answer, not real-world '
                      'prior knowledge. Return JSON {"answer":"..."}.')


def _balanced(rows, category, limit=None):
    buckets = defaultdict(list)
    for row in rows:
        buckets[category(row)].append(row)
    for bucket in buckets.values():
        bucket.sort(key=lambda x: digest(x.key))
    ordered = []
    for i in range(max(map(len, buckets.values()), default=0)):
        for key in sorted(buckets):
            if i < len(buckets[key]):
                ordered.append(buckets[key][i])
    return ordered if limit is None else ordered[:limit]


def make_plan(benchmark, scenes, manifest, *, subset=None, limit=None, max_questions=None):
    if benchmark not in ('memoryagentbench-cr', 'stale'):
        raise ValueError('Unsupported conflict benchmark')
    for value in (limit, max_questions):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError('Limits must be positive integers')
    tokens = {p.casefold() for value in (subset or []) for p in re.split(r'[,/]', value) if p}
    allowed = ({s.groups['source'] for s in scenes} | {'sh', 'mh', '6k', '32k', '64k', '262k'}
               if benchmark == 'memoryagentbench-cr' else {'t1', 't2'})
    if tokens - allowed:
        raise ValueError('Unknown subset: ' + ', '.join(sorted(tokens - allowed)))
    if benchmark == 'memoryagentbench-cr':
        sources = tokens & {s.groups['source'] for s in scenes}
        hops, lengths = tokens & {'sh', 'mh'}, tokens & {'6k', '32k', '64k', '262k'}
        chosen = [s for s in scenes if (not sources or s.groups['source'] in sources)
                  and (not hops or s.groups['hop'].lower() in hops)
                  and (not lengths or s.groups['length'] in lengths)]
    else:
        chosen = [s for s in scenes if not tokens or s.groups['type'].lower() in tokens]
        if max_questions is not None and max_questions % 3:
            raise ValueError('STALE max-questions must be divisible by 3; keep complete official probe triplets')
        if max_questions is not None:
            limit = min(limit or len(chosen), max_questions // 3)
    if not chosen:
        raise ValueError('Empty subset')
    group = lambda s: s.groups.get('source', s.groups.get('type'))
    chosen = _balanced(chosen, group, limit)
    ordered = _balanced([q for s in chosen for q in s.questions],
                        lambda q: next(s.key for s in chosen if any(x.key == q.key for x in s.questions)))
    selected_ids = {q.key for q in (ordered[:max_questions] if max_questions else ordered)}
    chosen = [replace(s, questions=tuple(q for q in s.questions if q.key in selected_ids)) for s in chosen]
    chosen = [s for s in chosen if s.questions]
    ids = [q.key for s in chosen for q in s.questions]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate task IDs')
    plan = {'protocol': PROTOCOL, 'benchmark': benchmark, 'sources': manifest,
            'subset': sorted(tokens), 'limit': limit, 'max_questions': max_questions,
            'ids': ids, 'contexts': [{'id': s.key, 'context_sha256': digest(s.context), 'context_chars': len(s.context),
                                    'groups': s.groups, 'questions': len(s.questions)} for s in chosen],
            'sampling': 'Deterministic hash ordering, round-robin across source/type; no Gold-guided selection',
            'scope': 'Pure Hybrid RAG; no M1/M2 memory writes, no oracle evidence filtering'}
    return plan, chosen


def _model_key(model):
    return {'name': model.name, 'endpoint_sha256': digest(getattr(model, 'endpoint', 'local')),
            'requested_device': getattr(model, 'requested_device', None),
            'require_cuda': getattr(model, 'require_cuda', False)}


def _resume_guard(folder, resume, retry_failed):
    if (Path(folder) / 'run.json').exists() and not (resume or retry_failed):
        raise ValueError('Output already has a run; use --resume/--retry-failed or a new directory')


def _predictions(output, plan):
    root = Path(output) / 'predictions' / 'checkpoints'
    return {key: json.loads((root / (digest(key) + '.json')).read_text())
            for key in plan['ids'] if (root / (digest(key) + '.json')).exists()}


def _judgments(output, scenes):
    root = Path(output) / 'judgments' / 'checkpoints'
    return {s.key: json.loads((root / (digest(s.key) + '.json')).read_text())
            for s in scenes if (root / (digest(s.key) + '.json')).exists()}


def _usage(rows):
    result = {k: 0 for k in ('prompt_tokens', 'completion_tokens', 'reasoning_tokens', 'total_tokens')}
    unknown = 0
    for row in rows:
        usage = row.get('usage')
        if not row.get('llm_called', True):
            continue
        if not isinstance(usage, dict) or type(usage.get('total_tokens')) is not int or usage['total_tokens'] < 0:
            unknown += 1
            continue
        for key in result:
            value = usage.get(key)
            if key == 'reasoning_tokens' and value is None:
                value = (usage.get('completion_tokens_details') or {}).get(key)
            if type(value) is int and value >= 0:
                result[key] += value
    # Most OpenAI-compatible totals already include reasoning. Never add it again.
    return {'known_usage_sum': result, 'unknown_usage_attempts': unknown,
            'reasoning_note': 'reasoning is reported separately where supplied; not added twice to total'}


def _expand_attempts(rows):
    expanded = []
    for row in rows:
        expanded.append(row)
        for sub in row.get('governance_attempts') or ():
            if isinstance(sub, dict):
                expanded.append(sub)
    return expanded


def _detect_arm(output, explicit=None):
    if explicit is not None:
        return explicit
    run_file = Path(output) / 'predictions' / 'run.json'
    if run_file.exists():
        try:
            return json.loads(run_file.read_text()).get('arm', 'hybrid')
        except (OSError, ValueError):
            pass
    return 'hybrid'


def _governance_summary(preds, all_pred_attempts):
    gov_attempts = [sub for a in all_pred_attempts for sub in (a.get('governance_attempts') or ()) if isinstance(sub, dict)]
    latest_gov = [p.get('governance') for p in preds.values() if isinstance(p.get('governance'), dict)]
    return {
        'consolidation_calls': sum(bool(a.get('llm_called', True)) for a in gov_attempts),
        'consolidation_failed_calls': sum(a.get('status') == 'failed' for a in gov_attempts),
        'consolidation_usage': _usage(gov_attempts),
        'consolidation_seconds': sum(a.get('seconds', 0) for a in gov_attempts),
        'questions_with_governance': len(latest_gov),
        'degraded_to_hybrid': sum(bool(g.get('degraded_to_hybrid')) for g in latest_gov),
        'hop2_triggered': sum(bool(g.get('hop2_triggered')) for g in latest_gov),
        'total_active_edges': sum(int(g.get('active_edges', 0)) for g in latest_gov),
        'total_superseded_edges': sum(int(g.get('superseded_edges', 0)) for g in latest_gov),
        'total_redirected_bridges': sum(len(g.get('redirected_bridges') or ()) for g in latest_gov),
    }


def _bucket(rows):
    n = len(rows)
    correct = sum(r['correct'] is True for r in rows)
    return {'planned': n, 'completed': sum(r['completed'] for r in rows),
            'failed': sum(r['failed'] for r in rows), 'missing': sum(r['missing'] for r in rows),
            'judged': sum(r['judged'] for r in rows), 'judge_errors': sum(r['judge_error'] for r in rows),
            'correct': correct, 'incorrect_or_unanswered': n - correct,
            'accuracy': correct / n if n and any(r['scorable'] for r in rows) else None,
            'query_wall_seconds': sum(r['seconds'] for r in rows),
            'index_seconds_amortized': sum(r['index_share'] for r in rows),
            'judge_seconds_amortized': sum(r['judge_seconds_share'] for r in rows),
            'judge_known_total_tokens_amortized': sum(r['judge_tokens_share'] for r in rows),
            'usage': _usage(_expand_attempts(p for r in rows for p in r['prediction_attempts']))}


def summarize(scenes, plan, output, *, stage='run', dry=False, arm=None):
    output = Path(output)
    resolved_arm = _detect_arm(output, arm)
    preds = _predictions(output, plan) if not dry else {}
    judges = _judgments(output, scenes) if not dry else {}
    context_keys = {scene.key: digest(scene.context) for scene in scenes}
    context_counts = Counter()
    for scene in scenes:
        context_counts[context_keys[scene.key]] += len(scene.questions)
    index_seconds = defaultdict(float)
    for path in (output / 'indexes').glob('*/builds/*.json'):
        index_seconds[path.parent.parent.name] += json.loads(path.read_text())['index_seconds']
    rows, groups = [], defaultdict(lambda: defaultdict(list))
    for scene in scenes:
        context_key = context_keys[scene.key]
        j = judges.get(scene.key, {})
        judge_attempts = ([j] if j else []) + ([json.loads(p.read_text()) for p in
            (output / 'judgments' / 'attempts' / digest(scene.key)).glob('*.json')] if not dry else [])
        judge_tokens = _usage(judge_attempts)['known_usage_sum']['total_tokens']
        judge_seconds = sum(j.get('seconds', 0) for j in judge_attempts)
        for q in scene.questions:
            p = preds.get(q.key, {})
            prediction_attempts = ([p] if p else []) + ([json.loads(a.read_text()) for a in
                (output / 'predictions' / 'attempts' / digest(q.key)).glob('*.json')] if not dry else [])
            completed = p.get('status') == 'completed'
            judged = bool(completed and j.get('status') == 'completed')
            cr = plan['benchmark'] == 'memoryagentbench-cr'
            correct = (substring_exact_match(p['hypothesis'], q.answers) if cr and completed
                       else j['verdicts'][q.dimension] if judged else False)
            row = dict(correct=correct, completed=completed, failed=p.get('status') == 'failed',
                       missing=not p, judged=judged, judge_error=j.get('status') == 'failed',
                       scorable=not dry and (cr or stage == 'score'),
                       seconds=sum(a.get('seconds', 0) for a in prediction_attempts),
                       prediction_attempts=prediction_attempts,
                       index_share=index_seconds[context_key] / context_counts[context_key],
                       judge_seconds_share=judge_seconds / len(scene.questions),
                       judge_tokens_share=judge_tokens / len(scene.questions))
            rows.append(row)
            for key, value in {**scene.groups, **({'dimension': q.dimension} if q.dimension else {})}.items():
                groups[key][value].append(row)
            if q.dimension:
                groups['type_dimension'][scene.groups['type'] + '/' + q.dimension].append(row)
    report = {'benchmark': plan['benchmark'], 'protocol': PROTOCOL, 'arm': resolved_arm, 'stage': stage,
              'status': 'dry_run' if dry else 'completed' if all(r['completed'] and (stage != 'score' or plan['benchmark'] != 'stale' or r['judged']) for r in rows) else 'incomplete',
              **_bucket(rows), 'context_count': len(scenes),
              **{'by_' + group: {key: _bucket(value) for key, value in sorted(buckets.items())} for group, buckets in groups.items()},
              'external_references': MAB_REFERENCE if plan['benchmark'] == 'memoryagentbench-cr' else STALE_REFERENCE,
              'comparison_note': 'Published external scores, not a matched baseline or a local reproduced result. Compare 262K CR only to its matching tier; subsets are diagnostic.',
              'plan_sha256': digest(plan)}
    # Costs include every preserved attempt, including consolidation calls and failures with unknown usage.
    pred_attempts = list(preds.values()) + [
        json.loads(path.read_text()) for path in (output / 'predictions' / 'attempts').glob('*/*.json')
    ]
    judge_attempts_all = list(judges.values()) + [
        json.loads(path.read_text()) for path in (output / 'judgments' / 'attempts').glob('*/*.json')
    ]
    top_attempts = pred_attempts + judge_attempts_all
    all_llm_attempts = _expand_attempts(pred_attempts) + judge_attempts_all
    report['all_attempt_usage'] = _usage(all_llm_attempts)
    report['all_attempt_seconds'] = sum(r.get('seconds', 0) for r in top_attempts)
    report['llm_calls_recorded'] = sum(bool(r.get('llm_called', True)) for r in all_llm_attempts)
    if resolved_arm == 'k2_governance':
        report['governance_summary'] = _governance_summary(preds, pred_attempts)
    stats = [json.loads(p.read_text()) for p in (output / 'indexes').glob('*/index.json')]
    index_attempts = [json.loads(p.read_text()) for p in (output / 'indexes').glob('*/builds/*.json')]
    report['indexing'] = {'contexts_built': len(stats), 'chunks': sum(r['chunks'] for r in stats),
                          'build_attempts': len(index_attempts),
                          'all_build_seconds': sum(r['index_seconds'] for r in index_attempts),
                          'original_encoding_seconds_including_reused_batches': sum(sum((r.get('vector_cache') or {}).get('batch_seconds', [])) for r in stats)}
    report['amortized_seconds_per_planned_question'] = (
        report['all_attempt_seconds'] + report['indexing']['all_build_seconds']) / report['planned']
    report['amortized_known_total_tokens_per_planned_question'] = (
        report['all_attempt_usage']['known_usage_sum']['total_tokens'] / report['planned'])
    report['planned_judgments'] = len(scenes) if plan['benchmark'] == 'stale' and stage == 'score' else 0
    report['judged_scenarios'] = sum(j.get('status') == 'completed' for j in judges.values())
    if dry:
        report['accuracy'] = None
        report['llm_calls'] = 0
    _write_report(output, report)
    return report


def _write_report(output, report):
    atomic_json(Path(output) / 'summary.json', report)
    lines = [f"# {report['benchmark']} · {report['stage']}", '',
             f"Status: {report['status']}; planned {report['planned']}; completed {report['completed']}; failed {report['failed']}; missing {report['missing']}.",
             f"Accuracy (all planned questions remain in denominator): {report['accuracy']}; judge errors: {report['judge_errors']}.", '',
             '## Local results', '', '| Group | Planned | Correct | Failed | Missing | Judge errors | Accuracy |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for field in ('source', 'hop', 'length', 'type', 'dimension', 'type_dimension'):
        for name, r in report.get('by_' + field, {}).items():
            acc = 'unscored' if r['accuracy'] is None else f"{100*r['accuracy']:.2f}%"
            lines.append(f"| {field}/{name} | {r['planned']} | {r['correct']} | {r['failed']} | {r['missing']} | {r['judge_errors']} | {acc} |")
    lines += ['', '## Costs', '', '```json', json.dumps({k: report[k] for k in ('all_attempt_usage', 'all_attempt_seconds', 'indexing')}, indent=2), '```', '']
    if report.get('governance_summary'):
        lines += ['## K2 Governance Summary', '', '```json', json.dumps(report['governance_summary'], indent=2), '```', '']
    lines += ['## Published external reference (not local results)', '', report['comparison_note'], '',
              report['external_references']['scope'], '',
              f"Source: {report['external_references']['paper']} · Table(s) {', '.join(report['external_references']['tables'])}", '']
    if report['benchmark'] == 'memoryagentbench-cr':
        lines += ['| Published method | SH 262K | MH 262K |', '| --- | ---: | ---: |']
        lines += [f"| {k} | {v['SH']:.1f}% | {v['MH']:.1f}% |" for k, v in MAB_REFERENCE['scores'].items()]
    else:
        lines += [STALE_REFERENCE['table_note'], '', '| Published method | Overall |', '| --- | ---: |']
        lines += [f'| {k} | {v:.1f}% |' for k, v in STALE_REFERENCE['scores'].items()]
    target = Path(output) / 'summary.md'
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=target.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write('\n'.join(lines) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


def dry_run(scenes, plan, output, *, chunk_chars=1200, arm='hybrid'):
    if arm not in ARMS:
        raise ValueError('Unsupported arm: ' + str(arm))
    began, checks = perf_counter(), 0
    output = Path(output)
    freeze(output / 'plan.json', plan)
    chunk_stats = []
    for scene in scenes:
        for q in scene.questions:
            view = runtime_view(scene, q)
            if set(view) != {'context', 'question'} or view['context'] != scene.context or view['question'] != q.text:
                raise ValueError('Runtime whitelist failed')
            checks += 1
        chunks = chunk_context(scene.context, chunk_chars)
        chunk_stats.append({'id': scene.key, 'groups': scene.groups, 'context_chars': len(scene.context),
                            'context_lines': len(scene.context.splitlines()), 'chunks': len(chunks),
                            'chunk_chars_min': min(len(c['text']) for c in chunks),
                            'chunk_chars_max': max(len(c['text']) for c in chunks), 'lossless': True})
    dry_payload = {'plan_sha256': digest(plan), 'chunk_chars': chunk_chars,
                   'runtime_view_checks': checks, 'contexts': chunk_stats, 'llm_calls': 0}
    if arm != 'hybrid':
        dry_payload['arm'] = arm
        dry_payload['estimated_logical_calls'] = {'min': 2 * checks, 'max': 3 * checks}
    atomic_json(output / 'dry-run.json', dry_payload)
    report = summarize(scenes, plan, output, dry=True, arm=arm)
    report.update(runtime_view_checks=checks, chunk_count=sum(r['chunks'] for r in chunk_stats),
                  dry_run_seconds=perf_counter() - began)
    _write_report(output, report)
    return report


def run_predictions(scenes, plan, output, embedder, reranker, model, *, resume=False, retry_failed=False,
                    top_k=16, candidate_limit=48, max_chars=24000, chunk_chars=1200, batch_size=32,
                    prompt=None, max_tokens=512, max_calls=None, arm='hybrid'):
    if arm not in ARMS:
        raise ValueError('Unsupported arm: ' + str(arm))
    if arm == 'k2_governance' and max_calls is not None and max_calls < 2:
        raise ValueError('k2_governance requires max_calls >= 2 (consolidation + Reader)')
    output = Path(output)
    _resume_guard(output / 'predictions', resume, retry_failed)
    freeze(output / 'plan.json', plan)
    prompt = prompt or (FALLBACK_CR_PROMPT if plan['benchmark'] == 'memoryagentbench-cr' else READER_PROMPT)
    if arm == 'k2_governance':
        from .conflict_k2_governance import GOVERNANCE_PROTOCOL, GOVERNANCE_READER_ADDENDUM, run_k2_governance_retrieval
        prompt = prompt + GOVERNANCE_READER_ADDENDUM
    metadata = {'ids': plan['ids'], 'plan_sha256': digest(plan), 'reader': _model_key(model),
                'embedding': _model_key(embedder), 'reranker': _model_key(reranker),
                'top_k': top_k, 'candidate_limit': candidate_limit, 'max_chars': max_chars,
                'chunk_chars': chunk_chars, 'batch_size': batch_size, 'prompt_sha256': digest(prompt),
                'reader_max_tokens': max_tokens, 'reader_timeout': getattr(model, 'timeout', None),
                'environment': environment(), 'provider_max_http_attempts_per_call': 3}
    if arm != 'hybrid':
        metadata['arm'] = arm
        metadata['governance_protocol'] = GOVERNANCE_PROTOCOL
    calls = 0
    # SH/MH rows in the official CR file share four identical raw contexts. Reuse
    # across those rows too, and finish each context group before releasing its index.
    context_groups = defaultdict(list)
    for scene in scenes:
        context_groups[digest(scene.context)].append(scene)
    min_calls_per_q = 2 if arm == 'k2_governance' else 1
    with RunStore(output / 'predictions', metadata) as run:
        for context_hash, shared in context_groups.items():
            scene = shared[0]
            todo = [q for s in shared for q in s.questions if run.load(q.key) is None
                    or (retry_failed and run.load(q.key)['status'] == 'failed')]
            if not todo or (max_calls is not None and calls + min_calls_per_q > max_calls):
                continue
            idx = None
            try:
                # Deliberately only raw context, never Scene/Gold/metadata, reaches index construction.
                idx = HybridIndex(scene.context, embedder, reranker, chunk_chars=chunk_chars,
                                  batch_size=batch_size, cache=output / 'indexes' / context_hash / 'vectors')
                index_path = output / 'indexes' / context_hash
                atomic_json(index_path / 'index.json', idx.stats)
                # Preserve all rebuild wall time on resumes, not only the latest run.
                builds = index_path / 'builds'
                number = len(list(builds.glob('*.json')))
                atomic_json(builds / f'{number:06d}.json', idx.stats)
            except Exception as error:
                for q in todo:
                    run.save(q.key, {'status': 'failed', 'error_type': type(error).__name__, 'llm_called': False, 'seconds': 0})
                continue
            for q in todo:
                if max_calls is not None and calls + min_calls_per_q > max_calls:
                    break
                began, called, usage, contexts, diagnostics = perf_counter(), False, None, [], {}
                model_began, model_seconds = None, 0.
                governance_attempts, governance_info = [], None
                try:
                    if arm == 'k2_governance':
                        def _can_call(needed):
                            return max_calls is None or calls + needed <= max_calls

                        def _on_call():
                            nonlocal calls
                            calls += 1

                        gov_out = run_k2_governance_retrieval(
                            q.text, idx, model, top_k=top_k, candidate_limit=candidate_limit,
                            max_chars=max_chars, can_call=_can_call, on_call=_on_call,
                        )
                        contexts = gov_out['contexts']
                        diagnostics = gov_out['retrieval']
                        governance_attempts = gov_out['governance_attempts']
                        governance_info = gov_out['governance']
                        view = {'context': gov_out['context_text'], 'question': q.text}
                    else:
                        contexts, diagnostics = idx.search(q.text, top_k=top_k, candidate_limit=candidate_limit, max_chars=max_chars)
                        view = {'context': '\n\n'.join(c['text'] for c in contexts), 'question': q.text}
                    called, calls = True, calls + 1
                    model_began = perf_counter()
                    result, usage = model.complete_json('conflict_reader', prompt, view, max_tokens=max_tokens)
                    model_seconds = perf_counter() - model_began
                    answer = result.get('answer') if isinstance(result, dict) else None
                    if not isinstance(answer, str) or not answer.strip():
                        raise ValueError('Empty/invalid Reader answer')
                    row = {'status': 'completed', 'hypothesis': answer}
                except Exception as error:
                    row = {'status': 'failed', 'error_type': type(error).__name__, **failure_metadata(error)}
                    usage = usage or row.get('usage')
                    if model_began is not None:
                        model_seconds = perf_counter() - model_began
                extra = {}
                if arm == 'k2_governance':
                    extra['governance_attempts'] = governance_attempts
                    extra['governance'] = governance_info
                run.save(q.key, {**row, 'llm_called': called, 'usage': usage, 'seconds': perf_counter() - began,
                                 'reader_seconds': model_seconds,
                                 'contexts': contexts, 'retrieval': diagnostics, **extra})
                print(f"{plan['benchmark']}[{arm}] {q.key} {row['status']}; invocation calls={calls}", flush=True)
    return summarize(scenes, plan, output, arm=arm)


def score_predictions(scenes, plan, output, judge=None, *, judge_prompt=None, resume=False, retry_failed=False, max_calls=None):
    if plan['benchmark'] == 'memoryagentbench-cr':
        return summarize(scenes, plan, output, stage='score')
    if judge is None or not judge_prompt:
        raise ValueError('STALE scoring requires an explicitly configured independent judge and pinned rubric')
    output = Path(output)
    _resume_guard(output / 'judgments', resume, retry_failed)
    preds = _predictions(output, plan)
    metadata = {'ids': [s.key for s in scenes], 'plan_sha256': digest(plan), 'judge': _model_key(judge),
                'predictions_sha256': digest(preds), 'rubric_sha256': digest(judge_prompt),
                'judge_timeout': getattr(judge, 'timeout', None), 'environment': environment()}
    calls = 0
    with RunStore(output / 'judgments', metadata) as run:
        for scene in scenes:
            previous = run.load(scene.key)
            if previous and not (retry_failed and previous['status'] == 'failed'):
                continue
            if any(preds.get(q.key, {}).get('status') != 'completed' for q in scene.questions):
                continue  # failed/missing Reader questions stay in denominator, no fabricated answers to judge
            if {q.dimension for q in scene.questions} != set(DIMENSIONS.values()):
                raise ValueError('Official STALE joint judge needs three complete probes')
            if max_calls is not None and calls >= max_calls:
                break
            data = judge_payload(scene, preds)
            began, usage = perf_counter(), None
            try:
                calls += 1
                result, usage = judge.complete_json('conflict_judge', judge_prompt, data, max_tokens=2000)
                row = {'status': 'completed', 'verdicts': parse_judgment(result), 'raw': result}
            except Exception as error:
                row = {'status': 'failed', 'error_type': type(error).__name__, **failure_metadata(error)}
                usage = usage or row.get('usage')
            run.save(scene.key, {**row, 'usage': usage, 'llm_called': True, 'seconds': perf_counter() - began})
            print(f"stale score {scene.key} {row['status']}; invocation calls={calls}", flush=True)
    return summarize(scenes, plan, output, stage='score')
