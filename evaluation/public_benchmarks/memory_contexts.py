"""Compare history retrievers on the same frozen questions, without Reader/judge calls."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .common import RunStore, atomic_json, digest, environment
from .longmemeval import history_context, load_data, runtime_view


def paired_report(rows):
    # Upstream retrieval metrics exclude abstention tasks: their answer-session
    # IDs are not evidence that an unavailable answer should be retrieved.
    complete = [row for row in rows if row['status'] == 'completed' and row['reference_recall'] is not None
                and '_abs' not in row.get('question_id', '')]
    failures = sum(row['status'] != 'completed' for row in rows)
    import numpy as np
    before = np.asarray([row['reference_recall'] for row in complete])
    after = np.asarray([row['candidate_recall'] for row in complete])
    delta = after - before
    rng = np.random.default_rng(20261215)
    bootstrap = (delta[rng.integers(0, len(delta), (10000, len(delta)))].mean(axis=1)
                 if complete else None)
    return {'planned': len(rows), 'failed': failures, 'compared': len(complete),
            'status': 'incomplete' if failures else 'completed' if complete else 'inapplicable',
            'unscored_no_gold_sessions': sum(row['status'] == 'completed' and row['reference_recall'] is None for row in rows),
            'excluded_abstention': sum('_abs' in row.get('question_id', '') for row in rows),
            'reference_mean_session_recall': float(before.mean()) if complete and not failures else None,
            'candidate_mean_session_recall': float(after.mean()) if complete and not failures else None,
            'mean_session_recall_delta': float(delta.mean()) if complete and not failures else None,
            'paired_delta_95ci': np.quantile(bootstrap, [.025, .975]).tolist() if complete and not failures else None,
            'improved': int(np.count_nonzero(delta > 1e-12)), 'regressed': int(np.count_nonzero(delta < -1e-12)),
            'unchanged': int(np.count_nonzero(abs(delta) <= 1e-12)),
            'reference_complete_session_coverage': int(sum(before >= 1 - 1e-12)),
            'candidate_complete_session_coverage': int(sum(after >= 1 - 1e-12)),
            'candidate_index_and_search_seconds': sum(row['seconds'] for row in rows),
            'scope': 'Coarse source-session coverage, not answer-bearing turn recall or final QA accuracy',
            'bootstrap': {'unit': 'question', 'samples': 10000, 'seed': 20261215}}


def run(source_run, data, output, cache, *, retry_failed=False):
    from .__main__ import model_key, read_plan
    from harness.backend import create_app  # noqa: F401
    from harness.qa.providers import configured_embedder
    from time import perf_counter
    source_run, output = Path(source_run), Path(output)
    plan, folder = read_plan(source_run, Path(data))
    if plan['benchmark'] != 'longmemeval-s' or plan['partition'] != 'dev':
        raise ValueError('This development probe requires a frozen LongMemEval-S Dev plan')
    refs = {r['question_id']: r for r in load_data(folder / 'longmemeval.json')}
    prior_meta = json.loads((source_run / 'predictions/run.json').read_text())
    if prior_meta['plan_digest'] != digest(plan) or prior_meta['adapter'] != 'history':
        raise ValueError('Reference must be a matching raw-history run')
    prior = {}
    for key in plan['ids']:
        value = json.loads((source_run / 'predictions/checkpoints' / (digest(key) + '.json')).read_text())
        if value['status'] != 'completed':
            raise ValueError('Reference has incomplete tasks')
        prior[key] = value['contexts']
    embedder = configured_embedder(cache)
    meta = {'ids': plan['ids'], 'plan_digest': digest(plan), 'reference_context_sha256': digest(prior),
            'embedding': model_key(embedder), 'reference_embedding': prior_meta['embedding'],
            'top_k': prior_meta['top_k'], 'max_context_chars': prior_meta['max_context_chars'],
            'environment': environment(), 'scope': 'history retrieval only; no Reader or judge'}
    with RunStore(output / 'contexts', meta) as store:
        for i, key in enumerate(plan['ids'], 1):
            previous = store.load(key)
            if previous and not (retry_failed and previous['status'] == 'failed'):
                continue
            began = perf_counter()
            try:
                view, mapping = runtime_view(refs[key])
                candidate, stats = history_context(view, embedder, top_k=meta['top_k'], max_chars=meta['max_context_chars'])
                gold = set(refs[key]['answer_session_ids'])
                def recall(contexts):
                    actual = {mapping[c['session_id']] for c in contexts}
                    return len(gold & actual) / len(gold) if gold else None
                result = {'status': 'completed', 'question_id': key,
                          'reference_recall': recall(prior[key]), 'candidate_recall': recall(candidate),
                          'question_type': refs[key]['question_type'], 'contexts': candidate, 'performance': stats}
            except Exception as error:
                result = {'status': 'failed', 'question_id': key, 'error_type': type(error).__name__}
            result['seconds'] = perf_counter() - began
            store.save(key, result)
            print(f'context probe {i}/{len(plan["ids"])} {result["status"]}', flush=True)
        rows = [store.load(key) for key in plan['ids']]
    report = paired_report(rows)
    categories = Counter(row['question_type'] for row in rows if row['status'] == 'completed')
    report['categories'] = {}
    for kind in categories:
        selected = [row for row in rows if row.get('question_type') == kind]
        if any(row.get('reference_recall') is not None for row in selected):
            report['categories'][kind] = paired_report(selected)
    report['configuration'] = meta
    atomic_json(output / 'results.json', report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--retry-failed', action='store_true')
    args = parser.parse_args(argv)
    try:
        report = run(args.source_run, args.data, args.output, args.cache, retry_failed=args.retry_failed)
        print(json.dumps({k: v for k, v in report.items() if k not in {'categories', 'configuration'}}, indent=2))
        return 1 if report['failed'] else 0
    except Exception as error:
        print('Context probe stopped: ' + type(error).__name__)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
