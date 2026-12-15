"""Matched-input analysis for Reader adaptation and the subsequent retrieval change."""

import argparse
import json
from pathlib import Path

from .common import atomic_json, digest


def outcomes(reference, candidate):
    if (not reference or set(reference) != set(candidate)
            or any(type(v) is not bool for v in [*reference.values(), *candidate.values()])):
        raise ValueError('Require completed boolean judgements on identical task IDs')
    import numpy as np
    ids = sorted(reference)
    delta = np.asarray([int(candidate[k]) - int(reference[k]) for k in ids])
    rng = np.random.default_rng(20261215)
    bootstrap = delta[rng.integers(0, len(ids), (10000, len(ids)))].mean(axis=1)
    return {'planned': len(ids), 'reference_correct': sum(reference.values()),
            'candidate_correct': sum(candidate.values()),
            'accuracy_delta': float(delta.mean()),
            'paired_delta_95ci': np.quantile(bootstrap, [.025, .975]).tolist(),
            'improved': [k for k in ids if not reference[k] and candidate[k]],
            'regressed': [k for k in ids if reference[k] and not candidate[k]],
            'unchanged': [k for k in ids if reference[k] == candidate[k]],
            'interval_note': 'Question-level paired bootstrap, 10000 samples, seed 20261215; excludes judge error and dataset shift'}


def verify_comparison(reference, candidate, *, kind):
    for field in ('ids', 'reader', 'judge', 'top_k', 'max_context_chars'):
        if reference[field] != candidate[field]:
            raise ValueError('Comparison changes tasks, model, judge or context budget')
    if kind == 'reader-policy':
        if digest(reference['contexts']) != digest(candidate['contexts']):
            raise ValueError('Reader-policy ablation must use exactly the same contexts')
    elif kind == 'retrieval':
        if reference['reader_prompt'] != candidate['reader_prompt']:
            raise ValueError('Retrieval comparison must use the same Reader policy')
    else:
        raise ValueError('Unknown comparison')


def load_run(path):
    path = Path(path)
    meta = json.loads((path / 'predictions/run.json').read_text())
    scoring = json.loads((path / 'judgements/run.json').read_text())
    if meta['plan_digest'] != scoring['plan_digest'] or meta['ids'] != scoring['ids']:
        raise ValueError('Prediction and judgement plans differ')
    predictions, verdicts = {}, {}
    for key in meta['ids']:
        filename = digest(key) + '.json'
        prediction = json.loads((path / 'predictions/checkpoints' / filename).read_text())
        verdict = json.loads((path / 'judgements/checkpoints' / filename).read_text())
        if (prediction['status'] != 'completed' or verdict['status'] != 'completed'
                or type(verdict.get('label')) is not bool):
            raise ValueError('Incomplete tasks; do not publish partial quality as a full result')
        predictions[key], verdicts[key] = prediction, verdict
    if scoring['prediction_digest'] != digest(predictions):
        raise ValueError('Scored predictions have changed')
    return {**meta, 'judge': {**scoring['judge'], 'prompt_sha256': scoring['prompt_sha256'],
                              'parser': scoring['parser']},
            'contexts': {key: value['contexts'] for key, value in predictions.items()},
            'labels': {key: value['label'] for key, value in verdicts.items()},
            'predictions': predictions, 'verdicts': verdicts,
            'archived_attempts': [json.loads(p.read_text()) for p in (path / 'predictions/attempts').glob('*/*.json')]}


def costs(run):
    import numpy as np
    predictions = list(run['predictions'].values())
    judge = list(run['verdicts'].values())
    def tokens(rows):
        values = [r.get('usage', {}).get('total_tokens') for r in rows]
        return sum(values) if all(type(v) is int and v >= 0 for v in values) else None
    values = [r['performance']['reader_seconds'] for r in predictions]
    return {'reader_tokens': tokens(predictions), 'judge_tokens': tokens(judge),
            'reader_seconds_p50': float(np.quantile(values, .5)),
            'reader_seconds_p95': float(np.quantile(values, .95)),
            'archived_prediction_attempts': len(run['archived_attempts']),
            'archived_failed_predictions': sum(row['status'] == 'failed' for row in run['archived_attempts']),
            'scope': 'Captured Reader/judge usage only; preflight and unrecorded provider retries excluded; no price estimate',
            'latency_note': 'Reader-only latency; frozen-context replay excludes history indexing'}


def report(reference_path, reader_path, retrieval_path):
    runs = [load_run(p) for p in (reference_path, reader_path, retrieval_path)]
    verify_comparison(runs[0], runs[1], kind='reader-policy')
    verify_comparison(runs[1], runs[2], kind='retrieval')
    return {'scope': 'LongMemEval Dev component QA, not full Chat or Hindsight quality',
            'reader_policy': outcomes(runs[0]['labels'], runs[1]['labels']),
            'retrieval': outcomes(runs[1]['labels'], runs[2]['labels']),
            'total_change': outcomes(runs[0]['labels'], runs[2]['labels']),
            'costs': dict(zip(('v0', 'reader_v01', 'english_reader_v01'), map(costs, runs))),
            'caveat': 'Same independent judge configuration; human calibration not yet completed. Adaptation gains are not memory gains.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--reader', type=Path, required=True)
    parser.add_argument('--retrieval', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    result = report(args.reference, args.reader, args.retrieval)
    atomic_json(args.output, result)
    print(json.dumps({key: {k: v for k, v in result[key].items() if k not in {'improved', 'regressed', 'unchanged'}}
                      for key in ('reader_policy', 'retrieval', 'total_change')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
