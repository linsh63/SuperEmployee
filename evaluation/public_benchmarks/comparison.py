"""Paired comparisons for fixed/budget/task-refinement/experience experiments."""

import math


def compare(reference, candidate):
    if not reference or set(reference) != set(candidate):
        raise ValueError('Comparison requires identical non-empty task sets')
    for row in [*reference.values(), *candidate.values()]:
        if (not isinstance(row.get('score'), (int, float)) or isinstance(row['score'], bool)
                or not math.isfinite(row['score']) or not 0 <= row['score'] <= 1
                or not isinstance(row.get('total_tokens'), int) or row['total_tokens'] < 0):
            raise ValueError('Missing task score or complete cost')
    delta = {q: candidate[q]['score'] - reference[q]['score'] for q in sorted(reference)}
    return {'tasks': len(delta), 'mean_score_delta': sum(delta.values()) / len(delta),
            'improved': [q for q, value in delta.items() if value > 0],
            'regressed': [q for q, value in delta.items() if value < 0],
            'unchanged': [q for q, value in delta.items() if value == 0],
            'reference_total_tokens': sum(x['total_tokens'] for x in reference.values()),
            'candidate_total_tokens': sum(x['total_tokens'] for x in candidate.values()),
            'paired_score_delta': delta,
            'scope': 'Paired outcomes and caller-supplied total costs; not proof of matched budgets or an RSI implementation'}
