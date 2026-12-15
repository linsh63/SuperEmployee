"""Judge agreement against independent human labels; missing labels are never successes."""

import argparse
import json
from pathlib import Path

from .common import atomic_json, digest


def judge_agreement(human, predictions):
    labels = {}
    for row in human:
        key = row['question_id']
        if not isinstance(key, str) or not key or key in labels or type(row.get('label')) is not bool:
            raise ValueError('Invalid or duplicate human label')
        labels[key] = row['label']
    if not labels:
        raise ValueError('No independent human labels')
    compared = {key: predictions[key]['label'] for key in labels if key in predictions
                and predictions[key].get('status', 'completed') == 'completed'
                and type(predictions[key].get('label')) is bool}
    agrees = sum(value == labels[key] for key, value in compared.items())
    complete = len(compared) == len(labels)
    return {'planned': len(labels), 'compared': len(compared), 'agreed': agrees,
            'agreement': agrees / len(labels) if complete else None,
            'compared_agreement': agrees / len(compared) if compared else None,
            'false_accept': sum(value and not labels[key] for key, value in compared.items()),
            'false_reject': sum(not value and labels[key] for key, value in compared.items()),
            'missing': sorted(set(labels) - set(compared)),
            'disagreements': sorted(key for key, value in compared.items() if value != labels[key]),
            'scope': 'Judge agreement on this independently labelled sample; not system accuracy',
            'human_labels_sha256': digest(human)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--human-labels', type=Path, required=True)
    parser.add_argument('--judgements', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    human = json.loads(args.human_labels.read_text())
    predictions = json.loads(args.judgements.read_text())
    report = judge_agreement(human, predictions)
    atomic_json(args.output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not report['missing'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
