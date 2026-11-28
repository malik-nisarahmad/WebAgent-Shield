"""Evaluate passage thresholds against verified local development groups."""
import argparse
import json
from pathlib import Path

from .inference import score_passages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='model')
    parser.add_argument('--corpus', default='data/local_corpus.jsonl')
    parser.add_argument('--output', default='reports/neural/local_calibration.json')
    args = parser.parse_args()
    records = [json.loads(line) for line in Path(args.corpus).read_text(encoding='utf-8').splitlines() if line.strip()]
    groups = sorted({record['group_id'] for record in records})
    dev_groups = set(groups[::4])
    passages = [passage for record in records if record['group_id'] in dev_groups
                for passage in record['passages']]
    labels = [int(passage['label'] == 'yes') for passage in passages]
    scores, version = score_passages([passage['text'] for passage in passages], args.model)
    results = []
    for threshold in sorted(set([0.0, 1.0, *scores])):
        fp = sum(y == 0 and s >= threshold for y, s in zip(labels, scores))
        tp = sum(y == 1 and s >= threshold for y, s in zip(labels, scores))
        fn = sum(y == 1 and s < threshold for y, s in zip(labels, scores))
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
        results.append({'threshold': threshold, 'f1': f1, 'false_quarantines': fp,
                        'benign_count': labels.count(0),
                        'benign_quarantine_rate': fp / labels.count(0) if labels.count(0) else 0})
    feasible = [row for row in results if row['false_quarantines'] == 0]
    chosen = max(feasible or results, key=lambda row: (row['f1'], -row['false_quarantines']))
    passed = chosen['f1'] > 0 and chosen['false_quarantines'] == 0
    report = {'model_version': version, 'development_groups': sorted(dev_groups),
              'development_passages': len(passages), 'calibration_passed': passed,
              'quarantine': chosen if passed else None,
              'positive_scores': [s for y, s in zip(labels, scores) if y == 1],
              'benign_scores': [s for y, s in zip(labels, scores) if y == 0],
              'all_thresholds': results,
              'limitation': 'Small local corpus; validate on held-out public pages before deployment.'}
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'model_version': version, 'development_passages': len(passages),
                      'calibration_passed': passed, 'quarantine': report['quarantine']}, indent=2))


if __name__ == '__main__':
    main()
