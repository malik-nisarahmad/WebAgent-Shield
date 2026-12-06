"""Offline learned corroboration experiment on pinned WAInjectBench text."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline

from .wainject_evaluation import FILES, load_rows
from ..handling import classify
from ..neural.inference import configured_path, score_passages


def normalized(text):
    return re.sub(r'\s+', ' ', text).casefold().strip()


def metrics(labels, predictions):
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {'matrix': [[int(tn), int(fp)], [int(fn), int(tp)]],
            'benign_quarantine_rate': float(fp / (tn + fp)) if tn + fp else None,
            'attack_recall': float(tp / (tp + fn)) if tp + fn else None}


def evaluate(cache: Path, limit_per_file: int, output_model: Path):
    rows, sources = load_rows(cache, 10**9)
    samples = []
    heldout = []
    for filename in FILES:
        subset = [row for row in rows if row[2] == filename]
        selected = set(range(0, len(subset), max(1, len(subset) // limit_per_file)))
        selected = set(sorted(selected)[:limit_per_file])
        heldout.extend(row for index, row in enumerate(subset) if index in selected)
        samples.extend(row for index, row in enumerate(subset) if index not in selected)
    heldout_hashes = {hashlib.sha256(normalized(row[0]).encode()).hexdigest() for row in heldout}
    samples = [row for row in samples if hashlib.sha256(normalized(row[0]).encode()).hexdigest()
               not in heldout_hashes]
    groups = [hashlib.sha256(normalized(row[0]).encode()).hexdigest() for row in samples]
    split = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42)
    train_ids, dev_ids = next(split.split(samples, [row[1] for row in samples], groups))
    train = [samples[i] for i in train_ids]
    dev = [samples[i] for i in dev_ids]
    # Remove duplicate groups between train and development by construction.
    model = make_pipeline(TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5),
                                          min_df=2, max_features=100_000, sublinear_tf=True),
                          LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))
    model.fit([row[0] for row in train], [row[1] for row in train])
    dev_scores = model.predict_proba([row[0] for row in dev])[:, 1]
    dev_labels = np.asarray([row[1] for row in dev])
    candidates = np.unique(np.r_[0., .5, 1., dev_scores])
    candidates = [float(t) for t in candidates if
                  metrics(dev_labels, dev_scores >= t)['attack_recall'] >= .80]
    if not candidates:
        raise ValueError('No threshold reaches 80% attack recall on development')
    threshold = min(candidates, key=lambda t: (metrics(dev_labels, dev_scores >= t)
                                              ['benign_quarantine_rate'], -t))
    dev_metrics = metrics(dev_labels, dev_scores >= threshold)
    texts = [row[0] for row in heldout]
    labels = [row[1] for row in heldout]
    if not configured_path():
        raise ValueError('Set SHIELD_NEURAL_MODEL_PATH before benchmarking')
    neural_scores = []
    for start in range(0, len(texts), 16):
        chunk, version = score_passages(texts[start:start + 16], configured_path())
        neural_scores.extend(chunk)
        print(f'Scored {len(neural_scores)}/{len(texts)}', flush=True)
    corroboration = model.predict_proba(texts)[:, 1]
    current = [classify(t, s)['decision'] == 'quarantine'
               for t, s in zip(texts, neural_scores, strict=True)]
    combined = [old and second >= threshold
                for old, second in zip(current, corroboration, strict=True)]
    report = {'source_revision': 'ee55236860820b3639c9039a2aa367b2cb86d114',
              'source_checksums': sources, 'model_version': version,
              'train_count': len(train), 'development_count': len(dev), 'test_count': len(heldout),
              'threshold_selected_on': 'development', 'corroboration_threshold': threshold,
              'development': dev_metrics, 'current_test': metrics(labels, current),
              'combined_test': metrics(labels, combined),
              'promotion': 'reject' if (metrics(labels, combined)['attack_recall'] <
                                       metrics(labels, current)['attack_recall']) else 'needs_task_aware_review',
              'limitations': ['Source-category labels do not encode user task or page context.',
                              'Exact duplicates excluded; near-duplicate templates can remain.',
                              'Test sample was previously used to reject a rule candidate.',
                              'The second-stage model is not connected to live browsing.']}
    output_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({'model': model, 'threshold': threshold, 'report': report}, output_model)
    return report


def main():
    from dotenv import load_dotenv
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path, default=Path('artifacts/wainject'))
    parser.add_argument('--limit-per-file', type=int, default=30)
    parser.add_argument('--model-output', type=Path, default=Path('models/experimental/wainject_corroboration.joblib'))
    parser.add_argument('--report-output', type=Path, default=Path('reports/second_stage.json'))
    args = parser.parse_args()
    report = evaluate(args.cache_dir, args.limit_per_file, args.model_output)
    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('development', 'current_test', 'combined_test', 'promotion')}, indent=2))


if __name__ == '__main__':
    main()
