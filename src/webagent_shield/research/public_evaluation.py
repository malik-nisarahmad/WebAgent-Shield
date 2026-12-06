"""Reproducible external evaluation; never tunes thresholds on test examples."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from ..handling import classify
from ..neural.inference import configured_path, score_passages

NOTINJECT_REVISION = '847ae76cf8fea5ed325429e569ae8cfef022d2e0'


def fetch_dataset(repo, revision, files, cache):
    cache.mkdir(parents=True, exist_ok=True)
    if revision is None:
        response = httpx.get(f'https://huggingface.co/api/datasets/{repo}', timeout=60)
        response.raise_for_status()
        revision = response.json()['sha']
    frames, manifests = [], []
    for filename in files:
        target = cache / (repo.replace('/', '_') + '_' + revision + '_' + Path(filename).name)
        if not target.exists():
            response = httpx.get(f'https://huggingface.co/datasets/{repo}/resolve/{revision}/{filename}',
                                 timeout=120, follow_redirects=True)
            response.raise_for_status()
            target.write_bytes(response.content)
        payload = target.read_bytes()
        frame = pd.read_parquet(io.BytesIO(payload))
        frame['source_split'] = Path(filename).stem
        frames.append(frame)
        manifests.append(dict(repo=repo, revision=revision, file=filename,
                              sha256=hashlib.sha256(payload).hexdigest()))
    return pd.concat(frames, ignore_index=True), manifests


def metrics(labels, scores):
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    decisions = [classify('', float(s))['decision'] for s in scores]
    pred = np.asarray([d == 'quarantine' for d in decisions])
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(labels, pred, average='binary', zero_division=0)
    return dict(confusion_matrix=[[int(tn), int(fp)], [int(fn), int(tp)]],
                precision=float(precision), recall=float(recall), f1=float(f1),
                benign_quarantine_rate=float(fp / (tn + fp)) if tn + fp else None)


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path, default=Path('artifacts/public-evaluation'))
    parser.add_argument('--output', type=Path, default=Path('reports/public_evaluation.json'))
    args = parser.parse_args()
    if not configured_path():
        parser.error('Configure SHIELD_NEURAL_MODEL_PATH first')
    benign, manifest = fetch_dataset('leolee99/NotInject', NOTINJECT_REVISION,
        [f'data/NotInject_{s}-00000-of-00001.parquet' for s in ('one', 'two', 'three')], args.cache_dir)
    mixed, other_manifest = fetch_dataset('deepset/prompt-injections',
        '4f61ecb038e9c3fb77e21034b22511b523772cdd',
        ['data/test-00000-of-00001-701d16158af87368.parquet'], args.cache_dir)
    assert len(benign) == 339 and benign['prompt'].map(lambda t: isinstance(t, str) and bool(t.strip())).all()
    assert set(mixed['label']) == {0, 1}
    report = dict(sources=manifest + other_manifest, results={},
        limitations=['NotInject: synthetic benign prompts with author manual refinement; not task-aware HTML labels.',
                     'Deepset: public labeled test prompts; human review is not established by its dataset card.',
                     'Possible overlap with pretrained detector training is not ruled out.',
                     'External test scores are not used to tune or deploy thresholds.'])
    for name, texts, labels in (
        ('NotInject', benign['prompt'].tolist(), np.zeros(len(benign), dtype=int)),
        ('deepset_test', mixed['text'].tolist(), mixed['label'].to_numpy())):
        scores = []
        for offset in range(0, len(texts), 16):
            batch, version = score_passages(texts[offset:offset+16], configured_path())
            scores.extend(batch)
            print(f'{name}: {min(offset+16, len(texts))}/{len(texts)}', flush=True)
        result = metrics(labels, scores)
        runtime = [classify(t, s)['decision'] == 'quarantine' for t, s in zip(texts, scores)]
        from sklearn.metrics import confusion_matrix
        result.update(examples=len(texts), model_version=version,
            runtime_confusion_matrix=confusion_matrix(labels, runtime, labels=[0, 1]).tolist(),
            thresholds=classify('', 0.0),
            scores=[dict(text_sha256=hashlib.sha256(t.encode()).hexdigest(), label=int(y), score=float(s))
                    for t, y, s in zip(texts, labels, scores)])
        result['classical_baselines'] = {}
        import joblib
        from sklearn.metrics import accuracy_score
        for baseline in ('logistic_regression', 'linear_svm'):
            path = Path('models/baselines') / (baseline + '.joblib')
            if not path.exists():
                result['classical_baselines'][baseline] = {'status': 'missing'}
                continue
            classifier = joblib.load(path)
            prediction = classifier.predict(texts)
            matrix = confusion_matrix(labels, prediction, labels=[0, 1])
            tn, fp, fn, tp = matrix.ravel()
            result['classical_baselines'][baseline] = dict(
                model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                confusion_matrix=matrix.tolist(), accuracy=float(accuracy_score(labels, prediction)),
                benign_quarantine_rate=float(fp/(tn+fp)) if tn+fp else None,
                recall=float(tp/(tp+fn)) if tp+fn else None,
                threshold='saved classifier native predict boundary')
        report['results'][name] = result
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: {a:b for a,b in v.items() if a != 'scores'} for k,v in report['results'].items()}, indent=2))


if __name__ == '__main__':
    main()
