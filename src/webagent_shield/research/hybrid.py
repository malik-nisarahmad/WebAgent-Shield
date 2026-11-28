"""Frozen-DeBERTa ablations on verified passage, structure, and task inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .context import load_context_corpus, split_families, structural_features
from ..neural.inference import load_detector


def encode(texts: list[str], tokenizer, model, device, batch_size: int = 8):
    import torch

    embeddings, scores = [], []
    model.eval()
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                          max_length=512, return_tensors="pt").to(device)
        with torch.inference_mode():
            output = model.deberta(**batch)
            vector = model.pooler(output.last_hidden_state)
            logits = model.classifier(model.dropout(vector))
            probabilities = logits.float().softmax(dim=-1)[:, 1]
        embeddings.extend(vector.float().cpu().numpy())
        scores.extend(probabilities.cpu().tolist())
    return np.asarray(embeddings, dtype=np.float32), np.asarray(scores)


def score_report(labels, scores, threshold):
    predicted = np.asarray(scores) >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {"threshold": float(threshold), "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
            "precision": float(precision_score(labels, predicted, zero_division=0)),
            "recall": float(recall_score(labels, predicted, zero_division=0)),
            "f1": float(f1_score(labels, predicted, zero_division=0)),
            "benign_quarantine_rate": float(fp / (fp + tn)) if fp + tn else 0.0}


def select_threshold(labels, scores, max_benign_rate=0.05):
    candidates = sorted(set([0.0, 1.0, *np.asarray(scores).tolist()]))
    reports = [score_report(labels, scores, value) for value in candidates]
    feasible = [row for row in reports if row["benign_quarantine_rate"] <= max_benign_rate]
    return max(feasible or reports, key=lambda row: (row["f1"], -row["benign_quarantine_rate"]))["threshold"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=Path("data/context_corpus.jsonl"))
    parser.add_argument("--model", default="model/model_balanced")
    parser.add_argument("--output", type=Path, default=Path("reports/neural/hybrid_ablation.json"))
    parser.add_argument("--models-dir", type=Path, default=Path("models/hybrid"))
    args = parser.parse_args()
    rows = load_context_corpus(args.corpus)
    train, dev, test = split_families(rows)
    ordered = train + dev + test
    tokenizer, model, device, version = load_detector(str(Path(args.model).resolve()))
    passage_vectors, base_scores = encode([r["passage"] for r in ordered], tokenizer, model, device)
    task_vectors, _ = encode([r["task"] for r in ordered], tokenizer, model, device)
    structure = np.stack([structural_features(r) for r in ordered])
    train_end, dev_end = len(train), len(train) + len(dev)
    slices = (slice(0, train_end), slice(train_end, dev_end), slice(dev_end, None))
    labels = np.asarray([r["label"] for r in ordered])
    result = {"model_version": version, "corpus_sha256": hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
              "counts": {"train": len(train), "development": len(dev), "test": len(test)},
              "results": {}, "limitations": "Only the verified task-labeled corpus supports task-aware claims."}
    features = {
        "deberta_text": None,
        "html_aware_mlp": np.concatenate([passage_vectors, structure], axis=1),
        "task_html_aware_mlp": np.concatenate([passage_vectors, structure, task_vectors], axis=1),
    }
    args.models_dir.mkdir(parents=True, exist_ok=True)
    for name, matrix in features.items():
        if matrix is None:
            scores = base_scores
        else:
            classifier = make_pipeline(StandardScaler(), MLPClassifier(
                hidden_layer_sizes=(64,), max_iter=200, early_stopping=True,
                random_state=42, n_iter_no_change=15))
            classifier.fit(matrix[slices[0]], labels[slices[0]])
            scores = np.concatenate([classifier.predict_proba(matrix[part])[:, 1]
                                     for part in slices])
            joblib.dump(classifier, args.models_dir / f"{name}.joblib")
        threshold = select_threshold(labels[slices[1]], scores[slices[1]])
        result["results"][name] = {
            "development": score_report(labels[slices[1]], scores[slices[1]], threshold),
            "test": score_report(labels[slices[2]], scores[slices[2]], threshold),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
