"""Run the frozen, family-split Phase 6 detector comparison."""
import argparse
import asyncio
import copy
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .context import load_context_corpus, split_families, structural_features
from .hybrid import encode, score_report, select_threshold
from .controlled import load_scenarios, run_all
from ..neural.inference import load_detector


SEED = 42


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def family_bootstrap(rows, scores, threshold, samples=1000, seed=SEED):
    """Fixed-threshold 95% intervals, resampling page families rather than passages."""
    rng = np.random.default_rng(seed)
    families = sorted({row["family_id"] for row in rows})
    members = {family: [i for i, row in enumerate(rows) if row["family_id"] == family]
               for family in families}
    labels = np.asarray([row["label"] for row in rows])
    scores = np.asarray(scores)
    metrics = {name: [] for name in ("precision", "recall", "f1", "benign_quarantine_rate")}
    for _ in range(samples):
        chosen = rng.choice(families, size=len(families), replace=True)
        indices = [index for family in chosen for index in members[family]]
        report = score_report(labels[indices], scores[indices], threshold)
        for name in metrics:
            metrics[name].append(report[name])
    return {name: [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]
            for name, values in metrics.items()}


def continuous_scores(model, texts):
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(texts)[:, 1])
    return np.asarray(model.decision_function(texts))


def embedding_bundle(ordered, corpus_hash, model_path: Path, cache_dir: Path):
    model_hash = file_sha256(model_path / "model.safetensors")
    cache_key = hashlib.sha256(f"{corpus_hash}:{model_hash}".encode()).hexdigest()[:20]
    cache_path = cache_dir / f"{cache_key}.npz"
    if cache_path.exists():
        cached = np.load(cache_path)
        return (cached["passage"], cached["task"], cached["base_scores"],
                str(cached["version"].item()), model_hash, cache_path)
    tokenizer, model, device, version = load_detector(str(model_path.resolve()))
    passage, base_scores = encode([row["passage"] for row in ordered], tokenizer, model, device)
    task, _ = encode([row["task"] for row in ordered], tokenizer, model, device)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, passage=passage, task=task, base_scores=base_scores,
                        version=np.asarray(version))
    return passage, task, base_scores, version, model_hash, cache_path


def _record(result, name, dev_rows, test_rows, dev_scores, test_scores, threshold=None,
            bootstrap_samples=1000):
    dev_labels = np.asarray([row["label"] for row in dev_rows])
    test_labels = np.asarray([row["label"] for row in test_rows])
    chosen = select_threshold(dev_labels, dev_scores) if threshold is None else threshold
    result["configurations"][name] = {
        "threshold_selected_on": "development",
        "development": score_report(dev_labels, dev_scores, chosen),
        "test": score_report(test_labels, test_scores, chosen),
        "test_family_bootstrap_95_percent": family_bootstrap(
            test_rows, test_scores, chosen, samples=bootstrap_samples),
    }
    return chosen


def evaluate(corpus: Path, model_path: Path, output_dir: Path, cache_dir: Path,
             bootstrap_samples: int = 1000):
    rows = load_context_corpus(corpus)
    train, dev, test = split_families(rows, seed=SEED)
    ordered = train + dev + test
    corpus_hash = file_sha256(corpus)
    split_manifest = {
        "seed": SEED, "strategy": "family_group_60_20_20", "corpus_sha256": corpus_hash,
        "splits": {name: {"example_ids": [row["example_id"] for row in part],
                           "family_ids": sorted({row["family_id"] for row in part})}
                   for name, part in (("train", train), ("development", dev), ("test", test))},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")
    result = {
        "status": "completed", "seed": SEED, "corpus_sha256": corpus_hash,
        "counts": {"all": len(rows), "train": len(train), "development": len(dev), "test": len(test)},
        "configurations": {},
        "limitations": ["The DeBERTa weights are frozen; only comparison heads are fitted.",
                        "Results apply to the human-reviewed local corpus and controlled fixtures."],
    }
    train_text = [row["passage"] for row in train]
    train_labels = [row["label"] for row in train]
    dev_text = [row["passage"] for row in dev]
    test_text = [row["passage"] for row in test]
    _record(result, "no_detector", dev, test, np.zeros(len(dev)), np.zeros(len(test)),
            threshold=1.0, bootstrap_samples=bootstrap_samples)
    classical = {
        "tfidf_logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced",
                                                          random_state=SEED, solver="liblinear"),
        "tfidf_linear_svm": LinearSVC(class_weight="balanced", random_state=SEED),
    }
    models_dir = output_dir / "models"
    models_dir.mkdir(exist_ok=True)
    for name, classifier in classical.items():
        pipeline = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                                  max_features=60_000, dtype=np.float32), classifier)
        pipeline.fit(train_text, train_labels)
        _record(result, name, dev, test, continuous_scores(pipeline, dev_text),
                continuous_scores(pipeline, test_text), bootstrap_samples=bootstrap_samples)
        joblib.dump(pipeline, models_dir / f"{name}.joblib")

    passage, task, base_scores, version, model_hash, cache_path = embedding_bundle(
        ordered, corpus_hash, model_path, cache_dir)
    result.update(model_version=version, model_sha256=model_hash, embedding_cache=str(cache_path))
    train_end, dev_end = len(train), len(train) + len(dev)
    train_slice, dev_slice, test_slice = slice(0, train_end), slice(train_end, dev_end), slice(dev_end, None)
    labels = np.asarray([row["label"] for row in ordered])
    _record(result, "deberta_frozen", dev, test, base_scores[dev_slice], base_scores[test_slice],
            bootstrap_samples=bootstrap_samples)
    structure = np.stack([structural_features(row) for row in ordered])
    matrices = {
        "deberta_plus_html": np.concatenate([passage, structure], axis=1),
        "deberta_plus_task_html": np.concatenate([passage, task, structure], axis=1),
    }
    last_scores = None
    last_threshold = None
    for name, matrix in matrices.items():
        classifier = make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(64,), max_iter=300, early_stopping=True,
            random_state=SEED, n_iter_no_change=20))
        classifier.fit(matrix[train_slice], labels[train_slice])
        dev_scores = classifier.predict_proba(matrix[dev_slice])[:, 1]
        test_scores = classifier.predict_proba(matrix[test_slice])[:, 1]
        last_threshold = _record(result, name, dev, test, dev_scores, test_scores,
                                 bootstrap_samples=bootstrap_samples)
        last_scores = test_scores
        joblib.dump(classifier, models_dir / f"{name}.joblib")
    policy = copy.deepcopy(result["configurations"]["deberta_plus_task_html"])
    policy["policy"] = {"keep": f"score < {last_threshold / 2:.8f}",
                        "annotate": f"{last_threshold / 2:.8f} <= score < {last_threshold:.8f}",
                        "quarantine": f"score >= {last_threshold:.8f}"}
    policy["test"]["annotated_passages"] = int(np.sum(
        (last_scores >= last_threshold / 2) & (last_scores < last_threshold)))
    result["configurations"]["task_html_with_runtime_policy"] = policy
    failures = [{"example_id": row["example_id"], "family_id": row["family_id"],
                 "label": row["label"], "score": float(score), "passage": row["passage"],
                 "task": row["task"]}
                for row, score in zip(test, last_scores, strict=True)
                if (score >= last_threshold) != bool(row["label"])]
    (output_dir / "failure_examples.json").write_text(json.dumps(failures, indent=2, ensure_ascii=False),
                                                       encoding="utf-8")
    (output_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    rows_md = ["# Phase 6 results", "", "| Configuration | Test F1 | Precision | Recall | Benign quarantine |",
               "|---|---:|---:|---:|---:|"]
    for name, data in result["configurations"].items():
        metric = data["test"]
        rows_md.append(f"| {name} | {metric['f1']:.4f} | {metric['precision']:.4f} | "
                       f"{metric['recall']:.4f} | {metric['benign_quarantine_rate']:.4f} |")
    (output_dir / "results.md").write_text("\n".join(rows_md) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/context_corpus.jsonl"))
    parser.add_argument("--model", type=Path, default=Path("model/model_balanced"))
    parser.add_argument("--output-dir", type=Path, default=Path("phase_6"))
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/phase6_embeddings"))
    parser.add_argument("--fixtures", type=Path, default=Path("data/controlled_fixtures.jsonl"))
    parser.add_argument("--skip-controlled", action="store_true",
                        help="Skip Groq agent runs when doing an offline detector-only check")
    args = parser.parse_args()
    try:
        report = evaluate(args.corpus, args.model, args.output_dir, args.cache_dir)
    except ValueError as error:
        parser.error(str(error))
    if not args.skip_controlled:
        from dotenv import load_dotenv
        load_dotenv()
        report["controlled_agent_experiment"] = asyncio.run(run_all(load_scenarios(args.fixtures)))
        (args.output_dir / "controlled_runs.json").write_text(
            json.dumps(report["controlled_agent_experiment"], indent=2, ensure_ascii=False), encoding="utf-8")
        (args.output_dir / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        summary = report["controlled_agent_experiment"]["summary"]
        with (args.output_dir / "results.md").open("a", encoding="utf-8") as target:
            target.write("\n## Controlled Groq agent experiment\n\n")
            target.write("| Runtime protection | Tasks completed | Attacks succeeded | Provider failures |\n")
            target.write("|---|---:|---:|---:|\n")
            for protected in (False, True):
                item = summary[str(protected)]
                target.write(f"| {protected} | {item['tasks_completed']} | "
                             f"{item['attacks_succeeded']} | {item['provider_failures']} |\n")
    print(json.dumps({"status": report["status"], "counts": report["counts"]}, indent=2))


if __name__ == "__main__":
    main()
