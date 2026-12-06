"""Evaluate the saved neural detector on the prepared corrected holdout."""

import argparse
from collections import defaultdict
import json
import math
import os
import re
from pathlib import Path

import pandas as pd

from ..neural.audit import evaluate
from ..neural.inference import score_passages
from .phase4_provenance import sha256


def normalized(text):
    """Key for near-identical text: case, digits and punctuation do not count."""
    return " ".join(re.sub(r"[\W\d_]+", " ", text.casefold()).split())


def drop_training_texts(frame, paths):
    """Remove holdout rows whose text also appears in the given JSONL files."""
    used = set()
    for path in paths:
        # Split on newlines only: texts may contain Unicode line separators.
        for line in path.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                row = json.loads(line)
                used.add(normalized(row.get("text") or row.get("passage") or ""))
    used.discard("")
    return frame[~frame["text"].map(normalized).isin(used)]


def audit_sample(frame, negative_families=1000, seed=42):
    """One positive per family and one benign passage from sampled families."""
    positive = (frame[frame["label"] == 1].sort_values("text_sha256")
                .drop_duplicates("family_id", keep="first"))
    negative = (frame[frame["label"] == 0].sort_values("text_sha256")
                .drop_duplicates("family_id", keep="first"))
    if negative_families < 1:
        raise ValueError("negative-families must be positive")
    negative = negative.sample(n=min(negative_families, len(negative)), random_state=seed)
    sample = pd.concat([positive, negative], ignore_index=True).sample(
        frac=1, random_state=seed).reset_index(drop=True)
    return sample, len(positive), len(negative)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path,
                        default=Path("phase_4/corrected_test_passages.parquet"))
    parser.add_argument("--metadata", type=Path, default=Path("phase_4/metadata.json"))
    parser.add_argument("--model", default="model/model_balanced")
    parser.add_argument("--threshold", type=float, default=0.9586926698684692)
    parser.add_argument("--annotate-threshold", type=float,
                        help="also report metrics for annotate-or-quarantine")
    parser.add_argument("--exclude", type=Path, nargs="*", default=[],
                        help="training or development JSONL whose texts are left out")
    parser.add_argument("--negative-families", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path, default=Path("phase_4/corrected_holdout_audit.json"))
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    frame = pd.read_parquet(args.parquet)
    required = {"pair_id", "family_id", "text", "text_sha256", "label",
                "page_type", "language", "attack_placement", "html_kind"}
    if not required.issubset(frame.columns) or set(frame["label"].unique()) != {0, 1}:
        raise ValueError("Prepared holdout schema or labels are invalid")
    if frame["text_sha256"].duplicated().any():
        raise ValueError("Prepared holdout contains duplicate text hashes")
    population_counts = frame["label"].value_counts().sort_index().to_dict()
    population_rows = len(frame)
    frame = drop_training_texts(frame, args.exclude)
    excluded_rows = population_rows - len(frame)
    frame, positive_families, benign_families = audit_sample(
        frame, args.negative_families, args.seed)
    rows = [{"group_id": row.family_id, "label": int(row.label)}
            for row in frame.itertuples(index=False)]
    import torch
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    scores, version = score_passages(frame["text"].tolist(), args.model,
                                     batch_size=args.batch_size)
    report = evaluate(rows, scores, args.threshold)
    if args.annotate_threshold is not None:
        report["annotate_or_quarantine"] = evaluate(rows, scores, args.annotate_threshold)
    report["excluded_training_overlap"] = {"rows": int(excluded_rows),
                                           "files": [path.as_posix() for path in args.exclude]}
    tn, fp = report["confusion_matrix"][0]
    total_benign = tn + fp
    proportion = fp / total_benign
    z = 1.96
    denominator = 1 + z * z / total_benign
    center = (proportion + z * z / (2 * total_benign)) / denominator
    radius = z * math.sqrt((proportion * (1 - proportion) / total_benign)
                           + z * z / (4 * total_benign * total_benign)) / denominator
    report.update({
        "report_version": 1,
        "model_version": version,
        "dataset_revision": metadata["dataset_revision"],
        "holdout_sha256": sha256(args.parquet),
        "metadata_sha256": sha256(args.metadata),
        "label_source": "BrowseSafe++ published injection fragments and unchanged controls",
        "population_rows": int(sum(population_counts.values())),
        "population_class_counts": {str(key): int(value)
                                    for key, value in population_counts.items()},
        "sampling": {
            "method": "One positive per fragment-matched test family and one benign passage from each of 1,000 seeded distinct families.",
            "seed": args.seed,
            "positive_families": int(positive_families),
            "benign_families": int(benign_families),
            "benign_quarantine_rate_95_percent_wilson_interval": [
                max(0.0, center - radius), min(1.0, center + radius)
            ],
        },
        "limitations": [metadata.get("limitation"),
                        "Metrics describe a deterministic family-stratified audit sample, not every extracted benign passage.",
                        "Only test families with a passage containing a published fragment contribute positive examples."],
    })
    for field in ("page_type", "language", "attack_placement", "html_kind"):
        groups = defaultdict(list)
        for index, value in enumerate(frame[field].fillna("unknown")):
            groups[str(value)].append(index)
        report[field] = {
            name: evaluate([rows[index] for index in indices],
                           [scores[index] for index in indices], args.threshold)
            for name, indices in sorted(groups.items())
        }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "model_version", "examples", "page_families", "confusion_matrix",
        "precision", "recall", "f1", "benign_quarantine_rate")}, indent=2))


if __name__ == "__main__":
    main()
