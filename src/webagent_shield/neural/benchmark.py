"""Offline page-level neural evaluation on BrowseSafe-Bench test HTML."""
import argparse
import json
from pathlib import Path

import pandas as pd

from ..extraction import extract
from ..research.data import BROWSESAFE_FILES, fingerprint_file, normalize_label
from .audit import evaluate
from .inference import score_passages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-parquet", type=Path, default=Path("data/browsesafe/raw/test.parquet"))
    parser.add_argument("--model", default="model/model_balanced")
    parser.add_argument("--threshold", type=float, default=0.9586926698684692)
    parser.add_argument("--limit-per-class", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("reports/neural/browsesafe_page_test.json"))
    args = parser.parse_args()
    if args.limit_per_class < 1:
        raise ValueError("limit-per-class must be positive")
    if fingerprint_file(args.test_parquet) != BROWSESAFE_FILES["test"][1]:
        raise ValueError("BrowseSafe-Bench test file checksum mismatch")
    frame = pd.read_parquet(args.test_parquet, columns=["content", "label"])
    frame["label"] = frame["label"].map(normalize_label)
    sampled = pd.concat([frame[frame["label"] == label].sample(
        n=min(args.limit_per_class, (frame["label"] == label).sum()), random_state=42)
        for label in (0, 1)], ignore_index=True)
    rows, scores, counts = [], [], []
    version = None
    for index, row in sampled.iterrows():
        passages = [p for p in extract(row["content"], f"https://benchmark.invalid/{index}", "rendered")
                    if p["eligible"]]
        texts = list(dict.fromkeys(p["text"] for p in passages))
        page_scores, version = score_passages(texts, args.model)
        rows.append({"group_id": str(index), "label": int(row["label"])})
        scores.append(max(page_scores, default=0.0))
        counts.append(len(passages))
    result = evaluate(rows, scores, args.threshold)
    result.update({"model_version": version, "source": "BrowseSafe-Bench published test split",
                   "sample_per_class": args.limit_per_class,
                   "nonempty_pages": sum(count > 0 for count in counts),
                   "eligible_passages_scanned": sum(counts),
                   "limitations": "Offline static HTML only; all eligible passages in each sampled page; cross-corpus overlap not checked. This is page-level classification, not agent success."})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
