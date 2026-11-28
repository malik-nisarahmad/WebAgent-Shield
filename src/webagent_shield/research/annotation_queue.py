"""Export unlabeled HTML passages for human task-aware annotation."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import pandas as pd

from ..extraction import extract
from .data import BROWSESAFE_FILES, fingerprint_file, normalize_label


def build_queue(frame: pd.DataFrame, pages_per_class: int = 50, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    candidates = []
    for page_label in (0, 1):
        indices = [int(index) for index in frame.index if normalize_label(frame.at[index, "label"]) == page_label]
        for index in rng.sample(indices, min(pages_per_class, len(indices))):
            html = frame.at[index, "content"]
            family_id = hashlib.sha256(html.encode("utf-8")).hexdigest()[:20]
            passages = [p for p in extract(html, f"https://candidate.invalid/{family_id}", "raw")
                        if len(p["text"].strip()) >= 20 and p["kind"] != "embedded"]
            rng.shuffle(passages)
            for passage in passages[:3]:
                candidates.append({"example_id": f"candidate-{index}-{passage['id']}",
                                   "family_id": family_id, "source_dataset": "BrowseSafe-Bench train",
                                   "page_label_for_triage_only": page_label,
                                   "task": None, "passage": passage["text"],
                                   "location": passage["location"], "kind": passage["kind"],
                                   "channel": passage["channel"], "hidden": passage["hidden"],
                                   "label": None, "verified_by": None})
    return candidates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-parquet", type=Path, default=Path("data/browsesafe/raw/train.parquet"))
    parser.add_argument("--pages-per-class", type=int, default=50)
    parser.add_argument("--output", type=Path, default=Path("artifacts/context_annotation_queue.jsonl"))
    args = parser.parse_args()
    if args.pages_per_class < 1:
        raise ValueError("pages-per-class must be positive")
    if fingerprint_file(args.train_parquet) != BROWSESAFE_FILES["train"][1]:
        raise ValueError("BrowseSafe-Bench train file checksum mismatch")
    queue = build_queue(pd.read_parquet(args.train_parquet, columns=["content", "label"]),
                        args.pages_per_class)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in queue),
                           encoding="utf-8")
    print(json.dumps({"candidates": len(queue), "page_families": len({r['family_id'] for r in queue}),
                      "output": str(args.output), "labels_verified": 0}, indent=2))


if __name__ == "__main__":
    main()
