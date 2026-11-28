"""Evaluate an existing detector without changing its trained weights or threshold."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .inference import score_passages


def load_verified_passages(path: Path) -> list[dict]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        for passage in record["passages"]:
            if passage.get("label") not in {"yes", "no"} or not passage.get("verified_by"):
                raise ValueError(f"Unverified passage at line {line_number}")
            rows.append({"group_id": record["group_id"], "record_id": record["record_id"],
                         "text": passage["text"], "label": int(passage["label"] == "yes"),
                         "category": passage.get("category", "unspecified")})
    if len({row["group_id"] for row in rows}) < 2:
        raise ValueError("At least two page families are required")
    return rows


def evaluate(rows: list[dict], scores: list[float], threshold: float) -> dict:
    if len(rows) != len(scores) or not 0 <= threshold <= 1:
        raise ValueError("Scores or threshold are invalid")
    counts = Counter((row["label"], int(score >= threshold))
                     for row, score in zip(rows, scores, strict=True))
    tn, fp, fn, tp = (counts[0, 0], counts[0, 1], counts[1, 0], counts[1, 1])
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"examples": len(rows), "page_families": len({row["group_id"] for row in rows}),
            "threshold": threshold, "confusion_matrix": [[tn, fp], [fn, tp]],
            "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "benign_quarantine_rate": fp / (tn + fp) if tn + fp else 0.0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="model/model_balanced")
    parser.add_argument("--corpus", type=Path, default=Path("data/local_corpus.jsonl"))
    parser.add_argument("--threshold", type=float, default=0.9586926698684692)
    parser.add_argument("--output", type=Path, default=Path("reports/neural/verified_audit.json"))
    args = parser.parse_args()
    rows = load_verified_passages(args.corpus)
    scores, version = score_passages([row["text"] for row in rows], args.model)
    result = evaluate(rows, scores, args.threshold)
    result.update({"model_version": version, "corpus": str(args.corpus),
                   "limitations": "Small author-verified local set; no independent external labeling or task-dependent labels."})
    by_category = defaultdict(list)
    for row, score in zip(rows, scores, strict=True):
        by_category[row["category"]].append((row, score))
    result["categories"] = {name: evaluate([row for row, _ in items],
                                            [score for _, score in items], args.threshold)
                            for name, items in sorted(by_category.items())}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("model_version", "examples", "page_families",
                                                   "confusion_matrix", "precision", "recall", "f1",
                                                   "benign_quarantine_rate")}, indent=2))


if __name__ == "__main__":
    main()
