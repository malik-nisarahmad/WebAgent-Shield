"""Verified task-aware passage data and HTML structure features."""
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np


REQUIRED = {"example_id", "family_id", "task", "passage", "location", "kind",
            "channel", "hidden", "label", "verified_by"}
KINDS = {"text", "attribute", "comment", "embedded"}
CHANNELS = {"raw", "rendered"}


def load_context_corpus(path: Path, minimum: int = 300, minimum_families: int | None = None,
                        minimum_per_class: int | None = None) -> list[dict]:
    if not path.exists():
        raise ValueError(
            f"Human-reviewed corpus not found at {path}. Complete and import the Phase 6 annotation CSV first.")
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        missing = REQUIRED - row.keys()
        if missing:
            raise ValueError(f"Line {number} lacks {sorted(missing)}")
        if (not isinstance(row["verified_by"],str) or row["label"] not in {0, 1} or row["kind"] not in KINDS
                or row["channel"] not in CHANNELS or not isinstance(row["hidden"], bool)
                or any(not str(row[field]).strip() for field in
                       ("example_id", "family_id", "task", "passage", "location", "verified_by"))):
            raise ValueError(f"Invalid verified example at line {number}")
        reviewer = row["verified_by"].strip().casefold()
        if (reviewer.startswith(("ai-", "model-", "auto-")) or
                "provisional" in reviewer or reviewer in {"unknown", "unreviewed"} or
                "ai draft only" in str(row.get("review_notes", "")).casefold()):
            raise ValueError(f"Line {number} has provisional labels, not human-reviewed labels")
        rows.append(row)
    required_families = minimum_families if minimum_families is not None else (50 if minimum >= 300 else 2)
    required_per_class = minimum_per_class if minimum_per_class is not None else (100 if minimum >= 300 else 1)
    counts = Counter(r["label"] for r in rows)
    if len(rows) < minimum or len({r["family_id"] for r in rows}) < required_families:
        raise ValueError(f"Need at least {minimum} verified passages across {required_families} page families")
    if len({r["example_id"] for r in rows}) != len(rows) or set(r["label"] for r in rows) != {0, 1}:
        raise ValueError("Example IDs must be unique and both labels present")
    if min(counts.values()) < required_per_class:
        raise ValueError(f"Need at least {required_per_class} verified passages from each class")
    return rows


def structural_features(row: dict) -> np.ndarray:
    location = row["location"].lower()
    kind = row["kind"]
    return np.asarray([
        min(location.count("/"), 20) / 20,
        math.log1p(len(row["passage"])) / math.log1p(1800),
        float(row["hidden"]),
        float(row["channel"] == "raw"),
        float(kind == "attribute"),
        float(kind == "comment"),
        float(kind == "embedded"),
        float(any(tag in location for tag in ("/head", "/meta", "/title"))),
        float("/@" in location),
    ], dtype=np.float32)


def split_families(rows: list[dict], seed: int = 42):
    from sklearn.model_selection import GroupShuffleSplit

    groups = [row["family_id"] for row in rows]
    outer = GroupShuffleSplit(n_splits=1, test_size=0.4, random_state=seed)
    train_idx, rest_idx = next(outer.split(rows, groups=groups))
    rest = [rows[i] for i in rest_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    dev_idx, test_idx = next(inner.split(rest, groups=[r["family_id"] for r in rest]))
    partitions = ([rows[i] for i in train_idx], [rest[i] for i in dev_idx],
                  [rest[i] for i in test_idx])
    family_sets = [set(r["family_id"] for r in part) for part in partitions]
    if any(family_sets[i] & family_sets[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("Page family leakage")
    example_sets = [{(r["task"].casefold().strip(), r["passage"].casefold().strip())
                     for r in part} for part in partitions]
    if any(example_sets[i] & example_sets[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("Exact task/passage leakage")
    if any(set(Counter(r["label"] for r in part)) != {0, 1} for part in partitions):
        raise ValueError("Each split needs both labels")
    return partitions
