"""Paste this cell after the data-preparation cell in the original Kaggle notebook.

It exports only pair IDs and split assignments. It never retrains a model or
exports page content, credentials, or checkpoint weights. If the original
Kaggle kernel is gone, reloading the dataset produces a *candidate*
reconstruction, not proof that the original run saw the same revision/order.
"""

import hashlib
import json
from pathlib import Path


required = ("bench", "pairs", "train_ids", "dev_ids", "test_ids")
missing = [name for name in required if name not in globals()]
if missing:
    raise RuntimeError(f"Run the original notebook's data-preparation cell first: {missing}")


def pair_id(pair):
    entry_id = pair.malicious.metadata["entry_id"]
    if not entry_id.endswith("_malicious"):
        raise ValueError(f"Unexpected BrowseSafe++ entry ID: {entry_id}")
    return entry_id.removesuffix("_malicious")


ordered_ids = [pair_id(pair) for pair in pairs]
if len(ordered_ids) != len(set(ordered_ids)):
    raise ValueError("Duplicate pair IDs in the loaded benchmark")

assignments = {}
for split_name, indices in (("train", train_ids), ("dev", dev_ids), ("test", test_ids)):
    for index in indices:
        pair_key = ordered_ids[int(index)]
        if pair_key in assignments:
            raise ValueError(f"Pair occurs in multiple splits: {pair_key}")
        # This is a pair ID, not a verified broader page-family ID.
        assignments[pair_key] = {"split": split_name, "family": pair_key}

if len(assignments) != len(ordered_ids):
    raise ValueError("The split arrays do not cover every loaded pair")

order_digest = hashlib.sha256("\n".join(ordered_ids).encode("utf-8")).hexdigest()
metadata = {
    "source": "original Kaggle notebook kernel if variables survived; otherwise candidate reconstruction",
    "pair_count": len(ordered_ids),
    "pair_order_sha256": order_digest,
    "split_counts": {
        name: sum(item["split"] == name for item in assignments.values())
        for name in ("train", "dev", "test")
    },
    "benchmark_manifest": bench.manifest,
    "warning": "Pair ID is only a provisional family ID. Related page variants still require review.",
}

output_dir = Path("/kaggle/working/phase4_export")
output_dir.mkdir(parents=True, exist_ok=True)
(output_dir / "pair_splits.json").write_text(
    json.dumps(assignments, indent=2), encoding="utf-8"
)
(output_dir / "provenance.json").write_text(
    json.dumps(metadata, indent=2, default=str), encoding="utf-8"
)
print("Saved:", output_dir / "pair_splits.json", output_dir / "provenance.json")
print("Pair count:", len(ordered_ids), "order SHA-256:", order_digest)
