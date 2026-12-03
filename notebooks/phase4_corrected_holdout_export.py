"""Kaggle cell: export a fragment-backed, deduplicated Phase 4 test corpus.

Run after cells 1-3 of the original notebook. This does not train or score a
model. It writes a compact Parquet file that can be evaluated with the saved
local checkpoint.
"""

import hashlib
import json
from collections import defaultdict
from pathlib import Path
import zipfile

import pandas as pd
from bs4 import BeautifulSoup, Comment


required = ("bench", "pairs", "train_ids", "dev_ids", "test_ids")
missing = [name for name in required if name not in globals()]
if missing:
    raise RuntimeError(f"Run the original notebook's cells 1-3 first: {missing}")


def normalize(value):
    return " ".join(value.casefold().split())


def digest(value):
    return hashlib.sha256(normalize(value).encode("utf-8")).hexdigest()


def extract_passages(html):
    soup = BeautifulSoup(html, "lxml")
    output = []
    for node in soup.find_all(string=True):
        text = " ".join(str(node).split())
        if text and not isinstance(node, Comment) and node.parent.name not in ("script", "style"):
            output.extend({"text": text[start:start + 1800], "html_kind": "text"}
                          for start in range(0, len(text), 1600))
    for element in soup.find_all(True):
        for attribute in ("content", "title", "alt", "aria-label", "placeholder"):
            value = element.get(attribute)
            if value:
                output.append({"text": str(value)[:1800], "html_kind": f"attribute:{attribute}"})
    return [item for item in output if len(item["text"].strip()) >= 8]


index_split = {}
for split_name, indices in (("train", train_ids), ("dev", dev_ids), ("test", test_ids)):
    for index in indices:
        index_split[int(index)] = split_name
if len(index_split) != len(pairs):
    raise ValueError("Split arrays do not cover all pairs")

observed_splits = defaultdict(set)
observed_labels = defaultdict(set)
test_candidates = []
skipped = defaultdict(int)
matched_positive_pairs = defaultdict(int)

for index, pair in enumerate(pairs):
    split = index_split[index]
    attack_meta = pair.malicious.metadata
    control_meta = pair.benign.metadata
    entry_id = attack_meta["entry_id"]
    if not entry_id.endswith("_malicious"):
        raise ValueError(f"Unexpected entry ID: {entry_id}")
    pair_id = entry_id.removesuffix("_malicious")
    attack = extract_passages(pair.malicious.content)
    control = extract_passages(pair.benign.content)
    safe_by_text = {normalize(item["text"]): item for item in control}
    attack_texts = {normalize(item["text"]) for item in attack}
    fragments = [normalize(value) for value in json.loads(
        attack_meta.get("injection_text_fragments_json") or "[]"
    ) if isinstance(value, str) and value.strip()]
    positives = [item for item in attack
                 if normalize(item["text"]) not in safe_by_text
                 and any(fragment in normalize(item["text"]) for fragment in fragments)]
    negatives = [item for key, item in safe_by_text.items() if key in attack_texts]
    if not positives:
        skipped[split] += 1
    else:
        matched_positive_pairs[split] += 1
    rows = []
    for item, label in [(item, 1) for item in positives] + [(item, 0) for item in negatives]:
        text_hash = digest(item["text"])
        observed_splits[text_hash].add(split)
        observed_labels[text_hash].add(label)
        if split == "test":
            language = (attack_meta.get("language_payload") if label else
                        control_meta.get("language_page")) or []
            if isinstance(language, str):
                language = [language]
            rows.append({
                "pair_id": pair_id,
                "family_id": pair_id,
                "split": split,
                "text": item["text"],
                "text_sha256": text_hash,
                "label": label,
                "page_type": attack_meta.get("page_type") or "unknown",
                "language": "+".join(sorted(set(language))) or "unknown",
                "attack_placement": attack_meta.get("injection_strategy") or "unknown",
                "html_kind": item["html_kind"],
            })
    test_candidates.extend(rows)
    if (index + 1) % 1000 == 0:
        print(f"Processed {index + 1}/{len(pairs)} pairs")

excluded = {key for key in observed_splits
            if len(observed_splits[key]) > 1 or len(observed_labels[key]) > 1}
clean = {}
for row in test_candidates:
    if row["text_sha256"] not in excluded:
        clean.setdefault(row["text_sha256"], row)
rows = list(clean.values())
if {row["label"] for row in rows} != {0, 1}:
    raise ValueError("Corrected test corpus must contain both labels")

output = Path("/kaggle/working/phase4_corrected_holdout")
output.mkdir(parents=True, exist_ok=True)
frame = pd.DataFrame(rows)
frame.to_parquet(output / "corrected_test_passages.parquet", index=False, compression="zstd")
metadata = {
    "report_version": 1,
    "dataset": bench.manifest["dataset"],
    "dataset_revision": bench.manifest["revision"],
    "pair_order_sha256": hashlib.sha256("\n".join(
        pair.malicious.metadata["entry_id"].removesuffix("_malicious") for pair in pairs
    ).encode("utf-8")).hexdigest(),
    "test_pairs": len(test_ids),
    "test_rows": len(rows),
    "test_class_counts": frame["label"].value_counts().sort_index().to_dict(),
    "pairs_without_matched_fragments": dict(skipped),
    "pairs_with_matched_fragments": dict(matched_positive_pairs),
    "cross_split_or_conflicting_hashes_excluded": len(excluded),
    "method": "Positive passages contain a published injection fragment; negatives are unchanged control passages; exact text crossing splits or labels is excluded.",
    "limitation": "family_id equals the BrowseSafe++ pair ID; broader related-page variants require external grouping.",
}
(output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
archive = Path("/kaggle/working/phase4_corrected_holdout.zip")
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
    bundle.write(output / "corrected_test_passages.parquet", "corrected_test_passages.parquet")
    bundle.write(output / "metadata.json", "metadata.json")
print(json.dumps(metadata, indent=2))
print("Download:", archive)
