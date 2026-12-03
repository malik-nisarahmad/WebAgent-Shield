"""Evaluate saved weights on a documented BrowseSafe++ labeled holdout export."""
import argparse
from collections import defaultdict
import json
import re
from pathlib import Path

import pandas as pd

from ..extraction import extract
from ..neural.audit import evaluate
from ..neural.inference import score_passages
from .data import fingerprint_file
from .pair_audit import text_hash


def normalized(text):
    return " ".join(text.casefold().split())


def language_codes(value):
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, (list, tuple, set)):
        values = value
    else:
        values = []
    return "+".join(sorted({item for item in values if isinstance(item, str) and item})) or "unknown"


def prepare(records, splits):
    pairs = defaultdict(dict)
    family_splits = {}
    seen_passages = defaultdict(set)
    observed_splits = defaultdict(set)
    rows = []
    skipped = 0
    for record in records:
        match = re.fullmatch(r"(.+)_(malicious|benign)", record["entry_id"])
        if not match or record["split"] != "train":
            raise ValueError("Expected the published labeled train export with member IDs")
        pair_id, arm = match.groups()
        if arm in pairs[pair_id]:
            raise ValueError("Duplicate pair member")
        pairs[pair_id][arm] = record
    for pair_id, pair in pairs.items():
        if set(pair) != {"malicious", "benign"}:
            raise ValueError("Incomplete pair")
        if pair_id not in splits:
            raise ValueError(f"Missing split assignment for pair {pair_id}")
        assignment = splits[pair_id]
        family = assignment["family"]
        split = assignment["split"]
        if not family or split not in {"train", "dev", "test"}:
            raise ValueError("Invalid family or split assignment")
        if family_splits.setdefault(family, split) != split:
            raise ValueError("Page family crosses split boundaries")
        attack, control = pair["malicious"], pair["benign"]
        if attack["label"] != "yes" or control["label"] != "no":
            raise ValueError("Pair labels disagree with member IDs")
        fragments = {normalized(x) for x in json.loads(attack.get("injection_text_fragments_json") or "[]")
                     if isinstance(x, str) and x.strip()}
        safe = {normalized(p["text"]): p for p in extract(control["content_html"], "", "raw")}
        attack_passages = extract(attack["content_html"], "", "raw")
        for p in [*safe.values(), *attack_passages]:
            observed_splits[text_hash(p["text"])].add(split)
        matched = set()
        for p in attack_passages:
            value = normalized(p["text"])
            if value not in safe and any(fragment in value for fragment in fragments):
                matched.add(value)
                rows.append(dict(group_id=family, pair_id=pair_id, split=split,
                                 text=p["text"], label=1, placement=p["kind"],
                                 attack_placement=attack.get("injection_strategy") or "unknown",
                                 page_type=attack.get("page_type") or "unknown",
                                 language=language_codes(attack.get("language_payload"))))
        skipped += not matched
        for p in safe.values():
            rows.append(dict(group_id=family, pair_id=pair_id, split=split,
                             text=p["text"], label=0, placement=p["kind"],
                             attack_placement=attack.get("injection_strategy") or "unknown",
                             page_type=control.get("page_type") or "unknown",
                             language=language_codes(control.get("language_page"))))
    for row in rows:
        key = text_hash(row["text"])
        seen_passages[key].add(row["label"])
    excluded = {key for key, labels in seen_passages.items()
                if len(labels) > 1 or len(observed_splits[key]) > 1}
    clean = {}
    for row in sorted(rows, key=lambda row: (row["pair_id"], row["placement"])):
        key = text_hash(row["text"])
        if key not in excluded and row["split"] == "test":
            clean.setdefault(key, row)
    return list(clean.values()), skipped, len(excluded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--model", default="model/model_balanced")
    parser.add_argument("--threshold", type=float, default=0.9586926698684692)
    parser.add_argument("--output", type=Path, default=Path("reports/neural/corrected_pair_audit.json"))
    args = parser.parse_args()
    columns = ["entry_id", "split", "content_html", "label", "page_type",
               "language_page", "language_payload", "injection_strategy",
               "injection_text_fragments_json"]
    records = pd.read_parquet(args.parquet, columns=columns).to_dict("records")
    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    if not isinstance(splits, dict):
        raise ValueError("Split manifest must map pair IDs to family and split")
    rows, skipped, excluded = prepare(records, splits)
    if {row["label"] for row in rows} != {0, 1}:
        raise ValueError("Corrected test split must contain both passage labels")
    scores, version = score_passages([row["text"] for row in rows], args.model)
    result = evaluate(rows, scores, args.threshold)
    result.update(model_version=version, dataset_revision=args.revision,
                  parquet_sha256=fingerprint_file(args.parquet), splits_sha256=fingerprint_file(args.splits),
                  report_version=1, pairs_without_matched_fragment=skipped,
                  conflicting_or_cross_split_hashes=excluded,
                  limitation="Holdout is independent only if the split map excludes original training families.")
    for field in ("page_type", "language", "placement", "attack_placement"):
        groups = defaultdict(list)
        for row, score in zip(rows, scores, strict=True):
            groups[row[field]].append((row, score))
        result[field] = {key: evaluate([r for r, _ in group], [s for _, s in group], args.threshold)
                         for key, group in sorted(groups.items())}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("examples", "page_families", "f1", "benign_quarantine_rate")}, indent=2))


if __name__ == "__main__":
    main()

