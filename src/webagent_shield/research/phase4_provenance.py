"""Validate the exported BrowseSafe++ identity and split provenance."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate(provenance: dict, assignments: dict) -> dict:
    manifest = provenance.get("benchmark_manifest", {})
    pair_count = provenance.get("pair_count")
    if pair_count != 29_500 or len(assignments) != pair_count:
        raise ValueError("Expected exactly 29,500 exported BrowseSafe++ pairs")
    selected = manifest.get("selected_pair_ids", [])
    pair_ids = manifest.get("pair_ids", [])
    if len(selected) != pair_count or set(selected) != set(assignments):
        raise ValueError("Exported split IDs do not match the benchmark selection")
    if pair_ids != selected:
        raise ValueError("SDK pair ID lists disagree")
    valid_splits = {"train", "dev", "test"}
    if any(set(value) != {"family", "split"} or value["split"] not in valid_splits
           or not value["family"] for value in assignments.values()):
        raise ValueError("Malformed pair split assignment")
    counts = Counter(value["split"] for value in assignments.values())
    if dict(counts) != provenance.get("split_counts"):
        raise ValueError("Split counts disagree with provenance")
    families = defaultdict(set)
    for value in assignments.values():
        families[value["family"]].add(value["split"])
    crossing = [family for family, splits in families.items() if len(splits) > 1]
    if crossing:
        raise ValueError("A declared page family crosses split boundaries")
    revision = manifest.get("revision", "")
    if len(revision) != 40 or any(character not in "0123456789abcdef" for character in revision):
        raise ValueError("Resolved dataset revision is not a Git commit hash")
    if manifest.get("dataset") != "perplexity-ai/browsesafe-plus-plus":
        raise ValueError("Unexpected dataset")
    selected_hash = hashlib.sha256("\n".join(selected).encode()).hexdigest()
    recorded_order_hash = provenance.get("pair_order_sha256")
    return {
        "report_version": 1,
        "status": "validated",
        "dataset": manifest["dataset"],
        "resolved_revision": revision,
        "requested_revision": manifest.get("requested_revision"),
        "revision_was_pinned_at_load": bool(manifest.get("revision_pinned")),
        "seed": manifest.get("seed"),
        "view": manifest.get("view"),
        "pair_count": pair_count,
        "page_count": manifest.get("loaded_pages"),
        "split_counts": dict(counts),
        "unique_declared_families": len(families),
        "families_crossing_splits": 0,
        "split_ids_cover_benchmark_selection": True,
        "sdk_selected_id_order_sha256": selected_hash,
        "bench_pair_order_sha256": recorded_order_hash,
        "order_hash_note": (
            "The SDK manifest list order differs from bench.pairs iteration order. "
            "The exported pair-to-split mapping is authoritative for the original run."
            if selected_hash != recorded_order_hash else "SDK and bench.pairs order hashes agree."
        ),
        "evidence_coverage": manifest.get("evidence_coverage"),
        "limitations": [
            "Exported family IDs equal pair IDs; broader related-page families were not annotated.",
            "The original load requested main, but the SDK resolved and recorded an immutable commit.",
            "This provenance validation does not contain page HTML and cannot rerun corrected passage scoring alone.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provenance", type=Path, default=Path("phase_4/provenance.json"))
    parser.add_argument("--splits", type=Path, default=Path("phase_4/pair_splits.json"))
    parser.add_argument("--output", type=Path, default=Path("phase_4/provenance_audit.json"))
    args = parser.parse_args()
    provenance = json.loads(args.provenance.read_text(encoding="utf-8"))
    assignments = json.loads(args.splits.read_text(encoding="utf-8"))
    report = validate(provenance, assignments)
    report["provenance_sha256"] = sha256(args.provenance)
    report["pair_splits_sha256"] = sha256(args.splits)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
