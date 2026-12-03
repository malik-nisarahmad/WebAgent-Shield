"""Create a reproducibility manifest without copying private data or weights."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("model/model_balanced"))
    parser.add_argument("--corpus", type=Path, default=Path("data/local_corpus.jsonl"))
    parser.add_argument("--metrics", type=Path, default=Path("reports/neural/metrics_balanced.json"))
    parser.add_argument("--provenance", type=Path, default=Path("phase_4/provenance.json"))
    parser.add_argument("--splits", type=Path, default=Path("phase_4/pair_splits.json"))
    parser.add_argument("--corrected-audit", type=Path,
                        default=Path("phase_4/corrected_holdout_audit.json"))
    parser.add_argument("--phase5-acceptance", type=Path,
                        default=Path("phase_5/acceptance.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/neural/manifest.json"))
    args = parser.parse_args()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"],
                                capture_output=True, text=True, check=True).stdout.strip())
    report = json.loads(args.metrics.read_text(encoding="utf-8"))
    provenance = (json.loads(args.provenance.read_text(encoding="utf-8"))
                  if args.provenance.exists() else None)
    dataset_revision = (provenance["benchmark_manifest"]["revision"] if provenance else
                        "unknown: original Kaggle run did not record a pinned revision")
    corrected = (json.loads(args.corrected_audit.read_text(encoding="utf-8"))
                 if args.corrected_audit.exists() else None)
    phase5 = (json.loads(args.phase5_acceptance.read_text(encoding="utf-8"))
              if args.phase5_acceptance.exists() else None)
    manifest = {"report_version": 2, "code_commit": commit, "code_dirty": dirty,
                "model_sha256": sha256(args.model / "model.safetensors"),
                "model_config_sha256": sha256(args.model / "config.json"),
                "local_corpus_sha256": sha256(args.corpus),
                "metrics_sha256": sha256(args.metrics),
                "thresholds": report.get("thresholds"),
                "training": report.get("training"),
                "dataset_revision": dataset_revision,
                "provenance_sha256": sha256(args.provenance) if provenance else None,
                "pair_splits_sha256": sha256(args.splits) if args.splits.exists() else None,
                "corrected_holdout_audit_sha256": (sha256(args.corrected_audit)
                                                    if corrected else None),
                "corrected_holdout": ({key: corrected[key] for key in (
                    "examples", "page_families", "confusion_matrix", "precision",
                    "recall", "f1", "benign_quarantine_rate")}
                                      if corrected else None),
                "phase5_acceptance_sha256": (sha256(args.phase5_acceptance)
                                               if phase5 else None),
                "phase5_status": phase5.get("status") if phase5 else None,
                "split_method": "Kaggle: 80/10/10 positional pair split, seed 42; shared exact text deduplication across test, dev, then train",
                "limitations": "The corrected audit uses published fragment-backed positives and a deterministic family-stratified benign sample. Broader related-page families and a larger independently human-reviewed corpus remain limitations."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
