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
    parser.add_argument("--output", type=Path, default=Path("reports/neural/manifest.json"))
    args = parser.parse_args()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"],
                                capture_output=True, text=True, check=True).stdout.strip())
    report = json.loads(args.metrics.read_text(encoding="utf-8"))
    manifest = {"code_commit": commit, "code_dirty": dirty,
                "model_sha256": sha256(args.model / "model.safetensors"),
                "model_config_sha256": sha256(args.model / "config.json"),
                "local_corpus_sha256": sha256(args.corpus),
                "metrics_sha256": sha256(args.metrics),
                "thresholds": report.get("thresholds"),
                "training": report.get("training"),
                "dataset_revision": "unknown: original Kaggle run did not record a pinned revision",
                "split_method": "Original notebook pair split; row deduplication requires audit",
                "limitations": "This manifest does not certify the original training labels or reported metrics."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
