"""Build the private Kaggle input for the v4 retrain."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import pandas as pd

from .evaluate_phase4_holdout import audit_sample, drop_training_texts

SPLITS = ("train", "development", "test", "real_diagnostic", "deepset_test")


def build(output=Path("artifacts/kaggle/webagent-shield-v4.zip"),
          v3_bundle=Path("artifacts/kaggle/webagent-shield-v3.zip"),
          holdout=Path("phase_4/corrected_test_passages.parquet"),
          assignments=Path("phase_4/pair_splits.json"),
          provenance=Path("phase_4/provenance_audit.json")):
    files = {}
    with zipfile.ZipFile(v3_bundle) as archive:
        for name in SPLITS:
            files[f"{name}.jsonl"] = archive.read(f"{name}.jsonl")
    work = output.parent / "v4_work"
    work.mkdir(parents=True, exist_ok=True)
    training = []
    for name in ("train", "development"):
        path = work / f"{name}.jsonl"
        path.write_bytes(files[f"{name}.jsonl"])
        training.append(path)
    # The same rows that evaluate_phase4_holdout scores with --exclude on these files.
    sample, _, _ = audit_sample(drop_training_texts(pd.read_parquet(holdout), training))
    test_rows = [dict(text=row.text, label=int(row.label), family_id=f"bspp-{row.family_id}",
                      source="browsesafe_test") for row in sample.itertuples(index=False)]
    files["browsesafe_test.jsonl"] = "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in test_rows).encode("utf-8")
    files["pair_splits.json"] = assignments.read_bytes()
    files["v4_data.py"] = Path(__file__).with_name("v4_data.py").read_bytes()
    audit = json.loads(provenance.read_text(encoding="utf-8"))
    manifest = dict(
        schema="v4_browsesafe_v1", dataset=audit["dataset"], revision=audit["resolved_revision"],
        pair_order_sha256=audit["bench_pair_order_sha256"], pair_count=audit["pair_count"],
        browsesafe_test=dict(rows=len(test_rows), attacks=sum(r["label"] for r in test_rows)),
        files={name: hashlib.sha256(data).hexdigest() for name, data in files.items()})
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
    for path in training:
        path.unlink()
    work.rmdir()
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/kaggle/webagent-shield-v4.zip"))
    result = build(parser.parse_args().output)
    print(json.dumps({k: v for k, v in result.items() if k != "files"}, indent=2))
