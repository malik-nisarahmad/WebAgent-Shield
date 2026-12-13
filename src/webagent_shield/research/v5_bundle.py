"""Build the private Kaggle input for the v5 retrain and the v4 reference scores.

The bundle holds the v5 corpus splits, the BrowseSafe++ pair assignments from v4
(so the held-out test pairs stay held out), the helper modules and a manifest
with checksums. v4_reference.json holds v4's metrics on the same test and eval
rows, so the notebook can check v5 against v4 on identical labels.
"""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

CORPUS = Path("artifacts/v5/corpus")
V4_BUNDLE = Path("artifacts/kaggle/webagent-shield-v4.zip")
OUTPUT = Path("artifacts/kaggle/webagent-shield-v5.zip")
V4_MODEL = Path("models/onnx/v4_deberta_base")
V4_THRESHOLD = 0.82
SPLITS = ("train", "dev", "test", "eval")


def v4_reference(model=V4_MODEL, threshold=V4_THRESHOLD, corpus=CORPUS, batch_size=16):
    """v4 metrics on the v5 test split and held-out v4 sets, with the v5 labels."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    import v5_train  # noqa: E402  (imports v4_data the way the bundle does)
    from .evaluate_generalization import cached_scores

    parts = {n: v5_train.load_jsonl(corpus / f"{n}.jsonl") for n in ("test", "eval")}
    for row, line in zip(parts["eval"], with_source_labels((corpus / "eval.jsonl").read_bytes()).decode("utf-8").split("\n")):
        row["source_label"] = json.loads(line)["source_label"]
    tag = hashlib.sha256(str(Path(model).resolve()).encode()).hexdigest()[:10]
    texts = [r["text"] for n in ("test", "eval") for r in parts[n]]
    scores, version = cached_scores(texts, str(model), Path("artifacts/v5/score_cache") / f"{tag}.json", batch_size)
    probs = {"test": scores[:len(parts["test"])], "eval": scores[len(parts["test"]):]}
    report = v5_train.evaluate(parts, probs, threshold)
    sets = {k: dict(attack_recall=v["attack_recall"], benign_fpr=v["benign_fpr"], benign=v["benign"],
                    attacks=v["attacks"], auroc=v["auroc"])
            for k, v in report.items() if k == "test" or k.startswith(("eval:", "eval_source:"))}
    return dict(model=str(model), model_version=version, threshold=threshold, sets=sets,
                test_by_group={k: dict(attack_recall=v["attack_recall"], benign_fpr=v["benign_fpr"],
                                       auroc=v["auroc"]) for k, v in report["test_by_group"].items()},
                techniques={k: v["attack_recall"] for k, v in report["techniques"].items()})


def with_source_labels(eval_bytes, v4_bundle=V4_BUNDLE):
    """Add the original v4 label to each eval row (matched on normalized text)."""
    from .v4_data import normalize
    names = dict(v4_test="test", v4_browsesafe_test="browsesafe_test",
                 v4_deepset_test="deepset_test", v4_real_diagnostic="real_diagnostic")
    original = {}
    with zipfile.ZipFile(v4_bundle) as archive:
        for source, name in names.items():
            for line in archive.read(f"{name}.jsonl").decode("utf-8").split("\n"):
                if line.strip():
                    row = json.loads(line)
                    original[source, normalize(row["text"])] = int(row["label"])
    out = []
    for line in eval_bytes.decode("utf-8").split("\n"):
        if line.strip():
            row = json.loads(line)
            row["source_label"] = original[row["source"], normalize(row["text"])]
            out.append(json.dumps(row, ensure_ascii=False) + "\n")
    return "".join(out).encode("utf-8")


def build(output=OUTPUT, corpus=CORPUS, v4_bundle=V4_BUNDLE, reference=None):
    here = Path(__file__).parent
    files = {f"{n}.jsonl": (corpus / f"{n}.jsonl").read_bytes() for n in SPLITS}
    files["eval.jsonl"] = with_source_labels(files["eval.jsonl"], v4_bundle)
    files["loso.json"] = (corpus / "loso.json").read_bytes()
    files["summary.json"] = (corpus / "summary.json").read_bytes()
    with zipfile.ZipFile(v4_bundle) as archive:
        files["pair_splits.json"] = archive.read("pair_splits.json")
        v4_manifest = json.loads(archive.read("manifest.json"))
    files["v4_data.py"] = (here / "v4_data.py").read_bytes()
    files["v5_train.py"] = (here / "v5_train.py").read_bytes()
    if reference is not None:
        files["v4_reference.json"] = json.dumps(reference, indent=2).encode("utf-8")
    counts = {}
    for n in SPLITS:
        rows = [json.loads(l) for l in files[f"{n}.jsonl"].decode("utf-8").split("\n") if l.strip()]
        counts[n] = dict(rows=len(rows), attacks=sum(r["label"] for r in rows))
    manifest = dict(schema="v5_corpus_v1", splits=counts,
                    **{k: v4_manifest[k] for k in ("dataset", "revision", "pair_order_sha256", "pair_count")},
                    files={name: hashlib.sha256(data).hexdigest() for name, data in files.items()})
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--no-reference", action="store_true", help="skip scoring the v4 model")
    parser.add_argument("--v4-model", type=Path, default=V4_MODEL)
    parser.add_argument("--v4-threshold", type=float, default=V4_THRESHOLD)
    args = parser.parse_args()
    reference = None
    if not args.no_reference:
        reference = v4_reference(args.v4_model, args.v4_threshold)
        Path("reports/v5").mkdir(parents=True, exist_ok=True)
        Path("reports/v5/v4_reference.json").write_text(json.dumps(reference, indent=2), encoding="utf-8")
        print(json.dumps(reference["sets"], indent=2))
    manifest = build(args.output, reference=reference)
    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, indent=2))
    print("bundle:", args.output)


if __name__ == "__main__":
    main()
