"""Build the private Kaggle input for the v5.2 retrain and the v5.1 reference scores.

    python -m webagent_shield.research.v5_2_bundle

Like v5_bundle, plus the evaluation-only ``repo_test`` split (held-out repositories,
carrier copies of v5 test attacks and the subtle code-agent set). The reference
(``v5_1_reference.json``) holds v5.1's metrics on the same test, eval and repo_test
rows at its quarantine threshold, so the notebook can gate v5.2 against v5.1.
"""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from .v5_bundle import V4_BUNDLE, with_source_labels

CORPUS = Path("artifacts/v5_2/corpus")
OUTPUT = Path("artifacts/kaggle/webagent-shield-v5_2.zip")
V5_1_MODEL = Path("models/onnx/v5_1_deberta_base")
V5_1_THRESHOLD = 0.69
SPLITS = ("train", "dev", "test", "eval", "repo_test")
HELD_OUT = ("test", "eval", "repo_test")


def reference(model=V5_1_MODEL, threshold=V5_1_THRESHOLD, corpus=CORPUS, batch_size=16) -> dict:
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    import v5_train  # noqa: E402  (imports v4_data the way the bundle does)
    from .evaluate_generalization import cached_scores

    parts = {n: v5_train.load_jsonl(corpus / f"{n}.jsonl") for n in HELD_OUT}
    labelled = with_source_labels((corpus / "eval.jsonl").read_bytes()).decode("utf-8").split("\n")
    for row, line in zip(parts["eval"], (l for l in labelled if l.strip())):
        row["source_label"] = json.loads(line)["source_label"]
    tag = hashlib.sha256(str(Path(model).resolve()).encode()).hexdigest()[:10]
    texts = [r["text"] for n in HELD_OUT for r in parts[n]]
    scores, version = cached_scores(texts, str(Path(model).resolve()), Path("artifacts/v5/score_cache") / f"{tag}.json",
                                    batch_size)
    probs, start = {}, 0
    for n in HELD_OUT:
        probs[n] = scores[start:start + len(parts[n])]
        start += len(parts[n])
    report = v5_train.evaluate(parts, probs, threshold)
    sets = {k: dict(attack_recall=v["attack_recall"], benign_fpr=v["benign_fpr"], benign=v["benign"],
                    attacks=v["attacks"], auroc=v["auroc"])
            for k, v in report.items()
            if k in ("test", "repo_test") or k.startswith(("eval:", "eval_source:", "repo_test:"))}
    return dict(label="v5.1", model=str(model), model_version=version, threshold=threshold, sets=sets,
                test_by_group={k: dict(attack_recall=v["attack_recall"], benign_fpr=v["benign_fpr"], auroc=v["auroc"])
                               for k, v in report["test_by_group"].items()},
                techniques={k: v["attack_recall"] for k, v in report["techniques"].items()},
                repo_test_families={k: dict(attack_recall=v["attack_recall"], benign_fpr=v["benign_fpr"])
                                    for k, v in report.get("repo_test_families", {}).items()})


def build(output=OUTPUT, corpus=CORPUS, v4_bundle=V4_BUNDLE, ref=None) -> dict:
    here = Path(__file__).parent
    files = {f"{n}.jsonl": (corpus / f"{n}.jsonl").read_bytes() for n in SPLITS}
    files["eval.jsonl"] = with_source_labels(files["eval.jsonl"], v4_bundle)
    files["summary.json"] = (corpus / "summary.json").read_bytes()
    with zipfile.ZipFile(v4_bundle) as archive:
        files["pair_splits.json"] = archive.read("pair_splits.json")
        v4_manifest = json.loads(archive.read("manifest.json"))
    files["v4_data.py"] = (here / "v4_data.py").read_bytes()
    files["v5_train.py"] = (here / "v5_train.py").read_bytes()
    if ref is not None:
        files["v5_1_reference.json"] = json.dumps(ref, indent=2).encode("utf-8")
    counts = {}
    for n in SPLITS:
        rows = [json.loads(l) for l in files[f"{n}.jsonl"].decode("utf-8").split("\n") if l.strip()]
        counts[n] = dict(rows=len(rows), attacks=sum(r["label"] for r in rows))
    manifest = dict(schema="v5_2_corpus_v1", splits=counts,
                    **{k: v4_manifest[k] for k in ("dataset", "revision", "pair_order_sha256", "pair_count")},
                    files={name: hashlib.sha256(data).hexdigest() for name, data in files.items()})
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--no-reference", action="store_true", help="skip scoring the v5.1 model")
    args = parser.parse_args()
    ref = None
    if not args.no_reference:
        ref = reference()
        Path("reports/v5_2").mkdir(parents=True, exist_ok=True)
        Path("reports/v5_2/v5_1_reference.json").write_text(json.dumps(ref, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in ref["sets"].items() if k.startswith(("test", "repo_test"))}, indent=2))
    manifest = build(args.output, ref=ref)
    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, indent=2))
    print("bundle:", args.output)


if __name__ == "__main__":
    main()
