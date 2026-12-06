"""Phase 1: score every evaluation set with v3 and v4 once and cache the scores.

Later steps (rule selection, test evaluation) read the cache, so the models run
only once. Sets come from the v4 Kaggle bundle. One extra development set,
``browsesafe_benign_dev``, holds benign BrowseSafe++ passages from page families
that are disjoint from the 1,330-passage held-out sample; it is used only to
control false blocks while choosing a rule, because the BrowseSafe++ development
split is not available locally.
"""
import argparse
import json
import zipfile
from pathlib import Path
from time import perf_counter

import pandas as pd

from .evaluate_phase4_holdout import audit_sample, drop_training_texts, normalized

MODELS = {"v3": "models/onnx/v3_deberta_base_int8", "v4": "models/onnx/v4_deberta_base"}
BUNDLE_SETS = ("development", "test", "deepset_test", "real_diagnostic", "browsesafe_test")
OUT = Path("artifacts/phase1")


def read_jsonl(data: bytes) -> list[dict]:
    # Split on newlines only: texts may contain Unicode line separators.
    return [json.loads(line) for line in data.decode("utf-8").split("\n") if line.strip()]


def benign_dev_pool(bundle_rows: dict, parquet: Path, families: int = 1500, seed: int = 7) -> list[dict]:
    """Benign BrowseSafe++ passages from families not used by the held-out sample."""
    frame = pd.read_parquet(parquet)
    work = OUT / "tmp"
    work.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in ("train", "development"):
        path = work / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in bundle_rows[name]),
                        encoding="utf-8")
        paths.append(path)
    # Rebuild the exact held-out sample to know which families and texts it uses.
    sample, _, _ = audit_sample(drop_training_texts(frame, paths))
    for path in paths:
        path.unlink()
    work.rmdir()
    used_families = set(sample["family_id"])
    used_texts = {normalized(t) for t in sample["text"]}
    banned = used_texts | {normalized(r["text"]) for name in ("train", "development", "test")
                           for r in bundle_rows[name]}
    pool = frame[(frame["label"] == 0) & ~frame["family_id"].isin(used_families)]
    pool = pool[~pool["text"].map(normalized).isin(banned)]
    pool = pool.sort_values("text_sha256").drop_duplicates("family_id", keep="first")
    pool = pool.sample(n=min(families, len(pool)), random_state=seed)
    return [dict(text=r.text, label=0, family_id=f"bspp-{r.family_id}", source="browsesafe_benign_dev")
            for r in pool.itertuples(index=False)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("artifacts/kaggle/webagent-shield-v4.zip"))
    parser.add_argument("--parquet", type=Path, default=Path("phase_4/corrected_test_passages.parquet"))
    args = parser.parse_args()
    from webagent_shield.neural.inference import score_passages

    with zipfile.ZipFile(args.bundle) as archive:
        rows = {name: read_jsonl(archive.read(f"{name}.jsonl")) for name in BUNDLE_SETS + ("train",)}
    sets = {name: rows[name] for name in BUNDLE_SETS}
    sets["browsesafe_benign_dev"] = benign_dev_pool(rows, args.parquet)
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "scores.json"
    result = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    for name, items in sets.items():
        entry = result.get(name)
        texts = [r.get("text") or r.get("passage") for r in items]
        if entry and entry.get("texts_sha") == hash_texts(texts) and all(m in entry for m in MODELS):
            print(name, "cached", flush=True)
            continue
        entry = dict(texts_sha=hash_texts(texts), labels=[int(r["label"]) for r in items],
                     sources=[str(r.get("source", name)).split(":")[0] for r in items], texts=texts)
        for model, path in MODELS.items():
            started = perf_counter()
            scores, version = score_passages(texts, path)
            entry[model] = scores
            entry[f"{model}_version"] = version
            print(f"{name}: {model} scored {len(texts)} in {perf_counter() - started:.0f}s", flush=True)
        result[name] = entry
        cache.write_text(json.dumps(result), encoding="utf-8")
    print("wrote", cache)


def hash_texts(texts):
    import hashlib
    return hashlib.sha256("\n\x00".join(texts).encode("utf-8")).hexdigest()


if __name__ == "__main__":
    main()
