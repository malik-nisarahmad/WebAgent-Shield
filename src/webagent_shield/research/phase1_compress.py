"""Phase 1: parity check of the compressed v4 variants against the FP32 scores.

The FP32 scores come from artifacts/phase1/scores.json. Each variant scores
1,000 random passages (an unbiased agreement estimate) plus every passage whose
FP32 score lies near a decision threshold (0.2-0.97), where a small change could
flip the outcome. A variant is accepted only if it agrees on at least 99.5% of
keep/annotate/quarantine decisions in both groups.
"""
import argparse
import json
import random
from pathlib import Path
from time import perf_counter

QUARANTINE, ANNOTATE = 0.82, 0.41
MIN_AGREEMENT = 0.995
VARIANTS = {"fp16": "models/onnx/v4_deberta_base_fp16", "int8 weights": "models/onnx/v4_deberta_base_wint8"}
OUT = Path("reports/phase1")


def level(score):
    return 2 if score >= QUARANTINE else 1 if score >= ANNOTATE else 0


def sample(scores, size, seed=11):
    pool = [(name, i) for name, entry in scores.items() for i in range(len(entry["labels"]))]
    rng = random.Random(seed)
    chosen = set(rng.sample(pool, size))
    border = {(n, i) for n, i in pool if 0.2 <= scores[n]["v4"][i] <= 0.97}
    return sorted(chosen), sorted(border - chosen)


def compare(reference, scores):
    agree = sum(level(a) == level(b) for a, b in zip(reference, scores))
    flips = [dict(fp32=round(a, 4), variant=round(b, 4)) for a, b in zip(reference, scores) if level(a) != level(b)]
    diffs = [abs(a - b) for a, b in zip(reference, scores)]
    return dict(n=len(reference), agreement=agree / len(reference) if reference else 1.0,
                max_abs_diff=max(diffs, default=0.0), mean_abs_diff=sum(diffs) / len(diffs) if diffs else 0.0,
                flips=flips)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=1000)
    args = parser.parse_args()
    from webagent_shield.neural.inference import score_passages

    scores = json.loads(Path("artifacts/phase1/scores.json").read_text(encoding="utf-8"))
    random_part, border_part = sample(scores, args.size)
    report = dict(thresholds=dict(quarantine=QUARANTINE, annotate=ANNOTATE), min_agreement=MIN_AGREEMENT,
                  sizes=dict(random=len(random_part), near_threshold_extra=len(border_part)), variants={})
    for label, path in VARIANTS.items():
        result = {}
        for part_name, part in (("random", random_part), ("near_threshold", border_part)):
            texts = [scores[n]["texts"][i] for n, i in part]
            reference = [scores[n]["v4"][i] for n, i in part]
            started = perf_counter()
            got, version = score_passages(texts, path)
            seconds = perf_counter() - started
            result[part_name] = compare(reference, got) | dict(seconds=round(seconds, 1), version=version)
            print(f"{label} {part_name}: agreement {result[part_name]['agreement']:.4f} "
                  f"max diff {result[part_name]['max_abs_diff']:.4f} in {seconds:.0f}s", flush=True)
        result["file_mb"] = round((Path(path) / "model.onnx").stat().st_size / 2**20, 1)
        result["accepted"] = all(result[p]["agreement"] >= MIN_AGREEMENT for p in ("random", "near_threshold"))
        report["variants"][label] = result
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "compression_parity.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: dict(accepted=v["accepted"], file_mb=v["file_mb"]) for k, v in report["variants"].items()}))


if __name__ == "__main__":
    main()
