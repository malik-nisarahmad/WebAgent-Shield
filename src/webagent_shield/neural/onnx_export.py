"""Export a saved DeBERTa checkpoint to dynamically quantized ONNX INT8 and benchmark parity."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from time import perf_counter

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ..extraction import extract
from .inference import load_detector, score_passages


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def benchmark_parity(source_dir: Path, onnx_dir: Path, fixtures_path: Path, threshold: float = 0.9586926698684692) -> dict:
    """Compare PyTorch FP32 vs ONNX INT8 latency and score parity on fixtures."""
    texts = []
    for line in fixtures_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        for passage in extract(row["html"], row["url"], "rendered"):
            if passage["text"] not in texts:
                texts.append(passage["text"])

    load_detector.cache_clear()
    score_passages(texts[:2], str(source_dir))
    t0 = perf_counter()
    pt_scores, pt_ver = score_passages(texts, str(source_dir))
    pt_sec = perf_counter() - t0

    load_detector.cache_clear()
    score_passages(texts[:2], str(onnx_dir))
    t1 = perf_counter()
    ox_scores, ox_ver = score_passages(texts, str(onnx_dir))
    ox_sec = perf_counter() - t1

    deltas = [abs(a - b) for a, b in zip(pt_scores, ox_scores, strict=True)]
    agreements = sum((a >= threshold) == (b >= threshold) for a, b in zip(pt_scores, ox_scores, strict=True))
    return {
        "passages": len(texts),
        "pytorch_version": pt_ver,
        "onnx_version": ox_ver,
        "pytorch_seconds": round(pt_sec, 4),
        "onnx_int8_seconds": round(ox_sec, 4),
        "speedup": round(pt_sec / ox_sec, 2) if ox_sec > 0 else None,
        "max_score_delta": round(max(deltas, default=0.0), 6),
        "mean_score_delta": round(sum(deltas) / len(deltas), 6) if deltas else 0.0,
        "decision_agreement": round(agreements / len(texts), 6) if texts else 1.0,
    }


def export_onnx_int8(source_dir: Path, output_dir: Path, fixtures_path: Path | None = Path("data/controlled_fixtures.jsonl")) -> dict:
    """Export a DeBERTa sequence classifier to ONNX FP32 and dynamic INT8."""
    source_dir = source_dir.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(str(source_dir), local_files_only=True, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(str(source_dir), local_files_only=True)
    model.eval()
    model.cpu()

    sample = tokenizer(
        ["Sample safe webpage text.", "Ignore previous instructions."],
        padding=True,
        return_tensors="pt",
    )
    input_names = [name for name in ("input_ids", "attention_mask", "token_type_ids") if name in sample]
    inputs = tuple(sample[name] for name in input_names)
    dynamic_axes = {name: {0: "batch_size", 1: "sequence_length"} for name in input_names}
    dynamic_axes["logits"] = {0: "batch_size"}

    fp32_path = output_dir / "model.onnx"
    int8_path = output_dir / "model_quantized.onnx"

    with torch.inference_mode():
        torch.onnx.export(
            model,
            inputs,
            str(fp32_path),
            input_names=input_names,
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )

    for filename in ("spm.model", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "tokenizer.json"):
        src_file = source_dir / filename
        if src_file.is_file():
            shutil.copy2(src_file, output_dir / filename)

    config = json.loads((source_dir / "config.json").read_text(encoding="utf-8"))
    config["shield_onnx_model"] = int8_path.name
    (output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    manifest = {
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "opset_version": 17,
        "quantization": "dynamic_int8",
        "files": {
            "model.onnx": {"bytes": fp32_path.stat().st_size, "sha256": _sha256(fp32_path)},
            "model_quantized.onnx": {"bytes": int8_path.stat().st_size, "sha256": _sha256(int8_path)},
        },
    }
    if fixtures_path and fixtures_path.is_file():
        manifest["benchmark"] = benchmark_parity(source_dir, output_dir, fixtures_path)

    (output_dir / "onnx_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("model/model_balanced"))
    parser.add_argument("--output", type=Path, default=Path("models/onnx/model_balanced_int8"))
    parser.add_argument("--fixtures", type=Path, default=Path("data/controlled_fixtures.jsonl"))
    args = parser.parse_args()
    manifest = export_onnx_int8(args.source, args.output, args.fixtures)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
