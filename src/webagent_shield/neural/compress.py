"""Shrink an exported FP32 ONNX detector by compressing only its stored weights.

Dynamic INT8 quantization changed 30% of v4's decisions because it also
quantizes activations at run time. These variants store large weight matrices
in a smaller format and convert them back to FP32 inside the graph, so every
computation still runs in FP32:

* ``fp16``: weights stored as float16 followed by a Cast node (about half size).
* ``int8``: symmetric per-channel int8 weights followed by DequantizeLinear
  (about a quarter of the weight size).

Accept a variant only after a parity check against the FP32 scores.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

MIN_ELEMENTS = 4096


def _gather_tables(graph):
    """Initializers used as the lookup table of a Gather (embeddings): quantize per row."""
    return {node.input[0] for node in graph.node if node.op_type == "Gather"}


def compress(source: Path, target: Path, mode: str) -> dict:
    model = onnx.load(str(source))
    graph = model.graph
    tables = _gather_tables(graph)
    graph_inputs = {i.name for i in graph.input}
    kept, added_nodes, converted, before, after = [], [], 0, 0, 0
    for init in graph.initializer:
        array = numpy_helper.to_array(init)
        before += array.nbytes
        if array.dtype != np.float32 or array.ndim != 2 or array.size < MIN_ELEMENTS or init.name in graph_inputs:
            kept.append(init)
            after += array.nbytes
            continue
        converted += 1
        name = init.name
        if mode == "fp16":
            stored = numpy_helper.from_array(array.astype(np.float16), f"{name}__fp16")
            kept.append(stored)
            added_nodes.append(helper.make_node("Cast", [stored.name], [name], to=onnx.TensorProto.FLOAT,
                                                name=f"{name}__cast"))
            after += array.size * 2
        elif mode == "int8":
            axis = 0 if name in tables else 1
            peak = np.max(np.abs(array), axis=1 - axis)
            scale = np.where(peak > 0, peak / 127.0, 1.0).astype(np.float32)
            shape = (-1, 1) if axis == 0 else (1, -1)
            quantized = np.clip(np.round(array / scale.reshape(shape)), -127, 127).astype(np.int8)
            q = numpy_helper.from_array(quantized, f"{name}__q")
            s = numpy_helper.from_array(scale, f"{name}__scale")
            z = numpy_helper.from_array(np.zeros(scale.shape, dtype=np.int8), f"{name}__zero")
            kept.extend([q, s, z])
            added_nodes.append(helper.make_node("DequantizeLinear", [q.name, s.name, z.name], [name], axis=axis,
                                                name=f"{name}__dq"))
            after += quantized.nbytes + scale.nbytes * 2
        else:
            raise ValueError(f"Unknown mode {mode}")
    del graph.initializer[:]
    graph.initializer.extend(kept)
    nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(added_nodes + nodes)
    target.mkdir(parents=True, exist_ok=True)
    for item in source.parent.iterdir():
        if item.is_file() and item.suffix != ".onnx" and item.name != "onnx_manifest.json":
            shutil.copy2(item, target / item.name)
    out_file = target / "model.onnx"
    onnx.save(model, str(out_file))
    onnx.checker.check_model(str(out_file))
    config_path = target / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["shield_onnx_model"] = "model.onnx"
    config["shield_weight_format"] = mode
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return dict(mode=mode, converted_tensors=converted, weight_bytes_before=before,
                weight_bytes_after=after, file_bytes=out_file.stat().st_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("models/onnx/v4_deberta_base/model.onnx"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("fp16", "int8"), required=True)
    args = parser.parse_args()
    print(json.dumps(compress(args.source, args.output, args.mode), indent=2))


if __name__ == "__main__":
    main()
