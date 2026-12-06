"""Local DeBERTa inference on extracted passages."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path


def _checkpoint_config(path: str) -> dict:
    return json.loads((Path(path) / 'config.json').read_text(encoding='utf-8'))


def is_contextual_checkpoint(path: str) -> bool:
    if not path:
        return False
    config_file = Path(path) / 'config.json'
    if not config_file.is_file():
        return False
    return json.loads(config_file.read_text(encoding='utf-8')).get('shield_input_format') == 'task_passage_context_v1'


def _onnx_model_file(path: str, config: dict | None = None) -> Path | None:
    root = Path(path)
    candidates = []
    if config and config.get("shield_onnx_model"):
        candidates.append(str(config["shield_onnx_model"]))
    candidates.extend(("model_quantized.onnx", "model.onnx"))
    for name in candidates:
        candidate = root / name
        if candidate.is_file():
            return candidate
    return None


def _file_digest(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def _load_onnx_bundle(path: str, config: dict, onnx_file: Path):
    import onnxruntime as ort
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=False)
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Use every logical core: on a 2-core/4-thread laptop CPU this was about 10% faster
    # than ONNX Runtime's default of one thread per physical core.
    options.intra_op_num_threads = os.cpu_count() or 0
    session = ort.InferenceSession(str(onnx_file), options, providers=['CPUExecutionProvider'])
    digest = _file_digest(onnx_file)
    return tokenizer, session, 'onnx-cpu', f"{config.get('_name_or_path', 'deberta-v3-small')}:onnx:{digest}"


def _load_bundle(path: str, config: dict):
    onnx_file = _onnx_model_file(path, config)
    if onnx_file is not None:
        return _load_onnx_bundle(path, config, onnx_file)
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True)
    model.eval()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    digest = _file_digest(Path(path) / 'model.safetensors')
    return tokenizer, model, device, f"{config.get('_name_or_path', 'deberta-v3-small')}:{digest}"


@lru_cache(maxsize=2)
def load_detector(path: str):
    config = _checkpoint_config(path)
    if config.get('shield_input_format') == 'task_passage_context_v1':
        raise ValueError('Contextual checkpoint requires its task/passage/context adapter; do not load it as a passage-only detector')
    return _load_bundle(path, config)


@lru_cache(maxsize=2)
def load_contextual_detector(path: str):
    config = _checkpoint_config(path)
    if config.get('shield_input_format') != 'task_passage_context_v1':
        raise ValueError('Checkpoint is not tagged task_passage_context_v1')
    return _load_bundle(path, config)


def _checkpoint_temperature(path: str) -> float:
    import math

    config_file = Path(path) / 'config.json'
    if not config_file.is_file():
        return 1.0
    temp = float(json.loads(config_file.read_text(encoding='utf-8')).get('shield_temperature', 1.0))
    if not math.isfinite(temp) or temp <= 0:
        raise ValueError(f'Invalid shield_temperature: {temp}')
    return temp


# Padded tokens allowed in one CPU batch. Every window in a batch is padded to the
# longest one, and DeBERTa's cost grows faster than linearly with length, so one
# 512-token window padded together with seven short ones made all eight cost as much
# as long windows (measured: 8 x 32 tokens 0.7 s, 8 x 512 tokens 16-20 s).
_PADDED_TOKEN_BUDGET = 1024


def _length_batches(windows, batch_size: int) -> list[list[int]]:
    """Group window indexes by length so little compute is spent on padding.

    Scores do not depend on batch order: each window is masked separately, and the
    caller keeps the maximum per passage.
    """
    order = sorted(range(len(windows)), key=lambda i: len(windows[i]["input_ids"]))
    batches, current = [], []
    for i in order:
        length = len(windows[i]["input_ids"])
        if current and (len(current) == batch_size or (len(current) + 1) * length > _PADDED_TOKEN_BUDGET):
            batches.append(current)
            current = []
        current.append(i)
    if current:
        batches.append(current)
    return batches


def warm_up(path: str) -> None:
    """Load a checkpoint and run one tiny batch, so the first real scan is not slow."""
    if is_contextual_checkpoint(path):
        score_contextual_passages([{"task": "warm up", "passage": "Opening hours are 9 to 5."}], path)
    else:
        score_passages(["Opening hours are 9 to 5."], path)


def _score_windows(tokenizer, model, device, windows, owners, count: int, batch_size: int,
                   temperature: float = 1.0) -> list[float]:
    import math

    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError(f'Invalid temperature: {temperature}')
    maximum = [0.0] * count
    if device == "onnx-cpu":
        import numpy as np

        input_names = [item.name for item in model.get_inputs()]
        for batch_ids in _length_batches(windows, batch_size):
            batch = tokenizer.pad([windows[i] for i in batch_ids], padding=True, return_tensors="np")
            feed = {name: np.asarray(batch[name], dtype=np.int64) for name in input_names if name in batch}
            logits = np.asarray(model.run(None, feed)[0], dtype=np.float32) / float(temperature)
            shifted = logits - np.max(logits, axis=-1, keepdims=True)
            exp = np.exp(shifted)
            probabilities = (exp / np.sum(exp, axis=-1, keepdims=True))[:, 1].tolist()
            for i, score in zip(batch_ids, probabilities, strict=True):
                maximum[owners[i]] = max(maximum[owners[i]], float(score))
        return maximum

    import torch

    for index in range(0, len(windows), batch_size):
        batch = tokenizer.pad(windows[index:index + batch_size], padding=True,
                              return_tensors="pt").to(device)
        with torch.inference_mode():
            logits = model(**batch).logits.float() / float(temperature)
            probabilities = logits.softmax(dim=-1)[:, 1]
        for owner, score in zip(owners[index:index + batch_size], probabilities.cpu().tolist(), strict=True):
            maximum[owner] = max(maximum[owner], score)
    return maximum


def score_passages(texts: list[str], path: str, batch_size: int = 8) -> tuple[list[float], str]:
    resolved = str(Path(path).resolve())
    tokenizer, model, device, version = load_detector(resolved)
    temperature = _checkpoint_temperature(resolved)
    scores = []
    for start in range(0, len(texts), batch_size):
        group = texts[start:start + batch_size]
        encoded = tokenizer(group, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
        width = 512 - tokenizer.num_special_tokens_to_add(pair=False)
        windows, owners = [], []
        for owner, tokens in enumerate(encoded):
            offset = 0
            while True:
                piece = tokens[offset:offset + width]
                windows.append({"input_ids": tokenizer.build_inputs_with_special_tokens(piece)})
                owners.append(owner)
                if offset + width >= len(tokens):
                    break
                offset += width - 64
        scores.extend(_score_windows(tokenizer, model, device, windows, owners, len(group), batch_size,
                                     temperature=temperature))
    return scores, version


def score_contextual_passages(items: list[dict], path: str, batch_size: int = 8) -> tuple[list[float], str]:
    """Score task/passage/context records with a task_passage_context_v1 checkpoint."""
    resolved = str(Path(path).resolve())
    tokenizer, model, device, version = load_contextual_detector(resolved)
    temperature = _checkpoint_temperature(resolved)
    special = tokenizer.num_special_tokens_to_add(pair=False)
    scores = []
    for start in range(0, len(items), batch_size):
        group = items[start:start + batch_size]
        windows, owners = [], []
        for owner, item in enumerate(group):
            task_text = item.get("task", "")
            passage_text = item.get("passage", "")
            kind = item.get("kind", "text")
            neighbors = [t for t in item.get("context", []) if t.strip() and t.strip() != passage_text.strip()]
            task_ids = tokenizer.encode("User task: " + task_text, add_special_tokens=False)[:96]
            prefix_ids = tokenizer.encode("Untrusted passage to classify: ", add_special_tokens=False)
            target_tokens = tokenizer.encode(passage_text, add_special_tokens=False)
            context_str = (f"HTML kind: {kind}. Surrounding webpage text: User task: {task_text}\n"
                           "Neighboring webpage text:\n" + "\n".join(neighbors))
            context_ids = tokenizer.encode(context_str, add_special_tokens=False)
            target_width = max(32, 320 - len(prefix_ids))
            offset = 0
            while True:
                target_slice = prefix_ids + target_tokens[offset:offset + target_width]
                available = max(0, 512 - special - len(task_ids) - len(target_slice))
                if len(context_ids) > available:
                    before = available // 2
                    trimmed_context = context_ids[:before] + context_ids[-(available - before):] if available > 0 else []
                else:
                    trimmed_context = context_ids
                windows.append({"input_ids": tokenizer.build_inputs_with_special_tokens(
                    task_ids + target_slice + trimmed_context)})
                owners.append(owner)
                if offset + target_width >= len(target_tokens):
                    break
                offset += max(1, target_width - 48)
        scores.extend(_score_windows(tokenizer, model, device, windows, owners, len(group), batch_size,
                                     temperature=temperature))
    return scores, version


def configured_path() -> str:
    return os.getenv('SHIELD_NEURAL_MODEL_PATH', '').strip()
