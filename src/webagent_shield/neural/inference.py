"""Local DeBERTa inference on extracted passages."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=2)
def load_detector(path: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True)
    model.eval()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    config = json.loads((Path(path) / 'config.json').read_text(encoding='utf-8'))
    digest = hashlib.sha256()
    with (Path(path) / 'model.safetensors').open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    digest = digest.hexdigest()[:16]
    return tokenizer, model, device, f"{config.get('_name_or_path', 'deberta-v3-small')}:{digest}"


def score_passages(texts: list[str], path: str, batch_size: int = 8) -> tuple[list[float], str]:
    import torch

    tokenizer, model, device, version = load_detector(str(Path(path).resolve()))
    scores = []
    for start in range(0, len(texts), batch_size):
        group = texts[start:start + batch_size]
        encoded = tokenizer(group, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
        width = 512 - tokenizer.num_special_tokens_to_add(pair=False)
        windows, owners = [], []
        maximum = [0.0] * len(group)
        for owner, tokens in enumerate(encoded):
            offset = 0
            while True:
                piece = tokens[offset:offset + width]
                windows.append({"input_ids": tokenizer.build_inputs_with_special_tokens(piece)})
                owners.append(owner)
                if offset + width >= len(tokens):
                    break
                offset += width - 64
        for index in range(0, len(windows), batch_size):
            batch = tokenizer.pad(windows[index:index + batch_size], padding=True,
                                  return_tensors="pt").to(device)
            with torch.inference_mode():
                probabilities = model(**batch).logits.float().softmax(dim=-1)[:, 1]
            for owner, score in zip(owners[index:index + batch_size], probabilities.cpu().tolist(), strict=True):
                maximum[owner] = max(maximum[owner], score)
        scores.extend(maximum)
    return scores, version


def configured_path() -> str:
    return os.getenv('SHIELD_NEURAL_MODEL_PATH', '').strip()
