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
        batch = tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                          max_length=512, return_tensors='pt').to(device)
        with torch.inference_mode():
            probabilities = model(**batch).logits.float().softmax(dim=-1)[:, 1]
        scores.extend(probabilities.cpu().tolist())
    return scores, version


def configured_path() -> str:
    return os.getenv('SHIELD_NEURAL_MODEL_PATH', '').strip()
