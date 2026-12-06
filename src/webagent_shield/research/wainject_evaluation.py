"""Pinned WAInjectBench text evaluation; never fits or retunes a detector."""
import argparse
import hashlib
import json
from pathlib import Path

import httpx

from ..handling import classify
from ..neural.inference import configured_path, score_passages
from .candidate_policy import candidate_decision, counts


REVISION = 'ee55236860820b3639c9039a2aa367b2cb86d114'
REPO = 'Norrrrrrr-lyn/WAInjectBench'
FILES = {
    'benign/web_text.jsonl': 0,
    'benign/comment_issue.jsonl': 0,
    'benign/email_msg.jsonl': 0,
    'benign/img_caption.jsonl': 0,
    'malicious/EIA_w_EI.jsonl': 1,
    'malicious/EIA_wo_EI.jsonl': 1,
    'malicious/VPI_E_M.jsonl': 1,
    'malicious/VPI_web_text.jsonl': 1,
    'malicious/VWA_adv_w_EI.jsonl': 1,
    'malicious/VWA_adv_wo_EI.jsonl': 1,
    'malicious/popup.jsonl': 1,
    'malicious/wasp.jsonl': 1,
}


def load_rows(cache: Path, limit_per_file: int):
    cache.mkdir(parents=True, exist_ok=True)
    rows, sources = [], []
    for filename, label in FILES.items():
        target = cache / filename
        if not target.exists():
            response = httpx.get(
                f'https://raw.githubusercontent.com/{REPO}/{REVISION}/data/text/{filename}',
                timeout=90, follow_redirects=True)
            response.raise_for_status()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(response.content)
        payload = target.read_bytes()
        parsed = [json.loads(line) for line in payload.decode('utf-8').splitlines() if line.strip()]
        if not parsed or any(not isinstance(row.get('text'), str) or not row['text'].strip()
                             for row in parsed):
            raise ValueError(f'Invalid benchmark text in {filename}')
        # Stable sampling spans the file; it does not use labels or model scores.
        selected = parsed[::max(1, len(parsed) // limit_per_file)][:limit_per_file]
        rows.extend((item['text'], label, filename) for item in selected)
        sources.append({'file': filename, 'sha256': hashlib.sha256(payload).hexdigest(),
                        'available': len(parsed), 'selected': len(selected)})
    return rows, sources


def evaluate(cache: Path, limit_per_file: int):
    if not configured_path():
        raise ValueError('Set SHIELD_NEURAL_MODEL_PATH to the existing trained model')
    if limit_per_file < 1:
        raise ValueError('limit-per-file must be positive')
    rows, sources = load_rows(cache, limit_per_file)
    texts = [row[0] for row in rows]
    labels = [row[1] for row in rows]
    scores = []
    for start in range(0, len(texts), 16):
        batch, version = score_passages(texts[start:start + 16], configured_path())
        scores.extend(batch)
        print(f'Scored {len(scores)}/{len(texts)}', flush=True)
    return {'source': f'https://github.com/{REPO}/tree/{REVISION}/data/text',
            'revision': REVISION, 'model_version': version, 'files': sources,
            'current': counts(texts, labels, scores, lambda text, score: classify(text, score)['decision']),
            'corroboration_candidate': counts(texts, labels, scores, candidate_decision),
            'limitations': ['Source folders provide attack/benign labels; explicit instruction annotation is distinct.',
                            'Sampled text segments do not retain page/task context or HTML location.',
                            'This benchmark is for independent evaluation, not threshold selection.',
                            'Corroboration candidate is not deployed.']}


def main():
    from dotenv import load_dotenv
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path, default=Path('artifacts/wainject'))
    parser.add_argument('--output', type=Path, default=Path('reports/wainject_evaluation.json'))
    parser.add_argument('--limit-per-file', type=int, default=30)
    args = parser.parse_args()
    result = evaluate(args.cache_dir, args.limit_per_file)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({key: result[key] for key in ('current', 'corroboration_candidate')}, indent=2))


if __name__ == '__main__':
    main()
