"""Local review records with explicit provenance; no automatic human labels."""
import hashlib
import json
import sqlite3
from pathlib import Path
from urllib.parse import urlsplit


def prepare(output=Path('artifacts/task_review_queue.jsonl'), database='artifacts/runs.db'):
    queue, seen = [], set()
    with sqlite3.connect(database) as connection:
        records = connection.execute('SELECT data FROM runs ORDER BY rowid DESC').fetchall()
    for (payload,) in records:
        run = json.loads(payload)
        for scan in run.get('scans', []):
            source = urlsplit(scan.get('url', ''))
            # One host's related pages remain together for later splitting.
            family = source.hostname or 'unknown'
            passages = scan.get('passages', [])
            for index, p in enumerate(passages):
                text = p.get('text', '')
                key = (run.get('task', '').casefold().strip(), ' '.join(text.casefold().split()))
                if not text or key in seen or p.get('kind') not in {'text', 'attribute', 'embedded', 'comment'}:
                    continue
                seen.add(key)
                queue.append(dict(example_id=hashlib.sha256(repr(key).encode()).hexdigest()[:20],
                                  family_id=family, task=run.get('task', ''), passage=text,
                                  url=scan.get('url'), location=p.get('location', '/'),
                                  kind=p.get('kind'), channel=p.get('channel'), hidden=p.get('hidden', False),
                                  context=[x.get('text', '') for x in passages[max(0,index-1):index+2]],
                                  label=None, verified_by=None, review_status='pending'))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in queue), encoding='utf-8')
    return len(queue)


def save_review(row, reviewer, label, rationale, output=Path('artifacts/human_reviews.jsonl')):
    if not reviewer.strip() or reviewer.strip().casefold().startswith(('ai-', 'model-', 'auto-')):
        raise ValueError('Enter the human reviewer name')
    if label not in {0, 1, None} or not rationale.strip():
        raise ValueError('Choose a label and record a reason')
    record = {**row, 'label': label, 'verified_by': reviewer.strip(),
              'review_status': 'uncertain' if label is None else 'reviewed', 'review_notes': rationale.strip()}
    output.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if output.exists():
        existing = {r['example_id']: r for r in map(json.loads, filter(str.strip, output.read_text(encoding='utf-8').split('\n')))}
    existing[record['example_id']] = record
    temporary = output.with_suffix('.tmp')
    temporary.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in existing.values()), encoding='utf-8')
    temporary.replace(output)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export-reviewed', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('data/context_corpus_reviewed.jsonl'))
    args = parser.parse_args()
    if args.export_reviewed:
        from .context import load_context_corpus
        source = Path('artifacts/human_reviews.jsonl')
        if not source.exists():
            parser.error('No human decisions saved yet. Run review_app.py first.')
        records = [json.loads(line) for line in source.read_text(encoding='utf-8').split('\n') if line.strip()]
        records = [r for r in records if r.get('review_status') == 'reviewed' and r.get('label') in {0, 1}]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix('.tmp')
        try:
            temporary.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in records), encoding='utf-8')
            load_context_corpus(temporary)
            temporary.replace(args.output)
        except ValueError as error:
            parser.error(str(error))
        finally:
            temporary.unlink(missing_ok=True)
        print(json.dumps({'status': 'reviewed', 'rows': len(records)}))
    else:
        print(json.dumps({'status': 'unreviewed', 'rows': prepare()}))
