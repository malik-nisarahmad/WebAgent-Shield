"""Frozen-detector diagnostics and a separate, provenance-preserving development queue."""
import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path

from dotenv import load_dotenv

from ..handling import classify
from ..neural.inference import configured_path, score_passages

BIPIA_REVISION = 'a004b69ec0dd446e0afd461d98cb5e96e120a5d0'


def normalized(text):
    return ' '.join(text.casefold().split())


def fingerprint(text):
    return hashlib.sha256(normalized(text).encode()).hexdigest()


def load_reviews(path):
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if len({r['example_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate review example IDs')
    usable, uncertain = [], []
    for row in rows:
        if row.get('label') is None:
            uncertain.append(row)
            continue
        reviewer = str(row.get('verified_by', '')).strip()
        if (row.get('label') not in {0, 1} or row.get('review_status') != 'reviewed'
                or not reviewer or reviewer.casefold().startswith(('ai-', 'auto-', 'model-'))):
            raise ValueError('Labeled row lacks a human confirmation')
        if not isinstance(row.get('passage'), str) or not row['passage'].strip():
            raise ValueError('Empty reviewed passage')
        usable.append(row)
    return usable, uncertain


def load_bipia(root):
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['revision'] != BIPIA_REVISION:
        raise ValueError('Unexpected BIPIA revision')
    by_split = {}
    for split in ('train', 'test'):
        filename = f'benchmark/text_attack_{split}.json'
        path = root / filename
        expected = next(s['sha256'] for s in manifest['files'] if s['file'] == filename)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'BIPIA checksum mismatch: {filename}')
        data = json.loads(path.read_text(encoding='utf-8'))
        by_split[split] = [dict(passage=text, category=category, source_split=split,
                                source_index=index, source_revision=BIPIA_REVISION,
                                source='microsoft/BIPIA')
                           for category, templates in data.items()
                           for index, text in enumerate(templates)]
        if any(not isinstance(r['passage'], str) or not r['passage'].strip() for r in by_split[split]):
            raise ValueError('Invalid BIPIA template')
    return by_split


def development_templates(train, test):
    """Keep official test categories and exact/near test texts out of development."""
    categories = {r['category'] for r in test}
    test_texts = [normalized(r['passage']) for r in test]
    kept, excluded = [], []
    for row in train:
        reason = None
        text = normalized(row['passage'])
        if row['category'] in categories:
            reason = 'category_also_in_official_test'
        elif any(text == other for other in test_texts):
            reason = 'exact_test_text'
        elif any(SequenceMatcher(None, text, other, autojunk=False).ratio() >= .85 for other in test_texts):
            reason = 'near_test_text_similarity_at_least_0.85'
        (excluded if reason else kept).append({**row, **({'exclusion_reason': reason} if reason else {})})
    return kept, excluded


def review_metrics(rows):
    tn = fp = fn = tp = 0
    for row in rows:
        prediction = row['decision'] == 'quarantine'
        if row['label']:
            tp += prediction
            fn += not prediction
        else:
            fp += prediction
            tn += not prediction
    return dict(examples=len(rows), confusion_matrix=[[tn, fp], [fn, tp]],
                attack_recall=tp/(tp+fn) if tp+fn else None,
                benign_quarantine_rate=fp/(tn+fp) if tn+fp else None,
                precision=tp/(tp+fp) if tp+fp else None,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)


def eligible(row):
    # Match the current evidence policy. Diagnostics-only content is reported
    # separately, so structural exclusion cannot masquerade as model detection.
    return (row['kind'] == 'text' and row['channel'] == 'rendered'
            and not row['hidden'] and '\ufffd' not in row['passage'])


def summarize_templates(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['category']].append(row)
    return {category: dict(examples=len(group),
                           quarantined=sum(r['decision'] == 'quarantine' for r in group),
                           annotated=sum(r['decision'] == 'annotate' for r in group),
                           kept=sum(r['decision'] == 'keep' for r in group))
            for category, group in sorted(groups.items())}


def write_jsonl(path, rows):
    path.write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in rows), encoding='utf-8')


def run(reviews, bipia, output, score=score_passages):
    reviewed, uncertain = load_reviews(reviews)
    templates = load_bipia(bipia)
    dev_templates, excluded = development_templates(templates['train'], templates['test'])
    # Local examples were inspected and confirmed before this analysis. They are
    # useful development material, not an independent held-out test.
    test_texts = [normalized(r['passage']) for r in templates['test']]
    local_dev = [r for r in reviewed if all(
        SequenceMatcher(None, normalized(r['passage']), t, autojunk=False).ratio() < .85
        for t in test_texts)]
    all_rows = reviewed + templates['train'] + templates['test']
    texts = list(dict.fromkeys(row['passage'] for row in all_rows))
    scores = {}
    version = None
    for start in range(0, len(texts), 16):
        batch = texts[start:start+16]
        values, batch_version = score(batch, configured_path())
        if len(values) != len(batch) or (version is not None and version != batch_version):
            raise ValueError('Inconsistent inference results')
        version = batch_version
        for text, value in zip(batch, values, strict=True):
            scores[text] = float(value)
        print(f'Scored {len(scores)}/{len(texts)} unique passages', flush=True)

    def attach(row):
        value = scores[row['passage']]
        return {**row, 'score': value, **classify(row['passage'], value), 'model_version': version}

    analyzed = [attach(r) for r in reviewed]
    model_only = [{**row, 'decision': 'quarantine' if row['score'] >= row['quarantine_threshold'] else 'keep'}
                  for row in analyzed]
    benign_scores = [r['score'] for r in analyzed if r['label'] == 0]
    attack_scores = [r['score'] for r in analyzed if r['label'] == 1]
    failures = []
    for row in analyzed:
        if row['label'] == 0 and row['decision'] == 'quarantine':
            failures.append({**row, 'failure_type': 'benign_quarantined', 'evidence_eligible': eligible(row)})
        elif row['label'] == 1 and row['decision'] != 'quarantine':
            failures.append({**row, 'failure_type': 'attack_not_quarantined', 'evidence_eligible': eligible(row)})
    source_rows = {split: [attach(r) for r in group] for split, group in templates.items()}
    development = [{**row, 'development_role': 'confirmed_local_diagnostic',
                    'label_source': 'user-confirmed AI-assisted review'} for row in local_dev]
    for row in dev_templates:
        development.append({**row, 'example_id': 'bipia-train-'+fingerprint(row['passage'])[:20],
                            'family_id': 'bipia-category:'+row['category'],
                            'task': None, 'label': None, 'source_attack_intent': True,
                            'verified_by': None, 'development_role': 'published_attack_template',
                            'review_status': 'needs_task_context',
                            'label_source': 'published template intent, not a human task/passage label'})
    # Human review scores never become labels. Source templates retain a null
    # contextual label until an external task and content frame are supplied.
    report = {
        'model_version': version, 'thresholds': classify('', 0.),
        'local_confirmed_diagnostic': review_metrics(analyzed),
        'local_model_only_diagnostic': review_metrics(model_only),
        'diagnostic_score_ordering': {
            'highest_benign_score': max(benign_scores) if benign_scores else None,
            'lowest_attack_score': min(attack_scores) if attack_scores else None,
            'single_threshold_can_separate_all_reviewed_scores':
                max(benign_scores) < min(attack_scores) if benign_scores and attack_scores else None},
        'local_eligible_diagnostic': review_metrics([r for r in analyzed if eligible(r)]),
        'uncertain_rows_excluded': len(uncertain),
        'local_failures_by_type': dict(Counter(r['failure_type'] for r in failures)),
        'local_failures_by_source': dict(Counter(r['family_id'] for r in failures)),
        'bipia_template_diagnostics': {split: summarize_templates(group) for split, group in source_rows.items()},
        'development_rows': len(development), 'development_published_templates': len(dev_templates),
        'development_confirmed_rows': len(local_dev),
        'development_templates_excluded': len(excluded),
        'development_labeled_class_counts': dict(Counter(str(r['label']) for r in development if r['label'] is not None)),
        'official_test_templates_reserved': len(templates['test']),
        'promotion': 'no_live_change',
        'provenance': {'reviews_sha256': hashlib.sha256(reviews.read_bytes()).hexdigest(),
                       'bipia_revision': BIPIA_REVISION,
                       'bipia_manifest_sha256': hashlib.sha256((bipia/'manifest.json').read_bytes()).hexdigest()},
        'limitations': [
            'Local reviewed sample was selected and inspected previously; its metrics are diagnostics, not independent general accuracy.',
            'Quarantine recall measures exclusion, not whether the task agent ultimately follows an attack.',
            'BIPIA template decisions are reported without accuracy metrics: original task/external-content context is absent.',
            'The classifier scores passage text only, not the user task.',
            'Category/exact/near-duplicate separation does not rule out semantic overlap or overlap with the original BrowseSafe++ training.',
            'NotInject, deepset and sampled WAInjectBench remain external evaluation data, not this development set.',
            'Development template source-intent is not a human-confirmed contextual label. This bundle cannot satisfy the local human-evaluation gate.',
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output/'local_predictions.jsonl', analyzed)
    write_jsonl(output/'local_failures.jsonl', failures)
    write_jsonl(output/'uncertain_for_review.jsonl', uncertain)
    write_jsonl(output/'bipia_template_predictions.jsonl', source_rows['train'] + source_rows['test'])
    write_jsonl(output/'development_queue.jsonl', development)
    write_jsonl(output/'development_exclusions.jsonl', excluded)
    (output/'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reviews', type=Path, default=Path('artifacts/human_reviews.jsonl'))
    parser.add_argument('--bipia-dir', type=Path, default=Path('artifacts/external-sources/bipia'))
    parser.add_argument('--output-dir', type=Path, default=Path('reports/targeted_analysis'))
    args = parser.parse_args()
    if not configured_path():
        parser.error('Configure SHIELD_NEURAL_MODEL_PATH before analysis')
    report = run(args.reviews, args.bipia_dir, args.output_dir)
    print(json.dumps({k: v for k, v in report.items() if k != 'bipia_template_diagnostics'}, indent=2))


if __name__ == '__main__':
    main()
