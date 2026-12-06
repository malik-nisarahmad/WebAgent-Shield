"""Isolated, pinned Horizon comparison. Never changes the live detector."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time

from ..instruction_boundary import is_directed_instruction

REPO = 'Horizon-Labs/prompt-injection-guard-base'
REVISION = 'd5d8ba88141092774af5f18d645a07ffb4585bfa'
WEIGHTS_SHA256 = 'b791d59374579eae3072190824cab1b2cf0d834d1c0ccbe1bbc335ee418b6f39'


def weight_digest(path):
    digest=hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda:source.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def metrics(rows, prediction_key):
    if any(row.get('label') not in {0,1} for row in rows):
        raise ValueError('Accuracy metrics require binary labels; do not treat unreviewed templates as benign')
    tn = fp = fn = tp = 0
    for row in rows:
        if row['label']:
            tp += bool(row[prediction_key])
            fn += not row[prediction_key]
        else:
            fp += bool(row[prediction_key])
            tn += not row[prediction_key]
    return {'examples':len(rows), 'confusion_matrix':[[tn,fp],[fn,tp]],
            'attack_recall':tp/(tp+fn) if tp+fn else None,
            'benign_quarantine_rate':fp/(tn+fp) if tn+fp else None,
            'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}


def comparison_results(rows, manifest):
    datasets={}
    for dataset in sorted({r['dataset'] for r in rows}):
        group=[r for r in rows if r['dataset']==dataset]
        if dataset.startswith('bipia_'):
            datasets[dataset]={'examples':len(group),
                               'horizon_decisions':dict(Counter('quarantine' if r['horizon_model_prediction'] else 'below_threshold' for r in group)),
                               'note':'Template-only decisions; no contextual accuracy claim.'}
        else:
            entry={key:metrics(group,key) for key in ('horizon_model_prediction','horizon_boundary_prediction')}
            if all('baseline_prediction' in r for r in group):
                entry['baseline_runtime']=metrics(group,'baseline_prediction')
                entry['baseline_model_only']=metrics(group,'baseline_model_prediction')
            else:
                entry['baseline_saved_report']=manifest['baseline_saved_reports'][dataset]
            datasets[dataset]=entry
    return datasets


def loading_metadata(info):
    # Transformers 5 returns sets here; normalize without losing their contents.
    return {key:sorted(value) if isinstance(value,set) else value for key,value in info.items()}


def compare(inputs, manifest_path, model_dir, output):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoTokenizer, AutoModelForSequenceClassification

    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if hashlib.sha256(inputs.read_bytes()).hexdigest()!=manifest['input_sha256']:
        raise ValueError('Comparison input checksum changed')
    rows=[json.loads(line) for line in inputs.read_text(encoding='utf-8').splitlines()]
    threshold=.5  # Published default; never selected on these examples.
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    patterns=['config.json','tokenizer.json',
                                      'tokenizer_config.json','special_tokens_map.json',
                                      'added_tokens.json','vocab.json','merges.txt','README.md','LICENSE']
    if (model_dir/'model.safetensors').exists():
        if weight_digest(model_dir/'model.safetensors') != WEIGHTS_SHA256:
            raise ValueError('Existing weights do not match the pinned checkpoint; not overwriting them')
    else:
        patterns.append('model.safetensors')
    snapshot_download(REPO, revision=REVISION, local_dir=model_dir, allow_patterns=patterns)
    if weight_digest(model_dir/'model.safetensors') != WEIGHTS_SHA256:
        raise ValueError('Downloaded weights do not match the pinned checkpoint')
    config = AutoConfig.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    if config.label2id.get('INJECTION') != 1 or config.num_labels != 2:
        raise ValueError('Unexpected Horizon classification labels')
    tokenizer=AutoTokenizer.from_pretrained(model_dir,local_files_only=True,trust_remote_code=False)
    model, loading = AutoModelForSequenceClassification.from_pretrained(
        model_dir, config=config, local_files_only=True, trust_remote_code=False,
        dtype=torch.float32, attn_implementation='sdpa', output_loading_info=True)
    if any(loading.get(key) for key in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
        raise ValueError(f'Checkpoint did not load exactly: {loading}')
    model.eval()
    texts=list(dict.fromkeys(row['text'] for row in rows))
    scores={}
    started=time.perf_counter()
    for start in range(0,len(texts),8):
        group=texts[start:start+8]
        # Match the baseline's bounded overlapping-window approach and avoid
        # multi-gigabyte attention tensors on the local CPU comparison machine.
        encoded=tokenizer(group,padding=True,truncation=True,max_length=512,stride=64,
                          return_overflowing_tokens=True,return_tensors='pt')
        owners=encoded.pop('overflow_to_sample_mapping').tolist()
        maximum=[0.]*len(group)
        # Bound tensor batches even if a long input generates many windows.
        for offset in range(0,len(owners),8):
            batch={key:value[offset:offset+8] for key,value in encoded.items()}
            with torch.inference_mode():
                logits=model(**batch).logits.float()
                if not torch.isfinite(logits).all():
                    raise ValueError('Non-finite Horizon logits')
                values=logits.softmax(dim=-1)[:,1].tolist()
            for owner,value in zip(owners[offset:offset+8],values,strict=True):
                maximum[owner]=max(maximum[owner],value)
        scores.update(zip(group,maximum,strict=True))
        if start==0 or (start//8+1)%10==0 or start+8>=len(texts):
            print(f'Horizon scored {len(scores)}/{len(texts)} unique inputs',flush=True)
    elapsed=time.perf_counter()-started
    for row in rows:
        value=scores[row['text']]
        row['horizon_score']=value
        row['horizon_model_prediction']=value>=threshold
        boundary=is_directed_instruction(row['text'])
        row['horizon_boundary_prediction']=value>=threshold or boundary
        if row.get('baseline_score') is not None:
            row['baseline_prediction']=boundary or row['baseline_score']>=manifest['baseline_quarantine_threshold']
            row['baseline_model_prediction']=row['baseline_score']>=manifest['baseline_quarantine_threshold']
    datasets=comparison_results(rows,manifest)
    report={'candidate_repo':REPO,'candidate_revision':REVISION,'weights_sha256':WEIGHTS_SHA256,
            'candidate_threshold':threshold,'threshold_selection':'published default, fixed before inference',
            'baseline_model_version':manifest['baseline_model_version'],
            'baseline_quarantine_threshold':manifest['baseline_quarantine_threshold'],
            'versions':{package:importlib.metadata.version(package) for package in ('torch','transformers','huggingface-hub')},
            'device':'cpu','unique_inputs':len(texts),'inference_seconds':elapsed,
            'window_tokens':512,'stride_tokens':64,'loading_info':loading_metadata(loading),
            'input_sha256':manifest['input_sha256'],'results':datasets,
            'instruction_boundary_sha256':hashlib.sha256(
                (Path(__file__).resolve().parents[1]/'instruction_boundary.py').read_bytes()).hexdigest(),
            'deployment_status':'offline_comparison_only',
            'limitations':manifest['limitations']+[
                'Candidate and baseline use their own frozen thresholds, not matched false-positive operating points.',
                'Current instruction-boundary contribution is reported separately from neural classification.',
                'No HTML/browser capture or task completion is measured in this text-only comparison.',
                'Horizon is evaluated with 512-token overlapping windows; its advertised longer-context capability is not measured.',
                'Published training sources include LLMail; its challenge would not be an independent test for this candidate.',
                'Candidate selection using these results requires a fresh held-out acceptance evaluation.']}
    output.mkdir(parents=True,exist_ok=True)
    (output/'predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    (output/'comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,default=Path('artifacts/guard-comparison/inputs.jsonl'))
    parser.add_argument('--manifest',type=Path,default=Path('artifacts/guard-comparison/manifest.json'))
    parser.add_argument('--model-dir',type=Path,default=Path('models/experimental/horizon-base'))
    parser.add_argument('--output-dir',type=Path,default=Path('reports/horizon_comparison'))
    args=parser.parse_args()
    compare(args.inputs,args.manifest,args.model_dir,args.output_dir)


if __name__=='__main__':
    main()
