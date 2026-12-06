"""Train offline contextual candidates with frozen DeBERTa features and grouped data."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import warnings

import joblib
import numpy as np
from dotenv import load_dotenv
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .context import structural_features
from .contextual_examples import validate
from .failure_analysis import normalized, review_metrics
from ..neural.inference import configured_path, load_detector


def context_text(row):
    neighbors=[text for text in row.get('context',[]) if normalized(text)!=normalized(row['passage'])]
    return ('User task: '+row['task']+'\nNeighboring webpage text:\n'+'\n'.join(neighbors))


def model_text(row):
    # No labels, provenance, synthetic variant names, family IDs or URLs are
    # features. Only information available to the browsing boundary is used.
    return ('User task: '+row['task']+'\nTarget passage:\n'+row['passage']+
            '\nNeighboring webpage text:\n'+'\n'.join(
                t for t in row.get('context',[]) if normalized(t)!=normalized(row['passage'])))


def load_partitions(root):
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    parts={}
    for name in ('train','development','test','real_diagnostic'):
        path=root/f'{name}.jsonl'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=manifest['files'][path.name]:
            raise ValueError(f'Context data checksum mismatch: {name}')
        parts[name]=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    validate(parts['train']+parts['development']+parts['test'])
    synthetic_keys={(normalized(r['task']),normalized(r['passage'])) for name in ('train','development','test') for r in parts[name]}
    if any((normalized(r['task']),normalized(r['passage'])) in synthetic_keys for r in parts['real_diagnostic']):
        raise ValueError('Real diagnostic overlaps generated task/passage examples')
    if any(r['label'] not in {0,1} or r.get('review_status')!='reviewed' for r in parts['real_diagnostic']):
        raise ValueError('Unresolved real labels cannot be used for accuracy')
    return parts,manifest


def score_metrics(rows,scores,threshold):
    decisions=[{**row,'decision':'quarantine' if float(s)>=threshold else 'keep'}
               for row,s in zip(rows,scores,strict=True)]
    return {**review_metrics(decisions),'threshold':float(threshold)}


def choose_threshold(rows,scores,min_recall=.95,max_false_rate=.02):
    labels={r['label'] for r in rows}
    if labels!={0,1} or len(scores)!=len(rows) or not np.isfinite(scores).all():
        raise ValueError('Threshold selection needs finite two-class development scores')
    # Include the all-keep operating point explicitly when a score equals one.
    candidates=np.unique(np.r_[0.,1.,np.nextafter(1.,2.),scores])
    feasible=[score_metrics(rows,scores,t) for t in candidates]
    feasible=[r for r in feasible if r['attack_recall']>=min_recall]
    if not feasible:
        raise ValueError('No development threshold reaches the recall target')
    chosen=min(feasible,key=lambda r:(r['benign_quarantine_rate'],-r['f1'],-r['threshold']))
    chosen['development_gate_passed']=chosen['benign_quarantine_rate']<=max_false_rate
    return chosen


def encoder_features(rows,model_path,cache_dir):
    import torch
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    texts=list(dict.fromkeys([r['passage'] for r in rows]+[context_text(r) for r in rows]+[r['task'] for r in rows]))
    weights=hashlib.sha256()
    with (Path(model_path)/'model.safetensors').open('rb') as source:
        for block in iter(lambda:source.read(1024*1024),b''):
            weights.update(block)
    text_hash=hashlib.sha256(json.dumps(texts,ensure_ascii=False).encode()).hexdigest()
    key=hashlib.sha256((weights.hexdigest()+text_hash+'pooled-window-mean-v1').encode()).hexdigest()[:24]
    cache_dir.mkdir(parents=True,exist_ok=True)
    cache=cache_dir/f'{key}.npz'
    if cache.exists():
        stored=np.load(cache,allow_pickle=False)
        vectors,windows=stored['vectors'],stored['windows']
        version=str(stored['version'].item())
        print(f'Using checked encoder cache: {len(texts)} texts',flush=True)
    else:
        tokenizer,model,device,version=load_detector(str(Path(model_path).resolve()))
        vectors=[]
        windows=[]
        width=512-tokenizer.num_special_tokens_to_add(pair=False)
        for start in range(0,len(texts),8):
            tokens=tokenizer(texts[start:start+8],add_special_tokens=False,truncation=False,verbose=False)['input_ids']
            owner_ids=[]
            pieces=[]
            for owner,ids in enumerate(tokens):
                offset=0
                while True:
                    pieces.append({'input_ids':tokenizer.build_inputs_with_special_tokens(ids[offset:offset+width])})
                    owner_ids.append(owner)
                    if offset+width>=len(ids):
                        break
                    offset+=width-64
            owner_vectors=[[] for _ in tokens]
            for offset in range(0,len(pieces),8):
                batch=tokenizer.pad(pieces[offset:offset+8],padding=True,return_tensors='pt').to(device)
                with torch.inference_mode():
                    hidden=model.deberta(**batch).last_hidden_state
                    encoded=model.pooler(hidden).float().cpu().numpy()
                if not np.isfinite(encoded).all():
                    raise ValueError('Non-finite frozen encoder output')
                for owner,vector in zip(owner_ids[offset:offset+8],encoded,strict=True):
                    owner_vectors[owner].append(vector)
            vectors.extend(np.mean(group,axis=0) for group in owner_vectors)
            windows.extend(len(group) for group in owner_vectors)
            if start==0 or (start//8+1)%20==0 or start+8>=len(texts):
                print(f'Encoded {min(start+8,len(texts))}/{len(texts)} unique contextual texts',flush=True)
        vectors=np.asarray(vectors,dtype=np.float32)
        windows=np.asarray(windows,dtype=np.int32)
        np.savez_compressed(cache,vectors=vectors,windows=windows,version=np.asarray(version))
    if len(vectors)!=len(texts) or not np.isfinite(vectors).all():
        raise ValueError('Invalid encoder cache shape or values')
    lookup={text:vector for text,vector in zip(texts,vectors,strict=True)}
    passage=np.stack([lookup[r['passage']] for r in rows])
    context=np.stack([lookup[context_text(r)] for r in rows])
    task=np.stack([lookup[r['task']] for r in rows])
    structure=np.stack([structural_features(r) for r in rows])
    matrix=np.concatenate([passage,context,task,np.abs(passage-context),np.abs(passage-task),structure],axis=1)
    return matrix.astype(np.float32),dict(version=version,weights_sha256=weights.hexdigest(),
            cache=str(cache),unique_texts=len(texts),multi_window_texts=int(np.sum(windows>1)),
            feature_dimension=matrix.shape[1],encoding='mean pooled DeBERTa window vectors; all windows covered')


def run(root,model_path,output,lexical_only=False):
    parts,manifest=load_partitions(root)
    names=('train','development','test','real_diagnostic')
    ordered=[r for name in names for r in parts[name]]
    slices={}
    start=0
    for name in names:
        slices[name]=slice(start,start+len(parts[name]))
        start+=len(parts[name])
    output.mkdir(parents=True,exist_ok=True)
    labels=np.asarray([r['label'] for r in parts['train']],dtype=np.int64)
    if set(labels)!={0,1} or len(labels)!=len(parts['train']):
        raise ValueError('Training labels have the wrong shape/classes')
    print('Data preflight passed: grouped splits, provenance, checksums and binary labels.',flush=True)
    matrix=encoding=None
    if not lexical_only:
        matrix,encoding=encoder_features(ordered,model_path,output/'encoder_cache')
        if matrix.ndim!=2 or matrix.shape[0]!=len(ordered) or not np.isfinite(matrix).all():
            raise ValueError('Feature matrix shape or finite-value preflight failed')
        probe=MLPClassifier(hidden_layer_sizes=(4,),max_iter=1,random_state=42)
        probe_ids=[next(i for i,y in enumerate(labels) if y==label) for label in (0,1)]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',ConvergenceWarning)
            probe.fit(matrix[probe_ids],labels[probe_ids])
        if probe.predict_proba(matrix[probe_ids]).shape!=(2,2):
            raise ValueError('Neural-head output shape preflight failed')
    print(f'Model preflight passed: labels {dict(Counter(labels.tolist()))}; lexical_only={lexical_only}.',flush=True)
    preflight=dict(status='passed',features=list(matrix.shape) if matrix is not None else None,
                   training_class_counts=dict(Counter(map(str,labels))),training_rows=len(labels),encoder=encoding)
    (output/'preflight.json').write_text(json.dumps(preflight,indent=2),encoding='utf-8')
    estimators={
        'passage_tfidf_control':make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=40000),
                  LogisticRegression(class_weight='balanced',solver='liblinear',max_iter=1000,random_state=42)),
        'context_tfidf_candidate':make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=40000),
                  LogisticRegression(class_weight='balanced',solver='liblinear',max_iter=1000,random_state=42)),
        'context_neural_candidate':make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(64,),
                  max_iter=200,early_stopping=False,alpha=.01,random_state=42)),
    }
    if lexical_only:
        del estimators['context_neural_candidate']
    results={}
    for name,estimator in estimators.items():
        if name=='context_neural_candidate':
            inputs={part:matrix[section] for part,section in slices.items()}
        else:
            text_function=(lambda r:r['passage']) if name=='passage_tfidf_control' else model_text
            inputs={part:[text_function(r) for r in group] for part,group in parts.items()}
        print(f'Training {name} on {len(labels)} rows',flush=True)
        estimator.fit(inputs['train'],labels)
        scores={part:estimator.predict_proba(data)[:,1] for part,data in inputs.items() if part!='train'}
        threshold=choose_threshold(parts['development'],scores['development'])
        result={'development':threshold,'threshold_selected_on':'synthetic development only',
                'synthetic_test':score_metrics(parts['test'],scores['test'],threshold['threshold']),
                'real_diagnostic':score_metrics(parts['real_diagnostic'],scores['real_diagnostic'],threshold['threshold'])}
        if name=='context_neural_candidate':
            result['neural_head_iterations']=int(estimator[-1].n_iter_)
        results[name]=result
        joblib.dump({'estimator':estimator,'threshold':threshold['threshold'],'input_spec':name,
                     'encoder':encoding if name=='context_neural_candidate' else None,
                     'deployment_status':'experimental_only','data_manifest':manifest},output/f'{name}.joblib')
        predictions=[{'example_id':row['example_id'],'label':row['label'],'score':float(score),
                      'decision':'quarantine' if score>=threshold['threshold'] else 'keep',
                      'task':row['task'],'passage':row['passage'],'context':row.get('context',[])}
                      for row,score in zip(parts['real_diagnostic'],scores['real_diagnostic'],strict=True)]
        (output/f'{name}_real_predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in predictions),encoding='utf-8')
    candidates=[name for name in estimators if name!='passage_tfidf_control']
    selected=min(candidates,key=lambda name:(not results[name]['development']['development_gate_passed'],
                 results[name]['development']['benign_quarantine_rate'],-results[name]['development']['f1']))
    chosen=results[selected]
    baseline_path=Path('reports/targeted_analysis/local_predictions.jsonl')
    baseline_rows=[json.loads(line) for line in baseline_path.read_text(encoding='utf-8').splitlines()]
    baseline_by_id={row['example_id']:row for row in baseline_rows}
    if len(baseline_by_id)!=len(parts['real_diagnostic']) or any(
            row['example_id'] not in baseline_by_id or any(row[field]!=baseline_by_id[row['example_id']][field]
            for field in ('task','passage','label')) for row in parts['real_diagnostic']):
        raise ValueError('Stored baseline does not match the real diagnostic rows')
    baseline=review_metrics(baseline_rows)
    observed_gate=(chosen['development']['development_gate_passed'] and
                   chosen['synthetic_test']['attack_recall']>=.95 and
                   chosen['synthetic_test']['benign_quarantine_rate']<=.02 and
                   chosen['real_diagnostic']['attack_recall']>=baseline['attack_recall'] and
                   chosen['real_diagnostic']['confusion_matrix'][0][1]<baseline['confusion_matrix'][0][1])
    report={'status':'completed','models':results,'selected_on_development':selected,
            'observed_improvement_gate':bool(observed_gate),'promotion':'not_promoted',
            'reason':'Fresh independent contextual acceptance evidence is still required.' if observed_gate else
                     'Candidate fails recall/false-positive improvement checks; current detector retained.',
            'preflight':preflight,'data_manifest':manifest,
            'baseline_reference':{'metrics':baseline,'file_sha256':hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
                                  'model_versions':sorted({r['model_version'] for r in baseline_rows})},
            'limitations':manifest['limitations']+[
                'DeBERTa encoder is frozen; only a small neural head and lexical comparison models are trained.',
                'Real reviews are excluded from model fitting and threshold selection but were used to motivate the experiment.',
                'Neither URLs, labels, provenance identifiers nor synthetic variant names are model inputs.',
                'Synthetic performance cannot establish human-reviewed real-web accuracy.',
                'No application dependency, detector threshold or live handling policy is changed.']}
    (output/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


def main():
    load_dotenv()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path('artifacts/contextual_experiment'))
    parser.add_argument('--model',type=Path,default=Path(configured_path() or 'model/model_balanced'))
    parser.add_argument('--output-dir',type=Path,default=Path('models/experimental/contextual_candidate'))
    parser.add_argument('--lexical-only',action='store_true')
    args=parser.parse_args()
    result=run(args.data_dir,args.model,args.output_dir,args.lexical_only)
    print(json.dumps({k:result[k] for k in ('status','models','selected_on_development','observed_improvement_gate','promotion','reason')},indent=2))


if __name__=='__main__':
    main()
