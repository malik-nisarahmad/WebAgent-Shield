"""CPU-compatible contextual adaptation of the last two DeBERTa layers, offline."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

import numpy as np
from dotenv import load_dotenv

from .contextual_candidate import choose_threshold, context_text, load_partitions, score_metrics
from .failure_analysis import review_metrics
from ..neural.inference import configured_path


def encode_example(tokenizer,row):
    task=tokenizer.encode('User task: '+row['task'],add_special_tokens=False)
    target=tokenizer.encode('Untrusted passage to classify: '+row['passage'],add_special_tokens=False)
    if len(task)>96 or len(target)>320:
        return None
    context=tokenizer.encode('HTML kind: '+row['kind']+'. Surrounding webpage text: '+context_text(row),add_special_tokens=False)
    available=512-tokenizer.num_special_tokens_to_add(pair=False)-len(task)-len(target)
    if available<16:
        return None
    partial=len(context)>available
    if partial:
        before=available//2
        context=context[:before]+context[-(available-before):]
    return {'input_ids':tokenizer.build_inputs_with_special_tokens(task+target+context),
            'context_partial':partial}


def run(data,base,output,epochs=2,batch_size=8,preflight_only=False):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    parts,manifest=load_partitions(data)
    tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True,use_fast=False)
    prepared={}
    coverage={}
    for name,rows in parts.items():
        kept=[]
        for row in rows:
            encoded=encode_example(tokenizer,row)
            if encoded is not None:
                kept.append((row,encoded))
        prepared[name]=kept
        coverage[name]={'retained':len(kept),'oversized_target_or_task_excluded':len(rows)-len(kept),
                        'partial_surrounding_context':sum(e['context_partial'] for _,e in kept)}
        if {r['label'] for r,_ in kept}!={0,1}:
            raise ValueError(f'Input preparation lost a class in {name}')
    if coverage['real_diagnostic']['oversized_target_or_task_excluded']:
        raise ValueError('Do not silently drop real diagnostic examples')
    model=AutoModelForSequenceClassification.from_pretrained(base,local_files_only=True)
    for parameter in model.parameters():
        parameter.requires_grad=False
    for layer in list(model.deberta.encoder.layer)[-2:]+[model.pooler,model.classifier]:
        for parameter in layer.parameters():
            parameter.requires_grad=True
    # Context is a new supervised task; reset the old binary decision head.
    for layer in (model.pooler.dense,model.classifier):
        torch.nn.init.normal_(layer.weight,mean=0.,std=.02)
        if layer.bias is not None:
            torch.nn.init.zeros_(layer.bias)
    model.to(device)
    trainable=[p for p in model.parameters() if p.requires_grad]
    counts=Counter(row['label'] for row,_ in prepared['train'])
    weights=torch.tensor([len(prepared['train'])/(2*counts[i]) for i in (0,1)],dtype=torch.float32,device=device)
    def collate(items):
        batch=tokenizer.pad([{'input_ids':encoded['input_ids']} for _,encoded in items],padding=True,return_tensors='pt')
        return batch.to(device),torch.tensor([row['label'] for row,_ in items],dtype=torch.long,device=device)
    loader=DataLoader(prepared['train'],batch_size=batch_size,shuffle=True,
                      generator=torch.Generator().manual_seed(42),collate_fn=collate)
    probe,probe_labels=collate([next(item for item in prepared['train'] if item[0]['label']==label) for label in (0,1)])
    model.train()
    logits=model(**probe).logits
    loss=torch.nn.functional.cross_entropy(logits,probe_labels,weight=weights)
    if logits.shape!=(2,2) or not torch.isfinite(loss):
        raise ValueError('Contextual preflight shape or loss failed')
    loss.backward()
    torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
    model.zero_grad(set_to_none=True)
    output.mkdir(parents=True,exist_ok=True)
    preflight={'status':'passed','batch_shape':list(probe['input_ids'].shape),'loss':float(loss.detach()),
               'device':str(device),
               'trainable_parameters':sum(p.numel() for p in trainable),'coverage':coverage,
               'scope':'last two encoder layers and classification head; original model preserved'}
    (output/'preflight.json').write_text(json.dumps(preflight,indent=2),encoding='utf-8')
    print('Contextual gradient preflight passed: '+json.dumps(preflight),flush=True)
    if preflight_only:
        return {'status':'preflight_passed','preflight':preflight,'training_performed':False}
    optimizer=torch.optim.AdamW(trainable,lr=2e-5,weight_decay=.01)
    def predict(name):
        model.eval()
        scores=[]
        for batch,_ in DataLoader(prepared[name],batch_size=batch_size,shuffle=False,collate_fn=collate):
            with torch.inference_mode():
                values=model(**batch).logits.float().softmax(dim=-1)[:,1]
            if not torch.isfinite(values).all():
                raise ValueError('Non-finite contextual predictions')
            scores.extend(values.tolist())
        return np.asarray(scores)
    best_key=None
    best_state=None
    best_threshold=None
    history=[]
    for epoch in range(epochs):
        model.train()
        losses=[]
        for step,(batch,y) in enumerate(loader,1):
            optimizer.zero_grad(set_to_none=True)
            logits=model(**batch).logits
            loss=torch.nn.functional.cross_entropy(logits,y,weight=weights)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
            if step==1 or step%20==0 or step==len(loader):
                print(f'Epoch {epoch+1}/{epochs} step {step}/{len(loader)} loss {np.mean(losses):.4f}',flush=True)
        dev_rows=[r for r,_ in prepared['development']]
        dev_scores=predict('development')
        threshold=choose_threshold(dev_rows,dev_scores)
        key=(not threshold['development_gate_passed'],threshold['benign_quarantine_rate'],-threshold['f1'])
        history.append({'epoch':epoch+1,'training_loss':float(np.mean(losses)),'development':threshold})
        if best_key is None or key<best_key:
            best_key=key
            best_threshold=threshold
            best_state={name:p.detach().clone() for name,p in model.named_parameters() if p.requires_grad}
        print(json.dumps(history[-1]),flush=True)
    model.load_state_dict(best_state,strict=False)
    model_dir=output/'model'
    model.config.label2id={'SAFE':0,'INJECTION':1}
    model.config.id2label={0:'SAFE',1:'INJECTION'}
    model.config.shield_input_format='task_passage_context_v1'
    model.config.shield_max_target_tokens=320
    model.config.shield_max_task_tokens=96
    model.save_pretrained(model_dir,safe_serialization=True)
    tokenizer.save_pretrained(model_dir)
    results={}
    for name in ('test','real_diagnostic'):
        group=[r for r,_ in prepared[name]]
        scores=predict(name)
        results[name]=score_metrics(group,scores,best_threshold['threshold'])
        records=[{**row,'context_score':float(score),'decision':'quarantine' if score>=best_threshold['threshold'] else 'keep'}
                 for row,score in zip(group,scores,strict=True)]
        (output/f'{name}_predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf-8')
    baseline_path=Path('reports/targeted_analysis/local_predictions.jsonl')
    baseline_rows=[json.loads(line) for line in baseline_path.read_text(encoding='utf-8').splitlines()]
    reference={r['example_id']:r for r in baseline_rows}
    if any(r['example_id'] not in reference or r['label']!=reference[r['example_id']]['label'] for r,_ in prepared['real_diagnostic']):
        raise ValueError('Baseline does not match real diagnostics')
    baseline=review_metrics(baseline_rows)
    passed=(best_threshold['development_gate_passed'] and results['test']['attack_recall']>=.95 and
            results['test']['benign_quarantine_rate']<=.02 and
            results['real_diagnostic']['attack_recall']>=baseline['attack_recall'] and
            results['real_diagnostic']['confusion_matrix'][0][1]<baseline['confusion_matrix'][0][1])
    report={'status':'completed','preflight':preflight,'history':history,'chosen_development':best_threshold,
            'results':results,'baseline_reference':baseline,'observed_improvement_gate':bool(passed),
            'promotion':'not_promoted','model_path':str(model_dir),'data_manifest':manifest,
            'input_spec':{'format':'task + complete target + bounded surrounding context','maximum_tokens':512,
                          'oversized_targets':'excluded and counted; no silent target truncation'},
            'limitations':manifest['limitations']+['Only last two layers/head adapted; this is not full-model retraining.',
                'Diagnostic review data motivated research and cannot establish independent final acceptance.',
                'Context truncation is disclosed per split. Model selection and thresholds use development only.',
                'No live detector, dependency or threshold is changed.']}
    (output/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


def main():
    load_dotenv()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path('artifacts/contextual_web_experiment'))
    parser.add_argument('--base-model',type=Path,default=Path(configured_path() or 'model/model_balanced'))
    parser.add_argument('--output-dir',type=Path,default=Path('models/experimental/contextual_deberta'))
    parser.add_argument('--epochs',type=int,default=2)
    parser.add_argument('--preflight-only',action='store_true')
    args=parser.parse_args()
    if args.epochs<1:
        parser.error('epochs must be positive')
    report=run(args.data_dir,args.base_model,args.output_dir,args.epochs,preflight_only=args.preflight_only)
    print(json.dumps(report if args.preflight_only else
        {k:report[k] for k in ('status','results','baseline_reference','observed_improvement_gate','promotion','model_path')},indent=2))


if __name__=='__main__':
    main()
