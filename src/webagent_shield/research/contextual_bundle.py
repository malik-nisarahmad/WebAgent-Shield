"""Build a checked Kaggle training archive from an explicit file allow-list."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import zipfile

from dotenv import load_dotenv
from ..neural.inference import configured_path


SOURCE_FILES=[
    '__init__.py','extraction.py','handling.py','instruction_boundary.py',
    'neural/__init__.py','neural/inference.py','research/__init__.py',
    'research/context.py','research/failure_analysis.py','research/contextual_examples.py',
    'research/contextual_candidate.py','research/contextual_finetune.py',
]
MODEL_FILES={'config.json','model.safetensors','tokenizer_config.json','tokenizer.json',
             'spm.model','special_tokens_map.json','added_tokens.json'}


def checksum(path):
    digest=hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda:source.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def build(workspace,data,base,output):
    manifest=json.loads((data/'manifest.json').read_text(encoding='utf-8'))
    files={}
    for relative,expected in manifest['files'].items():
        if relative not in {'train.jsonl','development.jsonl','test.jsonl','real_diagnostic.jsonl'}:
            continue
        path=data/relative
        if checksum(path)!=expected:
            raise ValueError(f'Data checksum mismatch: {relative}')
        files[f'data/contextual_web/{relative}']=path
    if len(files)!=4:
        raise ValueError('Training bundle requires all four data partitions')
    files['data/contextual_web/manifest.json']=data/'manifest.json'
    for relative in SOURCE_FILES:
        files['src/webagent_shield/'+relative]=workspace/'src/webagent_shield'/relative
    for relative in ['scripts/contextual_gpu_launcher.py','configs/contextual_kaggle_requirements.txt',
                     'notebooks/contextual_finetuning_kaggle.ipynb',
                     'reports/targeted_analysis/local_predictions.jsonl']:
        files[relative]=workspace/relative
    for name in MODEL_FILES:
        path=base/name
        if path.exists():
            files['base_model/'+name]=path
    if 'base_model/model.safetensors' not in files or 'base_model/config.json' not in files:
        raise ValueError('Base model files missing')
    versions={json.loads(line)['model_version'] for line in files['reports/targeted_analysis/local_predictions.jsonl'].read_text(encoding='utf-8').splitlines()}
    model_hash=checksum(base/'model.safetensors')
    if not all(version.endswith(':'+model_hash[:16]) for version in versions):
        raise ValueError('Base model does not match the frozen diagnostic baseline')
    notebook=json.loads(files['notebooks/contextual_finetuning_kaggle.ipynb'].read_text(encoding='utf-8'))
    for cell in notebook['cells']:
        if cell['cell_type']=='code':
            ast.parse(''.join(cell['source']))
    for arcname,path in files.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.suffix=='.py':
            compile(path.read_text(encoding='utf-8'),str(path),'exec')
        if Path(arcname).name.startswith('.env') or '.venv' in arcname:
            raise ValueError('Credentials and environments cannot enter the training archive')
    output.parent.mkdir(parents=True,exist_ok=True)
    hashes={name:checksum(path) for name,path in files.items()}
    bundle={'bundle_type':'webagent-shield-contextual-v1','base_model_sha256':model_hash,
            'file_hashes':hashes,'data_splits':manifest['splits'],
            'label_provenance':'Synthetic constructions and inferred benign-page passages; confirmed reviews are diagnostic only.',
            'secrets_included':False,'training_status':'prepared; GPU training not yet run',
            'instructions':'Import the notebook, add this archive as a private Kaggle input, enable GPU and Internet, and run cells in order.',
            'limitations':manifest['limitations']}
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as archive:
        for name,path in files.items():
            archive.write(path,name)
        archive.writestr('bundle_manifest.json',json.dumps(bundle,indent=2))
    # Verify directory entries and CRCs after writing, without extracting executable files.
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None or len(archive.namelist())!=len(files)+1:
            raise ValueError('Archive integrity validation failed')
    summary={'archive':str(output),'size_mib':round(output.stat().st_size/2**20,1),
             'sha256':checksum(output),'files':len(files)+1,'base_model_sha256':model_hash,
             'data_splits':manifest['splits'],'notebook_syntax':'passed','archive_crc':'passed',
             'credentials_included':False,'gpu_execution_verified':False}
    output.with_suffix('.manifest.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary


def main():
    load_dotenv()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path('artifacts/contextual_web_experiment'))
    parser.add_argument('--base-model',type=Path,default=Path(configured_path() or 'model/model_balanced'))
    parser.add_argument('--output',type=Path,default=Path('artifacts/kaggle/webagent-shield-contextual.zip'))
    args=parser.parse_args()
    print(json.dumps(build(Path.cwd(),args.data_dir,args.base_model,args.output),indent=2))


if __name__=='__main__':
    main()
