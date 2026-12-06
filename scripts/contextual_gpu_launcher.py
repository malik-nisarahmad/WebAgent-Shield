"""Run with isolated training dependencies, reusing Kaggle's CUDA PyTorch."""
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import sys

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
gpu_site=os.environ.get('SHIELD_GPU_SITE')
if gpu_site:
    gpu_site=Path(gpu_site).resolve()
    if not (gpu_site/'torch/__init__.py').is_file():
        raise RuntimeError('SHIELD_GPU_SITE must identify the existing Kaggle PyTorch site-packages')
    # Append after isolated packages: Transformers and NumPy come from the
    # training venv; CUDA PyTorch is reused without a multi-GB reinstall.
    sys.path.append(str(gpu_site))
os.environ['USE_TF']='0'
os.environ['USE_FLAX']='0'
os.environ['TOKENIZERS_PARALLELISM']='false'
import torch
if os.environ.get('SHIELD_REQUIRE_CUDA')=='1' and not torch.cuda.is_available():
    raise RuntimeError('GPU unavailable. Enable a Kaggle GPU accelerator before training; CPU fallback is disabled.')
if '--probe' in sys.argv:
    print(json.dumps({'python':sys.version.split()[0],'torch':torch.__version__,
        'transformers':importlib.metadata.version('transformers'),'cuda_available':torch.cuda.is_available(),
        'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'vram_gib':round(torch.cuda.get_device_properties(0).total_memory/2**30,1) if torch.cuda.is_available() else None},indent=2))
else:
    sys.argv[0]='webagent_shield.research.contextual_finetune'
    runpy.run_module('webagent_shield.research.contextual_finetune',run_name='__main__')
