#!/usr/bin/env python3
"""Training checks used by the shared environment verifier; no data or CLAP."""
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys


def verify_training_environment():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / 'src'))
    os.environ['XFORMERS_DISABLED'] = '1'
    os.environ.setdefault('WANDB_MODE', 'disabled')
    expected = {
        'accelerate': '1.3.0', 'deepspeed': '0.14.5', 'webdataset': '0.2.48',
        'pandas': '2.0.2', 'h5py': '3.12.1', 'pydantic': '1.10.13',
        'transformers': '4.48.3', 'tokenizers': '0.21.0', 'regex': '2024.11.6',
    }
    for package, version in expected.items():
        actual = importlib.metadata.version(package)
        assert actual == version, (package, actual, version)
    modules = ['accelerate', 'deepspeed', 'webdataset', 'pandas', 'h5py', 'transformers',
               'data.webdataset_ogamedata', 'train_diffusion', 'train_ect']
    for module in modules:
        importlib.import_module(module)
    # Exercise the integration path that a version/import-only check cannot cover.
    from accelerate.utils import DeepSpeedPlugin
    plugin = DeepSpeedPlugin(hf_ds_config={
        'zero_optimization': {'stage': 2},
        'train_micro_batch_size_per_gpu': 1,
        'gradient_accumulation_steps': 1,
    })
    plugin.set_deepspeed_weakref()
    assert plugin.dschf is not None
    assert 'laion_clap' not in sys.modules, 'Core training unexpectedly imported optional CLAP metrics'
    assert 'flash_attn' not in sys.modules, 'Core training unexpectedly imported FlashAttention'
    return dict(status='passed', versions=expected, imports=modules,
                deepspeed_transformers_integration=True, optional_metrics_imported=False)


if __name__ == '__main__':
    print(json.dumps(verify_training_environment(), indent=2))
