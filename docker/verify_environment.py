#!/usr/bin/env python3
"""Verify the shared training, inference and test environment; optional GPU check."""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true', help='Also execute a small CUDA BF16 SDPA operation')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / 'src'))
    os.environ['XFORMERS_DISABLED'] = '1'
    if not args.gpu:
        # CPU verification must not allocate a GPU on a shared training host.
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        os.environ.pop('DS_ACCELERATOR', None)
    expected = {
        'torch': '2.5.1+cu121', 'torchvision': '0.20.1+cu121',
        'torchaudio': '2.5.1+cu121', 'numpy': '1.23.5',
        'scipy': '1.15.1', 'timm': '0.9.12', 'einops': '0.8.1',
        'soundfile': '0.11.0', 'av': '14.1.0', 'webdataset': '0.2.48',
    }
    assert sys.version_info[:3] == (3, 10, 16), sys.version
    for name, version in expected.items():
        actual = importlib.metadata.version(name)
        assert actual == version, (name, actual, version)
    import torch
    import torchaudio
    import torchvision
    import av
    import soundfile
    from data.webdataset_ogamedata import FeatureFileDataset, build_dataloader
    from models.sound_engine import GNSE_models
    from models.vision_streaming import DINOv2StreamingEncoder
    from models.waveform_streaming import convert_decoder_to_streaming_inplace
    from modules_2.stable_audio_tools.models import create_model_from_config
    assert 'GNSE-T2' in GNSE_models
    assert torch.version.cuda == '12.1', torch.version.cuda
    assert callable(torch.nn.functional.scaled_dot_product_attention)
    # Instantiation catches optional imports that import-only checks miss.
    vae_dir = root / 'src/modules_2/stable_audio_tools/configs/model_configs/autoencoders'
    for variant in ['causal', 'noncausal_causal']:
        config = json.loads((vae_dir / f'stable_audio_2_0_vae_gnse_ds_1600_dim_64_{variant}.json').read_text())
        vae = create_model_from_config(config)
        assert vae.latent_dim == 64 and vae.downsampling_ratio == 1600 and vae.out_channels == 2
        del vae
    training_checks = runpy.run_path(str(root / 'docker/verify_training_environment.py'))
    training = training_checks['verify_training_environment']()
    test_versions = {'pytest': '8.3.5', 'iniconfig': '2.0.0', 'pluggy': '1.5.0', 'tomli': '2.2.1'}
    for name, version in test_versions.items():
        actual = importlib.metadata.version(name)
        assert actual == version, (name, actual, version)
        importlib.import_module(name)
    result = dict(status='passed', scopes=['inference', 'training', 'test'],
                  training=training, tests=dict(status='passed', versions=test_versions),
                  python=sys.version.split()[0], packages=expected, cuda=torch.version.cuda,
                  cudnn=torch.backends.cudnn.version(), imports='passed', vae_construction='passed',
                  ffmpeg=subprocess.check_output(['ffmpeg', '-version'], text=True).splitlines()[0])
    if args.gpu:
        assert torch.cuda.is_available(), 'CUDA unavailable: supply --gpus and NVIDIA Container Toolkit'
        with torch.inference_mode():
            q = torch.randn(1, 2, 16, 64, device='cuda', dtype=torch.bfloat16)
            y = torch.nn.functional.scaled_dot_product_attention(q, q, q)
            torch.cuda.synchronize()
            assert torch.isfinite(y).all().item()
        result['gpu'] = torch.cuda.get_device_name(0)
        result['gpu_sdpa'] = 'passed'
    if not args.gpu:
        assert not torch.cuda.is_initialized(), 'CPU environment verification initialized CUDA'
    result['cuda_initialized'] = torch.cuda.is_initialized()
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
