#!/usr/bin/env python3
"""Export portable L=0 ECT checkpoint/config bundles from explicit local assets.

Source checkpoints are trusted local pickle files. Nothing is downloaded and
source files are never modified. The output contains tensor states, public
settings and relative paths; optimizer states and private training arguments
are omitted. DINO source/weights are copied by default; --skip-dino creates a
cached-feature-only bundle. No checksum distribution inventory is generated.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from runtime import PROFILES, load_assets, load_ema_state, resolve_asset_paths, validate_public_profile_checkpoint

PUBLIC_ARGUMENTS = ('ect_q', 'ect_d', 'ect_d_rate', 'ect_k', 'ect_c', 'ect_b',
                    'noise_augmentation', 'noise_aug_max')


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--source-assets', type=Path, required=True,
                        help='Local dataset-keyed asset JSON; relative paths resolve against this file')
    result.add_argument('--dataset', choices=('ogame', 'vggsound', 'both'), default='both')
    result.add_argument('--output', type=Path, required=True, help='New or empty export directory')
    result.add_argument('--skip-dino', action='store_true', help='Export cached-feature-only assets; online video requires DINO')
    result.add_argument('--include-base', action='store_true',
                        help='Also export the optional base model for training initialization; inference uses EMA only')
    return result


def load_checkpoint(path):
    import torch
    try:
        return torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    except RuntimeError as error:
        if 'mmap' not in str(error):
            raise
        return torch.load(path, map_location='cpu', weights_only=False)


def tensor_state(checkpoint, keys, label):
    import torch
    if not isinstance(checkpoint, dict):
        raise ValueError(f'{label}: expected a checkpoint dictionary')
    state = next((checkpoint[key] for key in keys if key in checkpoint), None)
    if not isinstance(state, dict) or not state:
        raise ValueError(f'{label}: expected a nonempty tensor state in {keys}')
    if not all(isinstance(key, str) and torch.is_tensor(value) for key, value in state.items()):
        raise ValueError(f'{label}: state must contain only named tensors')
    if any(value.is_floating_point() and not torch.isfinite(value).all() for value in state.values()):
        raise ValueError(f'{label}: state contains nonfinite tensors')
    if all(key.startswith('_orig_mod.') for key in state):
        state = {key.removeprefix('_orig_mod.'): value for key, value in state.items()}
    return state


def checkpoint_step(checkpoint):
    values = []
    for key in ('steps', 'global_steps', 'step'):
        if checkpoint.get(key) is None:
            continue
        value = checkpoint[key]
        if isinstance(value, bool) or not math.isfinite(float(value)) or int(value) != value or value < 0:
            raise ValueError(f'Invalid checkpoint {key}')
        values.append(int(value))
    if values and len(set(values)) != 1:
        raise ValueError(f'Conflicting step metadata: {values}')
    return values[0] if values else None


def public_arguments(checkpoint):
    saved = checkpoint.get('args', {})
    if not isinstance(saved, dict):
        saved = vars(saved)
    result = {}
    for key in PUBLIC_ARGUMENTS:
        value = saved.get(key)
        if value is None:
            continue
        if not isinstance(value, (bool, int, float)) or not math.isfinite(value):
            raise ValueError(f'Public argument {key} must be a finite number or boolean')
        result[key] = value
    return result


def validate_transform_pair(paths, profile):
    import torch
    pca, stats = load_checkpoint(paths['pca']), load_checkpoint(paths['stats'])
    mean, components = torch.as_tensor(pca['mean']), torch.as_tensor(pca['components'])
    z_mean, z_std = torch.as_tensor(stats['z_mean']), torch.as_tensor(stats['z_std'])
    dimension = profile['model']['args']['video_embed_dim']
    if mean.shape != (384,) or components.shape != (dimension, 384):
        raise ValueError('PCA shape does not match the selected published profile')
    if z_mean.shape != (64,) or z_std.shape != (64,) or not torch.all(z_std > 0):
        raise ValueError('Invalid 64-dimensional latent statistics')
    if not all(torch.isfinite(value).all() for value in (mean, components, z_mean, z_std)):
        raise ValueError('PCA/statistics must be finite')


def validate_vae_config(path, dataset):
    config = json.loads(Path(path).read_text())
    model = config['model']
    if (config['sample_rate'], config['audio_channels'], model['latent_dim'], model['downsampling_ratio']) != (48000, 2, 64, 1600):
        raise ValueError('VAE must use stereo48kHz, latent64 and downsampling1600')
    expected_causal = dataset == 'vggsound'
    if bool(model['encoder']['config'].get('causal')) != expected_causal or not model['decoder']['config'].get('causal'):
        raise ValueError('VAE causality does not match the selected dataset profile')


def validate_ema_profile(checkpoint, dataset):
    """Require a complete EMA state for the selected public architecture."""
    from models.sound_engine import GNSE_models
    profile = PROFILES[dataset]['model']
    model = GNSE_models[profile['name']](**profile['args'])
    load_ema_state(model, checkpoint)


def validate_dino_source(repo, output):
    repo = Path(repo).resolve()
    if output.is_relative_to(repo):
        raise ValueError('Output cannot be inside the DINO source directory')
    for parent, dirs, files in os.walk(repo, followlinks=False):
        dirs[:] = [name for name in dirs if name not in ('.git', '__pycache__', '.pytest_cache')]
        for name in dirs + files:
            if (Path(parent) / name).is_symlink():
                raise ValueError('DINO source must not contain symlinks; provide a self-contained source checkout')
    if not (repo / 'hubconf.py').is_file():
        raise ValueError('DINO source requires hubconf.py')


def export(args):
    import torch
    torch.set_num_threads(4)
    datasets = ('ogame', 'vggsound') if args.dataset == 'both' else (args.dataset,)
    output = args.output.expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f'Output must be new or empty: {output}')
    document = json.loads(args.source_assets.read_text())
    sources = {}
    for dataset in datasets:
        if dataset not in document:
            raise ValueError(f'Source asset JSON requires a {dataset!r} section')
        sources[dataset] = resolve_asset_paths(dataset, load_assets(args.source_assets, dataset), load_vision=not args.skip_dino)
        if args.include_base and not Path(sources[dataset].get('model', '')).is_file():
            raise FileNotFoundError('--include-base requires a model checkpoint in the source assets')
        validate_transform_pair(sources[dataset], PROFILES[dataset])
        validate_vae_config(sources[dataset]['vae_config'], dataset)
        if not args.skip_dino:
            validate_dino_source(sources[dataset]['dino_repo'], output)
    output.mkdir(parents=True, exist_ok=True)
    assets, records, copied_dino = {}, {}, {}
    for dataset in datasets:
        paths = sources[dataset]
        folder = output / dataset
        folder.mkdir()
        ema = load_checkpoint(paths['ema'])
        validate_public_profile_checkpoint(ema, 'EMA checkpoint')
        ema_state = tensor_state(ema, ('ema_model',), 'EMA')
        validate_ema_profile(dict(ema_model=ema_state), dataset)
        step = checkpoint_step(ema)
        if args.include_base:
            model = load_checkpoint(paths['model'])
            validate_public_profile_checkpoint(model, 'Model checkpoint')
            model_state = tensor_state(model, ('model', 'module', 'state_dict'), 'Model')
            for key, value in ema_state.items():
                if key not in model_state or model_state[key].shape != value.shape:
                    raise ValueError(f'EMA/base tensor mismatch: {key}')
            model_step = checkpoint_step(model)
            if model_step is not None and step is not None and model_step != step:
                raise ValueError(f'Base/EMA step mismatch: {model_step} versus {step}')
            step = step if step is not None else model_step
        public_args = public_arguments(ema)
        common = dict(profile=dataset, steps=step, video_lookahead_frames=0)
        if args.include_base:
            torch.save(dict(model=model_state, **common), folder / 'model.pt')
            del model, model_state
        torch.save(dict(ema_model=ema_state, args=public_args, **common), folder / 'ema.pt')
        del ema, ema_state
        vae = load_checkpoint(paths['vae'])
        vae_state = tensor_state(vae, ('state_dict',), 'VAE')
        torch.save(dict(state_dict=vae_state), folder / 'vae.ckpt')
        del vae, vae_state
        for key, name in (('pca', 'pca.pth'), ('stats', 'z_stats.pt'), ('vae_config', 'vae_config.json')):
            shutil.copyfile(paths[key], folder / name)
        profile = copy.deepcopy(PROFILES[dataset])
        profile['vae_config'] = 'vae_config.json'
        (folder / 'profile.json').write_text(json.dumps(profile, indent=2) + '\n')
        exported = {key: f'{dataset}/{name}' for key, name in (
            ('ema', 'ema.pt'), ('vae', 'vae.ckpt'),
            ('pca', 'pca.pth'), ('stats', 'z_stats.pt'), ('vae_config', 'vae_config.json'))}
        if args.include_base:
            exported['model'] = f'{dataset}/model.pt'
        if not args.skip_dino:
            pair = (paths['dino_repo'], paths['dino_weights'])
            if pair not in copied_dino:
                relative = f'shared/dinov2-{len(copied_dino)}'
                destination = output / relative
                destination.mkdir(parents=True)
                shutil.copytree(paths['dino_repo'], destination / 'repo',
                                ignore=shutil.ignore_patterns('.git', '__pycache__', '*.pyc', '.pytest_cache'))
                shutil.copyfile(paths['dino_weights'], destination / 'weights.pth')
                copied_dino[pair] = (relative + '/repo', relative + '/weights.pth')
            exported['dino_repo'], exported['dino_weights'] = copied_dino[pair]
        assets[dataset] = exported
        records[dataset] = dict(profile=f'{dataset}/profile.json', steps=step,
                                video_lookahead_frames=0, public_training_arguments=public_args,
                                original_duration_seconds=profile['original_duration_seconds'],
                                video_embed_dim=profile['model']['args']['video_embed_dim'],
                                dino_included=not args.skip_dino)
        print(f'Exported {dataset}: step={step}, DINO={not args.skip_dino}', flush=True)
    (output / 'assets.json').write_text(json.dumps(assets, indent=2) + '\n')
    files = [dict(name=str(path.relative_to(output)), bytes=path.stat().st_size)
             for path in sorted(output.rglob('*')) if path.is_file()]
    manifest = dict(schema_version=1, datasets=records, files=files,
                    mode='cached_features_only' if args.skip_dino else 'online_and_cached',
                    contents='Tensor checkpoints and public configuration only; no optimizer states or private training arguments',
                    source_assets_modified=False)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


if __name__ == '__main__':
    export(parser().parse_args())
