#!/usr/bin/env python3
"""Download matching SoundReactor EMA, VAE and DINOv2 assets.

Downloads the EMA and matching VAE from one repository by default, and writes
a portable assets.json for preprocessing and inference. Hugging Face
authentication uses your existing login or HF_TOKEN. Local repository directories
can be supplied to install an exported release without contacting the Hub.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import sys
import tempfile
from urllib.request import urlretrieve
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from runtime import PROFILES, dump

DINO_SOURCE_URL = 'https://github.com/facebookresearch/dinov2/archive/refs/heads/main.zip'
DINO_WEIGHTS_URL = 'https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_reg4_pretrain.pth'
VAE_VARIANTS = {'ogame': 'noncausal_causal', 'vggsound': 'causal'}
MODEL_FILES = ('ema.pt', 'pca.pth', 'z_stats.pt', 'profile.json')


def parser():
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    model = result.add_mutually_exclusive_group(required=True)
    model.add_argument('--model-repo', help='SoundReactor Hugging Face model repository ID')
    model.add_argument('--model-dir', type=Path, help='Local directory with the same SoundReactor repository layout')
    vae = result.add_mutually_exclusive_group()
    vae.add_argument('--vae-repo', help='Optional separate VAE repository; defaults to the model repository')
    vae.add_argument('--vae-dir', type=Path, help='Optional standalone VAE directory; defaults to model-dir/vae for local installs')
    result.add_argument('--model-revision', default='main', help='SoundReactor repository revision (default: main)')
    result.add_argument('--vae-revision', help='VAE revision; defaults to model-revision in the same repository, otherwise main')
    result.add_argument('--dataset', choices=(*PROFILES, 'both'), default='both')
    result.add_argument('--output', type=Path, required=True, help='New or empty directory; writes assets.json here')
    result.add_argument('--dino-repo', type=Path, help='Use an existing DINOv2 source directory instead of downloading')
    result.add_argument('--dino-weights', type=Path, help='Existing dinov2_vits14_reg4_pretrain.pth; requires --dino-repo')
    result.add_argument('--skip-dino', action='store_true', help='Prepare only cached-feature inference assets')
    result.add_argument('--local-files-only', action='store_true', help='Use only cached Hub files; also requires local DINO or --skip-dino')
    return result


def resolve_vae_source(args):
    """Resolve combined repositories while retaining separate VAE sources."""
    args = argparse.Namespace(**vars(args))
    if args.vae_repo is None and args.vae_dir is None:
        if args.model_repo is not None:
            args.vae_repo = args.model_repo
        else:
            args.vae_dir = args.model_dir / 'vae'
    shared_repo = args.vae_repo is not None and args.vae_repo == args.model_repo
    args.vae_prefix = 'vae/' if shared_repo else ''
    if args.vae_revision is None:
        args.vae_revision = args.model_revision if shared_repo else 'main'
    return args


def validate_args(args):
    if bool(args.dino_repo) != bool(args.dino_weights):
        raise ValueError('--dino-repo and --dino-weights must be supplied together')
    if args.skip_dino and args.dino_repo is not None:
        raise ValueError('--skip-dino cannot be combined with local DINO paths')
    if args.local_files_only and not (args.skip_dino or args.dino_repo):
        raise ValueError('--local-files-only requires local DINO paths or --skip-dino')
    for kind in ('model', 'vae'):
        folder = getattr(args, kind + '_dir')
        if folder is not None:
            if not folder.is_dir():
                raise FileNotFoundError(f'Missing {kind} repository directory: {folder}')
            if getattr(args, kind + '_revision') != 'main':
                raise ValueError(f'--{kind}-revision requires --{kind}-repo')
    if args.dino_repo is not None:
        if not (args.dino_repo / 'hubconf.py').is_file():
            raise FileNotFoundError(f'DINOv2 source requires hubconf.py: {args.dino_repo}')
        if not args.dino_weights.is_file():
            raise FileNotFoundError(f'Missing DINOv2 weights: {args.dino_weights}')


def fetch_file(args, kind, name, destination):
    """Copy a single allowed file; Hub cache symlinks are materialized as files."""
    folder = getattr(args, kind + '_dir')
    if folder is not None:
        root = folder.expanduser().resolve()
        source = (root / name).resolve()
        if not source.is_relative_to(root):
            raise ValueError(f'File escapes the local {kind} repository: {name}')
    else:
        from huggingface_hub import hf_hub_download
        source = Path(hf_hub_download(
            repo_id=getattr(args, kind + '_repo'), filename=name, repo_type='model',
            revision=getattr(args, kind + '_revision'), local_files_only=args.local_files_only))
    if not source.is_file() or source.stat().st_size == 0:
        raise FileNotFoundError(f'Missing or empty {kind} file: {name}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def validate_dataset(folder, dataset):
    profile = json.loads((folder / 'profile.json').read_text())
    expected = PROFILES[dataset]
    for key in ('schema_version', 'dataset', 'fps', 'sample_rate', 'original_duration_seconds'):
        if profile.get(key) != expected[key]:
            raise ValueError(f'Wrong {dataset} profile field: {key}')
    if profile.get('model') != expected['model']:
        raise ValueError(f'Wrong {dataset} model configuration')
    config = json.loads((folder / 'vae_config.json').read_text())
    model = config['model']
    if (config['sample_rate'], config['audio_channels'], model['latent_dim'], model['downsampling_ratio']) != (48000, 2, 64, 1600):
        raise ValueError('VAE must use stereo 48 kHz audio, 64 latent dimensions and downsampling 1600')
    if model['encoder']['config'].get('causal', False) is not (dataset == 'vggsound'):
        raise ValueError(f'Wrong VAE encoder causality for {dataset}')
    if model['decoder']['config'].get('causal') is not True:
        raise ValueError('VAE decoder must be causal')


def extract_dino_source(archive_path, destination):
    """Extract the official source ZIP without following paths or symlinks."""
    destination.mkdir()
    with ZipFile(archive_path) as archive:
        for member in archive.infolist():
            name = PurePosixPath(member.filename)
            mode = member.external_attr >> 16
            if (name.is_absolute() or '..' in name.parts or '\\' in member.filename
                    or stat.S_ISLNK(mode)):
                raise ValueError(f'Unsafe DINOv2 archive entry: {member.filename}')
        for member in archive.infolist():
            target = destination / member.filename
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, target.open('wb') as output:
                    shutil.copyfileobj(source, output)
    roots = list(destination.iterdir())
    if len(roots) != 1 or not (roots[0] / 'hubconf.py').is_file():
        raise ValueError('DINOv2 archive must contain one source directory with hubconf.py')
    return roots[0]


def copy_dino_source(source, destination):
    ignored = ('.git', '__pycache__', '.pytest_cache')
    for parent, dirs, files in os.walk(source, followlinks=False):
        dirs[:] = [name for name in dirs if name not in ignored]
        for name in dirs + files:
            if (Path(parent) / name).is_symlink():
                raise ValueError('Local DINOv2 source must not contain symlinks')
    shutil.copytree(source, destination,
                    ignore=shutil.ignore_patterns(*ignored, '*.pyc'))


def install_dino(args, staging):
    relative = Path('shared/dinov2-0')
    target = staging / relative
    target.mkdir(parents=True)
    if args.dino_repo:
        copy_dino_source(args.dino_repo, target / 'repo')
        shutil.copyfile(args.dino_weights, target / 'weights.pth')
    else:
        archive_path = target / 'source.zip'
        urlretrieve(DINO_SOURCE_URL, archive_path)
        extracted = target / 'extracted'
        source = extract_dino_source(archive_path, extracted)
        source.rename(target / 'repo')
        extracted.rmdir()
        archive_path.unlink()
        urlretrieve(DINO_WEIGHTS_URL, target / 'weights.pth')
    if not (target / 'weights.pth').is_file() or (target / 'weights.pth').stat().st_size == 0:
        raise ValueError('DINOv2 weight download is empty')
    return dict(dino_repo=str(relative / 'repo'), dino_weights=str(relative / 'weights.pth'))


def run(args):
    args = resolve_vae_source(args)
    validate_args(args)
    output = args.output.expanduser().absolute()
    if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise FileExistsError(f'Output must be a new or empty directory: {output}')
    for source in (args.model_dir, args.vae_dir, args.dino_repo):
        if source is not None and output.resolve().is_relative_to(source.expanduser().resolve()):
            raise ValueError('Output cannot be inside a source directory')
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.' + output.name + '-', dir=output.parent))
    datasets = tuple(PROFILES) if args.dataset == 'both' else (args.dataset,)
    try:
        assets = {}
        for dataset in datasets:
            folder = staging / dataset
            for name in MODEL_FILES:
                fetch_file(args, 'model', f'{dataset}/{name}', folder / name)
            variant = VAE_VARIANTS[dataset]
            fetch_file(args, 'vae', f'{args.vae_prefix}{variant}/vae.ckpt', folder / 'vae.ckpt')
            fetch_file(args, 'vae', f'{args.vae_prefix}{variant}/config.json', folder / 'vae_config.json')
            validate_dataset(folder, dataset)
            assets[dataset] = {key: f'{dataset}/{name}' for key, name in (
                ('ema', 'ema.pt'), ('pca', 'pca.pth'), ('stats', 'z_stats.pt'),
                ('vae', 'vae.ckpt'), ('vae_config', 'vae_config.json'))}
        if not args.skip_dino:
            dino = install_dino(args, staging)
            for values in assets.values():
                values.update(dino)
        sources = {}
        for kind in ('model', 'vae'):
            repo = getattr(args, kind + '_repo')
            sources[kind] = (dict(type='huggingface', repo_id=repo, revision=getattr(args, kind + '_revision'))
                             if repo else dict(type='local'))
        if args.vae_prefix:
            sources['vae']['subfolder'] = args.vae_prefix.rstrip('/')
        if not args.skip_dino:
            sources['dino'] = (dict(type='local') if args.dino_repo else
                               dict(type='download', source_url=DINO_SOURCE_URL, weights_url=DINO_WEIGHTS_URL))
        dump(staging / 'download.json', dict(schema_version=1, datasets=list(datasets), sources=sources,
                                             mode='cached_features_only' if args.skip_dino else 'online_and_cached'))
        dump(staging / 'assets.json', assets)
        if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
            raise FileExistsError(f'Output changed during installation: {output}')
        staging.replace(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print(f'Prepared {", ".join(datasets)} assets: {output / "assets.json"}', flush=True)
    return assets


if __name__ == '__main__':
    argument_parser = parser()
    try:
        run(argument_parser.parse_args())
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        argument_parser.error(str(error))
