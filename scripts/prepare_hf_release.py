#!/usr/bin/env python3
"""Prepare one Hugging Face repository containing SoundReactor and its VAEs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import tempfile

import prepare_assets

ROOT = Path(__file__).resolve().parents[1]
VAE_VARIANTS = {'ogame': 'noncausal_causal', 'vggsound': 'causal'}


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--source-assets', type=Path, required=True)
    result.add_argument('--output', type=Path, required=True, help='New or empty directory; nothing is uploaded')
    result.add_argument('--model-repo', help='Optional Hugging Face organization/model repository ID')
    for name in ('model', 'vae'):
        result.add_argument(f'--{name}-license-id', help='Confirmed license identifier for model-card metadata')
        result.add_argument(f'--{name}-license-file', type=Path, help='Confirmed license text to include as LICENSE')
    return result


def validate_metadata(args):
    if args.model_repo is not None and not re.fullmatch(r'[\w.-]+/[\w.-]+', args.model_repo, flags=re.ASCII):
        raise ValueError('--model-repo must have the form organization/repository')
    for name in ('model', 'vae'):
        identifier = getattr(args, name + '_license_id')
        file = getattr(args, name + '_license_file')
        if bool(identifier) != bool(file):
            raise ValueError(f'--{name}-license-id and --{name}-license-file must be supplied together')
        if file is not None and not file.is_file():
            raise FileNotFoundError(file)


def write_card(args, kind, destination):
    template = ROOT / 'huggingface' / kind / 'README.md'
    text = template.read_text()
    text = text.replace('ORG/SoundReactor', args.model_repo or 'ORG/SoundReactor')
    prefix = 'model' if kind == 'soundreactor' else 'vae'
    identifier = getattr(args, prefix + '_license_id')
    license_file = getattr(args, prefix + '_license_file')
    if identifier:
        text = text.replace('---\n', '---\nlicense: ' + json.dumps(identifier) + '\n', 1)
        shutil.copyfile(license_file, destination / 'LICENSE')
        if args.model_repo:
            text = re.sub(r'\n<!-- Maintainer:.*?-->\n?', '\n', text, flags=re.DOTALL)
    (destination / 'README.md').write_text(text)


def export(args):
    validate_metadata(args)
    output = args.output.expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f'Output must be new or empty: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.hf-release-', dir=output.parent) as temporary:
        stage = Path(temporary)
        bundle = stage / 'bundle'
        prepare_assets.export(argparse.Namespace(
            source_assets=args.source_assets, output=bundle, dataset='both',
            skip_dino=True, include_base=False))
        release = stage / 'release'
        model_repo = release / 'soundreactor'
        vae_repo = model_repo / 'vae'
        vae_repo.mkdir(parents=True)
        for dataset, variant in VAE_VARIANTS.items():
            source = bundle / dataset
            model_target, vae_target = model_repo / dataset, vae_repo / variant
            model_target.mkdir()
            vae_target.mkdir()
            for name in ('ema.pt', 'pca.pth', 'z_stats.pt'):
                shutil.move(str(source / name), model_target / name)
            profile = json.loads((source / 'profile.json').read_text())
            # The downloader resolves each variant under vae/ into local assets.
            profile.pop('vae_config')
            profile['vae_variant'] = variant
            (model_target / 'profile.json').write_text(json.dumps(profile, indent=2) + '\n')
            shutil.move(str(source / 'vae.ckpt'), vae_target / 'vae.ckpt')
            shutil.move(str(source / 'vae_config.json'), vae_target / 'config.json')
        write_card(args, 'soundreactor', model_repo)
        write_card(args, 'vae', vae_repo)
        pending = [] if args.model_repo else ['model_repo']
        for name in ('model', 'vae'):
            if not getattr(args, name + '_license_id'):
                pending.append(name + '_license')
        report = dict(
            schema_version=1, layout='combined',
            repositories={'soundreactor': args.model_repo, 'vae': args.model_repo},
            datasets=list(VAE_VARIANTS), checkpoint_source='ema',
            pending_publication_metadata=pending,
            files=[{'name': str(path.relative_to(release)), 'bytes': path.stat().st_size}
                   for path in sorted(release.rglob('*')) if path.is_file()],
        )
        (release / 'release.json').write_text(json.dumps(report, indent=2) + '\n')
        # Check again before publishing the prepared local directory.
        if output.exists():
            output.rmdir()
        release.rename(output)
    print(f'Prepared {output / "soundreactor"}, including vae/; no files uploaded.', flush=True)
    return report


if __name__ == '__main__':
    argument_parser = parser()
    try:
        export(argument_parser.parse_args())
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        argument_parser.error(str(error))
