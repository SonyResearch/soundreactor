#!/usr/bin/env python3
"""Generate audio from a video or cached features.

Generation runs once per sample/NFE without speed measurement. With --video,
add --measure-speed for automatic warmup, repeated timing and stage breakdowns.
Cached features support ordinary DataLoader files and WebDataset tar shards.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import benchmark

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from runtime import (FPS, PROFILES, ROOT, SR, dump, load_assets,
                     load_runtime, positive_int, reset_seed, resolve_context_mode)


def parser():
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    result.add_argument('--dataset', choices=PROFILES, required=True)
    source = result.add_mutually_exclusive_group(required=True)
    source.add_argument('--video', type=Path, help='Input video for frame-by-frame audio generation')
    source.add_argument('--manifest', type=Path, help='Packed preprocessing manifest.json for cached features')
    result.add_argument('--data-backend', choices=('files', 'webdataset'),
                        help='Required with --manifest: files = ordinary DataLoader; webdataset = tar shards')
    result.add_argument('--csv', type=Path, help='Optional subset CSV with video_folder; defaults to manifest train_csv')
    result.add_argument('--sample-id', help='Select exactly one id, within the CSV selection')
    result.add_argument('--duration', type=benchmark.positive_seconds, default=8.,
                        help='Seconds (default: 8); videos round to 30 FPS, cached features require frame alignment')
    result.add_argument('--start-seconds', type=float, default=0., help='Deterministic crop; no padding')
    result.add_argument('--nfe', type=int, nargs='+', choices=(1, 2, 4), default=[4],
                        help='Head evaluations per audio latent (default: 4); accepts multiple values')
    result.add_argument('--context-mode', choices=('none', 'swa', 'pi', 'ntk'),
                        help='Default: ntk above 8 seconds of effective duration, none otherwise')
    result.add_argument('--measure-speed', action='store_true', help='Measure video inference speed with automatic warmup')
    result.add_argument('--mode', choices=('e2e', 'breakdown', 'both'),
                        help='With --measure-speed: timing mode (default: both)')
    result.add_argument('--warmup', type=positive_int,
                        help='With --measure-speed: full-clip warmups per mode/NFE (default: 1; at least 1)')
    result.add_argument('--repeats', type=positive_int,
                        help='With --measure-speed: measured repeats per mode/NFE (default: 3)')
    result.add_argument('--num-workers', type=int, default=0)
    result.add_argument('--limit', type=positive_int, help='Maximum samples; each sample uses an order-independent seed')
    result.add_argument('--seed', type=int, default=5031)
    result.add_argument('--gpu', type=int, default=0, help='Visible nvidia-smi index (default: 0)')
    result.add_argument('--assets', type=Path, required=True, help='Explicit JSON asset paths; DINO assets required only with --video')
    result.add_argument('--decoder-cuda-graph', action=argparse.BooleanOptionalAction, default=True)
    result.add_argument('--output', type=Path, required=True, help='New or empty directory for WAV, normalized latents and provenance')
    return result


def validate_args(args):
    if args.measure_speed and args.video is None:
        raise ValueError('--measure-speed requires --video; cached features do not measure the online pipeline')
    if not args.measure_speed:
        for name in ('mode', 'warmup', 'repeats'):
            if getattr(args, name) is not None:
                raise ValueError(f'--{name} requires --measure-speed')
    if args.video is not None:
        for name in ('data_backend', 'csv', 'sample_id', 'limit'):
            if getattr(args, name) is not None:
                raise ValueError(f'--{name.replace("_", "-")} requires --manifest')
        if args.num_workers != 0:
            raise ValueError('--num-workers is only used with --manifest')
    elif args.data_backend is None:
        raise ValueError('--data-backend is required with --manifest')


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def frame_count(seconds, label, *, zero=False):
    frames = seconds * FPS
    if not math.isfinite(frames) or frames < (0 if zero else 1) or not math.isclose(frames, round(frames), abs_tol=1e-6):
        raise ValueError(f'{label} must contain a {"nonnegative" if zero else "positive"} integer number of {FPS} FPS frames')
    return round(frames)


def validate_manifest(args):
    manifest = json.loads(args.manifest.read_text())
    profile = PROFILES[args.dataset]
    expected = dict(schema_version=1, dataset=args.dataset, fps=FPS, sample_rate=SR,
                    video_embed_dim=profile['model']['args']['video_embed_dim'], audio_embed_dim=64, audio_normalized=False)
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f'Manifest {key}={manifest.get(key)!r}; expected {value!r}')
    if args.data_backend not in manifest.get('formats', ['webdataset']):
        raise ValueError(f'Manifest does not contain the {args.data_backend} format; repack using --format both')
    if manifest.get('transform_mode') != 'reused':
        raise ValueError('Released checkpoints require reused PCA/stats, not newly fitted transforms')
    frames = frame_count(args.duration, '--duration')
    start = frame_count(args.start_seconds, '--start-seconds', zero=True)
    if start + frames > manifest['frames']:
        raise ValueError('Requested crop exceeds cached feature duration; re-extract a longer source, without padding')
    if args.num_workers < 0:
        raise ValueError('--num-workers must be nonnegative')
    ids = [row['id'] for row in manifest['samples']]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Manifest must contain unique, nonempty sample ids')
    if args.sample_id and args.sample_id not in ids:
        raise ValueError('--sample-id is absent from the manifest')
    return manifest, frames


def validate_transforms(manifest, asset_paths):
    hashes = {}
    for kind, asset in (('pca', 'pca'), ('z_stats', 'stats')):
        expected = manifest.get('source_' + kind + '_sha256')
        actual = file_hash(asset_paths[asset])
        if expected != actual:
            raise ValueError(f'Cached {kind} differs from the checkpoint runtime asset; re-pack with matching transforms')
        hashes[kind] = actual
    return hashes


def sample_seed(seed, sample_id):
    return (seed + int.from_bytes(hashlib.sha256(sample_id.encode()).digest()[:4], 'little')) % (2**32)


def output_stem(sample_id, nfe):
    label = re.sub(r'[^A-Za-z0-9_.-]', '_', sample_id)[:100].strip('.') or 'sample'
    return f'{label}_{hashlib.sha256(sample_id.encode()).hexdigest()[:12]}_nfe{nfe}'


def tensor_hash(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def make_loader(args, manifest):
    sys.path.insert(0, str(ROOT / 'src'))
    from data.webdataset_ogamedata import build_dataloader, read_filter
    csv_path = args.csv or args.manifest.parent / manifest['train_csv']
    if args.sample_id:
        if args.sample_id not in read_filter(csv_path):
            raise ValueError('--sample-id is absent from the selected CSV')
        csv_path = args.output / 'selected.csv'
        with csv_path.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=['video_folder'])
            writer.writeheader()
            writer.writerow(dict(video_folder=args.sample_id + '.mp4'))
    loader, _, total = build_dataloader(
        shard_pattern=manifest['shard_pattern'], shard_dir=args.manifest.parent / manifest['shard_dir'],
        csv_path=csv_path, batch_size=1, num_workers=args.num_workers, pin_memory=True,
        persistent_workers=False, shuffle_size=1, start_time=args.start_seconds,
        duration=args.duration, video_fps=FPS, drop_last=False, n_epochs=1,
        data=manifest['data'], video_embed_dim=PROFILES[args.dataset]['model']['args']['video_embed_dim'],
        backend=args.data_backend, manifest_path=args.manifest,
    )
    return loader, total


def generate(model, video, options, nfe, context_mode, decoder_cuda_graph):
    """The same cached-feature sampler and causal VAE path for either loader."""
    import torch
    from models.waveform_streaming import OnlineCausalWaveformDecoder
    device = options['device']
    dtype = next(model.parameters()).dtype
    cond = video.to(device=device, dtype=dtype)
    sampling = {key: options[key] for key in ('vision_aggregation', 'audio_pretraining', 'trans_cfg_scale',
                 'diff_cfg_scale', 'cfg_schedule', 'temperature', 'inference_noise', 'sigma_min',
                 'sigma_max', 'rho', 'S_churn', 'S_min', 'S_max', 'S_noise')}
    with torch.inference_mode(), torch.autocast(device.type, dtype=dtype):
        latents = model.offline_sample_tokens_condition_merge_pca(
            cond, max_new_tokens=2 * cond.shape[1] - 1,
            context_mode='sliding' if context_mode == 'swa' else context_mode,
            num_steps=nfe, **sampling)
        if not torch.isfinite(latents).all():
            raise FloatingPointError('Non-finite generated audio latents')
        decoder = OnlineCausalWaveformDecoder(
            stage1_model=options['stage1_model'], z_mean=options['z_mean'], z_std=options['z_std'],
            batch_size=1, total_T=cond.shape[1], device=device, dtype_latents=dtype,
            use_cuda_graph=decoder_cuda_graph)
        try:
            for frame in range(latents.shape[1]):
                decoder.push_token(latents[:, frame])
            waveform = decoder.audio.clone()
        finally:
            decoder.finalize()
        if waveform.shape != (1, 2, cond.shape[1] * (SR // FPS)) or not torch.isfinite(waveform).all():
            raise FloatingPointError('Invalid generated waveform')
    return latents, waveform


def run_video(args):
    """Generate one waveform per NFE without timing or benchmark warmups."""
    info = benchmark.resolve_input(args)
    context_mode = resolve_context_mode(args.context_mode, num_frames=info['frames'])
    assets = load_assets(args.assets, args.dataset)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f'Output directory must be empty: {args.output}')
    args.output.mkdir(parents=True, exist_ok=True)
    frames_array = benchmark.decode_input(info, measure_latency=False)
    dump(args.output / 'input.json', info)
    model, dino, options, environment = load_runtime(args.dataset, args.gpu, assets=assets)
    import numpy as np
    import soundfile as sf
    import torch
    frames = torch.from_numpy(frames_array)
    options.update(context_mode=context_mode, original_duration_seconds=8., video_fps=float(FPS),
                   measure_latency=False, latency_mode=None, decoder_use_cuda_graph=args.decoder_cuda_graph)
    environment.update(entrypoint='video inference', measure_speed=False,
                       duration_seconds=info['duration_seconds'], start_seconds=info['start_seconds'],
                       context_mode=context_mode,
                       extension_factor=max(1., info['duration_seconds'] / 8) if context_mode in ('pi', 'ntk') else 1.,
                       decoder_cuda_graph=args.decoder_cuda_graph, seed=args.seed)
    dump(args.output / 'environment.json', environment)
    media = args.output / 'audio'
    media.mkdir()
    records = []
    expected_samples = info['frames'] * (SR // FPS)
    with torch.inference_mode():
        for nfe in dict.fromkeys(args.nfe):
            reset_seed(args.seed, torch, np)
            latents, waveform = model.online_sample_tokens_from_video(frames, dino, num_steps=nfe, **options)
            if latents.shape != (1, info['frames'], 64) or not torch.isfinite(latents).all():
                raise FloatingPointError('Invalid generated audio latents')
            if waveform.shape != (1, 2, expected_samples) or not torch.isfinite(waveform).all():
                raise FloatingPointError('Invalid generated waveform')
            latents = latents.float().cpu()
            waveform = waveform[0].float().cpu().T.contiguous()
            stem = f'nfe{nfe}'
            sf.write(media / (stem + '.wav'), waveform.numpy(), SR, subtype='FLOAT')
            torch.save(latents, media / (stem + '.latents.pt'))
            record = dict(sample_id=info['sample_id'], dataset=args.dataset, nfe=nfe, seed=args.seed,
                          frames=info['frames'], sample_rate=SR, output_samples=len(waveform),
                          audio=f'audio/{stem}.wav', latents=f'audio/{stem}.latents.pt', finite=True)
            records.append(record)
            dump(args.output / 'outputs.json', records)
            print(f'SAVED {args.dataset} NFE={nfe}: {media / (stem + ".wav")}', flush=True)
    return records


def run_cached(args):
    manifest, frames = validate_manifest(args)
    context_mode = resolve_context_mode(args.context_mode, num_frames=frames)
    assets = load_assets(args.assets, args.dataset)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f'Output directory must be empty: {args.output}')
    args.output.mkdir(parents=True, exist_ok=True)
    loader, total = make_loader(args, manifest)
    model, dino, options, environment = load_runtime(args.dataset, args.gpu, assets=assets, load_vision=False)
    assert dino is None
    transforms = validate_transforms(manifest, environment['paths'])
    import numpy as np
    import soundfile as sf
    import torch
    nfe_values = list(dict.fromkeys(args.nfe))
    environment.update(entrypoint='cached-feature inference', data_backend=args.data_backend,
                       cudnn_benchmark=torch.backends.cudnn.benchmark,
                       cudnn_deterministic=torch.backends.cudnn.deterministic,
                       input_manifest=str(args.manifest.resolve()), input_manifest_sha256=file_hash(args.manifest),
                       transform_sha256=transforms, selected_samples=total, duration_seconds=args.duration,
                       start_seconds=args.start_seconds, context_mode=context_mode,
                       extension_factor=max(1., frames / FPS / 8) if context_mode in ('pi', 'ntk') else 1.,
                       decoder_cuda_graph=args.decoder_cuda_graph, measure_speed=False,
                       batch_size=1, sample_seed_policy='base seed + first 32 bits of SHA256(sample id), independent of loader order')
    dump(args.output / 'environment.json', environment)
    records = []
    seen = set()
    for index, batch in enumerate(loader):
        if args.limit and index >= args.limit:
            break
        sample_id = batch['sample_id'][0]
        if sample_id in seen:
            raise ValueError(f'Loader repeated sample {sample_id}')
        seen.add(sample_id)
        video = batch['video_feature']
        if video.shape[1] != frames:
            raise ValueError('Loader emitted an unexpected frame count')
        seed = sample_seed(args.seed, sample_id)
        for nfe in nfe_values:
            reset_seed(seed, torch, np)
            latents, waveform = generate(model, video, options, nfe, context_mode, args.decoder_cuda_graph)
            latents = latents.float().cpu()
            waveform = waveform[0].float().cpu().T.contiguous()
            stem = output_stem(sample_id, nfe)
            sf.write(args.output / (stem + '.wav'), waveform.numpy(), SR, subtype='FLOAT')
            torch.save(latents, args.output / (stem + '.latents.pt'))
            record = dict(sample_id=sample_id, dataset=args.dataset, data_backend=args.data_backend, nfe=nfe, seed=seed,
                          frames=frames, video_feature_shape=list(video.shape), video_feature_dtype=str(video.dtype),
                          video_feature_sha256=tensor_hash(video), latents_sha256=tensor_hash(latents),
                          waveform_sha256=tensor_hash(waveform), audio=stem + '.wav', latents=stem + '.latents.pt',
                          sample_rate=SR, output_samples=len(waveform), finite=True,
                          output_peak=float(waveform.abs().max()), output_rms=float(waveform.double().square().mean().sqrt()))
            records.append(record)
            dump(args.output / 'outputs.json', records)
            print(f"SAVED {args.dataset} {args.data_backend} {sample_id} NFE={nfe}: {len(waveform) / SR:.3f}s", flush=True)
    if not records:
        raise ValueError('The selected loader yielded no samples')
    return records


def run(args):
    validate_args(args)
    if args.measure_speed:
        measured = argparse.Namespace(**vars(args))
        measured.mode = args.mode or 'both'
        measured.warmup = args.warmup if args.warmup is not None else 1
        measured.repeats = args.repeats if args.repeats is not None else 3
        measured.save_audio = True
        return benchmark.run(measured)
    return run_video(args) if args.video is not None else run_cached(args)


if __name__ == '__main__':
    argument_parser = parser()
    args = argument_parser.parse_args()
    try:
        run(args)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        argument_parser.error(str(error))
