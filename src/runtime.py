"""Portable, fixed-profile ECT inference runtime shared by both public CLIs.

Model/data paths always come from an explicit asset configuration. The two JSON
profiles define architecture and sampling settings without embedding host paths.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FPS, SR = 30, 48000
ASSET_KEYS = {'model', 'ema', 'pca', 'stats', 'vae_config', 'vae', 'dino_repo', 'dino_weights'}


def read_profile(dataset):
    path = ROOT / 'configs' / 'checkpoints' / (dataset + '.json')
    profile = json.loads(path.read_text())
    if profile.get('schema_version') != 1 or profile.get('dataset') != dataset:
        raise ValueError(f'Invalid checkpoint profile: {path}')
    if profile.get('fps') != FPS or profile.get('sample_rate') != SR:
        raise ValueError('The released profiles require 30 FPS and 48 kHz audio')
    if profile.get('original_duration_seconds') != 8 or profile['model']['args']['seq_len'] != 240:
        raise ValueError('The released profiles require the original 8-second context')
    return profile


PROFILES = {name: read_profile(name) for name in ('ogame', 'vggsound')}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def resolve_context_mode(mode, *, num_frames):
    """Default to NTK beyond the public profiles' original 8-second context."""
    if mode is not None:
        if mode not in ('none', 'swa', 'pi', 'ntk'):
            raise ValueError(f'Unknown context mode: {mode!r}')
        return mode
    return 'ntk' if num_frames > 8 * FPS else 'none'


def normalize_asset_keys(values):
    """Copy asset paths, accepting the old codec names only as input aliases."""
    if not isinstance(values, dict):
        raise TypeError('Asset paths must be a dictionary')
    normalized = dict(values)
    for legacy, canonical in (('codec', 'vae'), ('codec_config', 'vae_config')):
        if legacy not in normalized:
            continue
        value = normalized.pop(legacy)
        if canonical in normalized and normalized[canonical] != value:
            raise ValueError(f'Conflicting asset paths for {canonical} and legacy alias {legacy}')
        normalized.setdefault(canonical, value)
    return normalized


def load_assets(path, dataset):
    if path is None:
        raise ValueError("An explicit asset JSON file is required")
    path = Path(path)
    document = json.loads(path.read_text())
    if not isinstance(document, dict):
        raise ValueError("Asset config must be a JSON object")
    values = document[dataset] if dataset in document else document
    if not isinstance(values, dict):
        raise ValueError("Dataset asset overrides must be a JSON object")
    values = normalize_asset_keys(values)
    unknown = set(values) - ASSET_KEYS
    if unknown:
        raise ValueError(f"Unknown asset keys: {sorted(unknown)}")
    resolved = {}
    for key, value in values.items():
        if not isinstance(value, str) or not value:
            raise ValueError(f"Asset {key} must be a nonempty path string")
        item = Path(value).expanduser()
        resolved[key] = str((path.parent / item).resolve() if not item.is_absolute() else item)
    return resolved


def resolve_asset_paths(dataset, assets, *, load_vision):
    """Require explicit weights/data paths before touching CUDA or allocating models."""
    if dataset not in PROFILES:
        raise ValueError(f'Unknown checkpoint profile: {dataset}')
    if not isinstance(assets, dict):
        raise TypeError('assets must be an explicit dictionary of asset paths')
    assets = normalize_asset_keys(assets)
    unknown = set(assets) - ASSET_KEYS
    if unknown:
        raise ValueError(f'Unknown asset keys: {sorted(unknown)}')
    required = {'ema', 'pca', 'stats', 'vae'}
    if load_vision:
        required.update(('dino_repo', 'dino_weights'))
    missing = required - set(assets)
    if missing:
        raise ValueError(f'Missing required asset keys: {sorted(missing)}')
    paths = {'vae_config': str(ROOT / PROFILES[dataset]['vae_config'])}
    for name, value in assets.items():
        if not isinstance(value, (str, Path)) or not str(value):
            raise ValueError(f'Asset {name} must be a nonempty path')
        paths[name] = str(Path(value).expanduser().resolve())
    for name, value in paths.items():
        # Older asset JSONs include a base checkpoint. EMA inference does not
        # read it, so a stale optional path must not prevent generation.
        if name == 'model':
            continue
        if not load_vision and name in ('dino_repo', 'dino_weights'):
            continue
        path = Path(value)
        if not (path.is_dir() if name == 'dino_repo' else path.is_file()):
            raise FileNotFoundError(f'Missing {name}: {path}')
    return paths


def validate_public_profile_checkpoint(checkpoint, source):
    """Legacy checkpoints omit L; known positive-lookahead weights need their sampler."""
    metadata = [checkpoint]
    metadata.extend(checkpoint.get(key) for key in ('model_config', 'training_config', 'args'))
    for values in metadata:
        for key in ('video_lookahead_frames', 'lookahead_frames'):
            lookahead = values.get(key) if isinstance(values, dict) else getattr(values, key, None)
            if lookahead is not None and lookahead != 0:
                raise ValueError(
                    f'{source} declares {key}={lookahead}. Published ECT inference profiles '
                    'require L=0; positive-lookahead checkpoints need the separate model/sampling APIs.'
                )


def load_ema_state(model, checkpoint):
    """Load a complete EMA state without retaining random or base parameters."""
    import torch
    if not isinstance(checkpoint, dict):
        raise ValueError('EMA checkpoint must be a dictionary')
    validate_public_profile_checkpoint(checkpoint, 'EMA checkpoint')
    state = checkpoint.get('ema_model')
    if not isinstance(state, dict) or not state:
        raise ValueError('EMA checkpoint requires a nonempty ema_model tensor state')
    if not all(isinstance(name, str) and torch.is_tensor(value) for name, value in state.items()):
        raise ValueError('EMA state must contain only named tensors')
    if all(name.startswith('_orig_mod.') for name in state):
        state = {name.removeprefix('_orig_mod.'): value for name, value in state.items()}
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    if missing or unexpected:
        raise ValueError(f'EMA state mismatch: missing={missing}, unexpected={unexpected}')
    for name, value in state.items():
        if value.shape != expected[name].shape:
            raise ValueError(f'EMA shape mismatch: {name}: {tuple(value.shape)} != {tuple(expected[name].shape)}')
        if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(value).all():
            raise ValueError(f'EMA state contains nonfinite tensors: {name}')
    model.load_state_dict(state, strict=True)


@contextmanager
def count_head_calls(model):
    """Instrument warmup only, restoring even if generation fails."""
    head = model.diffloss.diffusion_head
    original = head.inference
    had_override = "inference" in vars(head)
    previous_override = vars(head).get("inference")
    counter = {"calls": 0}

    def counted(*args, **kwargs):
        counter["calls"] += 1
        return original(*args, **kwargs)

    head.inference = counted
    try:
        yield counter
    finally:
        if had_override:
            head.inference = previous_override
        else:
            del head.inference


def reset_seed(seed, torch, np):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def load_runtime(dataset, gpu, assets, *, load_vision=True):
    paths = resolve_asset_paths(dataset, assets, load_vision=load_vision)
    p = PROFILES[dataset]
    gpu_status = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name,memory.used,utilization.gpu', '--format=csv,noheader'], text=True)
    gpu_rows = [line for line in gpu_status.splitlines() if int(line.split(',')[0]) == gpu]
    if not gpu_rows:
        raise ValueError(f'GPU index {gpu} is not visible to nvidia-smi')
    line = gpu_rows[0]
    gpu_uuid = line.split(',')[1].strip()
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu_uuid
    os.environ['XFORMERS_DISABLED'] = '1'
    for variable, folder in [('MPLCONFIGDIR', 'matplotlib'), ('NUMBA_CACHE_DIR', 'numba'), ('TORCHINDUCTOR_CACHE_DIR', 'inductor'), ('TRITON_CACHE_DIR', 'triton')]:
        os.environ.setdefault(variable, f'/tmp/soundreactor/{folder}')
    import torch
    from models.sound_engine import GNSE_models
    from models.vision_streaming import DINOv2StreamingEncoder, load_pca_components
    from models.waveform_streaming import convert_decoder_to_streaming_inplace
    from modules_2.stable_audio_tools.models import create_model_from_config
    torch.set_num_threads(p["torch_threads"])
    torch.cuda.set_device(0)
    device, dtype = torch.device('cuda:0'), getattr(torch, p['model_precision'])
    model = GNSE_models[p['model']['name']](**p['model']['args'])
    checkpoint = torch.load(paths['ema'], map_location='cpu', weights_only=False)
    load_ema_state(model, checkpoint)
    saved_args = checkpoint.get('args')
    training_schedule = {key: (saved_args.get(key) if isinstance(saved_args, dict) else getattr(saved_args, key, None))
                         for key in ['ect_q', 'ect_d', 'ect_d_rate', 'ect_k']}
    del checkpoint
    model.to(device=device, dtype=dtype).eval().requires_grad_(False)
    print(f'{dataset}: EMA loaded strictly', flush=True)
    dino = None
    if load_vision:
        dino = DINOv2StreamingEncoder.__new__(DINOv2StreamingEncoder)
        torch.nn.Module.__init__(dino)
        dino.model = torch.hub.load(paths['dino_repo'], p['dino']['architecture'], source='local', pretrained=False)
        dino.model.load_state_dict(torch.load(paths['dino_weights'], map_location='cpu', weights_only=False), strict=True)
        dino_dtype = getattr(torch, p['dino']['precision'])
        dino.model.to(device=device, dtype=dino_dtype).eval().requires_grad_(False)
        dino.patch_size = dino.model.patch_size
        dino.device, dino.autocast_dtype = device, dino_dtype
        dino.keep_aspect = p['dino']['keep_aspect']
        dino.resize_grid_factor = p['dino']['resize_grid_factor']
        dino.validated_uint8 = p['dino']['validated_uint8']
        mean, components = load_pca_components(paths['pca'])
        if components.shape != (p['model']['args']['video_embed_dim'], p['dino']['feature_dim']):
            raise ValueError(f'Unexpected PCA shape: {components.shape}')
        dino.pca_mu, dino.pca_W = mean.to(device), components.to(device)
        for name, values in [('img_mean', p['dino']['image_mean']), ('img_std', p['dino']['image_std'])]:
            dino.register_buffer(name, torch.tensor(values, device=device).view(1, 3, 1, 1), persistent=False)
        dino.eval().requires_grad_(False)
    vae = create_model_from_config(json.loads(Path(paths['vae_config']).read_text()))
    vae_state = torch.load(paths['vae'], map_location='cpu', weights_only=False)['state_dict']
    vae.load_state_dict(vae_state, strict=True)  # Never use fuzzy shape-based weight matching.
    del vae_state
    vae.to(device).eval().requires_grad_(False)
    convert_decoder_to_streaming_inplace(vae, device=device, dtype=dtype)
    if int(vae.downsampling_ratio) != SR // FPS or vae.out_channels != 2:
        raise ValueError('Unexpected VAE ratio or channels')
    stats = torch.load(paths['stats'], map_location='cpu', weights_only=False)
    options = dict(stage1_model=vae, device=device,
                   z_mean=stats['z_mean'].to(device=device, dtype=dtype).view(1, 1, -1),
                   z_std=stats['z_std'].to(device=device, dtype=dtype).view(1, 1, -1),
                   **p['sampling'])
    metadata = dict(dataset=dataset, profile=p,
                    profile_file=str(ROOT / 'configs/checkpoints' / (dataset + '.json')),
                    paths=paths, training_schedule=training_schedule,
                    checkpoint_strict_load=True, vae_strict_load=True,
                    checkpoint_source='ema', base_checkpoint_used=False,
                    gpu_index=gpu, gpu_uuid=gpu_uuid, gpu_status_before=gpu_status,
                    torch=torch.__version__, cuda=torch.version.cuda, python=sys.version,
                    torch_threads=torch.get_num_threads(), model_precision=p['model_precision'],
                    dino_precision=p['dino']['precision'] if load_vision else None,
                    vae_precision=p['model_precision'], batch_size=1,
                    transformer_backend='PyTorch SDPA', compile=False, decoder_cuda_graph=True,
                    vision_loaded=load_vision, gain=1., sample_rate=SR, fps=FPS,
                    frame_source=('Predecoded CPU uint8 frames, copied to GPU once per frame'
                                  if load_vision else 'Precomputed PCA grid tensors'),
                    timing_scope='Caller selects online timing or untimed cached-feature generation',
                    full_call_scope='See the calling CLI measurement scope',
                    first_frame_note='Online schema-v2 timing includes the first waveform segment')
    return model, dino, options, metadata

