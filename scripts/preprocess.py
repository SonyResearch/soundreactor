#!/usr/bin/env python3
"""Extract aligned features, fit train-only transforms, and build training shards.

No weights are downloaded, no existing outputs are overwritten, and incomplete
clips are rejected. Asset JSON paths are resolved relative to that JSON file.
Run each subcommand with --help for the portable command-line interface.
"""
from __future__ import annotations

import argparse
import csv
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from runtime import normalize_asset_keys
FPS, SAMPLE_RATE, AUDIO_DIM, DINO_DIM = 30, 48000, 64, 384
PROFILES = {
    "ogame": dict(width=854, height=480, grid=[18, 30], video_dim=59, variance=.70,
                  dino_precision="bfloat16", vae_variant="noncausal_causal", encoder_causal=False,
                  loader_data="ogamedata", grid_feature_length=540, transformer_grid_length=135),
    "vggsound": dict(width=640, height=360, grid=[13, 23], video_dim=146, variance=.80,
                     dino_precision="float16", vae_variant="causal", encoder_causal=True,
                     loader_data="vggsound", grid_feature_length=336, transformer_grid_length=84),
}


def save_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def fresh_directory(path):
    path = Path(path).resolve()
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output directory must be new or empty: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def sample_seed(seed, key):
    return (seed + int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")) % (2**32)


def resolve_media(raw, root, csv_parent):
    path = Path(raw).expanduser()
    candidates = [path] if path.is_absolute() else [csv_parent / path]
    if root:
        root = Path(root).resolve()
        if not path.is_absolute():
            candidates.append(root / path)
        candidates.extend((root / path.parent.name / path.name, root / path.name))
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"No source file for {raw!r}; checked {candidates}")


def read_sources(csv_path, dataset, video_root=None, audio_root=None, offset=0, limit=None):
    if offset < 0 or (limit is not None and limit < 1):
        raise ValueError("CSV offset must be nonnegative and limit must be positive")
    csv_path = Path(csv_path).resolve()
    with csv_path.open() as stream:
        reader = csv.DictReader(stream)
        if not ({"video_folder", "video_path"} & set(reader.fieldnames or [])):
            raise ValueError("CSV requires video_folder or video_path; optional id and audio_path")
        all_rows = list(reader)
    selected = all_rows[offset:None if limit is None else offset + limit]
    if not selected:
        raise ValueError("CSV selection is empty")
    result, seen = [], set()
    for row in selected:
        video = resolve_media(row.get("video_path") or row["video_folder"], video_root, csv_path.parent)
        key = row.get("id") or video.stem
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            raise ValueError(f"Sample id must contain only letters/digits/_/-: {key!r}")
        if key in seen:
            raise ValueError(f"Duplicate sample id: {key}")
        seen.add(key)
        audio_value = (row.get("audio_path") or "").strip()
        if audio_value:
            audio = resolve_media(audio_value, audio_root, csv_path.parent)
        elif dataset == "ogame" and audio_root:
            audio = Path(audio_root).resolve() / video.parent.name / (video.stem + "_sfx.flac")
            if not audio.is_file():
                raise FileNotFoundError(f"Missing OGame separated SFX target: {audio}")
        else:
            audio = video
        result.append(dict(id=key, video=str(video), audio=str(audio)))
    return result


def asset_paths(path, dataset):
    path = Path(path).resolve()
    document = json.loads(path.read_text())
    if not isinstance(document, dict):
        raise ValueError("Asset config must be a JSON object")
    values = normalize_asset_keys(document.get(dataset, document))
    required = ("vae", "dino_repo", "dino_weights")
    result = {}
    for key in (*required, "vae_config"):
        if key == "vae_config" and key not in values:
            result[key] = ROOT / f"src/modules_2/stable_audio_tools/configs/model_configs/autoencoders/stable_audio_2_0_vae_gnse_ds_1600_dim_64_{PROFILES[dataset]['vae_variant']}.json"
            continue
        if key not in values or not isinstance(values[key], str):
            raise ValueError(f"Asset JSON requires {key!r}")
        item = Path(values[key]).expanduser()
        result[key] = item.resolve() if item.is_absolute() else (path.parent / item).resolve()
    for key, item in result.items():
        if not (item.is_dir() if key == "dino_repo" else item.is_file()):
            raise FileNotFoundError(f"Missing {key}: {item}")
    config = json.loads(result["vae_config"].read_text())
    model = config["model"]
    if bool(model["encoder"]["config"].get("causal")) != PROFILES[dataset]["encoder_causal"]:
        raise ValueError(f"Wrong encoder causality for {dataset}")
    if (config["sample_rate"], config["audio_channels"], model["latent_dim"], model["downsampling_ratio"]) != (48000, 2, 64, 1600):
        raise ValueError("VAE must be stereo 48 kHz, latent_dim=64, downsampling_ratio=1600")
    return result, config


def source_timeline(video, audio):
    """Require prepared clip-local origins, so independent seeks stay aligned."""
    result = {}
    for kind, source in (("video", video), ("audio", audio)):
        metadata = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0" if kind == "video" else "a:0",
            "-show_entries", "stream=start_time,duration:format=start_time,duration",
            "-of", "json", str(source)], text=True))
        streams = metadata.get("streams", [])
        if kind == "audio" and not streams:
            label = "Video" if Path(audio).resolve() == Path(video).resolve() else "Audio source"
            raise ValueError(
                f"{label} has no audio stream: {source}. "
                "Set audio_path in the CSV to a file containing audio."
            )
        if len(streams) != 1:
            raise ValueError(f"Expected one selected {kind} stream: {source}")
        stream = metadata["streams"][0]
        # Raw audio formats such as FLAC omit start_time and use sample zero.
        origin = float(stream.get("start_time", metadata.get("format", {}).get("start_time", 0)))
        if not math.isfinite(origin) or abs(origin) > 1 / SAMPLE_RATE:
            raise ValueError(f"{kind} starts at {origin}s: {source}; prepare paired zero-origin clips before extraction")
        result[kind] = dict(start_seconds=origin, stream_duration=stream.get("duration"),
                            container_duration=metadata.get("format", {}).get("duration"))
    return result


def decode_video(source, profile, start, frames):
    command = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "2", "-ss", str(start), "-i", str(source),
               "-map", "0:v:0", "-an", "-sn", "-vf", f"fps={FPS},scale={profile['width']}:{profile['height']}:flags=bilinear",
               "-frames:v", str(frames), "-threads", "2", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    raw = subprocess.run(command, check=True, stdout=subprocess.PIPE).stdout
    stride = profile["width"] * profile["height"] * 3
    if len(raw) != frames * stride:
        raise ValueError(f"Video {source} produced {len(raw)//stride}/{frames} frames; padding is not permitted")
    array = np.frombuffer(raw, dtype=np.uint8).reshape(frames, profile["height"], profile["width"], 3)
    return np.ascontiguousarray(array.transpose(0, 3, 1, 2)), hashlib.sha256(raw).hexdigest()


def decode_audio(source, start, samples):
    # Input clips must have zero-origin streams (checked by source_timeline).
    # Seek after opening/decoding the input so AAC priming and decoder preroll
    # are preserved, including at start=0. Do not pad or repeat a short tail.
    # This does not repair discontinuous timestamps.
    command = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "2", "-i", str(source),
               "-map", "0:a:0", "-ss", f"{start:.9f}", "-vn", "-sn", "-t", f"{samples / SAMPLE_RATE:.9f}",
               "-ar", str(SAMPLE_RATE), "-ac", "2", "-f", "f32le", "pipe:1"]
    raw = subprocess.run(command, check=True, stdout=subprocess.PIPE).stdout
    values = np.frombuffer(raw, dtype=np.float32)
    if values.size != 2 * samples:
        raise ValueError(f"Audio {source} produced {values.size//2}/{samples} samples; padding is not permitted")
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite decoded audio: {source}")
    return np.ascontiguousarray(values.reshape(samples, 2).T), hashlib.sha256(raw).hexdigest()


def load_extractors(paths, config, profile, gpu):
    # Resolve the requested NVML index to a UUID before importing torch/CUDA.
    rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
    matches = [row.split(",")[1].strip() for row in rows.splitlines() if int(row.split(",")[0]) == gpu]
    if len(matches) != 1:
        raise ValueError(f"GPU {gpu} is not available")
    os.environ["CUDA_VISIBLE_DEVICES"] = matches[0]
    os.environ["XFORMERS_DISABLED"] = "1"
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/soundreactor-preprocessing-matplotlib")
    import torch
    from models.vision_streaming import DINOv2StreamingEncoder
    from modules_2.stable_audio_tools.models import create_model_from_config
    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    encoder = DINOv2StreamingEncoder.__new__(DINOv2StreamingEncoder)
    torch.nn.Module.__init__(encoder)
    encoder.model = torch.hub.load(str(paths["dino_repo"]), "dinov2_vits14_reg", source="local", pretrained=False)
    encoder.model.load_state_dict(torch.load(paths["dino_weights"], map_location="cpu", weights_only=False), strict=True)
    encoder.autocast_dtype = getattr(torch, profile["dino_precision"])
    encoder.model.to(device=device, dtype=encoder.autocast_dtype).eval().requires_grad_(False)
    encoder.patch_size, encoder.device = encoder.model.patch_size, device
    encoder.keep_aspect, encoder.resize_grid_factor, encoder.validated_uint8 = True, 2, True
    for name, values in (("img_mean", [.485, .456, .406]), ("img_std", [.229, .224, .225])):
        encoder.register_buffer(name, torch.tensor(values, device=device).view(1, 3, 1, 1), persistent=False)
    vae = create_model_from_config(config)
    weights = torch.load(paths["vae"], map_location="cpu", weights_only=False)["state_dict"]
    vae.load_state_dict(weights, strict=True)
    vae.to(device).eval().requires_grad_(False)
    return torch, encoder, vae, device, matches[0]


def extract(args):
    profile = PROFILES[args.dataset]
    exact_frames = args.duration * FPS
    if not math.isfinite(args.duration) or args.duration <= 0 or not math.isclose(exact_frames, round(exact_frames)):
        raise ValueError("Duration must be a positive exact multiple of 1/30 second")
    if not math.isfinite(args.start) or args.start < 0:
        raise ValueError("Start must be finite and nonnegative")
    frames = round(exact_frames)
    sources = read_sources(args.csv, args.dataset, args.video_root, args.audio_root, args.offset, args.limit)
    paths, config = asset_paths(args.assets, args.dataset)
    output = fresh_directory(args.output)
    (output / "features").mkdir()
    manifest = dict(schema_version=1, dataset=args.dataset, split=args.split, fps=FPS, sample_rate=SAMPLE_RATE,
                    frames=frames, duration_seconds=args.duration, start_seconds=args.start, profile=profile,
                    seed=args.seed, video_batch_size=args.video_batch_size, audio_precision=args.audio_precision,
                    latent_sampling="Stochastic VAE posterior sample; seed is SHA256(sample id) + run seed, independent of CSV ordering",
                    video_processing="Matches inference patch-aligned bicubic normalization then DINO grid and factor-2 bilinear grid resize; no temporal deltas stored",
                    asset_paths={k: str(v) for k, v in paths.items()},
                    asset_sha256={k: sha256(v) for k, v in paths.items() if k != "dino_repo"},
                    source_csv=str(args.csv.resolve()), source_csv_sha256=sha256(args.csv), samples=[])
    save_json(output / "manifest.partial.json", manifest)
    torch, encoder, vae, device, gpu_uuid = load_extractors(paths, config, profile, args.gpu)
    manifest["runtime"] = dict(torch=torch.__version__, cuda=torch.version.cuda, gpu_uuid=gpu_uuid, gpu_index=args.gpu,
                               xformers_disabled=True, tf32=False, cudnn_benchmark=False)
    for index, source in enumerate(sources):
        timeline = source_timeline(source["video"], source["audio"])
        seed = sample_seed(args.seed, source["id"])
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        pixels, pixel_hash = decode_video(source["video"], profile, args.start, frames)
        waveform, audio_hash = decode_audio(source["audio"], args.start, frames * 1600)
        video_path = output / "features" / f"{source['id']}.video.npy"
        raw = np.lib.format.open_memmap(video_path, mode="w+", dtype=np.float16,
                                        shape=(frames, *profile["grid"], DINO_DIM))
        with torch.inference_mode():
            for offset in range(0, frames, args.video_batch_size):
                batch = torch.from_numpy(pixels[offset:offset + args.video_batch_size]).to(device)
                grid = encoder.downsample_grid(encoder.encode_grid(batch))
                expected = (len(batch), *profile["grid"], DINO_DIM)
                if tuple(grid.shape) != expected or not torch.isfinite(grid).all():
                    raise ValueError(f"Invalid DINO features: {tuple(grid.shape)} expected {expected}")
                raw[offset:offset + len(batch)] = grid.float().cpu().numpy().astype(np.float16)
            raw.flush()
            # Reset after vision extraction so its implementation cannot alter
            # the VAE posterior random draw associated with this sample id.
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            with torch.autocast("cuda", dtype=getattr(torch, args.audio_precision) if args.audio_precision != "float32" else torch.float16,
                                enabled=args.audio_precision != "float32"):
                latent = vae.encode(torch.from_numpy(waveform)[None].to(device)).transpose(1, 2)[0].float().cpu().contiguous()
            if tuple(latent.shape) != (frames, AUDIO_DIM) or not torch.isfinite(latent).all():
                raise ValueError(f"Invalid audio latents: {tuple(latent.shape)}")
        audio_path = output / "features" / f"{source['id']}.audio.pt"
        torch.save(latent, audio_path)
        manifest["samples"].append(dict(id=source["id"], seed=seed, frames=frames,
                                         video=str(video_path.relative_to(output)), audio=str(audio_path.relative_to(output)),
                                         source_video=source["video"], source_audio=source["audio"], source_timeline=timeline,
                                         decoded_video_sha256=pixel_hash, decoded_audio_sha256=audio_hash,
                                         video_shape=list(raw.shape), audio_shape=list(latent.shape)))
        save_json(output / "manifest.partial.json", manifest)
        print(f"EXTRACTED {index+1}/{len(sources)} {source['id']}: video={tuple(raw.shape)} audio={tuple(latent.shape)}", flush=True)
        del raw, pixels, waveform, latent
    save_json(output / "manifest.json", manifest)


class RunningMoments:
    """Stable mergeable float64 moments, optionally with a full covariance."""
    def __init__(self, dimension, covariance=False):
        self.count = 0
        self.mean = np.zeros(dimension, dtype=np.float64)
        self.m2 = np.zeros((dimension, dimension) if covariance else dimension, dtype=np.float64)
        self.covariance = covariance

    def update(self, values):
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(self.mean) or not np.isfinite(values).all():
            raise ValueError("Invalid moment input")
        n = len(values)
        if not n:
            return
        mean = values.mean(axis=0)
        centered = values - mean
        m2 = centered.T @ centered if self.covariance else (centered ** 2).sum(axis=0)
        delta = mean - self.mean
        correction = np.outer(delta, delta) if self.covariance else delta ** 2
        self.m2 += m2 + correction * self.count * n / (self.count + n)
        self.mean += delta * n / (self.count + n)
        self.count += n


def feature_manifest(path):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text())
    if manifest.get("schema_version") != 1 or not manifest.get("samples"):
        raise ValueError("Expected a complete raw-feature manifest")
    if manifest.get("dataset") not in PROFILES or manifest.get("split") not in ("train", "validation", "test"):
        raise ValueError("Unknown raw-feature dataset or split")
    if manifest.get("frames", 0) < 1 or manifest["profile"]["grid"] != PROFILES[manifest["dataset"]]["grid"]:
        raise ValueError("Invalid raw-feature duration or grid")
    keys = [sample["id"] for sample in manifest["samples"]]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate sample ids in raw-feature manifest")
    return path, manifest


def fit(args):
    import torch
    torch.set_num_threads(4)
    path, manifest = feature_manifest(args.features)
    if manifest["split"] != "train":
        raise ValueError("PCA and z_stats may be fitted only on a manifest marked split=train")
    variance = args.variance if args.variance is not None else PROFILES[manifest["dataset"]]["variance"]
    if not 0 < variance <= 1:
        raise ValueError("PCA variance threshold must be in (0,1]")
    output = fresh_directory(args.output)
    vision, audio = RunningMoments(DINO_DIM, covariance=True), RunningMoments(AUDIO_DIM)
    sampled = []
    for sample in manifest["samples"]:
        raw = np.load(path.parent / sample["video"], mmap_mode="r").reshape(-1, DINO_DIM)
        rng = np.random.default_rng(sample_seed(args.seed, sample["id"]))
        indices = rng.choice(len(raw), min(len(raw), args.max_vectors_per_clip), replace=False)
        vision.update(raw[indices])
        latent = torch.load(path.parent / sample["audio"], map_location="cpu", weights_only=True)
        audio.update(latent.numpy())
        sampled.append(dict(id=sample["id"], pca_vectors=len(indices), audio_tokens=len(latent)))
    if vision.count < 2 or audio.count < 2:
        raise ValueError("At least two feature observations are required")
    eigenvalues, eigenvectors = np.linalg.eigh(vision.m2 / (vision.count - 1))
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, components = np.maximum(eigenvalues[order], 0), eigenvectors[:, order].T
    if eigenvalues.sum() <= 0:
        raise ValueError("Visual features have no variance")
    ratios = eigenvalues / eigenvalues.sum()
    dimension = args.components or min(DINO_DIM, int(np.searchsorted(np.cumsum(ratios), variance) + 1))
    if not 1 <= dimension <= DINO_DIM:
        raise ValueError("PCA components must be in 1..384")
    # Fix the arbitrary eigenvector sign for reproducibility.
    for vector in components:
        if vector[np.argmax(np.abs(vector))] < 0:
            vector *= -1
    std = np.sqrt(np.maximum(audio.m2 / audio.count, 0))
    if np.any(std <= 0):
        raise ValueError("Audio contains zero-variance latent dimensions")
    torch.save(dict(mean=torch.from_numpy(vision.mean.copy()), components=torch.from_numpy(components[:dimension].copy()),
                    explained_variance_ratio=torch.from_numpy(ratios[:dimension].copy())), output / "pca.pth")
    torch.save(dict(z_mean=torch.from_numpy(audio.mean.astype(np.float32)), z_std=torch.from_numpy(std.astype(np.float32))), output / "z_stats.pt")
    save_json(output / "fit_manifest.json", dict(schema_version=1, dataset=manifest["dataset"], split="train",
               source_manifest=str(path), source_manifest_sha256=sha256(path), seed=args.seed,
               method="Streaming centered float64 covariance eigendecomposition; deterministic per-clip spatial/time vector sampling",
               pca_dimension=dimension, variance_requested=variance, variance_retained=float(ratios[:dimension].sum()),
               pca_sha256=sha256(output / "pca.pth"), z_stats_sha256=sha256(output / "z_stats.pt"),
               pca_vector_count=vision.count, audio_token_count=audio.count, samples=sampled,
               stats_definition="Population mean/std of all unnormalized sampled VAE latent tokens from train clips",
               compatibility="Newly fitted transforms are for training from scratch; they do not replace pretrained checkpoint assets"))
    print(f"FITTED PCA={dimension}, variance={ratios[:dimension].sum():.6f}, audio_tokens={audio.count}")


def transforms(pca_path, stats_path):
    import torch
    pca = torch.load(pca_path, map_location="cpu", weights_only=False)
    stats = torch.load(stats_path, map_location="cpu", weights_only=False)
    mean, components = torch.as_tensor(pca["mean"]).float(), torch.as_tensor(pca["components"]).float()
    z_mean, z_std = torch.as_tensor(stats["z_mean"]).float(), torch.as_tensor(stats["z_std"]).float()
    if mean.shape != (384,) or components.ndim != 2 or components.shape[1] != 384 or not 1 <= components.shape[0] <= 384:
        raise ValueError("Invalid PCA shape")
    if z_mean.shape != (64,) or z_std.shape != (64,) or not torch.all(z_std > 0):
        raise ValueError("Invalid z_stats shape or nonpositive standard deviation")
    if not all(torch.isfinite(t).all() for t in (mean, components, z_mean, z_std)):
        raise ValueError("Nonfinite transform asset")
    return mean, components, z_mean, z_std


def pack(args):
    import torch
    import webdataset as wds
    torch.set_num_threads(4)
    path, features = feature_manifest(args.features)
    mean, components, z_mean, z_std = transforms(args.pca, args.z_stats)
    if args.asset_mode == "reused" and components.shape[0] != PROFILES[features["dataset"]]["video_dim"]:
        raise ValueError("Reused release PCA dimension does not match the dataset checkpoint")
    if args.asset_mode == "fitted":
        fit_path = args.pca.parent / "fit_manifest.json"
        fitted = json.loads(fit_path.read_text())
        if fitted["dataset"] != features["dataset"] or fitted["split"] != "train":
            raise ValueError("Fitted transforms must come from the same dataset's train split")
        if sha256(args.pca) != fitted.get("pca_sha256") or sha256(args.z_stats) != fitted.get("z_stats_sha256"):
            raise ValueError("PCA and z_stats must be the unmodified pair recorded by fit_manifest.json")
    output = fresh_directory(args.output)
    use_shards = args.format in ("webdataset", "both")
    use_files = args.format in ("files", "both")
    if use_shards:
        (output / "shards").mkdir()
    if use_files:
        (output / "features").mkdir()
    # Preserve the complete original assets and their exact hashes.
    shutil.copyfile(args.pca, output / "pca.pth")
    shutil.copyfile(args.z_stats, output / "z_stats.pt")
    records = []
    with ExitStack() as stack:
        sink = stack.enter_context(wds.ShardWriter(str(output / "shards" / "data-%06d.tar"), maxcount=args.shard_maxcount,
                                   maxsize=args.shard_maxbytes, mtime=0)) if use_shards else None
        for sample in features["samples"]:
            raw = np.load(path.parent / sample["video"], mmap_mode="r")
            expected = (features["frames"], *features["profile"]["grid"], DINO_DIM)
            if raw.shape != expected or not np.isfinite(raw).all():
                raise ValueError(f"Invalid raw video feature for {sample['id']}")
            chunks = []
            for begin in range(0, len(raw), 16):
                values = torch.from_numpy(np.array(raw[begin:begin+16], dtype=np.float32))
                chunks.append(((values - mean) @ components.T).half())
            video = torch.cat(chunks).contiguous()
            audio = torch.load(path.parent / sample["audio"], map_location="cpu", weights_only=True).float().contiguous()
            if audio.shape != (features["frames"], 64) or not torch.isfinite(audio).all() or not torch.isfinite(video).all():
                raise ValueError(f"Invalid aligned features for {sample['id']}")
            record = dict(id=sample["id"], source_video=sample["source_video"], source_audio=sample["source_audio"],
                          video_shape=list(video.shape), audio_shape=list(audio.shape))
            if sink is not None:
                sink.write({"__key__": sample["id"], "video.pth": video, "audio.pth": audio})
                record["shard"] = str(Path(sink.fname).relative_to(output))
            if use_files:
                for kind, value in (("video", video), ("audio", audio)):
                    target = output / "features" / f"{sample['id']}.{kind}.pt"
                    torch.save(value, target)
                    record[kind] = str(target.relative_to(output))
                    record[kind + "_sha256"] = sha256(target)
            records.append(record)
    with (output / "train.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["video_folder", "source_video", "source_audio"])
        writer.writeheader()
        for row in records:
            writer.writerow(dict(video_folder=row["id"] + ".mp4", source_video=row["source_video"], source_audio=row["source_audio"]))
    manifest = dict(schema_version=1, dataset=features["dataset"], data=features["profile"]["loader_data"], split=features["split"],
                    formats=(["webdataset"] if use_shards else []) + (["files"] if use_files else []),
                    sample_count=len(records), frames=features["frames"], duration_seconds=features["duration_seconds"],
                    fps=FPS, sample_rate=SAMPLE_RATE, video_embed_dim=int(components.shape[0]), audio_embed_dim=AUDIO_DIM,
                    grid_shape=features["profile"]["grid"], grid_feature_length=features["profile"]["grid_feature_length"],
                    transformer_grid_length=features["profile"]["transformer_grid_length"],
                    grid_note="grid_shape is the stored DINO grid; grid_feature_length is a historical model setting whose //4 equals the convolution aggregator token count, not necessarily grid_shape's product",
                    shard_dir="shards", shard_pattern="data-%06d.tar", train_csv="train.csv", pca="pca.pth", z_stats="z_stats.pt",
                    source_features_manifest=str(path), source_features_manifest_sha256=sha256(path),
                    transform_mode=args.asset_mode, source_pca=str(args.pca.resolve()), source_pca_sha256=sha256(args.pca),
                    source_z_stats=str(args.z_stats.resolve()), source_z_stats_sha256=sha256(args.z_stats),
                    audio_normalized=False, training_normalization="0.5 * (audio.pth - z_mean) / z_std",
                    shards=[dict(path=str(p.relative_to(output)), size=p.stat().st_size, sha256=sha256(p),
                                 sample_count=sum(row.get("shard") == str(p.relative_to(output)) for row in records))
                            for p in sorted((output/"shards").glob("*.tar"))],
                    samples=records)
    save_json(output / "manifest.json", manifest)
    validate_manifest(output / "manifest.json")


def validate_manifest(path):
    import torch
    torch.set_num_threads(4)
    from data.webdataset_ogamedata import build_dataloader, safe_tensor_decoder
    import webdataset as wds
    path = Path(path).resolve()
    manifest, root = json.loads(path.read_text()), path.parent
    _, _, mean, std = transforms(root / manifest["pca"], root / manifest["z_stats"])
    expected_ids = {row["id"] for row in manifest["samples"]}
    if len(expected_ids) != len(manifest["samples"]) or len(expected_ids) != manifest["sample_count"]:
        raise ValueError("Duplicate sample ids or incorrect sample count in manifest")
    with (root / manifest["train_csv"]).open() as handle:
        csv_ids = [Path(row["video_folder"]).stem for row in csv.DictReader(handle)]
    if len(csv_ids) != len(expected_ids) or set(csv_ids) != expected_ids:
        raise ValueError("CSV sample keys differ from the packed manifest")
    formats = manifest.get("formats", ["webdataset"])
    checks = {}
    if "webdataset" in formats:
        for shard in manifest["shards"]:
            shard_path = root / shard["path"]
            if not shard_path.is_file() or shard_path.stat().st_size != shard["size"] or sha256(shard_path) != shard["sha256"]:
                raise ValueError(f"Missing or modified shard: {shard_path}")
    if "files" in formats:
        for row in manifest["samples"]:
            for kind in ("video", "audio"):
                if sha256(root / row[kind]) != row[kind + "_sha256"]:
                    raise ValueError(f"Modified {kind} tensor for {row['id']}")
    def check(key, video, audio):
        if tuple(video.shape) != (manifest["frames"], *manifest["grid_shape"], manifest["video_embed_dim"]):
            raise ValueError(f"Wrong video shape: {key}")
        if tuple(audio.shape) != (manifest["frames"], 64) or not torch.isfinite(video).all() or not torch.isfinite(audio).all():
            raise ValueError(f"Invalid audio/video tensors: {key}")
        if not torch.isfinite(.5 * (audio - mean) / std).all():
            raise ValueError(f"Nonfinite normalized training audio: {key}")
    if "webdataset" in formats:
        seen = set()
        source = wds.WebDataset([str(root / row["path"]) for row in manifest["shards"]], shardshuffle=False).decode(safe_tensor_decoder)
        file_rows = {row["id"]: row for row in manifest["samples"]}
        for sample in source:
            key, video, audio = sample["__key__"], sample["video.pth"], sample["audio.pth"]
            if key in seen or key not in expected_ids:
                raise ValueError(f"Duplicate or unexpected shard key: {key}")
            seen.add(key)
            check(key, video, audio)
            if "files" in formats:
                row = file_rows[key]
                if not torch.equal(video, torch.load(root / row["video"], map_location="cpu", weights_only=True)) or not torch.equal(audio, torch.load(root / row["audio"], map_location="cpu", weights_only=True)):
                    raise ValueError(f"Files/WebDataset tensors differ for {key}")
        if seen != expected_ids:
            raise ValueError("Shard sample count differs from manifest")
    elif "files" in formats:
        for row in manifest["samples"]:
            check(row["id"], *(torch.load(root / row[kind], map_location="cpu", weights_only=True) for kind in ("video", "audio")))
    for backend in formats:
        # Exercise actual loaders, including the ordinary torch Dataset path.
        loader, grid_length, count = build_dataloader(
            shard_pattern=manifest["shard_pattern"], shard_dir=str(root / manifest["shard_dir"]),
            csv_path=root / manifest["train_csv"], batch_size=1, num_workers=0,
            persistent_workers=False, prefetch_factor=None, shuffle_size=1, start_time=0,
            duration=manifest["duration_seconds"], n_epochs=1, data=manifest["data"],
            video_embed_dim=manifest["video_embed_dim"], drop_last=False,
            backend=backend, manifest_path=path)
        first = next(iter(loader))
        if tuple(first["video_feature"].shape) != (1, manifest["frames"], *manifest["grid_shape"], manifest["video_embed_dim"]):
            raise ValueError("Training loader batch shape mismatch")
        checks[backend] = dict(training_loader_samples=count, grid_feature_length=grid_length,
                               first_video_batch_shape=list(first["video_feature"].shape),
                               first_audio_batch_shape=list(first["audio_feature"].shape), sample_ids=first["sample_id"])
    result = dict(samples=len(expected_ids), formats=formats, loader_checks=checks, finite=True,
                  temporal_alignment=True, normalization_checked=True, checksums_verified=True,
                  csv_keys_verified=True, files_webdataset_exact_parity=(True if len(formats) == 2 else None))
    save_json(root / "validation.json", result)
    print(json.dumps(result, indent=2))
    return result


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    ext = commands.add_parser("extract", help="Video + target audio to raw DINO grid and unnormalized VAE latent features")
    ext.add_argument("--dataset", choices=PROFILES, required=True)
    ext.add_argument("--csv", type=Path, required=True,
                     help="CSV with video_path or video_folder; optional audio_path overrides embedded video audio")
    ext.add_argument("--split", choices=("train", "validation", "test"), required=True)
    ext.add_argument("--assets", type=Path, required=True)
    ext.add_argument("--video-root", type=Path)
    ext.add_argument("--audio-root", type=Path,
                     help="Search root for audio_path; for OGame without audio_path, use <root>/<video-parent>/<stem>_sfx.flac")
    ext.add_argument("--output", type=Path, required=True)
    ext.add_argument("--duration", type=float, default=8)
    ext.add_argument("--start", type=float, default=0)
    ext.add_argument("--offset", type=int, default=0)
    ext.add_argument("--limit", type=positive_int)
    ext.add_argument("--video-batch-size", type=positive_int, default=8)
    ext.add_argument("--audio-precision", choices=("float32", "bfloat16", "float16"), default="float32")
    ext.add_argument("--gpu", type=int, default=0, help="nvidia-smi GPU index")
    ext.add_argument("--seed", type=int, default=5031)
    ext.set_defaults(func=extract)
    fitting = commands.add_parser("fit", help="Fit new PCA/z_stats on train features only (training from scratch)")
    fitting.add_argument("--features", type=Path, required=True)
    fitting.add_argument("--output", type=Path, required=True)
    dimension = fitting.add_mutually_exclusive_group()
    dimension.add_argument("--variance", type=float)
    dimension.add_argument("--components", type=positive_int)
    fitting.add_argument("--max-vectors-per-clip", type=positive_int, default=4096)
    fitting.add_argument("--seed", type=int, default=5031)
    fitting.set_defaults(func=fit)
    packing = commands.add_parser("pack", help="Apply PCA, retain raw audio latents, write and validate training shards")
    packing.add_argument("--features", type=Path, required=True)
    packing.add_argument("--pca", type=Path, required=True)
    packing.add_argument("--z-stats", type=Path, required=True)
    packing.add_argument("--asset-mode", choices=("reused", "fitted"), required=True)
    packing.add_argument("--output", type=Path, required=True)
    packing.add_argument("--format", choices=("webdataset", "files", "both"), default="webdataset")
    packing.add_argument("--shard-maxcount", type=positive_int, default=256)
    packing.add_argument("--shard-maxbytes", type=positive_int, default=1_000_000_000)
    packing.set_defaults(func=pack)
    validation = commands.add_parser("validate", help="Read every tensor and exercise the actual training loader")
    validation.add_argument("--manifest", type=Path, required=True)
    validation.set_defaults(func=lambda args: validate_manifest(args.manifest))
    return root


if __name__ == "__main__":
    args = parser().parse_args()
    args.func(args)
