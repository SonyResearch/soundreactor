"""Aligned cached features via ordinary PyTorch or WebDataset loaders.

Both backends leave audio unnormalized: the trainer applies the dataset's
z_stats. Files loaders are intentionally unsharded; Accelerator owns their
rank partition. WebDataset partitions whole shards with split_by_node.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import tarfile
from glob import glob
from typing import Optional

import torch
from torch.utils.data import DataLoader, Dataset, Sampler, default_collate
import webdataset as wds

GRID_LENGTHS = {"ogamedata": 540, "vggsound": 336}


def tensor_only_collate(batch):
    result = {key: default_collate([sample[key] for sample in batch])
              for key, value in batch[0].items() if torch.is_tensor(value)}
    if "sample_id" in batch[0]:
        result["sample_id"] = [sample["sample_id"] for sample in batch]
    return result


def read_filter(path):
    if path is None:
        return None
    with Path(path).open() as handle:
        reader = csv.DictReader(handle)
        if "video_folder" not in (reader.fieldnames or []):
            raise ValueError("Training CSV requires video_folder entries")
        rows = list(reader)
    if not rows or any(not row.get("video_folder", "").strip() for row in rows):
        raise ValueError("Training CSV requires nonempty video_folder entries")
    keys = [Path(row["video_folder"]).stem for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Training CSV contains duplicate sample keys")
    return set(keys)


def resolve_manifest(directory, explicit=None):
    if explicit is not None:
        path = Path(explicit).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    directory = Path(directory).resolve()
    for path in (directory / "manifest.json", directory.parent / "manifest.json"):
        if path.is_file():
            return path
    return None


def _expand_shards(pattern):
    pattern = re.sub(r"%0?\d*d", "*", str(pattern))
    shards = sorted(glob(pattern))
    if not shards:
        raise FileNotFoundError(f"No shards matched pattern: {pattern}")
    return shards


def safe_tensor_decoder(key, data):
    if key.endswith(".pth"):
        return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    return None


class FeatureFormatter:
    def __init__(self, audio_pretraining=False, start_index=0, duration_frame=240,
                 data="ogamedata", video_embed_dim=59, seed=42):
        if data not in GRID_LENGTHS:
            raise ValueError(f"Unknown training dataset: {data}")
        if duration_frame <= 0 or video_embed_dim <= 0:
            raise ValueError("Duration and video embedding dimension must be positive")
        if start_index is not None and start_index < 0:
            raise ValueError("start_index must be nonnegative or None")
        self.audio_pretraining, self.start_index = audio_pretraining, start_index
        self.duration_frame, self.video_embed_dim = duration_frame, video_embed_dim
        self.grid_feature_length, self.seed = GRID_LENGTHS[data], seed
        # Persistent DataLoader workers see epoch changes through shared CPU storage.
        self._epoch = torch.zeros((), dtype=torch.int64).share_memory_()

    def set_epoch(self, epoch):
        self._epoch.fill_(int(epoch))

    def format_sample(self, key, video, audio):
        if not torch.is_tensor(video) or not torch.is_tensor(audio):
            raise ValueError(f"{key}: video and audio features must be tensors")
        if video.ndim != 4 or audio.ndim != 2 or audio.shape[-1] != 64:
            raise ValueError(f"{key}: expected video [T,H,W,C] and audio [T,64]")
        if video.shape[0] != audio.shape[0] or video.shape[-1] < self.video_embed_dim:
            raise ValueError(f"{key}: misaligned audio/video lengths or insufficient video embedding dimensions")
        if ((video.shape[1] + 1) // 2) * ((video.shape[2] + 1) // 2) != self.grid_feature_length // 4:
            raise ValueError(f"{key}: spatial grid is incompatible with the dataset's stride-2 aggregator")
        if any(not value.is_floating_point() or not torch.isfinite(value).all() for value in (video, audio)):
            raise ValueError(f"{key}: features must be finite floating point tensors")
        available = len(video) - self.duration_frame
        if available < 0:
            raise ValueError(f"Clip shorter than duration: {key}")
        if self.start_index is None:
            # Sample-id/epoch-based cropping is independent of worker/order/backend.
            digest = hashlib.sha256(f"{self.seed}:{int(self._epoch)}:{key}".encode()).digest()
            start = random.Random(int.from_bytes(digest[:8], "little")).randint(0, available)
        else:
            start = self.start_index
            if start > available:
                raise ValueError(f"{key}: start_index + duration exceeds clip length")
        stop = start + self.duration_frame
        result = {"audio_feature": audio[start:stop], "sample_id": key}
        if not self.audio_pretraining:
            result["video_feature"] = video[start:stop, ..., :self.video_embed_dim]
        return result


class FeatureFileDataset(Dataset, FeatureFormatter):
    """Map-style Dataset backed by tensor pairs in manifest order, CSV-filtered."""
    def __init__(self, manifest_path, csv_filter=None, **format_options):
        FeatureFormatter.__init__(self, **format_options)
        self.manifest_path = Path(manifest_path).resolve()
        self.manifest = json.loads(self.manifest_path.read_text())
        rows = self.manifest.get("samples", [])
        keys = [row["id"] for row in rows]
        if not rows or len(set(keys)) != len(keys):
            raise ValueError("Files manifest must have unique, nonempty sample ids")
        selected = read_filter(csv_filter)
        if selected is not None and not selected <= set(keys):
            raise ValueError("Training CSV contains keys missing from the files manifest")
        self.samples = [row for row in rows if selected is None or row["id"] in selected]
        for row in self.samples:
            for kind in ("video", "audio"):
                if kind not in row or not (self.manifest_path.parent / row[kind]).is_file():
                    raise FileNotFoundError(f"Missing {kind} tensor for {row['id']} in files manifest")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        row = self.samples[index]
        video, audio = [torch.load(self.manifest_path.parent / row[kind], map_location="cpu", weights_only=True)
                        for kind in ("video", "audio")]
        return self.format_sample(row["id"], video, audio)


class EpochRandomSampler(Sampler):
    """Epoch-local order independent of worker initialization RNG draws."""
    def __init__(self, dataset):
        self.dataset = dataset

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.dataset.seed + int(self.dataset._epoch))
        return iter(torch.randperm(len(self.dataset), generator=generator).tolist())

    def __len__(self):
        return len(self.dataset)


def shard_keys(shards, manifest_path=None):
    """Use saved inventory when available; otherwise read tar headers only."""
    inventory = {}
    if manifest_path is not None:
        manifest = json.loads(Path(manifest_path).read_text())
        if all("shard" in row for row in manifest.get("samples", [])) and manifest.get("samples"):
            for row in manifest["samples"]:
                name = str((Path(manifest_path).parent / row["shard"]).resolve())
                inventory.setdefault(name, []).append(row["id"])
    result = []
    for path in shards:
        path = str(Path(path).resolve())
        if path in inventory:
            keys = inventory[path]
        else:
            with tarfile.open(path, mode="r:") as archive:
                video, audio = [], []
                for member in archive:
                    if member.name.endswith(".video.pth"):
                        video.append(member.name[:-len(".video.pth")])
                    elif member.name.endswith(".audio.pth"):
                        audio.append(member.name[:-len(".audio.pth")])
            if sorted(video) != sorted(audio):
                raise ValueError(f"Unpaired video/audio members in {path}")
            keys = video
        if len(keys) != len(set(keys)):
            raise ValueError(f"Duplicate sample keys in {path}")
        result.append(keys)
    return result


class OGameDataPipe(wds.DataPipeline, FeatureFormatter):
    def __init__(self, shard_dir, shard_pattern, csv_filter=None, shuffle_size=10000,
                 seed=42, audio_pretraining=False, start_index=None, duration_frame=360,
                 data="ogamedata", video_embed_dim=146, manifest_path=None):
        if shuffle_size < 1:
            raise ValueError("Shuffle size must be positive")
        self.shuffle_size = shuffle_size
        self.key_set = read_filter(csv_filter)
        self.shards = _expand_shards(os.path.join(shard_dir, shard_pattern))
        manifest_path = resolve_manifest(shard_dir, manifest_path)
        if manifest_path is not None:
            manifest = json.loads(manifest_path.read_text())
            if "shards" in manifest and "samples" in manifest:
                expected_keys = {sample["id"] for sample in manifest["samples"]}
                if self.key_set is not None and not self.key_set <= expected_keys:
                    raise ValueError("Training CSV contains keys missing from the packed manifest")
                expected_shards = {(manifest_path.parent / shard["path"]).resolve() for shard in manifest["shards"]}
                if {Path(shard).resolve() for shard in self.shards} != expected_shards:
                    raise ValueError("Training shard files differ from the packed manifest")
        self.manifest_path = manifest_path
        wds.DataPipeline.__init__(self,
            # Split a common sorted order before any rank-local randomization.
            wds.SimpleShardList(self.shards), wds.split_by_node, wds.split_by_worker,
            self._shuffle_shards, wds.tarfile_to_samples(),
            wds.select(self._selected), wds.decode(safe_tensor_decoder), wds.map(self._slice_and_format))
        # DataPipeline's cooperative super() also reaches FeatureFormatter;
        # apply requested formatting after that default initialization.
        FeatureFormatter.__init__(self, audio_pretraining, start_index, duration_frame, data, video_embed_dim, seed)

    def _selected(self, sample):
        return self.key_set is None or sample["__key__"] in self.key_set

    def _shuffle_shards(self, source):
        # Recreate the RNG from shared epoch state inside each worker. Resume
        # can reconstruct the same order without checkpointing worker RNGs.
        return wds.shuffle(self.shuffle_size, rng=random.Random(self.seed + int(self._epoch)))(source)

    def _slice_and_format(self, sample):
        return self.format_sample(sample["__key__"], sample["video.pth"], sample["audio.pth"])

    def __len__(self):
        if self.key_set is None:
            raise RuntimeError("Length cannot be determined without csv_filter")
        return len(self.key_set)


def set_data_epoch(loader, epoch):
    """Set reproducible per-sample crops, including persistent worker copies."""
    if hasattr(loader, "set_epoch"):
        loader.set_epoch(epoch)
    target = getattr(loader, "dataset", None)
    if target is not None and hasattr(target, "set_epoch"):
        target.set_epoch(epoch)
        generator = getattr(loader, "generator", None)
        if generator is not None:
            generator.manual_seed(target.seed + int(epoch))


def build_dataloader(shard_pattern, shard_dir, csv_path, batch_size, num_workers=4,
                     audio_pretraining=False, seed=42, pin_memory=True,
                     persistent_workers=True, prefetch_factor=2, shuffle_size=10000,
                     start_time=0, duration=10., video_fps=30, drop_last=True,
                     n_epochs=400, data="ogamedata", video_embed_dim=146,
                     backend="webdataset", manifest_path=None):
    if batch_size < 1 or num_workers < 0 or n_epochs < 1:
        raise ValueError("Batch size and epoch count must be positive; workers must be nonnegative")
    frames = duration * video_fps
    if not math.isfinite(frames) or frames <= 0 or not math.isclose(frames, round(frames)):
        raise ValueError("Duration must contain a positive integer number of video frames")
    start_index = None
    if start_time is not None and start_time >= 0:
        start_frames = start_time * video_fps
        if not math.isfinite(start_frames) or not math.isclose(start_frames, round(start_frames)):
            raise ValueError("Start time must align to an integer video frame")
        start_index = round(start_frames)
    format_options = dict(audio_pretraining=audio_pretraining, seed=seed,
                          start_index=start_index,
                          duration_frame=round(frames), data=data, video_embed_dim=video_embed_dim)
    worker_options = dict(persistent_workers=persistent_workers, prefetch_factor=prefetch_factor) if num_workers else {}
    if backend == "files":
        if n_epochs != 1:
            raise ValueError("Files DataLoader is one finite epoch; use n_epochs=1 and an outer epoch loop")
        manifest_path = resolve_manifest(shard_dir, manifest_path)
        if manifest_path is None:
            raise FileNotFoundError("Files backend requires a packed manifest.json or --data-manifest")
        dataset = FeatureFileDataset(manifest_path, csv_filter=csv_path, **format_options)
        loader = DataLoader(dataset, batch_size=batch_size,
                            sampler=EpochRandomSampler(dataset) if shuffle_size > 1 else None,
                            generator=torch.Generator().manual_seed(seed), num_workers=num_workers,
                            pin_memory=pin_memory, collate_fn=tensor_only_collate,
                            drop_last=drop_last, **worker_options)
        if not len(loader):
            raise ValueError("Files loader has zero batches; reduce batch size or disable drop_last")
        # No DistributedSampler: Accelerator.prepare shards this ordinary loader.
        return loader, dataset.grid_feature_length, len(dataset)
    if backend != "webdataset":
        raise ValueError(f"Unknown feature backend: {backend}")
    dataset = OGameDataPipe(shard_dir, shard_pattern, csv_filter=csv_path, shuffle_size=shuffle_size,
                           manifest_path=manifest_path, **format_options)
    n_samples = len(dataset)
    rank, world_size, _, _ = wds.utils.pytorch_worker_info()
    rank_samples = n_samples
    if world_size > 1:
        inventory = shard_keys(dataset.shards, dataset.manifest_path)
        keys = [key for group in inventory for key in group if key in dataset.key_set]
        if len(keys) != len(set(keys)) or set(keys) != dataset.key_set:
            raise ValueError("Distributed shard inventory contains duplicate or missing CSV keys")
        counts = [sum(key in dataset.key_set for group in inventory[node::world_size] for key in group)
                  for node in range(world_size)]
        batches = [(count // batch_size if drop_last else math.ceil(count / batch_size)) for count in counts]
        if len(set(batches)) != 1 or not batches[0]:
            raise ValueError(f"WebDataset requires balanced nonempty rank batch counts; samples={counts}, batches={batches}. Repack balanced shards or use files backend.")
        rank_samples = counts[rank]
    n_batches = rank_samples // batch_size if drop_last else math.ceil(rank_samples / batch_size)
    if not n_batches:
        raise ValueError("WebDataset loader has zero batches; reduce batch size or disable drop_last")
    loader = wds.WebLoader(dataset, batch_size=None, num_workers=num_workers,
                           pin_memory=pin_memory, **worker_options)
    # Batch only after workers merge, so drop_last drops one global tail.
    loader = loader.batched(batch_size, collation_fn=tensor_only_collate, partial=not drop_last).repeat(nepochs=n_epochs)
    loader = loader.with_length(n_batches * n_epochs)
    loader.set_epoch = dataset.set_epoch
    return loader, dataset.grid_feature_length, n_samples
