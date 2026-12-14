"""CPU checks for transform fitting, feature schemas, and both data backends."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("preprocess_release", ROOT / "scripts/preprocess.py")
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)
from data.webdataset_ogamedata import build_dataloader, set_data_epoch


def load(pack, backend, **options):
    manifest = json.loads((pack / "manifest.json").read_text())
    defaults = dict(shard_pattern="data-%06d.tar", shard_dir=pack / "shards", csv_path=pack / "train.csv",
                    batch_size=2, num_workers=0, pin_memory=False, persistent_workers=False,
                    shuffle_size=1, start_time=0, duration=6 / 30, n_epochs=1, data="ogamedata",
                    video_embed_dim=manifest["video_embed_dim"], drop_last=False,
                    backend=backend, manifest_path=pack / "manifest.json")
    defaults.update(options)
    return build_dataloader(**defaults)[0]


@pytest.fixture()
def source(tmp_path):
    root = tmp_path / "raw"
    root.mkdir()
    rng = np.random.default_rng(7)
    samples = []
    for index in range(3):
        key = f"clip{index}"
        video = rng.normal(size=(6, 18, 30, 384)).astype(np.float16)
        audio = torch.from_numpy(rng.normal(size=(6, 64)).astype(np.float32))
        np.save(root / f"{key}.video.npy", video)
        torch.save(audio, root / f"{key}.audio.pt")
        samples.append(dict(id=key, video=f"{key}.video.npy", audio=f"{key}.audio.pt",
                            source_video=f"/source/{key}.mp4", source_audio=f"/source/{key}.flac"))
    manifest = dict(schema_version=1, dataset="ogame", split="train", frames=6,
                    duration_seconds=6 / 30, profile=release.PROFILES["ogame"], samples=samples)
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest))
    pca, stats = tmp_path / "pca.pth", tmp_path / "stats.pt"
    torch.save(dict(mean=torch.zeros(384), components=torch.eye(384)[:59]), pca)
    torch.save(dict(z_mean=torch.arange(64).float(), z_std=torch.linspace(.5, 2, 64)), stats)
    return SimpleNamespace(features=path, pca=pca, z_stats=stats, asset_mode="reused", format="both",
                           shard_maxcount=1, shard_maxbytes=100_000_000, output=tmp_path / "packed")


@pytest.fixture()
def packed(source):
    release.pack(source)
    return source.output


def by_id(loader):
    result = {}
    for batch in loader:
        for index, key in enumerate(batch["sample_id"]):
            assert key not in result
            result[key] = (batch["video_feature"][index], batch["audio_feature"][index])
    return result


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("start,duration", [(0, 6/30), (1/30, 3/30), (None, 3/30)])
def test_files_and_webdataset_identical_samples_and_crops(packed, workers, start, duration):
    kwargs = dict(num_workers=workers, start_time=start, duration=duration)
    files, shards = load(packed, "files", **kwargs), load(packed, "webdataset", **kwargs)
    assert isinstance(files, DataLoader)
    set_data_epoch(files, 8)
    set_data_epoch(shards, 8)
    left, right = by_id(files), by_id(shards)
    assert left.keys() == right.keys()
    for key in left:
        assert all(torch.equal(a, b) for a, b in zip(left[key], right[key]))
        # Both retain raw audio; applying the same trainer stats stays exact.
        stats = torch.load(packed / "z_stats.pt", weights_only=True)
        assert torch.equal(.5*(left[key][1]-stats["z_mean"])/stats["z_std"],
                           .5*(right[key][1]-stats["z_mean"])/stats["z_std"])


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("drop,expected", [(True, 1), (False, 2)])
def test_global_batching_length_is_finite(packed, workers, drop, expected):
    for backend in ("files", "webdataset"):
        loader = load(packed, backend, num_workers=workers, drop_last=drop)
        assert len(loader) == expected
        assert sum(1 for _ in loader) == expected
    repeated = load(packed, "webdataset", num_workers=workers, drop_last=drop, n_epochs=2)
    assert len(repeated) == expected * 2
    assert sum(1 for _ in repeated) == expected * 2


def test_fit_is_train_only_and_paired_provenance(source, tmp_path):
    args = SimpleNamespace(features=source.features, output=tmp_path / "fit", variance=None,
                           components=4, max_vectors_per_clip=100, seed=91)
    release.fit(args)
    info = json.loads((args.output / "fit_manifest.json").read_text())
    assert info["audio_token_count"] == 18 and info["pca_vector_count"] == 300
    audio = torch.cat([torch.load(source.features.parent / f"clip{i}.audio.pt", weights_only=True) for i in range(3)])
    stats = torch.load(args.output / "z_stats.pt", weights_only=True)
    torch.testing.assert_close(stats["z_mean"], audio.mean(0))
    torch.testing.assert_close(stats["z_std"], audio.std(0, correction=0))
    source.asset_mode, source.pca, source.z_stats = "fitted", args.output / "pca.pth", args.output / "z_stats.pt"
    source.output = tmp_path / "fit-packed"
    release.pack(source)
    assert json.loads((source.output / "manifest.json").read_text())["video_embed_dim"] == 4
    source.z_stats = tmp_path / "wrong-stats.pt"
    torch.save(dict(z_mean=torch.zeros(64), z_std=torch.ones(64)), source.z_stats)
    with pytest.raises(ValueError, match="unmodified pair"):
        release.pack(source)
    manifest = json.loads(source.features.read_text())
    manifest["split"] = "test"
    source.features.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="split=train"):
        release.fit(args)


def test_stable_moments_large_offset():
    values = np.random.default_rng(4).normal(size=(30, 3)) + 1e8
    moments = release.RunningMoments(3, covariance=True)
    for chunk in np.array_split(values, 7):
        moments.update(chunk)
    np.testing.assert_allclose(moments.mean, values.mean(0), atol=1e-7, rtol=0)
    np.testing.assert_allclose(moments.m2 / 29, np.cov(values.T), rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize("dataset", ["ogame", "vggsound"])
@pytest.mark.parametrize("contents", [
    "video_folder\nclip.mp4\n",
    "video_path,audio_path\nclip.mp4,\n",
    "video_path,audio_path\nclip.mp4,   \n",
])
def test_sources_use_video_audio_when_audio_path_is_omitted(tmp_path, dataset, contents):
    video = tmp_path / "clip.mp4"
    video.touch()
    csv = tmp_path / "input.csv"
    csv.write_text(contents)
    assert release.read_sources(csv, dataset) == [dict(id="clip", video=str(video), audio=str(video))]


@pytest.mark.parametrize("dataset", ["ogame", "vggsound"])
@pytest.mark.parametrize("audio_name", ["separate.wav", "clip.mp4"])
def test_explicit_audio_path_takes_priority_over_audio_root(tmp_path, dataset, audio_name):
    video = tmp_path / "clip.mp4"
    video.touch()
    (tmp_path / "separate.wav").touch()
    csv = tmp_path / "input.csv"
    csv.write_text(f"id,video_path,audio_path\nexample,clip.mp4,{audio_name}\n")
    source = release.read_sources(csv, dataset, audio_root=tmp_path / "unused-root")[0]
    assert source == dict(id="example", video=str(video), audio=str(tmp_path / audio_name))


def test_explicit_ogame_audio_root_retains_separated_sfx_lookup(tmp_path):
    folder = tmp_path / "videos" / "scene"
    folder.mkdir(parents=True)
    video = folder / "clip.mp4"
    video.touch()
    csv = tmp_path / "input.csv"
    csv.write_text("video_path\nvideos/scene/clip.mp4\n")
    audio_root = tmp_path / "sfx"
    expected = audio_root / "scene" / "clip_sfx.flac"
    with pytest.raises(FileNotFoundError, match="separated SFX"):
        release.read_sources(csv, "ogame", audio_root=audio_root)
    expected.parent.mkdir(parents=True)
    expected.touch()
    assert release.read_sources(csv, "ogame", audio_root=audio_root)[0]["audio"] == str(expected)
    assert release.read_sources(csv, "vggsound", audio_root=audio_root)[0]["audio"] == str(video)
    csv.write_text("video_path,audio_path\nvideos/scene/clip.mp4,missing.wav\n")
    with pytest.raises(FileNotFoundError, match="missing.wav"):
        release.read_sources(csv, "ogame", audio_root=audio_root)


@pytest.mark.parametrize("dataset", ["ogame", "vggsound"])
def test_sources_reject_duplicate_ids(tmp_path, dataset):
    (tmp_path / "clip.mp4").touch()
    csv = tmp_path / "input.csv"
    csv.write_text("video_folder\nclip.mp4\nclip.mp4\n")
    with pytest.raises(ValueError, match="Duplicate sample"):
        release.read_sources(csv, dataset)


def test_inventory_rejects_missing_shards_and_unequal_rank_batches(packed, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "0")
    with pytest.raises(ValueError, match="balanced nonempty"):
        load(packed, "webdataset", batch_size=1)
    # Files are deliberately NOT distributed here: Accelerator owns sharding.
    assert len(load(packed, "files", batch_size=1)) == 3
    monkeypatch.delenv("WORLD_SIZE")
    monkeypatch.delenv("RANK")
    (packed / "shards/data-000002.tar").unlink()
    with pytest.raises(ValueError, match="shard files differ"):
        load(packed, "webdataset")


def test_validation_rejects_modified_tensor(packed):
    manifest = json.loads((packed / "manifest.json").read_text())
    path = packed / manifest["samples"][0]["audio"]
    torch.save(torch.full((6, 64), float("nan")), path)
    with pytest.raises(ValueError, match="Modified audio"):
        release.validate_manifest(packed / "manifest.json")
    with pytest.raises(ValueError, match="finite floating"):
        next(iter(load(packed, "files")))


@pytest.mark.parametrize('backend', ['files', 'webdataset'])
def test_zero_batches_fail_fast(packed, backend):
    with pytest.raises(ValueError, match='zero batches'):
        load(packed, backend, batch_size=16, drop_last=True)


@pytest.mark.parametrize('backend', ['files', 'webdataset'])
def test_epoch_replay_with_persistent_workers(packed, backend):
    loader = load(packed, backend, num_workers=2, persistent_workers=True,
                  shuffle_size=4, start_time=None, duration=3/30)
    set_data_epoch(loader, 9)
    first = by_id(loader)
    set_data_epoch(loader, 12)
    by_id(loader)
    set_data_epoch(loader, 9)
    repeated = by_id(loader)
    assert list(first) == list(repeated)
    for key in first:
        assert all(torch.equal(left, right) for left, right in zip(first[key], repeated[key]))


@pytest.mark.parametrize("dataset", ["ogame", "vggsound"])
@pytest.mark.parametrize("legacy_keys,explicit_config", [(False, False), (False, True), (True, True)])
def test_extraction_assets_normalize_vae_keys(tmp_path, dataset, legacy_keys, explicit_config):
    (tmp_path / "vae.pt").touch()
    (tmp_path / "dino.pth").touch()
    (tmp_path / "dino").mkdir()
    variant = release.PROFILES[dataset]["vae_variant"]
    config_path = ROOT / f"src/modules_2/stable_audio_tools/configs/model_configs/autoencoders/stable_audio_2_0_vae_gnse_ds_1600_dim_64_{variant}.json"
    (tmp_path / "vae_config.json").write_text(config_path.read_text())
    vae_key, config_key = ("codec", "codec_config") if legacy_keys else ("vae", "vae_config")
    values = {vae_key: "vae.pt", "dino_repo": "dino", "dino_weights": "dino.pth"}
    if explicit_config:
        values[config_key] = "vae_config.json"
    assets = tmp_path / "assets.json"
    assets.write_text(json.dumps({dataset: values}))
    paths, config = release.asset_paths(assets, dataset)
    assert set(paths) == {"vae", "vae_config", "dino_repo", "dino_weights"}
    assert paths["vae"] == tmp_path / "vae.pt"
    assert paths["vae_config"] == (tmp_path / "vae_config.json" if explicit_config else config_path)
    assert bool(config["model"]["encoder"]["config"].get("causal")) == release.PROFILES[dataset]["encoder_causal"]


@pytest.mark.parametrize("canonical,legacy", [("vae", "codec"), ("vae_config", "codec_config")])
def test_extraction_assets_reject_conflicting_aliases(tmp_path, canonical, legacy):
    assets = tmp_path / "assets.json"
    assets.write_text(json.dumps({canonical: "one.pt", legacy: "different.pt"}))
    with pytest.raises(ValueError, match="[Cc]onflict"):
        release.asset_paths(assets, "ogame")
