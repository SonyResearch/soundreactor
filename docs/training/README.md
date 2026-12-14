# Training

[Overview](../../README.md) · [Environment](../../docker/README.md) · [Inference](../inference/README.md)

Training has two stages: **Diffusion pre-training**, followed by **ECT training**.
Both use cached video features and audio latents from a pretrained VAE.

## Before you start

Set up the [shared environment](../../docker/README.md) and use the
[asset downloader](../checkpoints/README.md#download-from-hugging-face) to prepare
`assets/hf/assets.json`. It includes DINOv2, the matching VAE, PCA and latent
statistics for each dataset.
Run commands from the repository root with a CUDA GPU. Use new output directories
for preprocessing and new experiments.

The examples use OGameData. For VGGSound, use `--dataset vggsound`, paths under
`data/vggsound`, and the matching VGGSound assets. GPU selection is described in
the environment guide.

## Prepare data

### Source videos and audio

For videos that already contain audio, create `data/ogame/train.csv` with just
video paths:

```csv
id,video_path
clip_0001,videos/clip_0001.mp4
clip_0002,videos/clip_0002.mp4
```

By default, omitting `audio_path` uses the video's first audio stream for both
OGameData and VGGSound. To use separate audio, add the optional column; blank cells still
use the corresponding video's audio:

```csv
id,video_path,audio_path
clip_0001,videos/clip_0001.mp4,sfx/clip_0001_sfx.flac
clip_0002,videos/clip_0002.mp4,
```

A nonempty `audio_path` takes precedence and may point to an audio file or an
MP4 with audio. Videos without an audio stream require a separate `audio_path`.

For an existing OGameData SFX directory, `extract --audio-root DIR` selects
`DIR/<video-parent-name>/<video-stem>_sfx.flac` for rows without `audio_path`.
A missing SFX file is an error when this option is used.

Relative media paths resolve against the CSV directory. IDs must be unique and
contain only letters, digits, `_` or `-`. Video and audio must be aligned, start
at timestamp zero and contain at least the requested duration. Keep training
and evaluation samples in separate CSVs.

### Extract and pack features

```bash
python scripts/preprocess.py extract \
  --dataset ogame --csv data/ogame/train.csv --split train \
  --assets assets/hf/assets.json --duration 8 --gpu 0 \
  --output data/ogame/raw

python scripts/preprocess.py pack \
  --features data/ogame/raw/manifest.json \
  --pca assets/hf/ogame/pca.pth --z-stats assets/hf/ogame/z_stats.pt \
  --asset-mode reused --format both \
  --output data/ogame/packed

python scripts/preprocess.py validate \
  --manifest data/ogame/packed/manifest.json
```

Extraction computes DINO grids and VAE latents. Packing applies PCA and writes
`manifest.json`, `train.csv`, `pca.pth`, `z_stats.pt`, tensor files in `features/`
and WebDataset shards in `shards/`. `--format files` or `--format webdataset`
stores only the chosen backend. Audio normalization is applied by the trainer;
do not normalize the saved latents again.

Use `extract --limit 2` to process a small subset first. `--video-batch-size`
controls DINO extraction batch size; `--start` selects a common video/audio offset.
Use the PCA, statistics and VAE belonging to the same dataset and checkpoint.

## Train the model

### Stage 1: Diffusion

```bash
python scripts/train.py \
  --dataset ogame --stage stage1 \
  --data-format files --feature-dir data/ogame/packed/features \
  --data-manifest data/ogame/packed/manifest.json \
  --train-csv data/ogame/packed/train.csv \
  --z-stats data/ogame/packed/z_stats.pt \
  --gpus 0 --stop-after-steps 300000 \
  --output outputs/ogame-stage1
```

This saves the OGameData stage-1 handoff at update 300,000 while keeping its
600,000-update schedule horizon. For VGGSound, use `--stop-after-steps 200000`.
Reduce memory use with `--set batch-per-gpu=1`; adjust this value for your GPU.

### Stage 2: ECT

```bash
python scripts/train.py \
  --dataset ogame --stage stage2 \
  --data-format files --feature-dir data/ogame/packed/features \
  --data-manifest data/ogame/packed/manifest.json \
  --train-csv data/ogame/packed/train.csv \
  --z-stats data/ogame/packed/z_stats.pt \
  --init-model outputs/ogame-stage1/checkpoints/model_0300000.pt \
  --init-ema outputs/ogame-stage1/checkpoints/ema_0300000.pt \
  --gpus 0 --output outputs/ogame-stage2
```

Use model and EMA files from the same stage-1 update. For the VGGSound example,
use `model_0200000.pt` and `ema_0200000.pt`. Stage 2 starts a new optimizer and
schedule from these weights.

To use WebDataset in either stage, replace
`--data-format files --feature-dir data/ogame/packed/features` with
`--data-format webdataset --shard-dir data/ogame/packed/shards`.
Keep the manifest, CSV and statistics arguments unchanged.

### Checkpoints and resume

Each experiment writes these files under `checkpoints/`:

- `model_XXXXXXX.pt` and `ema_XXXXXXX.pt`: model weights for stage handoff.
- `XXXXXXX.pt/`: optimizer, scheduler, RNG and progress for resuming that stage.
- `latest.json`: the latest saved checkpoint paths.

Saving occurs every 50,000 updates and at a `--stop-after-steps` boundary.
For a short run, use `--stop-after-steps 2 --set batch-per-gpu=1`; its weights
are named `model_0000002.pt` and `ema_0000002.pt`.

To continue stage 1 from update 300,000 to its configured horizon:

```bash
python scripts/train.py \
  --dataset ogame --stage stage1 \
  --data-format files --feature-dir data/ogame/packed/features \
  --data-manifest data/ogame/packed/manifest.json \
  --train-csv data/ogame/packed/train.csv \
  --z-stats data/ogame/packed/z_stats.pt \
  --resume outputs/ogame-stage1/checkpoints/0300000.pt \
  --gpus 0 --output outputs/ogame-stage1
```

For stage 2, repeat its command with `--resume` instead of `--init-model` and
`--init-ema`. Preserve the original recipe overrides, data, batch size, GPU count
and backend. `--stop-after-steps` counts additional updates in the current launch.

## Training settings

Defaults are defined in [ogame.json](../../configs/training/ogame.json) and
[vggsound.json](../../configs/training/vggsound.json).

| Setting | OGame Diffusion | OGame ECT | VGGSound Diffusion | VGGSound ECT |
| --- | ---: | ---: | ---: | ---: |
| Noise augmentation maximum | 0.3 | 0.3 | 0.8 | 0.3 |
| Batch per GPU | 16 | 24 | 16 | 16 |
| Diffusion batch multiplier | 12 | 8 | 8 | 4 |
| LR warmup updates | 1,000 | 1,000 | 5,000 | 5,000 |
| Schedule horizon | 600,000 | 200,000 | 400,000 | 200,000 |
| `P-mean` / `P-std` | −0.4 / 1.0 | −0.8 / 1.6 | −0.4 / 1.0 | −0.8 / 1.6 |

Both recipes use GNSE-T2, 8-second clips at 30 FPS, BF16, AdamW, LR `1e-4`
and EMA decay `0.9999`. ECT uses `q=2`, `d-rate=8`, `k=8`, `c=0.06`, `b=1`,
and trains the transformer and head jointly. Noise augmentation is enabled in
both stages. FP32 is available with `--set mixed-precision='"no"'`; FP16 training
is unsupported.

### Multiple GPUs

Replace `--gpus 0` with `--gpus 0,1 --num-processes 2` for DDP.
For ZeRO-2, also add `--deepspeed-config configs/training/deepspeed_zero2.json`.
Global batch size is batch per GPU multiplied by the number of GPUs.
WebDataset requires enough balanced shards to give every rank nonempty, equal
batch counts; use `pack --shard-maxcount` to control shard size.

### Ablations

Append `--set OPTION=JSON` to override a recipe value, or use `--config` with an
edited copy of the dataset recipe. Give each new experiment its own output path.

| Ablation | Options |
| --- | --- |
| Disable noise augmentation | `--set noise-augmentation=false` |
| Change noise strength | `--set noise-aug-max=0.5` |
| Change diffusion loss sampling | `--set diffusion-batch-mul=4` |
| Change the ECT schedule | `--set ect-q=4.0 --set ect-d-rate=16` |
| Train only the ECT head | `--set train-transformer=false` |
| Add four frames of video lookahead | `--video-lookahead-frames 4` |

Keep the stage-1 and stage-2 lookahead settings consistent. With `T` input frames
and lookahead `L`, training uses `T-L` audio targets; `0 ≤ L < T` is required.
Lookahead adds `L/30` seconds of input availability delay. The supplied dataset
recipes support these lookahead settings; the inference CLIs expect `L=0`.
Lookahead sampling is available through the [model API](../../src/models/sound_engine_lookahead.py).

For longer training clips, extract the full duration with `--duration 16`, pack
those features, and add `--set duration=16` to both training stages. An 8-second
cache cannot supply a 16-second training example. Start a new experiment when
changing duration. Inference-time SWA, PI and NTK settings are described in the
[inference guide](../inference/README.md).

## Fit PCA and statistics for a new model

Fit on extracted **training features only**:

```bash
python scripts/preprocess.py fit \
  --features data/ogame/raw/manifest.json --components 59 \
  --output data/ogame/fitted
```

Use `--components 146` for the VGGSound recipe, or set the recipe's
`video-embed-dim` to your chosen dimension. Pack with the fitted directory's
`pca.pth` and `z_stats.pt`, and set `--asset-mode fitted`.
The provided cached-inference CLI rejects fitted-transform manifests; use the
original transforms when generating with the supplied checkpoints.
