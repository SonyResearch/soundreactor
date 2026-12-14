# Inference and speed measurement

[Overview](../../README.md) · [Environment](../../docker/README.md) · [Checkpoints](../checkpoints/README.md) · [Training](../training/README.md)

Set up the [shared environment](../../docker/README.md), then use the
[asset download script](../checkpoints/README.md#download-from-hugging-face)
to prepare `assets/hf/assets.json`, including the matching VAE and DINOv2.
For existing local weights, follow the [manual asset setup](../checkpoints/README.md#set-asset-paths)
and pass your own JSON path with `--assets`.
Run commands from the repository root. Inference requires an NVIDIA GPU;
weights and DINOv2 assets must be available locally.

## Generate audio from a video

Place a video with at least 8 seconds of content at `data/example.mp4`, then run:

```bash
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

python scripts/infer.py \
  --dataset ogame --assets assets/hf/assets.json --gpu 0 \
  --video data/example.mp4 --duration 8 --nfe 4 \
  --output outputs/ogame-8s
```

Choose the GPU index shown by `nvidia-smi`. For VGGSound, change `--dataset` to
`vggsound` and use its matching assets. Output directories must be new or empty.

The generated stereo 48 kHz WAV is saved to `outputs/ogame-8s/audio/nfe4.wav`,
alongside its latent tensor. NFE defaults to 4. Each requested NFE generates audio
once, without timing or full-clip warmup. Use `--nfe 1 2 4` to generate all three variants.
Use `--start-seconds` to select an input offset. The video must cover the entire
requested interval; it is not looped or padded.

## Measure inference speed

Add `--measure-speed` to enable timing. `--mode both` runs E2E timing and a
separate four-stage breakdown:

```bash
python scripts/infer.py \
  --dataset ogame --assets assets/hf/assets.json --gpu 0 \
  --video data/example.mp4 --duration 8 --nfe 4 \
  --measure-speed --mode both --warmup 1 --repeats 3 \
  --output outputs/ogame-speed
```

Each mode/NFE combination receives a full-clip warmup before measurement.
`--warmup` must be at least 1; warmups are excluded from summaries.
The first measured repeat for each mode/NFE is saved under `audio/`, for example
`audio/e2e_nfe4_repeat000.wav`. The defaults are `--mode both --warmup 1 --repeats 3`;
these options require `--measure-speed`.

| Mode | Measurement |
| --- | --- |
| `e2e` | Complete generation request, synchronized at waveform-segment boundaries |
| `breakdown` | Separate request with synchronization around each processing stage |
| `both` | Both passes; use E2E rows for the overall speed comparison |

| Breakdown field | Processing stage |
| --- | --- |
| `before_ar` | Frame transfer to GPU, DINOv2, PCA, frame differences and vision aggregation |
| `ar` | Autoregressive transformer decoding |
| `diffusion` | ECT sampling and diffusion-head evaluation |
| `vae` | Latent denormalization, causal VAE decoding and waveform assembly |

`wall_s` includes per-request setup, every frame and waveform finalization.
`ttfa_ms` measures from the same request start until the first waveform segment
is complete, including setup and first-token computation. At 30 FPS, one segment
contains 1,600 stereo samples. RTF is generation time divided by audio duration.

The timed input/output boundary is **predecoded CPU frames → GPU waveform**.
Model loading, video decoding, warmup, copying output to CPU and writing files
are excluded. Video decoding is recorded separately as `input_decode_s`;
`decode_plus_*` fields add that cost to the generation measurements. Breakdown
includes extra synchronization, so its totals differ from the E2E pass.

| Output | Contents |
| --- | --- |
| `summary.csv`, `summary.json` | Results grouped by mode and NFE |
| `per_run.csv`, `runs/*.json` | Request time, RTF, first-audio latency and generation settings |
| `per_frame.csv` | Per-frame timings, including the first frame and stage breakdowns |
| `warmup.json` | Warmup measurements and diffusion-head call counts |
| `environment.json`, `input.json` | Runtime settings and input information |
| `audio/` | WAV files and latent tensors from the first measured repeat |

The dedicated `scripts/benchmark.py` command is also available for measurement.
It accepts the same speed options without `--measure-speed`; add `--save-audio`
when audio outputs are needed.

## Longer generation

Set `--duration` to generate longer audio. When `--context-mode` is omitted,
generation beyond 8 seconds uses **NTK**; 8 seconds or less uses `none`.
This applies to video inference, cached features and speed measurement.

For a video containing at least 16 seconds:

```bash
python scripts/infer.py \
  --dataset ogame --assets assets/hf/assets.json --gpu 0 \
  --video data/example-long.mp4 --duration 16 --nfe 4 \
  --output outputs/ogame-16s
```

Use `--context-mode` to select a mode explicitly:

| Context mode | Behavior |
| --- | --- |
| `ntk` | NTK-aware RoPE scaling; default beyond 8 seconds |
| `none` | Full history with the original RoPE frequencies; default up to 8 seconds |
| `swa` | Sliding-window attention over the most recent 8 seconds |
| `pi` | Positional interpolation with `factor = max(1, duration / 8)` |

PI and NTK use `factor = max(1, duration / 8)`, so 16-second generation uses
factor 2. Automatic mode selection and the factor use the effective duration
rounded to 30 FPS frames. An explicit mode takes precedence at any duration.
Add `--measure-speed` to compare latency between modes.

## Inference ablations

CUDA graphs for VAE decoding are enabled by default. Repeat the same command
with `--no-decoder-cuda-graph` and a different output directory to use eager
decoding. Add `--measure-speed` for a speed comparison. Use
`--decoder-cuda-graph` to enable graphs explicitly.

Use `--nfe 1`, `--nfe 2` or `--nfe 4` to select head evaluations per audio latent.
Use `--nfe 1 2 4` to compare all three settings in one command.
Keep the input, duration, seed and context mode fixed when comparing settings.
Sampling parameters such as AR CFG, diffusion CFG, temperature and inference
noise are in the `sampling` section of the dataset profiles:
[OGameData](../../configs/checkpoints/ogame.json) and
[VGGSound](../../configs/checkpoints/vggsound.json).
These parameters are edited in JSON rather than passed as CLI flags.

## Generate from cached features

Prepare features with the [preprocessing instructions](../training/README.md),
using the selected checkpoint's PCA and latent statistics. Pack with
`--format both` to use either ordinary PyTorch DataLoader files or WebDataset:

```bash
for backend in files webdataset; do
  python scripts/infer.py \
    --dataset ogame --assets assets/hf/assets.json --gpu 0 \
    --data-backend "$backend" --manifest data/ogame/packed/manifest.json \
    --duration 8 --nfe 4 --limit 10 \
    --output "outputs/ogame-${backend}"
done
```

Outputs include WAV files, `.latents.pt` tensors, `outputs.json` and runtime
settings. Use `--sample-id ID` for a specific sample, `--csv SUBSET.csv` for a subset,
and `--num-workers` to control data loading. Cached inference does not run DINOv2
and does not support `--measure-speed`; use `--video` for online E2E/TTFA and
stage measurements.

The cache must cover the full requested interval. `--duration` and
`--start-seconds` must align to 30 FPS frames. The selected profiles require
reused PCA/statistics; manifests created with newly fitted transforms are rejected.
Both CLIs use fixed model profiles with zero video lookahead (`L=0`). For
lookahead models, use the [model APIs](../../src/models/sound_engine_lookahead.py)
and [training options](../training/README.md).

## Docker

Use the shared image and mounts described in the
[environment guide](../../docker/README.md). Paths in `assets.json` must resolve
inside the container. Run `scripts/infer.py` with the GPU index reported by
`nvidia-smi` inside the container. Use the mounted `data/` directory for input and
`outputs/` for generated files.
