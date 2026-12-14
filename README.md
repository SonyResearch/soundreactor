# SoundReactor

The official implementation of SoundReactor: Frame-level Streaming Video-to-Audio Generation.

[Paper](https://openreview.net/forum?id=Fi3Wob8YyE) |
[Demo samples](https://anonymous-sr-submission.github.io/) |
[Models and VAE](docs/checkpoints/README.md) |
[Training](docs/training/README.md) |
[Inference](docs/inference/README.md) |
[Evaluation toolkit](https://github.com/SonyResearch/soundreactor_v2a_eval)

## Demo video

<video src="asset/SoundReactor_public_demo.mp4" controls playsinline preload="metadata" width="800"></video>


## Installation

Requirements: Linux x86_64, Python **3.10.16**, an NVIDIA GPU, FFmpeg/ffprobe,
libsndfile and an OpenMP runtime. Run all commands from this repository's root.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python scripts/install_environment.py
python docker/verify_environment.py
```

Training, inference and tests use the same environment. For system dependencies,
Docker and container mounts, see the [environment guide](docker/README.md).

## Pretrained models

| Training dataset | `--dataset` | Model configuration |
| --- | --- | --- |
| OGameData | `ogame` | [ogame.json](configs/checkpoints/ogame.json) |
| VGGSound | `vggsound` | [vggsound.json](configs/checkpoints/vggsound.json) |

Download the EMA checkpoints, matching VAEs, PCA and latent statistics from
[Sony/SoundReactor](https://huggingface.co/Sony/SoundReactor).
The same command also downloads the official DINOv2 ViT-S/14 with registers
source and weights:

```bash
HF_HUB_OFFLINE=0 python scripts/download_assets.py \
  --model-repo Sony/SoundReactor --dataset both --output assets/hf
```

This creates `assets/hf/assets.json` for preprocessing and inference. A separate
base model checkpoint is not required. See the
[asset guide](docs/checkpoints/README.md) for individual datasets, local assets
and the matching [SoundReactor VAEs](https://github.com/SonyResearch/soundreactor_vae).

## Generate audio

With an input video at `data/example.mp4` containing at least 8 seconds:

```bash
python scripts/infer.py \
  --dataset ogame --assets assets/hf/assets.json \
  --video data/example.mp4 --gpu 0 \
  --duration 8 --nfe 4 --output outputs/ogame-example
```

The generated audio is saved to
`outputs/ogame-example/audio/nfe4.wav`. NFE defaults to 4.
Use a new output directory for each run.
Add `--measure-speed` to enable timing with automatic warmup.
Generation beyond 8 seconds uses NTK by default; override it with `--context-mode`.

The [inference guide](docs/inference/README.md) covers NFE 1/2/4, cached-feature
inputs, longer generation, sampling ablations and streaming latency measurements.

## Training

See the [training guide](docs/training/README.md) for data preprocessing,
stage 1 (Diffusion), stage 2 (ECT), checkpoint resume and training ablations.
Both ordinary DataLoader and WebDataset inputs are supported.

## Evaluation

Use [soundreactor_v2a_eval](https://github.com/SonyResearch/soundreactor_v2a_eval)
for audio-quality and audio-visual alignment metrics. Follow that repository's
installation and usage instructions.

## Citation

To cite this repository, please use the following BibTeX entry:

```bibtex
@article{saito2026soundreactor,
  title={SoundReactor: Frame-level Streaming Video-to-Audio Generation},
  author={Koichi Saito and Julian Tanke and Christian Simon and Masato Ishii and Kazuki Shimada and Zachary Novack and Zhi Zhong and Akio Hayakawa and Takashi Shibuya and Yuki Mitsufuji},
  year={2026},
  url={https://openreview.net/forum?id=Fi3Wob8YyE}, 
  journal={Transactions on Machine Learning Research},
}
```
