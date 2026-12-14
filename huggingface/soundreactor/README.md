---
tags:
  - soundreactor
  - video-to-audio
  - audio-generation
  - pytorch
---

# SoundReactor

[Paper and citation](https://openreview.net/forum?id=Fi3Wob8YyE) ·
[VAE code](https://github.com/SonyResearch/soundreactor_vae) ·
[Evaluation toolkit](https://github.com/SonyResearch/soundreactor_v2a_eval)

## Models

| Directory | Training data | Checkpoint | Required VAE encoder / decoder |
| --- | --- | --- | --- |
| `ogame/` | OGameData | GNSE-T2 ECT, step 200,000 | Noncausal / causal |
| `vggsound/` | VGGSound | GNSE-T2 ECT, step 200,000 | Causal / causal |

Training consists of Diffusion pre-training followed by ECT training. Each
directory contains `ema.pt`, `pca.pth`, `z_stats.pt` and `profile.json`.
Inference uses the EMA checkpoint; a separate base model checkpoint is not
required. Keep each checkpoint paired with its own PCA, statistics and VAE.

The matching VAE checkpoints and configurations are included in this repository:

| Directory | Encoder | Decoder | SoundReactor model |
| --- | --- | --- | --- |
| `vae/noncausal_causal/` | Noncausal | Causal | OGameData |
| `vae/causal/` | Causal | Causal | VGGSound |

Each VAE directory contains `vae.ckpt` and `config.json`. See the
[VAE guide](https://huggingface.co/ORG/SoundReactor/blob/main/vae/README.md) for standalone encoding and decoding.

## Generate audio

Set up the shared environment in the accompanying SoundReactor codebase, then
run these commands from its repository root. Replace `ORG/SoundReactor` with
this repository's ID.

```bash
HF_HUB_OFFLINE=0 python scripts/download_assets.py \
  --model-repo ORG/SoundReactor \
  --dataset ogame --output assets/hf

python scripts/infer.py \
  --dataset ogame --assets assets/hf/assets.json --gpu 0 \
  --video data/example.mp4 --duration 8 --nfe 4 \
  --output outputs/example
```

Use a video containing at least 8 seconds. The downloader also obtains the
matching VAE and DINOv2 ViT-S/14 with registers. Generated audio is written to
`outputs/example/audio/nfe4.wav`. Output directories must be new or empty.
For VGGSound, use `--dataset vggsound` in both commands.

NFE defaults to 4; `--nfe 1` and `--nfe 2` are also supported. Speed measurement
is optional and enabled with `--measure-speed`.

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