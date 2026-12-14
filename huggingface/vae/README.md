---
tags:
  - soundreactor
  - audio
  - variational-autoencoder
  - pytorch
---

# SoundReactor VAE

Continuous waveform VAEs for 48 kHz stereo audio. Both variants encode audio
into 64-dimensional latents at 30 Hz, with a temporal downsampling ratio of
1,600 samples per latent.

[VAE code and usage](https://github.com/SonyResearch/soundreactor_vae) ·
[SoundReactor paper](https://openreview.net/forum?id=Fi3Wob8YyE)

## Variants

| Directory | Encoder | Decoder | SoundReactor model |
| --- | --- | --- | --- |
| `vae/noncausal_causal/` | Noncausal | Causal | OGameData |
| `vae/causal/` | Causal | Causal | VGGSound |

Each directory contains `vae.ckpt` and the matching `config.json`.
The original checkpoint names are
`sr_noncausal_causal_ds_1600_dim_64.ckpt` and
`sr_causal_ds_1600_dim_64.ckpt`, respectively.

Both VAEs were trained on AudioSet and WavCaps. The SoundReactor dataset names
above identify which model uses each VAE, rather than the VAE training data.

## Download and use

Download the desired variant with `huggingface_hub`:

```python
from huggingface_hub import hf_hub_download

repo_id = "ORG/SoundReactor"
variant = "causal"  # Use "noncausal_causal" for the OGameData model.
checkpoint = hf_hub_download(repo_id, f"vae/{variant}/vae.ckpt")
config = hf_hub_download(repo_id, f"vae/{variant}/config.json")
print(checkpoint, config)
```

Both variants are distributed in the same repository as the SoundReactor model
weights. Replace the example repository ID with that repository. For standalone audio
encoding, decoding or reconstruction, follow the
[VAE codebase instructions](https://github.com/SonyResearch/soundreactor_vae)
using the downloaded checkpoint and configuration. Both variants use the causal
VAE implementation with their respective encoder/decoder settings.

For SoundReactor video-to-audio generation, its `scripts/download_assets.py`
selects the matching VAE automatically and writes the paths into `assets.json`.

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
