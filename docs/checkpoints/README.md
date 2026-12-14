# Models and VAE

[Overview](../../README.md) · [Training](../training/README.md) · [Inference](../inference/README.md)

Use the assets for the same dataset together. Prepare the SoundReactor EMA
weights and the VAE checkpoint below before running inference or feature extraction.

## Download from Hugging Face

Run from the SoundReactor repository root in the shared environment. All
SoundReactor and VAE weights are in
[Sony/SoundReactor](https://huggingface.co/Sony/SoundReactor).
For private repository access, run `huggingface-cli login` first.

```bash
HF_HUB_OFFLINE=0 python scripts/download_assets.py \
  --model-repo Sony/SoundReactor --dataset both --output assets/hf
```

The output directory must be new or empty. This downloads the EMA weights,
PCA and latent statistics for each dataset, the matching VAE and configuration,
and the official DINOv2 source and weights. Use `--dataset ogame` or
`--dataset vggsound` to download one model. Pass
`--assets assets/hf/assets.json` to preprocessing and inference.

Use `--model-revision` to select a specific HF revision for both the model and
VAE. To reuse an existing DINOv2 installation, provide both `--dino-repo PATH` and
`--dino-weights PATH`; the files are copied into the output bundle.
`--skip-dino` downloads only the assets needed for cached-feature inference.
For Docker, prepare the bundle on the host before mounting `assets/` read-only.

## Required assets

| Asset key | File or directory | Used by |
| --- | --- | --- |
| `ema` | SoundReactor EMA checkpoint | Inference |
| `vae` | Audio VAE checkpoint | Feature extraction and waveform decoding |
| `pca` | DINO feature PCA transform | Data packing and inference |
| `stats` | `z_stats.pt` containing audio-latent mean/std | Data packing, training and inference |
| `dino_repo` | Local DINOv2 source checkout | Feature extraction and raw-video inference |
| `dino_weights` | `dinov2_vits14_reg4_pretrain.pth` weights | Feature extraction and raw-video inference |
| `vae_config` | Optional VAE configuration override | Defaults to the dataset's bundled JSON |

The EMA checkpoint is sufficient; a separate base model checkpoint is not
required. Cached-feature inference does not load DINOv2. Keep the PCA, latent statistics and VAE paired with the selected
model; equal tensor dimensions do not make different transforms interchangeable.

| Setting | OGameData | VGGSound |
| --- | --- | --- |
| Dataset flag | `ogame` | `vggsound` |
| ECT model | GNSE-T2, step 200,000 | GNSE-T2, step 200,000 |
| PCA dimensions | 59 | 146 |
| Audio latents | 64 dimensions at 30 Hz | 64 dimensions at 30 Hz |
| Original context | 8 seconds | 8 seconds |

Architecture and sampling defaults are in
[configs/checkpoints](../../configs/checkpoints); training defaults are in
[configs/training](../../configs/training).

## VAE checkpoints

Use the 48 kHz stereo VAEs from
[SonyResearch/soundreactor_vae](https://github.com/SonyResearch/soundreactor_vae).
Both variants and their configurations are included in the same
[HF repository](https://huggingface.co/Sony/SoundReactor/tree/main/vae):

| Dataset | HF checkpoint path | Encoder | Decoder |
| --- | --- | --- | --- |
| OGameData | `vae/noncausal_causal/vae.ckpt` | Noncausal | Causal |
| VGGSound | `vae/causal/vae.ckpt` | Causal | Causal |

The downloader selects the matching VAE and configuration automatically.
Both variants use 64-dimensional latents at 30 Hz. The original checkpoint names
are `sr_noncausal_causal_ds_1600_dim_64.ckpt` and
`sr_causal_ds_1600_dim_64.ckpt`, respectively.

## DINOv2 setup

Both datasets use **DINOv2 ViT-S/14 register tokens**
(`dinov2_vits14_reg`). The asset downloader obtains the source and backbone
weights from [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2)
automatically. For manual setup, run the following from the repository root in
the shared Python environment.
For Docker, prepare these files on the host before mounting `assets/` read-only.

```bash
python - <<'PY'
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

target = Path("assets/shared/dinov2-0")
target.mkdir(parents=True, exist_ok=True)
urlretrieve("https://github.com/facebookresearch/dinov2/archive/refs/heads/main.zip",
            target / "source.zip")
with ZipFile(target / "source.zip") as archive:
    archive.extractall(target)
(target / "dinov2-main").rename(target / "repo")
(target / "source.zip").unlink()
urlretrieve("https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_reg4_pretrain.pth",
            target / "weights.pth")
PY
```

The asset template already points both datasets to these files:

```json
{
  "dino_repo": "shared/dinov2-0/repo",
  "dino_weights": "shared/dinov2-0/weights.pth"
}
```

These paths resolve from `assets/assets.json`. The shared environment provides
the dependencies; DINOv2 is loaded directly from this local source directory.
Verify that the model and weights load on CPU:

```bash
XFORMERS_DISABLED=1 python - <<'PY'
import torch

model = torch.hub.load("assets/shared/dinov2-0/repo", "dinov2_vits14_reg",
                       source="local", pretrained=False)
state = torch.load("assets/shared/dinov2-0/weights.pth",
                   map_location="cpu", weights_only=True)
model.load_state_dict(state, strict=True)
print("DINOv2 ViT-S/14 with registers loaded successfully")
PY
```

## Set asset paths manually

For existing local checkpoints, one possible layout is:

```text
assets/
  assets.json
  ogame/{ema.pt,pca.pth,z_stats.pt}
  ogame/sr_noncausal_causal_ds_1600_dim_64.ckpt
  vggsound/{ema.pt,pca.pth,z_stats.pt}
  vggsound/sr_causal_ds_1600_dim_64.ckpt
  shared/dinov2-0/repo/
  shared/dinov2-0/weights.pth
```

```bash
mkdir -p assets
cp configs/assets.example.json assets/assets.json
```

Edit `assets/assets.json` to match your files. Its paths are relative to the
JSON file, so this layout works both natively and with the documented Docker
mounts. The top-level keys are `ogame` and `vggsound`; you only need to prepare
the dataset you will use. Use `--assets assets/assets.json` in preprocessing
and inference commands. Existing bundles with their own `assets.json` can be
used directly without copying the template.

## Export an existing set of weights

If your checkpoints are stored in different locations, create an asset JSON
pointing to them and export a self-contained directory:

```bash
python scripts/prepare_assets.py \
  --source-assets source-assets.json --output outputs/asset-bundle
```

The output directory must be new or empty. The exporter writes EMA and
VAE weights, copies PCA/statistics and DINOv2 assets, and creates `assets.json`
with relative paths. Pass `--assets outputs/asset-bundle/assets.json` to use the
bundle, and use its PCA/statistics paths when packing data. Use `--dataset ogame`
or `--dataset vggsound` to export one model, or `--skip-dino` for cached-feature
inference only.

Exported EMA weights are for inference. Add `--include-base` to also export
`model.pt` when preparing weights for training initialization. To resume a
training run, use its full checkpoint directory as shown in the
[training guide](../training/README.md#checkpoints-and-resume).

To prepare one Hugging Face repository containing SoundReactor and VAE weights:

```bash
python scripts/prepare_hf_release.py \
  --source-assets source-assets.json --output outputs/hf-release \
  --model-repo Sony/SoundReactor
```

Upload the contents of `outputs/hf-release/soundreactor/` to the model repository
root. It contains `ogame/`, `vggsound/`, `vae/` and a Model Card. Supply each
weight license with `--model-license-id` / `--model-license-file` and
`--vae-license-id` / `--vae-license-file` before publication.
