# Standalone release validation

[Overview](../../README.md) · [Training](../training/README.md) · [Inference](../inference/README.md)

Validation date: **2026-12-01 UTC**. The checks below ran against this standalone
source tree in a new isolated Python environment. Detailed, machine-independent
results are in [results.json](results.json); all 20 timing rows are in
[benchmarks.csv](benchmarks.csv). Private source paths and training data are not
part of this source distribution.

## Environment and scope

Linux x86_64, Python 3.10.16, PyTorch 2.5.1+cu121, NVIDIA H100 PCIe,
PyTorch SDPA, BF16 model/VAE execution. The VGGSound DINO path uses FP16,
as specified by its profile. Training GPU checks use BF16 only.

The new venv has no system or user site-packages. To avoid duplicating large CUDA
packages, it was seeded with hardlinked package payloads from a previously
lock-verified clean venv; this was **not a second full network reinstall**.
The missing pinned Transformers integration dependencies were then installed
into the new venv. All **136 runtime/training lock entries** and **4 test-tool pins** match,
`pip check` passes,
and import-origin checks found no dependency on the original experiment source
or host Python packages. CPU tests did not initialize CUDA.

Docker and Podman were unavailable. The Dockerfile and native installation
instructions are supplied, but no Docker image build or container execution is
claimed. Host FFmpeg and NVIDIA drivers remain environment prerequisites.

## Completed checks

| Area | Executed check | Result |
| --- | --- | --- |
| CPU suite | **112 tests**, VAE construction, data, context extension, training state, CLI and asset export | Passed |
| Raw preprocessing | Two real 8-second training clips per dataset; DINO and dataset-specific VAE extraction | Passed |
| Transform reuse | Pack using each selected profile's PCA/statistics into files and WebDataset | Passed |
| New transform fitting | Train-only PCA/statistics fit, then pack both formats; exact loader parity and finite normalization | Passed |
| OGameData training | Full GNSE-T2; Diffusion 2 updates → resume to 3 → ECT 2 updates → resume to 3; WebDataset | Passed |
| VGGSound training | Same stage/save/resume sequence; ordinary files, 2 loader workers | Passed |
| Distributed training | OGameData, 2 GPUs, ZeRO-2: Diffusion/files 2 updates → ECT/WebDataset 2 updates → resume to 3 | Passed |
| Portable assets | Every model/EMA/VAE/DINO tensor compared with its original; PCA/statistics bytes unchanged; strict loads | Passed |
| Cached inference | Each dataset, 1 second, NFE=1, graph off, automatic warmup; files/WebDataset and repeated-files control | Bitwise-equal inputs, latents and waveforms |
| Online streaming | Each dataset, 16 seconds, NFE=1/2/4, graph off, separate E2E and four-stage breakdown | Passed |
| Extension/graph controls | Each dataset, 16 seconds, NFE=1: SWA, PI, NTK and CUDA graph on | Passed |
| Lookahead | Architecture/sampling code, training controls and CPU tests | Code delivery only |

Training used batch size 1 per GPU and reused published transforms. Stage 2
initialized from the matching model and EMA saved by the preceding stage 1.
Losses, gradients, model/EMA tensors and optimizer moments were finite; actual
parameter changes, optimizer/scheduler counters and explicit RNG restoration
were checked. ZeRO-2 checks inspected both optimizer shards and both rank RNG
files. The tiny newly fitted transforms were checked for pipeline correctness
and did not replace published assets or feed the GPU training runs.

The first ZeRO-2 attempt exposed an undeclared Accelerate → Transformers
integration dependency before model initialization. The training lock now pins
Transformers 4.48.3, tokenizers 0.21.0 and regex 2024.11.6; the environment verifier
checks the actual plugin-selection path. The complete two-GPU run passed after
this correction.

### Resume comparison

An additional OGameData run compared three uninterrupted updates with two
updates followed by save/restart and one update, for both stages. Model maximum
absolute difference was **1.1921e-7** in each stage; EMA differences were
**7.4506e-9** for Diffusion and **3.7253e-9** for ECT. Final loss differences were
4.7684e-7 and 0 respectively. This is numerical closeness, **not bitwise
reproducibility**. Full optimizer comparisons are included in the JSON report.
Loader prefetch/worker RNG is not serialized; the comparison used zero workers.

## Streaming measurements

All requests generated 480 frames / 768,000 samples per channel with finite
waveforms. Each of the **20 measured runs** had its own full-clip warmup, for
**20 warmups**. Actual diffusion-head calls matched 480 × NFE. PI and NTK used
factor **16 / 8 = 2**; SWA used a 480-position AR window.

The table below uses `context-mode=none`, decoder CUDA graphs **off**, and the
separate E2E pass. These are **one-repeat measurements on a shared server**.
Other jobs were running, so do not interpret differences as stable comparative
performance or a guarantee of real-time generation. Both models used the same
16-second OGameData video; this is not an in-domain VGGSound quality evaluation.

| Model | NFE | E2E seconds | RTF | First audio (ms) |
| --- | ---: | ---: | ---: | ---: |
| ogame | 1 | 13.858 | 0.866 | 31.63 |
| ogame | 2 | 14.633 | 0.915 | 33.32 |
| ogame | 4 | 15.777 | 0.986 | 36.46 |
| vggsound | 1 | 12.160 | 0.760 | 27.93 |
| vggsound | 2 | 16.363 | 1.023 | 47.96 |
| vggsound | 4 | 16.878 | 1.055 | 37.71 |

E2E starts before per-request cache/decoder setup and ends after waveform
finalization. TTFA includes setup and the first completed GPU waveform segment.
Video-file decoding, model loading, warmup, output CPU copy and file writing
are excluded. Breakdown is a separate pass with stage synchronization; its
stage sums are not an uninstrumented E2E measurement.

| Model | NFE | Before AR (ms/frame) | AR (ms/frame) | Diffusion head (ms/frame) | VAE (ms/frame) |
| --- | ---: | ---: | ---: | ---: | ---: |
| ogame | 1 | 9.458 | 16.202 | 1.745 | 4.833 |
| ogame | 2 | 9.463 | 16.219 | 3.157 | 4.888 |
| ogame | 4 | 9.583 | 16.698 | 6.077 | 5.243 |
| vggsound | 1 | 6.730 | 17.927 | 1.948 | 5.338 |
| vggsound | 2 | 7.323 | 21.330 | 4.161 | 6.483 |
| vggsound | 4 | 6.813 | 17.717 | 6.423 | 5.429 |

See the [inference guide](../inference/README.md) for stage boundaries, output
fields, timing exclusions and commands for repeated measurements.

## VAE terminology follow-up

The public asset keys and output metadata use `vae` / `vae_config` and VAE
terminology. Portable exports write `vae.ckpt` and `vae_config.json`. Older asset
keys remain accepted at input; all resolved and exported configurations use the
new names. The full CPU suite passed **109 tests** after this update, including
canonical/legacy input compatibility, conflicting-key checks and portable export.
Both VAE constructors and both datasets' existing asset paths were checked.
Model architecture and weights were unchanged; the GPU measurements above were
not repeated for this naming change.

## Shared environment follow-up

Training, inference and tests now use one Docker image, `soundreactor:cu121`,
and one native venv. Both installation paths use
[`scripts/install_environment.py`](../../scripts/install_environment.py), which
installs PyTorch before DeepSpeed and includes the test tools in the same Python
environment. The pinned dependency versions are unchanged.

The unified verifier passed runtime/VAE, training/DeepSpeed integration and
test-dependency checks in the existing isolated native venv without initializing
CUDA. All **140 runtime/training/test package pins** matched, `pip check` passed,
and the complete CPU suite passed **112 tests**. Installer checks covered order,
scoped GPU settings, a dry run and invocation outside the repository directory.
The unified installer was not used for a new full dependency reinstall in this
follow-up; Docker image build/container execution remains unverified because
Docker and Podman are unavailable. See the
[shared environment guide](../../docker/README.md) for installation and reuse.

## Limits and publication preparation

These checks establish execution, asset compatibility and short-run training
state correctness. They do not establish convergence, paper-metric reproduction,
a new listening evaluation, or long-duration audio quality. Cached inference
parity is a same-process backend comparison, not an equality claim between
cached generation and raw-video streaming. Fixed-profile inference expects the
published PCA/statistics; arbitrary newly fitted models need matching runtime
configuration.

Positive-lookahead GPU experiments and FP32 training were not run. Lookahead is
included as code as requested; public ECT inference profiles remain L=0. Model
checkpoints and matching VAE assets are available from
[Sony/SoundReactor](https://huggingface.co/Sony/SoundReactor).

The authoritative paper and citation record is linked in the
[project README](../../README.md#citation).
