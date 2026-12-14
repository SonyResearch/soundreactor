# Environment

[Overview](../README.md) · [Training](../docs/training/README.md) · [Inference](../docs/inference/README.md)

Choose native installation or Docker. Both provide one environment for
preprocessing, training, inference and tests. Run commands from the repository root.

## Requirements

- Linux x86_64 and an NVIDIA GPU for training and inference.
- A compatible NVIDIA driver with `nvidia-smi` available.
- Native installation: Python **3.10.16** with `venv` support, FFmpeg/ffprobe,
  libsndfile and an OpenMP runtime. On Debian/Ubuntu, the system-library packages
  are `ffmpeg`, `libsndfile1` and `libgomp1`.
- Docker installation: Docker and NVIDIA Container Toolkit on the host.

The installer supplies PyTorch **2.5.1+cu121** and the remaining Python packages.
A separate CUDA toolkit, `flash-attn` or `xformers` installation is not required.

## Native installation

```bash
python3.10 -m venv .venv
source .venv/bin/activate
export PYTHONNOUSERSITE=1
export XFORMERS_DISABLED=1

python scripts/install_environment.py
python docker/verify_environment.py
```

Activate `.venv` in each new shell before following the
[training](../docs/training/README.md) or [inference](../docs/inference/README.md)
commands. All dependencies are installed together; use this same environment
for every workflow.

To check CUDA on a selected GPU and run the CPU tests:

```bash
CUDA_VISIBLE_DEVICES=0 python docker/verify_environment.py --gpu
CUDA_VISIBLE_DEVICES='' python -m pytest -q
```

## Docker installation

Build the shared image:

```bash
docker build --platform linux/amd64 -t soundreactor:cu121 .
```

Start a reusable container with the repository's asset, data and output directories:

```bash
mkdir -p assets data outputs
docker run -it --name soundreactor --gpus 'device=0' \
  --shm-size 8g \
  --mount type=bind,source="$(pwd)/assets",target=/opt/soundreactor/assets,readonly \
  --mount type=bind,source="$(pwd)/data",target=/opt/soundreactor/data \
  --mount type=bind,source="$(pwd)/outputs",target=/opt/soundreactor/outputs \
  soundreactor:cu121 bash
```

The container starts in `/opt/soundreactor`, so the guides' relative paths work
in both native and Docker environments. `assets/` is read-only; `data/` is writable
for preprocessing, and `outputs/` is writable for training and generated audio.
Use relative paths in asset JSONs; they resolve from the JSON file's directory.

Run all workflows in this same container:

```bash
python docker/verify_environment.py
python scripts/preprocess.py --help
python scripts/train.py --help
python scripts/infer.py --help
python docker/run_benchmark.py --help
CUDA_VISIBLE_DEVICES='' python -m pytest -q
```

Follow the [training](../docs/training/README.md) and
[inference](../docs/inference/README.md) commands using the same relative paths.
Leave the container with `exit`. To return to the same container:

```bash
docker start -ai soundreactor
```

Files written under `data/` and `outputs/` remain in those host directories.

## GPU selection

The Docker example exposes one host GPU. Training uses `--gpus 0` for the first
visible CUDA device; use `--gpus` and `--num-processes` for multiple GPUs as
shown in the [training guide](../docs/training/README.md).

Inference and preprocessing use the index reported by `nvidia-smi` inside the
container; pass that index with `--gpu`. Normal video-to-audio generation uses
`scripts/infer.py`; add `--measure-speed` to enable timing. For the dedicated
benchmark command with one exposed GPU, `python docker/run_benchmark.py`
selects the index automatically.
