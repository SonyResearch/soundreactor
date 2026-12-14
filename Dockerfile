# syntax=docker/dockerfile:1
# CPU-side Python is exact; CUDA 12.1/cuDNN are supplied by pinned PyTorch wheels.
# The digest is the official Python 3.10.16 multi-platform image index.
ARG PYTHON_IMAGE=python:3.10.16-slim-bookworm@sha256:f9fd9a142c9e3bc54d906053b756eb7e7e386ee1cf784d82c251cf640c502512
FROM ${PYTHON_IMAGE} AS soundreactor

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_CONFIG_FILE=/dev/null \
    XFORMERS_DISABLED=1 \
    HF_HUB_OFFLINE=1 \
    WANDB_MODE=disabled \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    PYTHONPATH=/opt/soundreactor/src \
    MPLCONFIGDIR=/tmp/soundreactor/matplotlib \
    NUMBA_CACHE_DIR=/tmp/soundreactor/numba \
    TORCHINDUCTOR_CACHE_DIR=/tmp/soundreactor/inductor \
    TRITON_CACHE_DIR=/tmp/soundreactor/triton

# Freeze Debian packages to a repository snapshot as well as pinning Python.
ARG DEBIAN_SNAPSHOT=20250215T000000Z
RUN rm /etc/apt/sources.list.d/debian.sources \
    && printf 'deb [check-valid-until=no] https://snapshot.debian.org/archive/debian/%s/ bookworm main\ndeb [check-valid-until=no] https://snapshot.debian.org/archive/debian/%s/ bookworm-updates main\ndeb [check-valid-until=no] https://snapshot.debian.org/archive/debian-security/%s/ bookworm-security main\n' \
       "$DEBIAN_SNAPSHOT" "$DEBIAN_SNAPSHOT" "$DEBIAN_SNAPSHOT" > /etc/apt/sources.list \
    && apt-get -o Acquire::Check-Valid-Until=false update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/soundreactor
# One installer and one Python environment for native use and this image.
COPY requirements-inference.txt requirements-training.txt requirements-test.txt ./
COPY scripts/install_environment.py scripts/install_environment.py
RUN python scripts/install_environment.py

# The build context is the standalone public source tree.
COPY . .
RUN python docker/verify_environment.py \
    && CUDA_VISIBLE_DEVICES="" python -m pytest -q -p no:cacheprovider \
    && python -m pip freeze --all > /opt/soundreactor/docker/installed-packages.txt \
    && dpkg-query -W > /opt/soundreactor/docker/installed-system-packages.txt

# The same image supports interactive use and every public CLI/test command.
CMD ["bash"]
