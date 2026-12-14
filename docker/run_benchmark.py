#!/usr/bin/env python3
"""Run on the single GPU exposed by Docker, preserving its NVML index."""
import os
from pathlib import Path
import subprocess
import sys

indices = subprocess.check_output(
    ['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'], text=True,
).strip().splitlines()
if len(indices) != 1:
    raise SystemExit('Expose exactly one GPU with docker --gpus device=...; '
                     'or invoke scripts/benchmark.py --gpu INDEX directly.')
root = Path(__file__).resolve().parents[1]
os.execv(sys.executable, [sys.executable, str(root / 'scripts/benchmark.py'),
                         '--gpu', indices[0].strip(), *sys.argv[1:]])
