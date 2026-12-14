#!/usr/bin/env python3
"""Install the shared training, inference and test environment in this Python.

Run inside the native virtual environment or during the Docker build. The
runtime lock is installed before DeepSpeed because its metadata/build step
requires an already installed PyTorch. No environment variables are exported
back to the invoking shell.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import os
from pathlib import Path
import shlex
import subprocess
import sys


@dataclass
class InstallStep:
    label: str
    command: list[str]
    set_env: dict[str, str] = field(default_factory=dict)
    unset_env: tuple[str, ...] = ()


def build_install_steps(python_executable, root):
    root = Path(root).resolve()
    pip = [str(python_executable), '-m', 'pip']
    install = [*pip, 'install', '--no-cache-dir', '--index-url', 'https://pypi.org/simple']
    common_env = {'PIP_CONFIG_FILE': os.devnull, 'PIP_DISABLE_PIP_VERSION_CHECK': '1'}
    return [
        InstallStep('bootstrap', [*install, 'pip==25.0.1', 'setuptools==75.8.0', 'wheel==0.45.1'],
                    dict(common_env)),
        InstallStep('runtime', [*install, '--no-build-isolation', '--require-hashes',
                               '--extra-index-url', 'https://download.pytorch.org/whl/cu121',
                               '-r', str(root / 'requirements-inference.txt')], dict(common_env)),
        InstallStep('training', [*install, '--no-build-isolation', '--require-hashes',
                                '-r', str(root / 'requirements-training.txt')],
                    {**common_env, 'CUDA_VISIBLE_DEVICES': '', 'DS_BUILD_OPS': '0'},
                    ('DS_ACCELERATOR',)),
        InstallStep('tests', [*install, '-r', str(root / 'requirements-test.txt')], dict(common_env)),
        InstallStep('pip_check', [*pip, 'check'], dict(common_env)),
    ]


def execute_steps(steps, dry_run=False):
    for step in steps:
        display = ['env']
        for name in step.unset_env:
            display.extend(('-u', name))
        display.extend(f'{name}={value}' for name, value in step.set_env.items())
        print(f'[{step.label}] {shlex.join([*display, *step.command])}', flush=True)
        if dry_run:
            continue
        child_env = os.environ.copy()
        for name in step.unset_env:
            child_env.pop(name, None)
        child_env.update(step.set_env)
        subprocess.run(step.command, check=True, env=child_env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true', help='Print the installation commands without executing them')
    args = parser.parse_args()
    if not args.dry_run and sys.version_info[:3] != (3, 10, 16):
        parser.error(f'The shared environment requires Python 3.10.16; running {sys.version.split()[0]}')
    root = Path(__file__).resolve().parents[1]
    execute_steps(build_install_steps(sys.executable, root), dry_run=args.dry_run)


if __name__ == '__main__':
    main()
