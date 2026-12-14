"""Protect the shared installer boundaries without installing any packages."""
import importlib.util
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts/install_environment.py'


def installer_module():
    spec = importlib.util.spec_from_file_location('soundreactor_environment_installer', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_installer_orders_torch_before_deepspeed_and_scopes_gpu_mask(monkeypatch, capsys):
    installer = installer_module()
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '7')
    monkeypatch.setenv('DS_BUILD_OPS', '1')
    monkeypatch.setenv('DS_ACCELERATOR', 'cuda')
    monkeypatch.setenv('SOUNDREACTOR_TEST_SENTINEL', 'do-not-print-inherited-environment')
    inherited = dict(os.environ)
    calls = []

    def capture(command, **kwargs):
        assert kwargs['check'] is True
        calls.append((list(command), dict(kwargs['env'])))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(installer.subprocess, 'run', capture)
    installer.execute_steps(installer.build_install_steps(sys.executable, ROOT))
    requirements = []
    for command, environment in calls:
        assert command[:3] == [sys.executable, '-m', 'pip']
        if '-r' in command:
            path = Path(command[command.index('-r') + 1])
            assert path.is_absolute() and path.is_file()
            requirements.append(path.name)
        is_training = any(arg.endswith('requirements-training.txt') for arg in command)
        if is_training:
            assert environment['CUDA_VISIBLE_DEVICES'] == ''
            assert environment['DS_BUILD_OPS'] == '0'
            assert 'DS_ACCELERATOR' not in environment
        else:
            assert environment['CUDA_VISIBLE_DEVICES'] == '7'
            assert environment['DS_BUILD_OPS'] == '1'
            assert environment['DS_ACCELERATOR'] == 'cuda'
    assert requirements == ['requirements-inference.txt', 'requirements-training.txt', 'requirements-test.txt']
    assert calls[-1][0] == [sys.executable, '-m', 'pip', 'check']
    assert dict(os.environ) == inherited
    assert 'do-not-print-inherited-environment' not in capsys.readouterr().out


def test_dry_run_quotes_paths_without_subprocess_or_environment_changes(monkeypatch, tmp_path, capsys):
    installer = installer_module()
    before = dict(os.environ)
    source = tmp_path / 'source with spaces'
    steps = installer.build_install_steps(sys.executable, source)

    def forbidden(*args, **kwargs):
        raise AssertionError('Dry run must not execute installers')

    monkeypatch.setattr(installer.subprocess, 'run', forbidden)
    installer.execute_steps(steps, dry_run=True)
    output = capsys.readouterr().out
    assert dict(os.environ) == before
    for name in ('requirements-inference.txt', 'requirements-training.txt', 'requirements-test.txt'):
        expected = str(source / name)
        assert any(expected in shlex.split(line) for line in output.splitlines() if '-r ' in line)


def test_standalone_dry_run_works_outside_repository(tmp_path):
    completed = subprocess.run([sys.executable, '-B', str(SCRIPT), '--dry-run'], cwd=tmp_path,
                               capture_output=True, text=True, check=True)
    for name in ('requirements-inference.txt', 'requirements-training.txt', 'requirements-test.txt'):
        assert str(ROOT / name) in completed.stdout
    assert 'pip check' in completed.stdout
