"""Portable EMA-only installation from Hub files or local release directories."""
import importlib.util
import json
from pathlib import Path
import shutil
import stat
import sys
from types import SimpleNamespace
from zipfile import ZipFile, ZipInfo

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('download_assets', ROOT / 'scripts/download_assets.py')
downloader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(downloader)


@pytest.fixture()
def repositories(tmp_path):
    models, vaes = tmp_path / 'models', tmp_path / 'vaes'
    for dataset, variant in downloader.VAE_VARIANTS.items():
        folder = models / dataset
        folder.mkdir(parents=True)
        for name in ('ema.pt', 'pca.pth', 'z_stats.pt'):
            (folder / name).write_bytes(f'{dataset}:{name}'.encode())
        profile = downloader.PROFILES[dataset]
        (folder / 'profile.json').write_text(json.dumps(profile))
        vae = vaes / variant
        vae.mkdir(parents=True)
        (vae / 'vae.ckpt').write_bytes(variant.encode())
        shutil.copyfile(ROOT / profile['vae_config'], vae / 'config.json')
    return models, vaes


def arguments(tmp_path, repositories, *extra):
    models, vaes = repositories
    return downloader.parser().parse_args([
        '--model-dir', str(models), '--vae-dir', str(vaes),
        '--output', str(tmp_path / 'installed'), *extra])


def dino_source(tmp_path):
    source = tmp_path / 'dino'
    source.mkdir()
    (source / 'hubconf.py').write_text('MODEL = "fixture"\n')
    (source / '.git').mkdir()
    (source / '.git/config').write_text('private origin')
    (source / '__pycache__').mkdir()
    (source / '__pycache__/fixture.pyc').write_bytes(b'cache')
    weights = tmp_path / 'dino.pth'
    weights.write_bytes(b'official-reg4-weight-fixture')
    return source, weights


def test_local_install_produces_relative_ema_only_assets_and_shared_dino(tmp_path, repositories):
    dino, weights = dino_source(tmp_path)
    args = arguments(tmp_path, repositories, '--dino-repo', str(dino), '--dino-weights', str(weights))
    args.output.mkdir()  # Existing empty output directories are supported.
    result = downloader.run(args)
    assert set(result) == {'ogame', 'vggsound'}
    for dataset, values in result.items():
        assert set(values) == {'ema', 'pca', 'stats', 'vae', 'vae_config', 'dino_repo', 'dino_weights'}
        assert all(not Path(value).is_absolute() for value in values.values())
        assert all((args.output / value).exists() for value in values.values())
        assert (args.output / values['ema']).read_bytes() == (repositories[0] / dataset / 'ema.pt').read_bytes()
        assert (args.output / values['vae']).read_bytes() == downloader.VAE_VARIANTS[dataset].encode()
    assert result['ogame']['dino_repo'] == result['vggsound']['dino_repo']
    installed_dino = args.output / result['ogame']['dino_repo']
    assert (installed_dino / 'hubconf.py').is_file()
    assert not (installed_dino / '.git').exists()
    assert not (installed_dino / '__pycache__').exists()
    assert json.loads((args.output / 'assets.json').read_text()) == result
    assert json.loads((args.output / 'download.json').read_text())['sources'] == {
        'model': {'type': 'local'}, 'vae': {'type': 'local'}, 'dino': {'type': 'local'}}


@pytest.mark.parametrize('dataset', ['ogame', 'vggsound'])
def test_hub_download_selects_exact_files_revisions_and_vae(tmp_path, repositories, monkeypatch, dataset):
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        root = repositories[0] if kwargs['repo_id'] == 'organization/SoundReactor' else repositories[1]
        return str(root / kwargs['filename'])

    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(hf_hub_download=download))
    monkeypatch.setenv('HF_TOKEN', 'not-for-output')
    args = downloader.parser().parse_args([
        '--model-repo', 'organization/SoundReactor', '--vae-repo', 'organization/SoundReactor-VAE',
        '--model-revision', 'release-v1', '--vae-revision', 'vae-v2', '--dataset', dataset,
        '--local-files-only', '--skip-dino', '--output', str(tmp_path / 'downloaded')])
    assets = downloader.run(args)
    assert list(assets) == [dataset]
    assert len(calls) == 6
    assert [call['filename'] for call in calls[:4]] == [f'{dataset}/{name}' for name in downloader.MODEL_FILES]
    assert [call['filename'] for call in calls[4:]] == [f'{downloader.VAE_VARIANTS[dataset]}/{name}' for name in ('vae.ckpt', 'config.json')]
    assert all(call['repo_type'] == 'model' and call['local_files_only'] is True for call in calls)
    assert [call['revision'] for call in calls] == ['release-v1'] * 4 + ['vae-v2'] * 2
    assert 'dino_repo' not in assets[dataset]
    metadata = (args.output / 'download.json').read_text()
    assert 'not-for-output' not in metadata
    assert json.loads(metadata)['mode'] == 'cached_features_only'


@pytest.mark.parametrize('explicit_same_repo', [False, True])
@pytest.mark.parametrize('vae_revision', [None, 'vae-v2'])
def test_single_hub_repository_downloads_both_models_and_nested_vaes(
        tmp_path, repositories, monkeypatch, explicit_same_repo, vae_revision):
    models, vaes = repositories
    shutil.copytree(vaes, models / 'vae')
    repo = 'koichisaito/SoundReactor'
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        assert kwargs['repo_id'] == repo
        return str(models / kwargs['filename'])

    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(hf_hub_download=download))
    extra = ['--vae-repo', repo] if explicit_same_repo else []
    if vae_revision is not None:
        extra += ['--vae-revision', vae_revision]
    args = downloader.parser().parse_args([
        '--model-repo', repo, '--model-revision', 'model-v1', '--skip-dino',
        '--output', str(tmp_path / 'downloaded'), *extra])
    result = downloader.run(args)
    assert set(result) == {'ogame', 'vggsound'}
    expected = []
    for dataset, variant in downloader.VAE_VARIANTS.items():
        expected.extend((f'{dataset}/{name}', 'model-v1') for name in downloader.MODEL_FILES)
        expected.extend((f'vae/{variant}/{name}', vae_revision or 'model-v1')
                        for name in ('vae.ckpt', 'config.json'))
        assert (args.output / result[dataset]['vae']).read_bytes() == variant.encode()
    assert [(call['filename'], call['revision']) for call in calls] == expected
    metadata = json.loads((args.output / 'download.json').read_text())['sources']
    assert metadata['model'] == {'type': 'huggingface', 'repo_id': repo, 'revision': 'model-v1'}
    assert metadata['vae'] == {'type': 'huggingface', 'repo_id': repo,
                               'revision': vae_revision or 'model-v1', 'subfolder': 'vae'}


def test_local_combined_repository_needs_only_model_dir(tmp_path, repositories):
    models, vaes = repositories
    shutil.copytree(vaes, models / 'vae')
    args = downloader.parser().parse_args([
        '--model-dir', str(models), '--skip-dino', '--output', str(tmp_path / 'combined')])
    result = downloader.run(args)
    assert set(result) == {'ogame', 'vggsound'}
    for dataset, variant in downloader.VAE_VARIANTS.items():
        assert (args.output / result[dataset]['vae']).read_bytes() == variant.encode()
        assert (args.output / result[dataset]['ema']).read_bytes() == (models / dataset / 'ema.pt').read_bytes()
    assert json.loads((args.output / 'download.json').read_text())['sources'] == {
        'model': {'type': 'local'}, 'vae': {'type': 'local'}}


def test_separate_vae_repository_defaults_to_main_revision(tmp_path, repositories, monkeypatch):
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        root = repositories[0] if kwargs['repo_id'] == 'org/model' else repositories[1]
        return str(root / kwargs['filename'])

    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(hf_hub_download=download))
    args = downloader.parser().parse_args([
        '--model-repo', 'org/model', '--model-revision', 'model-v1', '--vae-repo', 'org/vae',
        '--dataset', 'ogame', '--skip-dino', '--output', str(tmp_path / 'separate')])
    downloader.run(args)
    assert [call['revision'] for call in calls] == ['model-v1'] * 4 + ['main'] * 2
    assert [call['filename'] for call in calls[4:]] == [
        'noncausal_causal/vae.ckpt', 'noncausal_causal/config.json']


def test_local_combined_repository_rejects_vae_revision_before_writing(tmp_path, repositories):
    models, vaes = repositories
    shutil.copytree(vaes, models / 'vae')
    args = downloader.parser().parse_args([
        '--model-dir', str(models), '--vae-revision', 'other', '--skip-dino',
        '--output', str(tmp_path / 'invalid')])
    with pytest.raises(ValueError, match='--vae-revision requires --vae-repo'):
        downloader.run(args)
    assert not args.output.exists()


def test_default_dino_download_uses_official_source_and_reg4_weights(tmp_path, repositories, monkeypatch):
    source_zip = tmp_path / 'source.zip'
    with ZipFile(source_zip, 'w') as archive:
        archive.writestr('dinov2-main/hubconf.py', 'MODEL = "fixture"\n')
        archive.writestr('dinov2-main/dinov2/__init__.py', '')
    requested = []

    def download(url, destination):
        requested.append(url)
        if url == downloader.DINO_SOURCE_URL:
            shutil.copyfile(source_zip, destination)
        else:
            assert url == downloader.DINO_WEIGHTS_URL
            Path(destination).write_bytes(b'reg4-weights')

    monkeypatch.setattr(downloader, 'urlretrieve', download)
    args = arguments(tmp_path, repositories)
    assets = downloader.run(args)
    assert requested == [downloader.DINO_SOURCE_URL, downloader.DINO_WEIGHTS_URL]
    assert (args.output / assets['ogame']['dino_repo'] / 'hubconf.py').is_file()
    assert (args.output / assets['ogame']['dino_weights']).read_bytes() == b'reg4-weights'
    assert not list(args.output.rglob('*.zip'))


@pytest.mark.parametrize('existing_empty', [False, True])
def test_missing_file_rolls_back_installation(tmp_path, repositories, existing_empty):
    args = arguments(tmp_path, repositories, '--skip-dino')
    if existing_empty:
        args.output.mkdir()
    (repositories[1] / 'causal/vae.ckpt').unlink()
    with pytest.raises(FileNotFoundError, match='Missing or empty vae'):
        downloader.run(args)
    assert not (args.output / 'assets.json').exists()
    assert not list(tmp_path.glob('.installed-*'))
    if existing_empty:
        assert args.output.is_dir() and not list(args.output.iterdir())
    else:
        assert not args.output.exists()


def test_hub_network_failure_leaves_no_partial_bundle(tmp_path, monkeypatch):
    def unavailable(**kwargs):
        raise RuntimeError('Repository is not published yet')
    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(hf_hub_download=unavailable))
    args = downloader.parser().parse_args([
        '--model-repo', 'org/not-published', '--vae-repo', 'org/not-published-vae',
        '--skip-dino', '--output', str(tmp_path / 'assets')])
    with pytest.raises(RuntimeError, match='not published'):
        downloader.run(args)
    assert not args.output.exists()
    assert not list(tmp_path.glob('.assets-*'))


@pytest.mark.parametrize('bad_entry', ['../outside.txt', '/outside.txt', 'dinov2-main/../../outside.txt', 'dinov2-main\\outside.txt', 'symlink'])
def test_dino_archive_rejects_unsafe_paths_and_symlinks(tmp_path, bad_entry):
    archive_path = tmp_path / 'unsafe.zip'
    with ZipFile(archive_path, 'w') as archive:
        archive.writestr('dinov2-main/hubconf.py', 'pass')
        if bad_entry == 'symlink':
            member = ZipInfo('dinov2-main/linked')
            member.create_system = 3
            member.external_attr = (stat.S_IFLNK | 0o777) << 16
            archive.writestr(member, '/private/target')
        else:
            archive.writestr(bad_entry, 'unsafe')
    with pytest.raises(ValueError, match='Unsafe DINOv2'):
        downloader.extract_dino_source(archive_path, tmp_path / 'extracted')
    assert not (tmp_path / 'outside.txt').exists()


def test_existing_output_and_nested_source_are_preserved(tmp_path, repositories):
    args = arguments(tmp_path, repositories, '--skip-dino')
    args.output.mkdir()
    marker = args.output / 'keep.txt'
    marker.write_text('preserve')
    with pytest.raises(FileExistsError):
        downloader.run(args)
    assert marker.read_text() == 'preserve'
    args.output = repositories[0] / 'nested-output'
    with pytest.raises(ValueError, match='inside a source'):
        downloader.run(args)
    assert not args.output.exists()


def test_wrong_vae_causality_is_rejected_before_install(tmp_path, repositories):
    path = repositories[1] / 'causal/config.json'
    config = json.loads(path.read_text())
    config['model']['encoder']['config']['causal'] = False
    path.write_text(json.dumps(config))
    args = arguments(tmp_path, repositories, '--dataset', 'vggsound', '--skip-dino')
    with pytest.raises(ValueError, match='encoder causality'):
        downloader.run(args)
    assert not args.output.exists()


@pytest.mark.parametrize('extra,match', [
    (['--dino-repo', 'source'], 'supplied together'),
    (['--dino-weights', 'weights'], 'supplied together'),
    (['--local-files-only'], 'requires local DINO'),
    (['--model-revision', 'other', '--skip-dino'], 'requires --model-repo'),
    (['--vae-revision', 'other', '--skip-dino'], 'requires --vae-repo'),
])
def test_incompatible_download_flags_fail_before_writes(tmp_path, repositories, extra, match):
    args = arguments(tmp_path, repositories, *extra)
    with pytest.raises(ValueError, match=match):
        downloader.run(args)
    assert not args.output.exists()
