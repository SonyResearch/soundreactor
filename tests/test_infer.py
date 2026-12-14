"""CPU coverage for normal generation, optional timing and loader parity."""
import io
import json
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))
import infer as inference


def fixture_pack(root):
    root.mkdir()
    (root / 'shards').mkdir()
    (root / 'features').mkdir()
    torch.save({'mean': torch.zeros(384)}, root / 'pca.pth')
    torch.save({'z_mean': torch.zeros(64), 'z_std': torch.ones(64)}, root / 'z_stats.pt')
    samples = []
    with tarfile.open(root / 'shards/data-000000.tar', 'w') as tar:
        for i, key in enumerate(('video_a', 'video_b')):
            video = torch.arange(4 * 18 * 30 * 59, dtype=torch.float32).reshape(4, 18, 30, 59) / 10000 + i
            audio = torch.zeros(4, 64) + i
            record = dict(id=key, shard='shards/data-000000.tar')
            for kind, value in (('video', video), ('audio', audio)):
                path = f'features/{key}.{kind}.pt'
                torch.save(value, root / path)
                record[kind] = path
                data = io.BytesIO()
                torch.save(value, data)
                member = tarfile.TarInfo(f'{key}.{kind}.pth')
                member.size = len(data.getvalue())
                tar.addfile(member, io.BytesIO(data.getvalue()))
            samples.append(record)
    (root / 'train.csv').write_text('video_folder\nvideo_a.mp4\nvideo_b.mp4\n')
    manifest = dict(schema_version=1, dataset='ogame', data='ogamedata', fps=30, sample_rate=48000,
                    video_embed_dim=59, audio_embed_dim=64, audio_normalized=False,
                    formats=['files', 'webdataset'], transform_mode='reused', frames=4,
                    train_csv='train.csv', shard_dir='shards', shard_pattern='data-%06d.tar',
                    source_pca_sha256=inference.file_hash(root / 'pca.pth'),
                    source_z_stats_sha256=inference.file_hash(root / 'z_stats.pt'),
                    shards=[dict(path='shards/data-000000.tar')], samples=samples)
    (root / 'manifest.json').write_text(json.dumps(manifest))
    (root / 'assets.json').write_text(json.dumps({'pca': 'pca.pth', 'stats': 'z_stats.pt'}))
    return root / 'manifest.json'


def args_for(manifest, output, backend='files', *extra):
    return inference.parser().parse_args(['--dataset', 'ogame', '--assets', str(manifest.parent / 'assets.json'), '--manifest', str(manifest),
        '--data-backend', backend, '--duration', '0.1', '--nfe', '1', '2', '4', '--output', str(output), *extra])


def test_both_backend_cli_paths_use_identical_tensors_and_per_sample_seeds(tmp_path, monkeypatch):
    manifest = fixture_pack(tmp_path / 'pack')
    head = SimpleNamespace(inference=lambda: None)
    model = SimpleNamespace(diffloss=SimpleNamespace(diffusion_head=head))
    calls = []
    def runtime(dataset, gpu, assets=None, *, load_vision=True):
        assert not load_vision
        return model, None, {}, {'paths': dict(pca=str(manifest.parent / 'pca.pth'), stats=str(manifest.parent / 'z_stats.pt'))}
    def generate(model, video, options, nfe, context_mode, decoder_cuda_graph):
        assert context_mode == 'none'
        calls.append(nfe)
        for _ in range(video.shape[1] * nfe):
            model.diffloss.diffusion_head.inference()
        # Random output catches any order-dependent seed difference.
        latents = torch.rand(1, video.shape[1], 64)
        wave = torch.rand(1, 2, video.shape[1] * 1600)
        return latents, wave
    monkeypatch.setattr(inference, 'load_runtime', runtime)
    monkeypatch.setattr(inference, 'generate', generate)
    outputs = {}
    for backend in ('files', 'webdataset'):
        calls.clear()
        args = args_for(manifest, tmp_path / backend, backend)
        records = inference.run(args)
        outputs[backend] = {(row['sample_id'], row['nfe']): row for row in records}
        assert len(records) == 6
        assert calls == [1, 2, 4, 1, 2, 4]
        assert not (args.output / 'warmup.json').exists()
    for key, file_row in outputs['files'].items():
        shard_row = outputs['webdataset'][key]
        for field in ('seed', 'video_feature_sha256', 'latents_sha256', 'waveform_sha256'):
            assert file_row[field] == shard_row[field]


def test_selected_sample_and_crop_match_for_both_loaders(tmp_path):
    manifest_path = fixture_pack(tmp_path / 'pack')
    values = []
    for backend in ('files', 'webdataset'):
        output = tmp_path / backend
        output.mkdir()
        args = args_for(manifest_path, output, backend, '--sample-id', 'video_b', '--start-seconds', str(1 / 30))
        manifest, frames = inference.validate_manifest(args)
        loader, total = inference.make_loader(args, manifest)
        rows = list(loader)
        assert total == 1 and len(rows) == 1 and frames == 3
        assert rows[0]['sample_id'] == ['video_b']
        values.append(rows[0]['video_feature'])
    assert torch.equal(*values)


def test_incompatible_assets_or_long_crop_rejected(tmp_path):
    path = fixture_pack(tmp_path / 'pack')
    args = args_for(path, tmp_path / 'out')
    manifest, _ = inference.validate_manifest(args)
    wrong = tmp_path / 'wrong.pt'
    wrong.write_bytes(b'different PCA')
    with pytest.raises(ValueError, match='Cached pca differs'):
        inference.validate_transforms(manifest, dict(pca=wrong, stats=path.parent / 'z_stats.pt'))
    args.duration = 1.
    with pytest.raises(ValueError, match='exceeds'):
        inference.validate_manifest(args)


def test_duration_and_sample_paths_are_safe():
    with pytest.raises(ValueError, match='integer'):
        inference.frame_count(.101, 'duration')
    assert inference.frame_count(1 / 30, 'duration') == 1
    assert '/' not in inference.output_stem('../../not/a/path', 1)
    assert inference.sample_seed(5031, 'a') == inference.sample_seed(5031, 'a')
    assert inference.sample_seed(5031, 'a') != inference.sample_seed(5031, 'b')


def test_public_runtime_rejects_known_lookahead_weights_but_accepts_legacy():
    from runtime import validate_public_profile_checkpoint
    validate_public_profile_checkpoint({'ema_model': {}}, 'EMA')
    validate_public_profile_checkpoint({'model_config': {'video_lookahead_frames': 0}}, 'Model')
    for document in ({'video_lookahead_frames': 4},
                     {'model_config': {'video_lookahead_frames': 4}},
                     {'training_config': {'video_lookahead_frames': 4}},
                     {'args': SimpleNamespace(video_lookahead_frames=4)}):
        with pytest.raises(ValueError, match='require L=0'):
            validate_public_profile_checkpoint(document, 'Model or EMA')


def video_args(tmp_path, *extra):
    video = tmp_path / 'video.mp4'
    video.touch()
    assets = tmp_path / 'assets.json'
    assets.write_text('{}')
    return inference.parser().parse_args([
        '--dataset', 'ogame', '--assets', str(assets), '--video', str(video),
        '--duration', str(2 / 30), '--output', str(tmp_path / 'output'), *extra])


@pytest.mark.parametrize('flags,expected_nfe', [([], [4]), (['--nfe', '1', '2', '4', '2'], [1, 2, 4])])
def test_video_generation_skips_measurement_and_full_clip_warmups(tmp_path, monkeypatch, flags, expected_nfe):
    import numpy as np
    import soundfile as sf

    args = video_args(tmp_path, *flags)
    calls = []
    dino = object()

    def decode(info, *, measure_latency=True):
        assert measure_latency is False
        return np.zeros((1, info['frames'], 3, 2, 2), dtype=np.uint8)

    def online(frames, encoder, *, num_steps, **options):
        assert encoder is dino
        assert options['measure_latency'] is False
        assert options.get('latency_mode') is None
        assert torch.is_inference_mode_enabled()
        calls.append(num_steps)
        return torch.full((1, 2, 64), .1), torch.full((1, 2, 3200), .2)

    def forbidden(*args, **kwargs):
        raise AssertionError('Normal inference must not invoke timing or benchmark passes')

    model = SimpleNamespace(online_sample_tokens_from_video=online)
    monkeypatch.setattr(inference.benchmark, 'decode_input', decode)
    monkeypatch.setattr(inference, 'load_runtime', lambda *a, **kw: (model, dino, {}, {}))
    monkeypatch.setattr(inference.benchmark, 'run', forbidden)
    monkeypatch.setattr(torch.cuda, 'synchronize', forbidden)
    records = inference.run(args)
    assert calls == expected_nfe
    assert len(records) == len(expected_nfe)
    for nfe in expected_nfe:
        waveform, sr = sf.read(args.output / f'audio/nfe{nfe}.wav', always_2d=True)
        assert sr == 48000 and waveform.shape == (3200, 2)
        np.testing.assert_allclose(waveform, .2, rtol=1e-6)
    assert len(list((args.output / 'audio').glob('*.wav'))) == len(expected_nfe)
    assert not (args.output / 'warmup.json').exists()
    assert not (args.output / 'summary.csv').exists()
    assert not (args.output / 'per_frame.csv').exists()
    assert 'decode_s' not in json.loads((args.output / 'input.json').read_text())


def test_untimed_video_decode_never_reads_clock(tmp_path, monkeypatch):
    def forbidden():
        raise AssertionError('Normal input decoding must not collect timings')
    info = dict(source=str(tmp_path / 'video.mp4'), start_seconds=0., frames=2, width=2, height=2)
    monkeypatch.setattr(inference.benchmark.time, 'perf_counter', forbidden)
    monkeypatch.setattr(inference.benchmark.subprocess, 'run',
                        lambda *a, **kw: SimpleNamespace(stdout=bytes(2 * 2 * 2 * 3)))
    frames = inference.benchmark.decode_input(info, measure_latency=False)
    assert frames.shape == (1, 2, 3, 2, 2)
    assert 'decode_s' not in info


@pytest.mark.parametrize('flags,error', [
    (['--mode', 'both'], '--measure-speed'),
    (['--warmup', '1'], '--measure-speed'),
    (['--repeats', '1'], '--measure-speed'),
    (['--data-backend', 'files'], '--manifest'),
    (['--sample-id', 'video'], '--manifest'),
    (['--csv', 'selection.csv'], '--manifest'),
    (['--limit', '1'], '--manifest'),
    (['--num-workers', '1'], '--manifest'),
])
def test_video_rejects_inapplicable_options_before_generation(tmp_path, flags, error):
    args = video_args(tmp_path, *flags)
    with pytest.raises(ValueError, match=error):
        inference.run(args)
    assert not args.output.exists()


def test_cached_inputs_require_backend_and_cannot_report_online_speed(tmp_path):
    base = ['--dataset', 'ogame', '--assets', str(tmp_path / 'assets.json'),
            '--manifest', str(tmp_path / 'manifest.json'), '--output', str(tmp_path / 'out')]
    with pytest.raises(ValueError, match='--data-backend'):
        inference.run(inference.parser().parse_args(base))
    with pytest.raises(ValueError, match='--video'):
        inference.run(inference.parser().parse_args(base + ['--data-backend', 'files', '--measure-speed']))
    assert not (tmp_path / 'out').exists()


def test_speed_mode_keeps_automatic_warmup_full_frame_timing_and_separate_modes(tmp_path, monkeypatch):
    import numpy as np

    args = video_args(tmp_path, '--measure-speed')
    benchmark = inference.benchmark
    calls = []
    head = SimpleNamespace(inference=lambda: None)

    def online(frames, dino, *, num_steps, **options):
        assert options['measure_latency'] is True
        mode = options['latency_mode']
        calls.append(mode)
        for _ in range(frames.shape[1] * num_steps):
            head.inference()
        latency = dict(schema_version=2, mode=mode, frame_ms=[40., 20.], ttfa_ms=50.,
                       setup_ms=10., finalize_ms=5., wall_s=.075,
                       stage_ms={name: [5., 4.] for name in benchmark.STAGES} if mode == 'breakdown' else {},
                       overhead_ms=[20., 4.] if mode == 'breakdown' else [],
                       context=dict(mode='none', factor=1., window_size=None))
        return torch.zeros(1, 2, 64), torch.zeros(1, 2, 3200), latency

    def decode(info):
        info['decode_s'] = .2
        return np.zeros((1, info['frames'], 3, 2, 2), dtype=np.uint8)

    decoder = SimpleNamespace(use_cuda_graph=True, _step_graphed=SimpleNamespace(_graph=None, disable=False))
    model = SimpleNamespace(online_sample_tokens_from_video=online, _online_dec=decoder,
                            diffloss=SimpleNamespace(diffusion_head=head))
    monkeypatch.setattr(benchmark, 'decode_input', decode)
    monkeypatch.setattr(benchmark, 'load_runtime', lambda *a, **kw: (model, None, {'device': torch.device('cpu')}, {}))
    monkeypatch.setattr(benchmark.subprocess, 'check_output', lambda *a, **kw: 'CPU test fixture')
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *a: None)
    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', lambda *a: None)
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda *a: 0)

    inference.run(args)
    assert calls == ['e2e'] * 4 + ['breakdown'] * 4  # One warmup + three repeats per mode.
    warmups = json.loads((args.output / 'warmup.json').read_text())
    assert len(warmups) == 2 and all(row['actual_head_calls'] == 8 for row in warmups)
    summaries = json.loads((args.output / 'summary.json').read_text())
    assert {row['mode'] for row in summaries} == {'e2e', 'breakdown'}
    for row in summaries:
        assert row['repeats'] == 3
        assert row['frames_per_run'] == 2
        assert row['mean_ttfa_ms'] == 50.
        assert row['frame_mean_ms'] == 30.
    assert len(list((args.output / 'runs').glob('*.json'))) == 6
    assert len(list((args.output / 'audio').glob('*.wav'))) == 2


def test_speed_mode_cannot_disable_warmup(tmp_path):
    with pytest.raises(SystemExit):
        video_args(tmp_path, '--measure-speed', '--warmup', '0')


@pytest.mark.parametrize('duration,requested,expected,frames', [
    (8., None, 'none', 240),
    (8.01, None, 'none', 240),
    (8.02, None, 'ntk', 241),
    (16., None, 'ntk', 480),
    (16., 'none', 'none', 480),
    (16., 'swa', 'swa', 480),
    (16., 'pi', 'pi', 480),
    (16., 'ntk', 'ntk', 480),
    (4., 'ntk', 'ntk', 120),
])
def test_video_context_default_uses_effective_duration_and_preserves_overrides(
        tmp_path, monkeypatch, duration, requested, expected, frames):
    import numpy as np
    import soundfile as sf

    flags = ['--duration', str(duration)]
    if requested is not None:
        flags += ['--context-mode', requested]
    args = video_args(tmp_path, *flags)
    calls = []

    def decode(info, *, measure_latency):
        assert info['frames'] == frames
        assert measure_latency is False
        return np.zeros((1, frames, 3, 2, 2), dtype=np.uint8)

    def online(video, dino, *, num_steps, **options):
        calls.append(options['context_mode'])
        assert options['context_mode'] == expected
        return torch.zeros(1, frames, 64), torch.zeros(1, 2, frames * 1600)

    monkeypatch.setattr(inference.benchmark, 'decode_input', decode)
    monkeypatch.setattr(inference, 'load_runtime',
                        lambda *a, **kw: (SimpleNamespace(online_sample_tokens_from_video=online), None, {}, {}))
    monkeypatch.setattr(sf, 'write', lambda *a, **kw: None)
    inference.run(args)
    environment = json.loads((args.output / 'environment.json').read_text())
    assert calls == [expected]
    assert environment['context_mode'] == expected
    factor = max(1., frames / 240) if expected in ('pi', 'ntk') else 1.
    assert environment['extension_factor'] == pytest.approx(factor)
    assert environment['duration_seconds'] == frames / 30
    assert args.context_mode == requested  # Reusing arguments must not keep a resolved default.


@pytest.mark.parametrize('backend', ['files', 'webdataset'])
@pytest.mark.parametrize('requested,expected', [(None, 'ntk'), ('none', 'none')])
def test_cached_context_default_reaches_sampler_and_metadata(
        tmp_path, monkeypatch, backend, requested, expected):
    import soundfile as sf

    manifest_path = fixture_pack(tmp_path / 'pack')
    manifest = json.loads(manifest_path.read_text())
    manifest['frames'] = 480
    manifest_path.write_text(json.dumps(manifest))
    flags = ['--duration', '16', '--nfe', '4']
    if requested is not None:
        flags += ['--context-mode', requested]
    args = args_for(manifest_path, tmp_path / 'out', backend, *flags)
    calls = []

    def loader(options, manifest):
        assert options.data_backend == backend
        return [dict(sample_id=['video_a'], video_feature=torch.zeros(1, 480, 1))], 1

    def generate(model, video, options, nfe, context_mode, decoder_cuda_graph):
        calls.append(context_mode)
        assert video.shape[1] == 480
        assert context_mode == expected
        return torch.zeros(1, 480, 64), torch.zeros(1, 2, 480 * 1600)

    paths = dict(pca=str(manifest_path.parent / 'pca.pth'), stats=str(manifest_path.parent / 'z_stats.pt'))
    monkeypatch.setattr(inference, 'make_loader', loader)
    monkeypatch.setattr(inference, 'load_runtime', lambda *a, **kw: (None, None, {}, {'paths': paths}))
    monkeypatch.setattr(inference, 'generate', generate)
    monkeypatch.setattr(sf, 'write', lambda *a, **kw: None)
    records = inference.run(args)
    assert len(records) == 1 and calls == [expected]
    environment = json.loads((args.output / 'environment.json').read_text())
    assert environment['context_mode'] == expected
    assert environment['extension_factor'] == (2. if expected == 'ntk' else 1.)
    assert args.context_mode == requested


@pytest.mark.parametrize('entrypoint', ['infer', 'benchmark_video', 'benchmark_manifest'])
@pytest.mark.parametrize('requested,expected', [(None, 'ntk'), ('none', 'none')])
def test_measured_long_context_matches_sampler_warmups_and_reports(
        tmp_path, monkeypatch, entrypoint, requested, expected):
    import numpy as np
    import soundfile as sf

    benchmark = inference.benchmark
    args = video_args(tmp_path, '--measure-speed', '--duration', '16', '--mode', 'e2e', '--repeats', '1')
    if requested is not None:
        args.context_mode = requested
    if entrypoint != 'infer':
        flags = ['--dataset', args.dataset, '--assets', str(args.assets),
                 '--duration', '16', '--mode', 'e2e', '--repeats', '1', '--output', str(args.output)]
        if entrypoint == 'benchmark_manifest':
            manifest = tmp_path / 'source.json'
            manifest.write_text(json.dumps({'samples': [dict(id='source', dataset='ogame', source=str(args.video))]}))
            flags += ['--manifest', str(manifest), '--sample-id', 'source']
        else:
            flags += ['--video', str(args.video)]
        if requested is not None:
            flags += ['--context-mode', requested]
        args = benchmark.parser().parse_args(flags)

    calls = []
    head = SimpleNamespace(inference=lambda: None)
    factor = 2. if expected == 'ntk' else 1.

    def online(video, dino, *, num_steps, **options):
        assert video.shape[1] == 480
        assert options['context_mode'] == expected
        calls.append(expected)
        for _ in range(480 * num_steps):
            head.inference()
        latency = dict(schema_version=2, mode='e2e', frame_ms=[2.] * 480,
                       ttfa_ms=3., setup_ms=1., finalize_ms=1., wall_s=.962,
                       stage_ms={}, overhead_ms=[],
                       context=dict(mode=expected, factor=factor, window_size=None))
        return torch.zeros(1, 480, 64), torch.zeros(1, 2, 480 * 1600), latency

    def decode(info):
        info['decode_s'] = .2
        return np.zeros((1, info['frames'], 3, 2, 2), dtype=np.uint8)

    decoder = SimpleNamespace(use_cuda_graph=True, _step_graphed=SimpleNamespace(_graph=None, disable=False))
    model = SimpleNamespace(online_sample_tokens_from_video=online, _online_dec=decoder,
                            diffloss=SimpleNamespace(diffusion_head=head))
    monkeypatch.setattr(benchmark, 'decode_input', decode)
    monkeypatch.setattr(benchmark, 'load_runtime', lambda *a, **kw: (model, None, {'device': torch.device('cpu')}, {}))
    monkeypatch.setattr(benchmark.subprocess, 'check_output', lambda *a, **kw: 'CPU test fixture')
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *a: None)
    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', lambda *a: None)
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda *a: 0)
    monkeypatch.setattr(sf, 'write', lambda *a, **kw: None)

    (inference.run if entrypoint == 'infer' else benchmark.run)(args)
    assert calls == [expected, expected]  # Automatic warmup followed by one measured request.
    environment = json.loads((args.output / 'environment.json').read_text())
    assert environment['context_mode'] == expected
    warmups = json.loads((args.output / 'warmup.json').read_text())
    assert warmups[0]['context']['mode'] == expected
    assert warmups[0]['context']['factor'] == factor
    summary = json.loads((args.output / 'summary.json').read_text())[0]
    assert summary['context_mode'] == expected
    assert summary['extension_factor'] == factor
    record = json.loads(next((args.output / 'runs').glob('*.json')).read_text())
    assert record['context_mode'] == expected and record['extension_factor'] == factor
    assert args.context_mode == requested
