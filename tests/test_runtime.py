"""Portable asset resolution and fixed-profile boundaries, without CUDA."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
import runtime
import benchmark
import infer


def asset_config(tmp_path):
    asset_root = tmp_path / 'assets'
    asset_root.mkdir()
    values = {}
    for key in ('model', 'ema', 'pca', 'stats', 'vae'):
        file = asset_root / (key + '.pt')
        file.touch()
        values[key] = file.name
    path = asset_root / 'assets.json'
    path.write_text(json.dumps({'ogame': values}))
    return path


def test_assets_are_required_and_gpu_default_is_zero():
    for module, source_args in ((benchmark, ['--video', 'input.mp4']),
                                (infer, ['--data-backend', 'files', '--manifest', 'manifest.json'])):
        base = ['--dataset', 'ogame', '--output', 'output', *source_args]
        with pytest.raises(SystemExit):
            module.parser().parse_args(base)
        args = module.parser().parse_args([*base, '--assets', 'assets.json'])
        assert args.gpu == 0


def test_incomplete_assets_fail_before_gpu_query(monkeypatch):
    def unexpected_gpu_query(*args, **kwargs):
        raise AssertionError('Incomplete assets must fail before nvidia-smi or model allocation')
    monkeypatch.setattr(runtime.subprocess, 'check_output', unexpected_gpu_query)
    with pytest.raises(ValueError, match='Missing required asset keys'):
        runtime.load_runtime('ogame', 0, {})
    with pytest.raises(ValueError, match='explicit asset'):
        runtime.load_assets(None, 'ogame')


def test_relative_assets_resolve_against_json_not_working_directory(tmp_path, monkeypatch):
    path = asset_config(tmp_path)
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    values = runtime.load_assets(path, 'ogame')
    result = runtime.resolve_asset_paths('ogame', values, load_vision=False)
    assert Path(result['model']) == path.parent / 'model.pt'
    assert Path(result['vae_config']) == ROOT / runtime.PROFILES['ogame']['vae_config']
    assert 'dino_repo' not in result
    with pytest.raises(ValueError, match='dino_repo'):
        runtime.resolve_asset_paths('ogame', values, load_vision=True)
    values['dino_repo'] = str(tmp_path / 'dino')
    values['dino_weights'] = str(tmp_path / 'dino.pt')
    Path(values['dino_repo']).mkdir()
    Path(values['dino_weights']).touch()
    online = runtime.resolve_asset_paths('ogame', values, load_vision=True)
    assert online['dino_repo'] == values['dino_repo']


def test_missing_files_and_unknown_asset_keys_are_reported(tmp_path):
    path = asset_config(tmp_path)
    values = runtime.load_assets(path, 'ogame')
    values['stats'] = str(tmp_path / 'missing.pt')
    with pytest.raises(FileNotFoundError, match='Missing stats'):
        runtime.resolve_asset_paths('ogame', values, load_vision=False)
    values['unsupported'] = 'anything'
    with pytest.raises(ValueError, match='Unknown asset keys'):
        runtime.resolve_asset_paths('ogame', values, load_vision=False)


def test_ema_assets_do_not_require_or_validate_unused_base_checkpoint(tmp_path):
    values = runtime.load_assets(asset_config(tmp_path), 'ogame')
    values.pop('model')
    resolved = runtime.resolve_asset_paths('ogame', values, load_vision=False)
    assert 'model' not in resolved
    values['model'] = str(tmp_path / 'removed-base.pt')
    resolved = runtime.resolve_asset_paths('ogame', values, load_vision=False)
    assert resolved['ema'] == values['ema']


def test_complete_ema_replaces_all_parameters_and_buffers_without_base():
    model = torch.nn.Linear(3, 2)
    model.register_buffer('scale', torch.zeros(2))
    state = {name: torch.full_like(value, .75) for name, value in model.state_dict().items()}
    runtime.load_ema_state(model, {'ema_model': state, 'video_lookahead_frames': 0})
    for value in model.state_dict().values():
        torch.testing.assert_close(value, torch.full_like(value, .75), rtol=0, atol=0)
    compiled = {'_orig_mod.' + name: value + 1 for name, value in state.items()}
    runtime.load_ema_state(model, {'ema_model': compiled})
    for value in model.state_dict().values():
        torch.testing.assert_close(value, torch.full_like(value, 1.75), rtol=0, atol=0)


@pytest.mark.parametrize('problem', ['parameter_missing', 'buffer_missing', 'unexpected', 'wrong_shape', 'nonfinite'])
def test_incomplete_or_invalid_ema_is_rejected_without_partial_loading(problem):
    model = torch.nn.Linear(3, 2)
    model.register_buffer('scale', torch.zeros(2))
    before = {name: value.clone() for name, value in model.state_dict().items()}
    state = {name: torch.ones_like(value) for name, value in before.items()}
    if problem == 'parameter_missing':
        state.pop('weight')
    elif problem == 'buffer_missing':
        state.pop('scale')
    elif problem == 'unexpected':
        state['unknown'] = torch.ones(1)
    elif problem == 'wrong_shape':
        state['weight'] = torch.ones(1)
    else:
        state['bias'][0] = float('nan')
    with pytest.raises(ValueError, match='EMA'):
        runtime.load_ema_state(model, {'ema_model': state})
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_profiles_pair_fixed_architecture_with_causal_decoder():
    for dataset, dim, cfg in (('ogame', 59, 3.), ('vggsound', 146, 4.)):
        profile = runtime.PROFILES[dataset]
        assert profile['model']['args']['video_embed_dim'] == dim
        assert profile['model']['args']['seq_len'] == 240
        assert profile['sampling']['trans_cfg_scale'] == cfg
        assert profile['sampling']['inference_noise'] == .1
        config = json.loads((ROOT / profile['vae_config']).read_text())
        assert config['model']['decoder']['config']['causal'] is True
        assert config['model']['encoder']['config']['causal'] is (dataset == 'vggsound')


def test_legacy_lookahead_alias_cannot_silently_select_baseline():
    for metadata in ({'lookahead_frames': 4}, {'model_config': {'lookahead_frames': 4}},
                     {'args': SimpleNamespace(lookahead_frames=4)}):
        with pytest.raises(ValueError, match='require L=0'):
            runtime.validate_public_profile_checkpoint(metadata, 'EMA')


@pytest.mark.parametrize('legacy,canonical', [('codec', 'vae'), ('codec_config', 'vae_config')])
def test_legacy_asset_keys_normalize_without_modifying_inputs(tmp_path,legacy,canonical):
    path=asset_config(tmp_path)
    document=json.loads(path.read_text())
    values=document['ogame']
    values.setdefault('vae_config',str(ROOT/runtime.PROFILES['ogame']['vae_config']))
    values[legacy]=values.pop(canonical)
    before=dict(values)
    path.write_text(json.dumps(document))
    loaded=runtime.load_assets(path,'ogame')
    assert legacy not in loaded and canonical in loaded
    assert values==before
    direct={legacy if key==canonical else key:value for key,value in loaded.items()}
    resolved=runtime.resolve_asset_paths('ogame',direct,load_vision=False)
    assert legacy not in resolved and resolved[canonical]==loaded[canonical]
    assert runtime.normalize_asset_keys({legacy:'same',canonical:'same','unknown':'keep'})=={
        canonical:'same','unknown':'keep'}


@pytest.mark.parametrize('legacy,canonical', [('codec', 'vae'), ('codec_config', 'vae_config')])
def test_conflicting_legacy_asset_keys_are_rejected_before_resolution(tmp_path,legacy,canonical):
    values={legacy:'old.pt',canonical:'new.pt'}
    path=tmp_path/'conflicting.json';path.write_text(json.dumps(values))
    with pytest.raises(ValueError,match='Conflicting asset paths'):
        runtime.load_assets(path,'ogame')
    with pytest.raises(ValueError,match='Conflicting asset paths'):
        runtime.resolve_asset_paths('ogame',values,load_vision=False)
