"""CPU-only portable asset export and private metadata removal checks."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('prepare_assets', ROOT/'scripts/prepare_assets.py')
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)
from runtime import load_assets, resolve_asset_paths


@pytest.fixture()
def source(tmp_path, monkeypatch):
    def validate_tiny_model(checkpoint, dataset):
        model = torch.nn.Module()
        model.layer = torch.nn.Linear(2, 2, bias=False)
        exporter.load_ema_state(model, checkpoint)
    monkeypatch.setattr(exporter, 'validate_ema_profile', validate_tiny_model)
    folder = tmp_path/'source';folder.mkdir()
    dino = folder/'dinov2';dino.mkdir()
    (dino/'hubconf.py').write_text('MODEL_NAME = "fixture"\n')
    (dino/'.git').mkdir();(dino/'.git/config').write_text('private fixture origin')
    (dino/'__pycache__').mkdir();(dino/'__pycache__/old.pyc').write_bytes(b'ignored')
    torch.save({'weight':torch.ones(2)},folder/'dino.pth')
    state = {'layer.weight':torch.arange(4).reshape(2,2).float()}
    document = {}
    for dataset,dimension in (('ogame',59),('vggsound',146)):
        base = folder/dataset;base.mkdir()
        torch.save({'module':state,'global_steps':7,'optimizer':{'private':True},
                    'args':argparse.Namespace(private_path='/private/training/source')},base/'base.pt')
        torch.save({'ema_model':{'layer.weight':state['layer.weight']+.5},'steps':7,
                    'args':argparse.Namespace(ect_q=2.,ect_d_rate=8,noise_aug_max=.3,
                                              private_token='not-for-export',training_path='/private/weights')},base/'ema.pt')
        torch.save({'state_dict':state,'optimizer_state_dict':{'private':True}},base/'vae.pt')
        torch.save({'mean':torch.zeros(384),'components':torch.eye(384)[:dimension]},base/'pca.pth')
        torch.save({'z_mean':torch.zeros(64),'z_std':torch.ones(64)},base/'stats.pt')
        document[dataset] = dict(model=f'{dataset}/base.pt',ema=f'{dataset}/ema.pt',vae=f'{dataset}/vae.pt',
                                 pca=f'{dataset}/pca.pth',stats=f'{dataset}/stats.pt',
                                 dino_repo='dinov2',dino_weights='dino.pth')
    path=folder/'source.json';path.write_text(json.dumps(document))
    return path


def arguments(source,output,*extra):
    return exporter.parser().parse_args(['--source-assets',str(source),'--output',str(output),*extra])


@pytest.mark.parametrize('legacy_keys', [False, True])
@pytest.mark.parametrize('include_base', [False, True])
def test_complete_bundle_removes_private_fields_and_is_relative(source,tmp_path,legacy_keys,include_base):
    if legacy_keys:
        document=json.loads(source.read_text())
        for dataset,values in document.items():
            values['codec']=values.pop('vae')
            values['codec_config']=str(ROOT/exporter.PROFILES[dataset]['vae_config'])
        source.write_text(json.dumps(document))
    before={path:path.read_bytes() for path in source.parent.rglob('*') if path.is_file()}
    output=tmp_path/'bundle'
    report=exporter.export(arguments(source,output,*(['--include-base'] if include_base else [])))
    assert report['mode']=='online_and_cached' and len(report['datasets'])==2
    assert all('sha256' not in row for row in report['files'])
    assert str(source.parent) not in (output/'manifest.json').read_text()
    assets=json.loads((output/'assets.json').read_text())
    assert assets['ogame']['dino_repo']==assets['vggsound']['dino_repo']
    assert not (output/assets['ogame']['dino_repo']/'.git').exists()
    assert not (output/assets['ogame']['dino_repo']/'__pycache__').exists()
    for dataset in ('ogame','vggsound'):
        assert all(not Path(path).is_absolute() for path in assets[dataset].values())
        assert assets[dataset]['vae']==f'{dataset}/vae.ckpt'
        assert assets[dataset]['vae_config']==f'{dataset}/vae_config.json'
        assert not {'codec','codec_config'} & assets[dataset].keys()
        profile=json.loads((output/dataset/'profile.json').read_text())
        assert profile['vae_config']=='vae_config.json' and 'codec_config' not in profile
        paths=resolve_asset_paths(dataset,load_assets(output/'assets.json',dataset),load_vision=True)
        ema=torch.load(paths['ema'],weights_only=True)
        vae=torch.load(paths['vae'],weights_only=True)
        assert set(vae)=={'state_dict'}
        assert ema['args']=={'ect_q':2.,'ect_d_rate':8,'noise_aug_max':.3}
        assert ema['steps']==7 and ema['video_lookahead_frames']==0
        original=torch.load(source.parent/dataset/'ema.pt',weights_only=False)
        assert torch.equal(ema['ema_model']['layer.weight'],original['ema_model']['layer.weight'])
        if include_base:
            base=torch.load(paths['model'],weights_only=True)
            assert set(base)=={'model','profile','steps','video_lookahead_frames'}
            assert base['steps']==7
            original_base=torch.load(source.parent/dataset/'base.pt',weights_only=False)
            assert torch.equal(base['model']['layer.weight'],original_base['module']['layer.weight'])
        else:
            assert 'model' not in paths and not (output/dataset/'model.pt').exists()
        assert (output/dataset/'pca.pth').read_bytes()==(source.parent/dataset/'pca.pth').read_bytes()
        assert (output/dataset/'z_stats.pt').read_bytes()==(source.parent/dataset/'stats.pt').read_bytes()
    assert all(path.read_bytes()==value for path,value in before.items())


def test_cached_only_bundle_needs_no_dino(source,tmp_path):
    document=json.loads(source.read_text())
    for values in document.values():
        del values['dino_repo'];del values['dino_weights']
        del values['model']
    source.write_text(json.dumps(document))
    output=tmp_path/'cached'
    report=exporter.export(arguments(source,output,'--dataset','ogame','--skip-dino'))
    assert report['mode']=='cached_features_only'
    assert list(report['datasets'])==['ogame']
    paths=resolve_asset_paths('ogame',load_assets(output/'assets.json','ogame'),load_vision=False)
    assert 'dino_repo' not in paths
    with pytest.raises(ValueError,match='Missing required asset'):
        resolve_asset_paths('ogame',load_assets(output/'assets.json','ogame'),load_vision=True)


@pytest.mark.parametrize('change,match',[
    ('step','step mismatch'),('lookahead','L=0'),('shape','mismatch'),('nonfinite','nonfinite')])
def test_invalid_checkpoint_pairs_rejected(source,tmp_path,change,match):
    path=source.parent/'ogame/ema.pt'
    ema=torch.load(path,weights_only=False)
    if change=='step':ema['steps']=8
    if change=='lookahead':ema['video_lookahead_frames']=4
    if change=='shape':ema['ema_model']['layer.weight']=torch.ones(3,3)
    if change=='nonfinite':ema['ema_model']['layer.weight'][0,0]=float('nan')
    torch.save(ema,path)
    with pytest.raises(ValueError,match=match):
        exporter.export(arguments(source,tmp_path/'bad','--dataset','ogame','--skip-dino',
                                  *(['--include-base'] if change=='step' else [])))


def test_existing_output_and_external_dino_symlinks_rejected(source,tmp_path):
    output=tmp_path/'existing';output.mkdir();(output/'keep.txt').write_text('untouched')
    with pytest.raises(FileExistsError):exporter.export(arguments(source,output))
    assert (output/'keep.txt').read_text()=='untouched'
    (source.parent/'dinov2/external').symlink_to(source)
    with pytest.raises(ValueError,match='symlinks'):
        exporter.export(arguments(source,tmp_path/'new'))


def test_prefix_cleanup_and_conflicting_steps():
    payload={'model':{'_orig_mod.weight':torch.ones(2)},'steps':7,'global_steps':8}
    assert list(exporter.tensor_state(payload,('model',),'fixture'))==['weight']
    with pytest.raises(ValueError,match='Conflicting step'):exporter.checkpoint_step(payload)


def hf_exporter(monkeypatch):
    monkeypatch.setitem(sys.modules, 'prepare_assets', exporter)
    spec = importlib.util.spec_from_file_location('prepare_hf_release', ROOT/'scripts/prepare_hf_release.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, 'prepare_assets', exporter)
    return module


@pytest.mark.parametrize('repo_id', [None, 'example/SoundReactor'])
def test_hf_release_contains_only_complete_ema_and_matching_vae(source,tmp_path,monkeypatch,repo_id):
    hf = hf_exporter(monkeypatch)
    # Neither inference nor its public packaging needs access to a base file.
    document=json.loads(source.read_text())
    for values in document.values():
        Path(source.parent/values.pop('model')).unlink()
    source.write_text(json.dumps(document))
    output=tmp_path/'hf'
    args=hf.parser().parse_args(['--source-assets',str(source),'--output',str(output),
                               *(['--model-repo',repo_id] if repo_id else [])])
    report=hf.export(args)
    assert report['layout']=='combined'
    assert report['repositories']=={'soundreactor':repo_id,'vae':repo_id}
    assert report['pending_publication_metadata']==([] if repo_id else ['model_repo'])+['model_license','vae_license']
    assert {p.name for p in output.iterdir()}=={'soundreactor','release.json'}
    assert len(list(output.rglob('vae.ckpt')))==2
    assert len(report['files'])==14
    assert all(item['name'].startswith('soundreactor/') for item in report['files'])
    for dataset,variant in hf.VAE_VARIANTS.items():
        model=output/'soundreactor'/dataset
        assert {p.name for p in model.iterdir()}=={'ema.pt','pca.pth','z_stats.pt','profile.json'}
        assert json.loads((model/'profile.json').read_text())['vae_variant']==variant
        vae=output/'soundreactor'/'vae'/variant
        assert {p.name for p in vae.iterdir()}=={'vae.ckpt','config.json'}
        config=json.loads((vae/'config.json').read_text())
        assert config['model']['encoder']['config']['causal'] is (dataset=='vggsound')
        state=torch.load(model/'ema.pt',weights_only=True)
        assert state['args']=={'ect_q':2.,'ect_d_rate':8,'noise_aug_max':.3}
    assert not list(output.rglob('model.pt'))
    assert not list(output.rglob('LICENSE'))
    assert not list(tmp_path.glob('.hf-release-*'))
    for card in (output/'soundreactor/README.md',output/'soundreactor/vae/README.md'):
        assert (repo_id or 'ORG/SoundReactor') in card.read_text()
        if repo_id:
            assert 'ORG/' not in card.read_text()
    assert '/private/' not in (output/'release.json').read_text()


def test_hf_card_repo_rendering_and_confirmed_license(tmp_path,monkeypatch):
    hf=hf_exporter(monkeypatch)
    license_path=tmp_path/'license.txt';license_path.write_text('Confirmed fixture license\n')
    args=hf.parser().parse_args(['--source-assets','unused.json','--output',str(tmp_path/'unused'),
                               '--model-repo','example/SoundReactor'])
    destination=tmp_path/'card';destination.mkdir()
    hf.write_card(args,'soundreactor',destination)
    text=(destination/'README.md').read_text()
    assert '--model-repo example/SoundReactor' in text
    assert '--vae-repo' not in text
    args.model_license_id='mit';args.model_license_file=license_path
    hf.validate_metadata(args)
    hf.write_card(args,'soundreactor',destination)
    assert 'license: "mit"' in (destination/'README.md').read_text()
    assert '<!-- Maintainer:' not in (destination/'README.md').read_text()
    assert (destination/'LICENSE').read_text()==license_path.read_text()
    vae=destination/'vae';vae.mkdir()
    hf.write_card(args,'vae',vae)
    text=(vae/'README.md').read_text()
    assert 'repo_id = "example/SoundReactor"' in text
    assert 'f"vae/{variant}/vae.ckpt"' in text
    assert 'f"vae/{variant}/config.json"' in text
    assert 'license:' not in text and not (vae/'LICENSE').exists()
    args.vae_license_id='apache-2.0';args.vae_license_file=license_path
    hf.write_card(args,'vae',vae)
    assert 'license: "apache-2.0"' in (vae/'README.md').read_text()
    assert (vae/'LICENSE').read_text()==license_path.read_text()


def test_failed_hf_export_leaves_no_partial_repository(source,tmp_path,monkeypatch):
    hf=hf_exporter(monkeypatch)
    (source.parent/'vggsound/ema.pt').unlink()
    output=tmp_path/'hf'
    args=hf.parser().parse_args(['--source-assets',str(source),'--output',str(output)])
    with pytest.raises(FileNotFoundError):hf.export(args)
    assert not output.exists() and not list(tmp_path.glob('.hf-release-*'))
