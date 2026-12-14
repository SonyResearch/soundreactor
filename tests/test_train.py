"""Public recipe and launcher checks independent of CUDA."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('train_release', ROOT/'scripts/train.py')
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


@pytest.mark.parametrize('dataset,dim,layers', [('ogame',59,1),('vggsound',146,3)])
def test_public_recipe_defaults(dataset, dim, layers):
    r = json.loads((ROOT/'configs/training'/f'{dataset}.json').read_text())
    assert r['common']['noise-augmentation'] and r['common']['noise-aug-max'] == .3
    assert r['common']['video-embed-dim'] == dim
    assert r['common']['num-layers-aggregate'] == layers
    assert r['stage1']['diffusion-type'] == 'diffusion_v2'
    assert r['stage1']['noise-aug-max'] == (.3 if dataset == 'ogame' else .8)
    assert r['stage2']['diffusion-type'] == 'ect'
    assert (r['stage2']['ect-q'], r['stage2']['ect-d-rate']) == (2,8)
    assert r['stage2']['train-transformer']
    assert r['stage2']['noise-aug-max'] == .3


def test_false_overrides_emit_negative_flags():
    cmd = release.make_command(SimpleNamespace(stage='stage2',num_processes=1),
                               {'noise-augmentation':False, 'train-transformer':False, 'ema':False, 'skip-evaluation':False})
    assert '--no-noise-augmentation' in cmd
    assert '--no-train-transformer' in cmd
    assert '--no-skip-evaluation' in cmd
    assert '--ema' not in cmd


def test_initialization_and_resume_are_distinct(tmp_path):
    csv = tmp_path/'train.csv';csv.write_text('video_folder\n')
    stats = tmp_path/'stats.pt';stats.touch()
    model = tmp_path/'model.pt';model.touch()
    base = ['--dataset','ogame','--stage','stage2','--train-csv',str(csv),
            '--shard-dir',str(tmp_path),'--z-stats',str(stats),'--output',str(tmp_path/'run')]
    with pytest.raises(ValueError, match='requires --init-model'):
        release.recipe_options(release.parser().parse_args(base))
    with pytest.raises(ValueError, match='either --resume'):
        release.recipe_options(release.parser().parse_args(base+['--resume',str(tmp_path),'--init-model',str(model)]))
    _, options = release.recipe_options(release.parser().parse_args(base+['--init-model',str(model),
                                         '--stop-after-steps','2','--set','batch-per-gpu=1']))
    assert options['max-train-steps'] == 200000
    assert options['stop-after-steps'] == 2 and options['batch-per-gpu'] == 1


def test_files_route_and_distributed_lookahead_launch(tmp_path):
    csv = tmp_path/'train.csv'; csv.write_text('video_folder\n')
    stats = tmp_path/'stats.pt'; stats.touch()
    base = ['--dataset','ogame','--stage','stage1','--train-csv',str(csv),
            '--data-backend','files','--feature-dir',str(tmp_path),
            '--z-stats',str(stats),'--output',str(tmp_path/'run'),
            '--gpus','4,5','--num-processes','2', '--video-lookahead-frames','4',
            '--deepspeed-config',str(ROOT/'configs/training/deepspeed_zero2.json')]
    args = release.parser().parse_args(base)
    _, options = release.recipe_options(args)
    cmd = release.make_command(args, options)
    assert options['data-format'] == 'files' and 'shard_dir' not in options
    assert options['video-lookahead-frames'] == 4
    assert 'torch.distributed.run' in cmd and '--nproc-per-node=2' in cmd
    with pytest.raises(ValueError, match='only the directory'):
        release.recipe_options(release.parser().parse_args(base+['--shard-dir',str(tmp_path)]))
    with pytest.raises(ValueError, match='Lookahead'):
        release.recipe_options(release.parser().parse_args(base+['--video-lookahead-frames','240']))
