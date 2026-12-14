#!/usr/bin/env python3
"""Portable launcher for Diffusion stage-1 and ECT stage-2 training."""
from __future__ import annotations
import argparse
import datetime
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINTS = {"stage1": "train_diffusion.py", "stage2": "train_ect.py"}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['ogame', 'vggsound'], required=True)
    p.add_argument('--stage', choices=ENTRYPOINTS, required=True)
    p.add_argument('--config', type=Path, help='Override the dataset recipe JSON')
    p.add_argument('--train-csv', type=Path, required=True)
    p.add_argument('--shard-dir', type=Path, help='WebDataset tar directory')
    p.add_argument('--data-format', '--data-backend', dest='data_format', choices=['webdataset','files'], default='webdataset')
    p.add_argument('--data-manifest', type=Path, help='Packed feature manifest; inferred from data directory when omitted')
    p.add_argument('--feature-dir', type=Path, help='Individual projected feature tensors for --data-format files')
    p.add_argument('--deepspeed-config', type=Path, help='Optional ZeRO-2 configuration; uses torchrun for rank setup')
    p.add_argument('--shard-pattern', default='data-%06d.tar')
    p.add_argument('--z-stats', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True, help='Dedicated experiment directory')
    p.add_argument('--init-model', type=Path, help='Stage-1 portable model checkpoint for ECT initialization')
    p.add_argument('--init-ema', type=Path, help='Stage-1 EMA weights, applied after model initialization')
    p.add_argument('--resume', type=Path, help='Accelerate checkpoint directory from the same stage')
    p.add_argument('--stop-after-steps', type=int, help='Additional optimizer updates this invocation; keeps schedule horizon')
    p.add_argument('--video-lookahead-frames', type=int, default=0, help='Future video frames available to each audio prediction; 0 is baseline')
    p.add_argument('--gpus', help='CUDA_VISIBLE_DEVICES value, e.g. 4 or 4,5 or GPU UUID')
    p.add_argument('--num-processes', type=int, default=1, help='1 = single GPU; >1 = DDP via torchrun')
    p.add_argument('--set', action='append', default=[], metavar='OPTION=JSON', help='Override a recipe option, e.g. batch-per-gpu=1')
    p.add_argument('--dry-run', action='store_true', help='Validate paths and print command without creating a run')
    return p


def recipe_options(args):
    config_path = (args.config or ROOT/'configs/training'/f'{args.dataset}.json').resolve()
    recipe = json.loads(config_path.read_text())
    if recipe.get('dataset') != args.dataset:
        raise ValueError('Recipe dataset does not match --dataset')
    options = dict(recipe['common'])
    options.update(recipe[args.stage])
    for item in args.set:
        key, sep, value = item.partition('=')
        if not sep or key not in options:
            raise ValueError(f'--set requires an existing recipe key and JSON value: {item}')
        options[key] = json.loads(value)
    if args.stage == 'stage2' and not (args.init_model or args.resume):
        raise ValueError('stage2 requires --init-model (stage1 output) or --resume')
    if args.stage == 'stage1' and (args.init_model or args.init_ema):
        raise ValueError('--init-model/--init-ema initialize stage2; use --resume for stage1')
    if args.init_ema and not args.init_model:
        raise ValueError('--init-ema requires --init-model')
    if args.resume and (args.init_model or args.init_ema):
        raise ValueError('Use either --resume or --init-model/--init-ema')
    if args.video_lookahead_frames < 0 or args.video_lookahead_frames >= options['duration'] * options['video-fps']:
        raise ValueError('Lookahead must be nonnegative and shorter than the video clip')
    options['video-lookahead-frames'] = args.video_lookahead_frames
    if args.num_processes < 1 or (args.stop_after_steps is not None and args.stop_after_steps < 1):
        raise ValueError('Process count and stop-after-steps must be positive')
    for key in ['train_csv', 'z_stats', 'init_model', 'init_ema', 'data_manifest']:
        path = getattr(args, key)
        if path is not None and not path.is_file():
            raise FileNotFoundError(f'{key}: {path}')
    if args.shard_dir is not None and args.feature_dir is not None:
        raise ValueError('Specify only the directory for the selected data format')
    required_input = args.shard_dir if args.data_format == 'webdataset' else args.feature_dir
    if required_input is None:
        raise ValueError('--shard-dir is required for webdataset; --feature-dir is required for files')
    if args.deepspeed_config and not args.deepspeed_config.is_file():
        raise FileNotFoundError(args.deepspeed_config)
    for key in ['shard_dir', 'feature_dir', 'resume']:
        path = getattr(args, key)
        if path is not None and not path.is_dir():
            raise FileNotFoundError(f'{key}: {path}')
    options.update({'train-csv-path': str(args.train_csv.resolve()),
                    'data-format': args.data_format, 'shard_pattern': args.shard_pattern,
                    'z-stats-path': str(args.z_stats.resolve()),
                    'experiment-dir': str(args.output.resolve())})
    if args.data_manifest is not None:
        options['data-manifest'] = str(args.data_manifest.resolve())
    if args.shard_dir is not None:
        options['shard_dir'] = str(args.shard_dir.resolve())
    if args.feature_dir is not None:
        options['feature-dir'] = str(args.feature_dir.resolve())
    if args.deepspeed_config is not None:
        options['deepspeed-config'] = str(args.deepspeed_config.resolve())
    for cli, key in [('model-checkpoint','init_model'), ('ema-checkpoint','init_ema'), ('resume-from-checkpoint','resume')]:
        if getattr(args, key):
            options[cli] = str(getattr(args,key).resolve())
    if args.stop_after_steps is not None:
        options['stop-after-steps'] = args.stop_after_steps
    return config_path, options


def make_command(args, options):
    cmd = [sys.executable]
    if args.num_processes > 1 or getattr(args, 'deepspeed_config', None):
        cmd += ['-m', 'torch.distributed.run', '--standalone', '--nnodes=1', f'--nproc-per-node={args.num_processes}']
    cmd += [str(ROOT/'src'/ENTRYPOINTS[args.stage])]
    for key, value in options.items():
        if value is True:
            cmd += ['--'+key]
        elif value is False and key in ('noise-augmentation', 'train-transformer', 'skip-evaluation'):
            cmd += ['--no-'+key]
        elif value is not False and value is not None:
            cmd += ['--'+key, str(value)]
    return cmd


def main():
    args = parser().parse_args()
    config_path, options = recipe_options(args)
    cmd = make_command(args, options)
    if args.dry_run:
        print(json.dumps({'config':str(config_path), 'options':options, 'command':cmd}, indent=2))
        return
    if args.output.exists() and any(args.output.iterdir()) and args.resume is None:
        raise FileExistsError(f'Output is nonempty: {args.output}; use a new directory or --resume')
    args.output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if args.gpus is not None:
        env['CUDA_VISIBLE_DEVICES'] = args.gpus
    env['XFORMERS_DISABLED'] = '1'
    env.setdefault('OMP_NUM_THREADS','4')
    for variable, subdir in [('MPLCONFIGDIR','matplotlib'),('NUMBA_CACHE_DIR','numba'),('TRITON_CACHE_DIR','triton')]:
        env.setdefault(variable, '/tmp/soundreactor-training/'+subdir)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    record = {'stage':args.stage,'dataset':args.dataset,'recipe':str(config_path),
              'options':options,'command':cmd,'cuda_visible_devices':env.get('CUDA_VISIBLE_DEVICES'),
              'num_processes':args.num_processes,'started_utc':stamp,
              'note':'A bounded run verifies execution, not convergence or released checkpoint quality.'}
    record_path = args.output/f'launch_{stamp}.json'
    record_path.write_text(json.dumps(record, indent=2)+'\n')
    print(shlex.join(cmd), flush=True)
    result = subprocess.run(cmd, cwd=ROOT, env=env)
    record['exit_code'] = result.returncode
    record_path.write_text(json.dumps(record, indent=2)+'\n')
    raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
