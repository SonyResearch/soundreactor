"""Shared cached-feature training loop for Diffusion and ECT.

The original training entrypoints were adapted from fast-DiT, nanoGPT and
LlamaGen: https://github.com/chuanyangjin/fast-DiT,
https://github.com/karpathy/nanoGPT, https://github.com/FoundationVision/LlamaGen.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import inspect
import json
import logging
from pathlib import Path
import random
import time

import numpy as np
import torch
from accelerate import Accelerator, DistributedDataParallelKwargs

from data.webdataset_ogamedata import build_dataloader, set_data_epoch
from models.sound_engine import GNSE_models
from trainer.lr_scheduler import CosineLRScheduler, WarmupConstantLRScheduler
from trainer.release_training import (
    configure_training_lookahead, ect_stage, ensure_epoch_progress,
    load_initial_weights, make_deepspeed_plugin, optimizer_mode,
    restore_training_checkpoint, run_stop_step, save_training_checkpoint,
    skip_consumed_batches, training_gradient_norm, unwrap_model,
    validate_data_provenance,
)


def build_parser(stage):
    if stage not in ("diffusion", "ect"):
        raise ValueError(f"Unknown training stage: {stage}")
    parser = argparse.ArgumentParser(description=f"SoundReactor {stage} training on cached features")
    parser.set_defaults(training_stage=stage, audio_pretraining=False, disperse_loss=False, disperse_lambda=0.25)
    parser.add_argument("--train-csv-path", required=True)
    parser.add_argument("--shard_dir", "--feature-dir", dest="shard_dir", required=True)
    parser.add_argument("--shard_pattern", default="data-%06d.tar")
    parser.add_argument("--data-format", "--data-backend", dest="data_format", choices=["files", "webdataset"], default="webdataset")
    parser.add_argument("--data-manifest")
    parser.add_argument("--data", choices=["ogamedata", "vggsound"], default="ogamedata")
    parser.add_argument("--z-stats-path", required=True)
    parser.add_argument("--experiment-dir", required=True)
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--ema-ckpt-path")
    parser.add_argument("--deepspeed-config")
    parser.add_argument("--report-to", choices=["none", "wandb"], default="none")
    parser.add_argument("--wandb-project", default="soundreactor")
    parser.add_argument("--skip-evaluation", action=argparse.BooleanOptionalAction, default=True,
                        help="Cached-feature training only; --no-skip-evaluation is unsupported")
    parser.add_argument("--mixed-precision", choices=["no", "bf16"], default="bf16")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--ema", action="store_true")
    parser.add_argument("--condition-merge", action="store_true")
    parser.add_argument("--vision-aggregation", action="store_true")
    parser.add_argument("--no-subtract", "--no_subtract", dest="no_subtract", action="store_true")
    parser.add_argument("--noise-augmentation", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gnse-model", choices=["GNSE-T2"], default="GNSE-T2")
    parser.add_argument("--diffusion-type", choices=["ect" if stage == "ect" else "diffusion_v2"],
                        default="ect" if stage == "ect" else "diffusion_v2")
    parser.add_argument("--input-type", choices=["interleave", "concat"], default="interleave")
    parser.add_argument("--norm-type", choices=["rms", "dyt"], default="rms")
    parser.add_argument("--norm-type-agg", choices=["rms", "dyt"], default="rms")
    parser.add_argument("--aggregate-trans-architecture", choices=["linear", "sdpa"], default="sdpa")
    parser.add_argument("--aggregation-method", choices=["self", "cross"], default="self")
    parser.add_argument("--lr-scheduler", choices=["constant", "cosine"], default="constant")
    integers = {
        "batch-per-gpu": 16, "num-workers": 8, "shuffle_size": 1000, "global-seed": 5031,
        "video-fps": 30, "video-lookahead-frames": 0, "audio-embed-dim": 64, "video-embed-dim": 59,
        "per-frame-len": 1, "num-types": 2, "multiple-of": 256, "num-kv-heads": None,
        "d-aggregate": 512, "num-heads-aggregate": 8, "num-layers-aggregate": 1,
        "num-aggregated-tokens": 1, "spatial-ds-rate": 2, "diffusion-batch-mul": 4,
        "epochs": 6400, "max-train-steps": 200000 if stage == "ect" else 600000,
        "stop-after-steps": None, "warmup-steps": 1000, "log-every": 100, "ckpt-every": 50000,
    }
    for name, default in integers.items():
        parser.add_argument("--" + name, type=int, default=default)
    floats = {
        "duration": 8., "start-time": -1., "noise-aug-max": .3, "ema-rate": .9999,
        "lr": 1e-4, "weight-decay": .05, "beta1": .9, "beta2": .99, "max-grad-norm": 1.,
        "lr-min-ratio": 1e-6, "cycle-length": 1., "max-period": 10000., "ffn-dim-multiplier": None,
        "drop-path-rate": .1, "token-dropout-p": 0., "type-dropout-p": 0.,
        "resid-dropout-p": .1, "ffn-dropout-p": .1, "attn-dropout-p": .1,
        "trans-cfg-dropout-prob": .1, "head-dropout-p": .2 if stage == "ect" else .1,
        "label-balance": .5, "label-drop-prob": .1, "sigma-data": .5,
        "P-mean": -.8 if stage == "ect" else -.4, "P-std": 1.6 if stage == "ect" else 1.,
    }
    for name, default in floats.items():
        parser.add_argument("--" + name, type=float, default=default)
    if stage == "ect":
        parser.add_argument("--model-checkpoint")
        parser.add_argument("--ema-checkpoint")
        parser.add_argument("--train-transformer", action=argparse.BooleanOptionalAction, default=True)
        for name, default in (("ect-q", 2.), ("ect-c", .06), ("ect-k", 8.), ("ect-b", 1.), ("ect-d-rate", 8.)):
            parser.add_argument("--" + name, type=float, default=default)
    return parser


def validate_arguments(args):
    if args.mixed_precision not in ("no", "bf16"):
        raise ValueError("Training supports mixed-precision no or bf16; fp16 is not supported")
    if not args.skip_evaluation:
        raise ValueError("This trainer only consumes cached features. A built-in evaluation loop is not implemented; evaluate checkpoints separately.")
    if args.ckpt_every <= 0 or args.log_every <= 0 or args.epochs <= 0 or args.max_train_steps <= 0:
        raise ValueError("Checkpoint/log intervals, epochs and max-train-steps must be positive")
    if args.max_grad_norm < 0 or not 0 <= args.noise_aug_max <= 1:
        raise ValueError("max-grad-norm must be nonnegative and noise-aug-max must be in [0, 1]")
    run_stop_step(0, args.max_train_steps, args.stop_after_steps)
    if args.training_stage == "ect":
        if args.ect_q <= 1 or args.ect_d_rate <= 0:
            raise ValueError("ECT requires q > 1 and d-rate > 0")
        if args.resume_from_checkpoint and (args.model_checkpoint or args.ema_checkpoint):
            raise ValueError("Choose checkpoint resume or stage-1 initialization, not both")
        if not args.resume_from_checkpoint and not args.model_checkpoint:
            raise ValueError("ECT requires --model-checkpoint or --resume-from-checkpoint")
        if args.ema_checkpoint and not args.model_checkpoint:
            raise ValueError("--ema-checkpoint requires --model-checkpoint")
    validate_data_provenance(args)


def build_model(args, grid_feature_length):
    names = (
        "num_kv_heads", "multiple_of", "per_frame_len", "ffn_dim_multiplier", "max_period",
        "num_types", "input_type", "drop_path_rate", "audio_embed_dim", "video_embed_dim",
        "noise_augmentation", "noise_aug_max", "diffusion_batch_mul", "P_mean", "P_std", "sigma_data",
        "label_drop_prob", "label_balance", "trans_cfg_dropout_prob", "vision_aggregation",
        "num_aggregated_tokens", "d_aggregate", "num_heads_aggregate", "num_layers_aggregate",
        "aggregate_trans_architecture", "aggregation_method", "norm_type", "norm_type_agg",
        "condition_merge", "head_dropout_p", "diffusion_type", "no_subtract", "spatial_ds_rate",
    )
    config = {name: getattr(args, name) for name in names}
    config.update(seq_len=round(args.duration * args.video_fps), grid_feature_length=grid_feature_length,
                  audio_pretraining=False, naive_mar_mlp=False, disperse_loss=False, disperse_lambda=.25)
    for cli, model_name in (("type_dropout_p", "type_drop_p"), ("token_dropout_p", "token_dropout_p"),
                            ("attn_dropout_p", "attn_dropout_p"), ("resid_dropout_p", "resid_dropout_p"),
                            ("ffn_dropout_p", "ffn_dropout_p")):
        config[model_name] = getattr(args, cli)
    if args.training_stage == "ect":
        config.update({name: getattr(args, name) for name in ("ect_q", "ect_c", "ect_k", "ect_b")})
    model = GNSE_models[args.gnse_model](**config)
    return configure_training_lookahead(model, args)


def create_optimizer(model, args):
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    groups = [dict(params=[parameter for parameter in parameters if parameter.ndim >= 2], weight_decay=args.weight_decay),
              dict(params=[parameter for parameter in parameters if parameter.ndim < 2], weight_decay=0.)]
    fused = "fused" in inspect.signature(torch.optim.AdamW).parameters and parameters[0].is_cuda
    return torch.optim.AdamW(groups, lr=args.lr, betas=(args.beta1, args.beta2), **({"fused": True} if fused else {}))


@torch.no_grad()
def update_ema(ema, model, decay):
    parameters = dict(ema.named_parameters())
    for name, parameter in model.named_parameters():
        parameters[name].mul_(decay).add_(parameter.data, alpha=1 - decay)


def create_logger(directory, accelerator):
    logger = logging.getLogger("soundreactor.training")
    logger.handlers.clear()
    logger.propagate = False
    if accelerator.is_main_process:
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter("[%(asctime)s] %(message)s")
        for handler in (logging.StreamHandler(), logging.FileHandler(directory / "log.txt")):
            handler.setFormatter(formatter)
            logger.addHandler(handler)
    else:
        logger.addHandler(logging.NullHandler())
    return logger


def main(args):
    validate_arguments(args)
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA GPU")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    accelerator = Accelerator(
        mixed_precision=args.mixed_precision, step_scheduler_with_optimizer=False,
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=False)],
        deepspeed_plugin=make_deepspeed_plugin(args),
        log_with="wandb" if args.report_to == "wandb" else None,
    )
    seed = args.global_seed * accelerator.num_processes + accelerator.process_index
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    device = accelerator.device
    dtype = {"no": torch.float32, "bf16": torch.bfloat16}[args.mixed_precision]
    directory = Path(args.experiment_dir)
    checkpoint_dir = directory / "checkpoints"
    if accelerator.is_main_process:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()
    logger = create_logger(directory, accelerator)
    logger.info("Training arguments: %s", json.dumps(vars(args), sort_keys=True))
    if args.report_to == "wandb":
        accelerator.init_trackers(args.wandb_project, config=vars(args),
                                  init_kwargs={"wandb": {"name": directory.name, "dir": str(directory)}})
    loader, grid, n_samples = build_dataloader(
        csv_path=args.train_csv_path, shard_dir=args.shard_dir, shard_pattern=args.shard_pattern,
        backend=args.data_format, manifest_path=args.data_manifest, batch_size=args.batch_per_gpu,
        num_workers=args.num_workers, seed=args.global_seed, shuffle_size=args.shuffle_size,
        pin_memory=True, persistent_workers=args.num_workers > 0,
        prefetch_factor=1 if args.num_workers > 0 else None, drop_last=True,
        start_time=args.start_time, duration=args.duration, video_fps=args.video_fps,
        n_epochs=1, data=args.data, video_embed_dim=args.video_embed_dim, audio_pretraining=False,
    )
    model = build_model(args, grid // args.spatial_ds_rate ** 2).to(device)
    if args.training_stage == "ect":
        if args.model_checkpoint:
            load_initial_weights(model, args.model_checkpoint, args.ema_checkpoint)
            logger.info("Loaded stage-1 model and optional matching EMA")
        model.requires_grad_(args.train_transformer)
        model.diffloss.diffusion_head.requires_grad_(True)
        for name in ("logvar_pe", "logvar_linear"):
            getattr(model.diffloss.diffusion_head, name).requires_grad_(False)
    ema = deepcopy(model).requires_grad_(False).eval() if args.ema else None
    optimizer = create_optimizer(model, args)
    total_steps = args.max_train_steps
    if args.lr_scheduler == "constant":
        scheduler = WarmupConstantLRScheduler(optimizer, total_steps, args.warmup_steps)
    else:
        scheduler = CosineLRScheduler(optimizer, total_steps, args.warmup_steps, args.lr_min_ratio, args.cycle_length)
    if ema is not None:
        update_ema(ema, model, 0.)
    stats = torch.load(args.z_stats_path, map_location="cpu", weights_only=True)
    mean, std = stats["z_mean"], stats["z_std"]
    if mean.numel() != args.audio_embed_dim or std.numel() != args.audio_embed_dim:
        raise ValueError("z_stats dimensions must match audio-embed-dim")
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or not (std > 0).all():
        raise ValueError("z_stats must contain finite means and positive finite standard deviations")
    mean = mean.to(device=device, dtype=dtype).view(1, 1, -1)
    std = std.to(device=device, dtype=dtype).view(1, 1, -1)
    if not args.no_compile:
        model = torch.compile(model)
    model.train()
    model, loader, optimizer, scheduler = accelerator.prepare(model, loader, optimizer, scheduler)
    steps, start_epoch, offset = restore_training_checkpoint(accelerator, ema, args, total_steps)
    stop = run_stop_step(steps, total_steps, args.stop_after_steps)
    logger.info("Samples=%s; parameters=%s; update %s -> %s; horizon=%s; lookahead=%s",
                n_samples, sum(p.numel() for p in model.parameters()), steps, stop, total_steps, args.video_lookahead_frames)
    if args.resume_from_checkpoint:
        logger.info("Explicit per-rank RNG restore succeeded: %s", args.rng_resume)
    if args.training_stage == "ect":
        unwrap_model(accelerator, model).diffloss.update_schedule(ect_stage(steps, total_steps, args.ect_d_rate))
    optimizer_mode(optimizer, "train")
    running = torch.zeros(5, device=device)
    log_steps = 0
    log_start = time.perf_counter()
    last_saved = steps
    final_epoch, final_batch, last_metrics = start_epoch, offset, {}
    for epoch in range(start_epoch, args.epochs):
        if steps >= stop:
            break
        epoch_start = steps
        set_data_epoch(loader, epoch)
        consumed = offset if epoch == start_epoch else 0
        batches = skip_consumed_batches(loader, consumed) if consumed else loader
        for index, batch in enumerate(batches, start=consumed):
            if steps >= stop:
                break
            audio = batch["audio_feature"].to(device)
            audio = (0.5 * ((audio - mean) / std)).to(dtype)
            video = batch["video_feature"].to(device=device, dtype=dtype)
            with accelerator.autocast():
                losses = model(video=video, audio=audio, target=audio)
            if not torch.isfinite(losses[0]).all():
                raise FloatingPointError("Non-finite training loss")
            accelerator.backward(losses[0])
            norm = training_gradient_norm(accelerator, model, args.max_grad_norm)
            optimizer.step()
            if accelerator.optimizer_step_was_skipped:
                optimizer.zero_grad()
                logger.warning("Optimizer overflow: consumed batch without counting an update")
                continue
            scheduler.step()
            optimizer.zero_grad()
            if accelerator.is_main_process and ema is not None:
                update_ema(ema, unwrap_model(accelerator, model), args.ema_rate)
            steps += 1
            if args.training_stage == "ect":
                unwrap_model(accelerator, model).diffloss.update_schedule(ect_stage(steps, total_steps, args.ect_d_rate))
            running += torch.stack([loss.detach().float() for loss in losses])
            log_steps += 1
            final_epoch, final_batch = epoch, index + 1
            last_metrics = dict(loss=float(losses[0].item()), loss_finite=True,
                                gradient_norm=None if norm is None else float(norm.item()),
                                gradient_finite=None if norm is None else True,
                                learning_rate=float(optimizer.param_groups[0]["lr"]))
            if steps % args.log_every == 0:
                values = accelerator.reduce(running / log_steps, reduction="mean").cpu().tolist()
                metrics = dict(zip(("loss", "weighted_dsm", "dsm", "logvar", "disperse"), values))
                metrics["updates_per_second"] = log_steps / (time.perf_counter() - log_start)
                logger.info("Update %s: %s", steps, metrics)
                accelerator.log(metrics, step=steps)
                running.zero_(); log_steps = 0; log_start = time.perf_counter()
            if steps % args.ckpt_every == 0 or steps >= stop:
                path = save_training_checkpoint(accelerator, model, ema, optimizer, checkpoint_dir,
                                                args, steps, final_epoch, final_batch, total_steps, last_metrics)
                last_saved = steps
                logger.info("Saved update %s: %s; %s", steps, path, last_metrics)
        ensure_epoch_progress(epoch_start, steps, epoch, start_epoch, offset)
    if steps > last_saved:
        save_training_checkpoint(accelerator, model, ema, optimizer, checkpoint_dir,
                                 args, steps, final_epoch, final_batch, total_steps, last_metrics)
    accelerator.end_training()
    if args.stop_after_steps is not None and steps < stop:
        raise RuntimeError(f"Epoch limit reached at update {steps}, before the requested bounded stop {stop}")
    logger.info("Done: %s optimizer updates", steps)


def run(stage):
    main(build_parser(stage).parse_args())
