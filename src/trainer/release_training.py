"""Checkpoint and bounded-run helpers shared by diffusion and ECT training."""
from pathlib import Path
from dataclasses import asdict, is_dataclass
from itertools import islice
import hashlib
import json
import math
import os
import random
import numpy as np
import torch


def validate_data_provenance(args):
    """Resolve packed metadata and verify that normalization uses its z_stats."""
    directory = getattr(args, "shard_dir", None)
    explicit = getattr(args, "data_manifest", None)
    if directory is None and explicit is None:
        return None
    from data.webdataset_ogamedata import resolve_manifest
    manifest_path = resolve_manifest(directory or Path(explicit).parent, explicit)
    if manifest_path is None:
        return None  # Legacy WebDataset inputs may predate packed manifests.
    manifest = json.loads(manifest_path.read_text())
    stats_path = getattr(args, "z_stats_path", None)
    if stats_path is None:
        raise ValueError(f"Packed manifest {manifest_path} requires --z-stats-path")
    expected = manifest.get("z_stats_sha256")
    reference = "the recorded packed z_stats_sha256"
    if expected is None and manifest.get("z_stats"):
        # Early packed artifacts reserialized equivalent tensors, so their file
        # bytes need not match the original source asset's digest.
        packed_stats = manifest_path.parent / manifest["z_stats"]
        if not packed_stats.is_file():
            raise FileNotFoundError(f"Manifest z_stats file is missing: {packed_stats}")
        expected = hashlib.sha256(packed_stats.read_bytes()).hexdigest()
        reference = str(packed_stats)
    if expected is None:
        expected = manifest.get("source_z_stats_sha256")
        reference = "the recorded source_z_stats_sha256"
    if expected is None:
        raise ValueError(f"Manifest {manifest_path} must record z_stats or its SHA256 digest")
    actual = hashlib.sha256(Path(stats_path).read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"--z-stats-path {stats_path} does not match {reference} in {manifest_path}; "
                         "use the z_stats paired with these packed features")
    args.data_manifest = str(manifest_path)
    return manifest_path


def training_signature(args):
    validate_data_provenance(args)
    keys = ("training_stage", "diffusion_type", "gnse_model", "data", "duration", "video_fps", "audio_embed_dim", "video_embed_dim",
            "d_aggregate", "num_heads_aggregate", "num_layers_aggregate", "num_aggregated_tokens", "spatial_ds_rate",
            "condition_merge", "vision_aggregation", "audio_pretraining", "no_subtract", "train_transformer",
            "noise_augmentation", "noise_aug_max", "diffusion_batch_mul", "head_dropout_p", "global_seed",
            "P_mean", "P_std", "sigma_data", "label_drop_prob", "trans_cfg_dropout_prob", "ema_rate",
            "lr", "lr_scheduler", "warmup_steps", "lr_min_ratio", "cycle_length", "weight_decay", "beta1", "beta2",
            "max_grad_norm", "mixed_precision", "ect_q", "ect_c", "ect_k", "ect_b", "ect_d_rate",
            "video_lookahead_frames", "data_format", "start_time", "num_workers", "shuffle_size",
            "num_kv_heads", "multiple_of", "input_type", "per_frame_len", "max_period",
            "type_dropout_p", "token_dropout_p", "attn_dropout_p", "resid_dropout_p", "ffn_dropout_p",
            "drop_path_rate", "ffn_dim_multiplier", "norm_type", "norm_type_agg",
            "aggregate_trans_architecture", "aggregation_method", "label_balance")
    signature = {key: getattr(args, key, None) for key in keys}
    signature["video_lookahead_frames"] = getattr(args, "video_lookahead_frames", 0)
    signature["data_format"] = getattr(args, "data_format", "webdataset")
    for attribute in ("z_stats_path", "train_csv_path", "data_manifest", "deepspeed_config"):
        path = getattr(args, attribute, None)
        signature[attribute + "_sha256"] = hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None
    return signature


def resolved_deepspeed_config(args, world_size):
    """Resolve ZeRO-2's batch sizes explicitly, including WebDataset loaders."""
    config = json.loads(Path(args.deepspeed_config).read_text())
    if config.get("zero_optimization", {}).get("stage") != 2:
        raise ValueError("Release training currently supports DeepSpeed ZeRO stage 2")
    if "optimizer" in config or "scheduler" in config:
        raise ValueError("Keep optimizer/scheduler in training arguments, not the DeepSpeed JSON")
    if args.mixed_precision not in ("no", "bf16"):
        raise ValueError("DeepSpeed release training supports no or bf16 precision; fp16 is not supported")
    expected = {"train_micro_batch_size_per_gpu": args.batch_per_gpu,
                "gradient_accumulation_steps": 1,
                "train_batch_size": args.batch_per_gpu * world_size,
                "gradient_clipping": args.max_grad_norm}
    for key, value in expected.items():
        if config.get(key, "auto") not in ("auto", value):
            raise ValueError(f"DeepSpeed {key} must match training arguments ({value}), or be auto")
        config[key] = value
    for precision in ("fp16", "bf16"):
        settings = config.setdefault(precision, {})
        enabled = args.mixed_precision == precision
        if settings.get("enabled", "auto") not in ("auto", enabled):
            raise ValueError(f"DeepSpeed {precision}.enabled conflicts with --mixed-precision")
        settings["enabled"] = enabled
    return config


def make_deepspeed_plugin(args):
    if not args.deepspeed_config:
        return None
    from accelerate import DeepSpeedPlugin
    return DeepSpeedPlugin(hf_ds_config=resolved_deepspeed_config(args, int(os.environ.get("WORLD_SIZE", "1"))))


def training_gradient_norm(accelerator, model, max_grad_norm):
    norm = accelerator.clip_grad_norm_(model.parameters(), max_grad_norm if max_grad_norm > 0 else float("inf"))
    if norm is None and hasattr(model, "get_global_grad_norm"):
        # DeepSpeed already clips and steps inside accelerator.backward().
        norm = model.get_global_grad_norm()
    if norm is not None:
        norm = torch.as_tensor(norm)
        if not torch.isfinite(norm).all():
            raise FloatingPointError("Non-finite gradient norm")
    return norm


def configure_training_lookahead(model, args):
    """Preserve the L=0 architecture; positive L trains the valid T-L prefix."""
    from models.sound_engine_lookahead import configure_lookahead
    from models.transformer_lookahead import valid_audio_frame_count
    valid_audio_frame_count(model.config.seq_len, args.video_lookahead_frames)
    return configure_lookahead(model, args.video_lookahead_frames)


def model_training_metadata(model):
    config = getattr(model, "config", None)
    config_dict = asdict(config) if is_dataclass(config) else None
    lookahead = int(getattr(model, "video_lookahead_frames", 0))
    frames = getattr(config, "seq_len", None)
    return dict(model_config=config_dict, video_lookahead_frames=lookahead,
                valid_audio_frames=frames - lookahead if frames is not None else None)


def unwrap_model(accelerator, model):
    model = accelerator.unwrap_model(model)
    return getattr(model, "_orig_mod", model)


def optimizer_mode(optimizer, mode):
    method = getattr(optimizer, mode, None)
    if callable(method):
        method()


def skip_consumed_batches(dataloader, count):
    """Skip emitted batches without assuming a torch DataLoader's .dataset API."""
    if count < 0:
        raise ValueError("Saved batch offset must be nonnegative")
    return islice(dataloader, count, None)


def ensure_epoch_progress(steps_before, steps_after, epoch, start_epoch, resume_offset):
    # The first resumed epoch may consist entirely of already consumed batches.
    if steps_after == steps_before and not (epoch == start_epoch and resume_offset > 0):
        raise RuntimeError("Training epoch produced no batches; check CSV keys, data files, rank sharding and batch size")


def restore_rank_rng(restart, process_index, device_type):
    """Restore this trainer's trusted RNG pickle without Accelerate's swallowed error.

    Some Accelerate weights-only loaders cannot rebuild NumPy uint32 dtype state
    in this environment. This file is part of the explicitly selected training
    checkpoint, just like its trusted optimizer and model state.
    """
    path = Path(restart) / f"random_states_{process_index}.pkl"
    if not path.is_file():
        raise FileNotFoundError(f"Resume requires per-rank RNG state: {path}")
    state = torch.load(path, map_location="cpu", weights_only=False)
    random.setstate(state["random_state"])
    np.random.set_state(state["numpy_random_seed"])
    torch.set_rng_state(state["torch_manual_seed"])
    cuda_count = 0
    if device_type == "cuda":
        cuda_states = state["torch_cuda_manual_seed"]
        cuda_count = torch.cuda.device_count()
        if len(cuda_states) != cuda_count:
            raise ValueError(f"RNG checkpoint has {len(cuda_states)} CUDA devices; current visibility has {cuda_count}")
        torch.cuda.set_rng_state_all(cuda_states)
    return dict(python=True, numpy=True, torch_cpu=True, cuda_devices=cuda_count,
                process_index=process_index, accelerator_step=state.get("step"))


def load_initial_weights(model, model_path, ema_path=None):
    """Load all model buffers strictly; optionally replace learned parameters with EMA."""
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    state = next((checkpoint[key] for key in ("model", "module", "state_dict") if key in checkpoint), None)
    if state is None:
        raise ValueError("Initial checkpoint must contain model, module or state_dict")
    if state and all(key.startswith("_orig_mod.") for key in state):
        state = {key.removeprefix("_orig_mod."): value for key, value in state.items()}
    # Diffusion caches deterministic sinusoidal frequencies; ECT computes the
    # same constants on demand. Validate only those known buffers before removal.
    target = model.state_dict()
    modules = dict(model.named_modules())
    for key in list(state):
        if key in target or not key.endswith(("time_embed.freqs", "logvar_pe.freqs")):
            continue
        owner = modules.get(key.rsplit(".", 1)[0])
        size = getattr(owner, "frequency_embedding_size", None)
        if size is None:
            continue  # Let strict loading reject an unrelated architecture.
        half = size // 2
        expected = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half).to(state[key].dtype)
        if state[key].shape != expected.shape or not torch.equal(state[key], expected):
            raise ValueError(f"Nonstandard timestep frequency buffer cannot be dropped: {key}")
        state.pop(key)
    model.load_state_dict(state, strict=True)
    if ema_path:
        ema_checkpoint = torch.load(ema_path, map_location="cpu", weights_only=False)
        model_step = checkpoint.get("steps", checkpoint.get("global_steps"))
        ema_step = ema_checkpoint.get("steps", ema_checkpoint.get("global_steps"))
        if model_step is not None and ema_step is not None:
            if model_step != ema_step:
                raise ValueError("Initial model and EMA checkpoint steps differ; select the same stage-1 update")
        ema_state = ema_checkpoint["ema_model"]
        combined = model.state_dict()
        for name, parameter in model.named_parameters():
            if name not in ema_state or ema_state[name].shape != parameter.shape:
                raise ValueError(f"Initial EMA parameter mismatch: {name}")
            combined[name] = ema_state[name]
        model.load_state_dict(combined, strict=True)


def ect_stage(step, total_steps, d_rate):
    if total_steps <= 0 or d_rate <= 0:
        raise ValueError("ECT total_steps and d_rate must be positive")
    return float(step) * float(d_rate) / float(total_steps)


def run_stop_step(current_step, total_steps, stop_after_steps):
    if stop_after_steps is not None and stop_after_steps <= 0:
        raise ValueError("--stop-after-steps must be positive")
    return min(total_steps, current_step + stop_after_steps) if stop_after_steps is not None else total_steps


def save_training_checkpoint(accelerator, model, ema, optimizer, checkpoint_dir,
                             args, step, epoch, batches_consumed, total_steps, metrics=None):
    """Full restart state plus portable stage-1 -> stage-2/inference weights."""
    checkpoint_dir = Path(checkpoint_dir)
    restart_dir = checkpoint_dir / f"{step:07d}.pt"
    optimizer_mode(optimizer, "eval")
    accelerator.wait_for_everyone()
    accelerator.save_state(str(restart_dir))
    state = accelerator.get_state_dict(model)
    if state and all(key.startswith("_orig_mod.") for key in state):
        state = {key.removeprefix("_orig_mod."): value for key, value in state.items()}
    if accelerator.is_main_process:
        model_metadata = model_training_metadata(unwrap_model(accelerator, model))
        progress = dict(schema_version=2, steps=step, epoch=epoch, batches_consumed=batches_consumed,
                        total_steps=total_steps, world_size=accelerator.num_processes,
                        batch_per_gpu=args.batch_per_gpu, ema_enabled=ema is not None,
                        metrics=metrics or {},
                        legacy_manifest_resume=bool(getattr(args, "legacy_manifest_resume", False)),
                        rng_resume=getattr(args, "rng_resume", None),
                        training_config=training_signature(args), **model_metadata,
                        data_resume="Epoch/batch offset is saved; worker prefetch/RNG is not serialized.")
        (restart_dir / "training_state.json").write_text(json.dumps(progress, indent=2) + "\n")
        accelerator.save(dict(model=state, steps=step, args=args, **model_metadata), str(checkpoint_dir / f"model_{step:07d}.pt"))
        if ema is not None:
            accelerator.save(dict(ema_model=ema.state_dict(), steps=step, args=args, **model_metadata),
                             str(checkpoint_dir / f"ema_{step:07d}.pt"))
        (checkpoint_dir / "latest.json").write_text(json.dumps(dict(progress, restart_directory=str(restart_dir)), indent=2) + "\n")
    accelerator.wait_for_everyone()
    optimizer_mode(optimizer, "train")
    return str(restart_dir)


def restore_training_checkpoint(accelerator, ema, args, total_steps):
    if not args.resume_from_checkpoint:
        return 0, 0, 0
    restart = Path(args.resume_from_checkpoint)
    progress_file = restart / "training_state.json"
    if not progress_file.is_file():
        raise ValueError("Resume requires training_state.json from the release trainer; use --model-checkpoint for old stage-1 initialization")
    progress = json.loads(progress_file.read_text())
    signature = training_signature(args)
    previous = progress.get("training_config", {})
    if previous and previous.get("video_lookahead_frames") is None:
        previous["video_lookahead_frames"] = 0  # Earlier release trainer only supported L=0.
    if previous and previous.get("data_format") is None:
        previous["data_format"] = "webdataset"  # Earlier checkpoints only used WebDataset.
    legacy_manifest = previous.get("data_manifest_sha256") is None
    changed = [key for key, value in signature.items() if previous.get(key) != value
               and not (key == "data_manifest_sha256" and legacy_manifest)]
    if not previous or changed:
        raise ValueError(f"Resume training configuration differs (use initialization, not resume, for a new stage): {changed}")
    if progress["total_steps"] != total_steps:
        raise ValueError("Resume must retain --max-train-steps so LR and ECT schedule horizons remain unchanged")
    if progress["world_size"] != accelerator.num_processes or progress["batch_per_gpu"] != args.batch_per_gpu:
        raise ValueError("Resume requires the original world size and batch-per-gpu for its saved batch offset")
    if progress["ema_enabled"] != (ema is not None):
        raise ValueError("Resume requires the original EMA setting")
    args.legacy_manifest_resume = bool(progress.get("legacy_manifest_resume", False)
                                      or (legacy_manifest and signature["data_manifest_sha256"] is not None))
    accelerator.load_state(str(restart))
    if ema is not None:
        ema_path = Path(args.ema_ckpt_path) if args.ema_ckpt_path else restart.parent / f"ema_{progress['steps']:07d}.pt"
        checkpoint = torch.load(ema_path, map_location="cpu", weights_only=False)
        if checkpoint["steps"] != progress["steps"]:
            raise ValueError("EMA and optimizer checkpoint steps differ")
        ema.load_state_dict(checkpoint["ema_model"], strict=True)
    device_type = getattr(getattr(accelerator, "device", None), "type", "cpu")
    args.rng_resume = restore_rank_rng(restart, getattr(accelerator, "process_index", 0), device_type)
    if args.rng_resume["accelerator_step"] is not None:
        accelerator.step = args.rng_resume["accelerator_step"]
    return progress["steps"], progress["epoch"], progress["batches_consumed"]
