"""CPU regressions for bounded training, restart state and stage handoff."""
import argparse
import ast
import hashlib
import json
import random
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Optional

import pytest
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from trainer.release_training import (ect_stage, load_initial_weights, restore_training_checkpoint,
                                      run_stop_step, save_training_checkpoint, configure_training_lookahead,
                                      model_training_metadata, skip_consumed_batches, resolved_deepspeed_config,
                                      training_gradient_norm, ensure_epoch_progress,
                                      validate_data_provenance, training_signature, restore_rank_rng)


def test_bounded_resume_preserves_schedule_horizon():
    assert run_stop_step(0, 200000, 2) == 2
    assert run_stop_step(2, 200000, 1) == 3
    assert run_stop_step(199999, 200000, 5) == 200000
    assert ect_stage(1, 4, 8) == 2  # No integer floor / zero division for short tests.
    assert ect_stage(25000, 200000, 8) == 1


def test_webloader_resume_skip_preserves_next_epoch():
    import webdataset as wds
    loader = wds.WebLoader(torch.utils.data.TensorDataset(torch.arange(6)),
                           batch_size=2, num_workers=0).with_length(3)
    assert not hasattr(loader, "dataset")
    assert [batch[0].tolist() for batch in skip_consumed_batches(loader, 2)] == [[4, 5]]
    assert list(skip_consumed_batches(loader, 3)) == []
    assert list(skip_consumed_batches(loader, 9)) == []
    assert [batch[0].tolist() for batch in loader] == [[0, 1], [2, 3], [4, 5]]


def test_empty_epoch_fails_except_the_already_consumed_resume_prefix():
    ensure_epoch_progress(12, 12, epoch=3, start_epoch=3, resume_offset=2)
    ensure_epoch_progress(12, 13, epoch=4, start_epoch=3, resume_offset=2)
    with pytest.raises(RuntimeError, match="no batches"):
        ensure_epoch_progress(12, 12, epoch=4, start_epoch=3, resume_offset=2)
    with pytest.raises(RuntimeError, match="no batches"):
        ensure_epoch_progress(0, 0, epoch=0, start_epoch=0, resume_offset=0)


def test_inferred_manifest_hash_and_legacy_packed_stats_are_validated(tmp_path):
    shards = tmp_path / "shards"
    shards.mkdir()
    stats = tmp_path / "z_stats.pt"
    stats.write_bytes(b"legacy packed tensor serialization")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"z_stats": "z_stats.pt",
                                    "source_z_stats_sha256": hashlib.sha256(b"original serialization").hexdigest()}))
    args = SimpleNamespace(shard_dir=shards, data_manifest=None, z_stats_path=stats)
    signature = training_signature(args)
    assert args.data_manifest == str(manifest.resolve())
    assert signature["data_manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    wrong = tmp_path / "wrong.pt"
    wrong.write_bytes(b"different statistics")
    args.z_stats_path = wrong
    with pytest.raises(ValueError, match="use the z_stats paired"):
        validate_data_provenance(args)


def test_manifest_source_digest_is_supported_without_a_packed_copy(tmp_path):
    stats = tmp_path / "source.pt"
    stats.write_bytes(b"source statistics")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"source_z_stats_sha256": hashlib.sha256(stats.read_bytes()).hexdigest()}))
    args = SimpleNamespace(data_manifest=manifest, z_stats_path=stats)
    assert validate_data_provenance(args) == manifest
    stats.write_bytes(b"changed source statistics")
    with pytest.raises(ValueError, match="source_z_stats_sha256"):
        validate_data_provenance(args)


def test_resume_accepts_unknown_legacy_manifest_but_enforces_recorded_digest(tmp_path):
    stats = tmp_path / "z_stats.pt"
    stats.write_bytes(b"statistics")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"z_stats": "z_stats.pt"}))
    restart = tmp_path / "restart"
    restart.mkdir()
    torch.save(dict(random_state=random.getstate(), numpy_random_seed=np.random.get_state(),
                    torch_manual_seed=torch.get_rng_state(), step=0), restart / "random_states_0.pkl")
    args = SimpleNamespace(shard_dir=tmp_path, data_manifest=None, z_stats_path=stats,
                           batch_per_gpu=1, resume_from_checkpoint=restart)
    signature = training_signature(args)
    progress = dict(training_config=signature, total_steps=100, world_size=1,
                    batch_per_gpu=1, ema_enabled=False, steps=3, epoch=0, batches_consumed=3)
    loaded = []
    accelerator = SimpleNamespace(num_processes=1, load_state=lambda path: loaded.append(path))
    progress_file = restart / "training_state.json"
    progress_file.write_text(json.dumps(progress))
    assert restore_training_checkpoint(accelerator, None, args, 100) == (3, 0, 3)
    manifest.write_text(json.dumps({"z_stats": "z_stats.pt", "samples_changed": True}))
    with pytest.raises(ValueError, match="data_manifest_sha256"):
        restore_training_checkpoint(accelerator, None, args, 100)
    assert len(loaded) == 1  # Reject before loading model/optimizer state.
    for legacy in (None, "missing"):
        if legacy is None:
            progress["training_config"]["data_manifest_sha256"] = None
        else:
            progress["training_config"].pop("data_manifest_sha256")
        progress_file.write_text(json.dumps(progress))
        assert restore_training_checkpoint(accelerator, None, args, 100) == (3, 0, 3)
        assert args.legacy_manifest_resume is True


def test_rank_rng_restore_reproduces_python_numpy_torch_sequences(tmp_path):
    random.seed(67); np.random.seed(68); torch.manual_seed(69)
    torch.save(dict(random_state=random.getstate(), numpy_random_seed=np.random.get_state(),
                    torch_manual_seed=torch.get_rng_state(), step=17), tmp_path / "random_states_2.pkl")
    expected = (random.random(), np.random.rand(4), torch.rand(4))
    random.seed(1); np.random.seed(2); torch.manual_seed(3)
    status = restore_rank_rng(tmp_path, 2, "cpu")
    actual = (random.random(), np.random.rand(4), torch.rand(4))
    assert actual[0] == expected[0]
    np.testing.assert_array_equal(actual[1], expected[1])
    assert torch.equal(actual[2], expected[2])
    assert status == dict(python=True, numpy=True, torch_cpu=True, cuda_devices=0,
                          process_index=2, accelerator_step=17)
    with pytest.raises(FileNotFoundError, match="per-rank RNG"):
        restore_rank_rng(tmp_path, 3, "cpu")


def test_deepspeed_resolves_webdataset_batches_and_rejects_conflicting_recipes(tmp_path):
    path = tmp_path / "deepspeed.json"
    base = {"zero_optimization": {"stage": 2}, "train_batch_size": "auto",
            "train_micro_batch_size_per_gpu": "auto", "bf16": {"enabled": "auto"}}
    path.write_text(json.dumps(base))
    args = SimpleNamespace(deepspeed_config=path, batch_per_gpu=3, max_grad_norm=1., mixed_precision="bf16")
    config = resolved_deepspeed_config(args, world_size=2)
    assert config["train_micro_batch_size_per_gpu"] == 3 and config["train_batch_size"] == 6
    assert config["gradient_accumulation_steps"] == 1 and config["gradient_clipping"] == 1.
    assert config["bf16"]["enabled"] is True and config["fp16"]["enabled"] is False
    for invalid, message in [({"train_batch_size": 3}, "train_batch_size"),
                             ({"gradient_accumulation_steps": 2}, "gradient_accumulation_steps"),
                             ({"zero_optimization": {"stage": 3}}, "ZeRO stage 2"),
                             ({"optimizer": {}}, "optimizer/scheduler"),
                             ({"fp16": {"enabled": True}}, "mixed-precision")]:
        path.write_text(json.dumps(dict(base, **invalid)))
        with pytest.raises(ValueError, match=message):
            resolved_deepspeed_config(args, world_size=2)
    path.write_text(json.dumps(base))
    args.mixed_precision = "fp16"
    with pytest.raises(ValueError, match="fp16 is not supported"):
        resolved_deepspeed_config(args, world_size=2)


def test_deepspeed_gradient_norm_is_measured_and_nonfinite_rejected():
    accelerator = SimpleNamespace(clip_grad_norm_=lambda *args: None)
    model = torch.nn.Linear(1, 1)
    model.get_global_grad_norm = lambda: 3.25
    assert training_gradient_norm(accelerator, model, 1.).item() == 3.25
    model.get_global_grad_norm = lambda: float("nan")
    with pytest.raises(FloatingPointError, match="gradient norm"):
        training_gradient_norm(accelerator, model, 1.)


def test_strict_model_plus_ema_handoff_retains_base_buffers(tmp_path):
    source = torch.nn.Linear(2, 2)
    source.register_buffer("buffer", torch.tensor([7.]))
    target = deepcopy(source)
    model_path, ema_path = tmp_path / "model.pt", tmp_path / "ema.pt"
    torch.save({"model": source.state_dict()}, model_path)
    ema_state = {key: value + 1 for key, value in source.state_dict().items()}
    torch.save({"ema_model": ema_state}, ema_path)
    load_initial_weights(target, model_path, ema_path)
    assert torch.equal(target.weight, source.weight + 1)
    assert torch.equal(target.buffer, source.buffer)
    torch.save({"model": source.state_dict(), "global_steps": 3}, model_path)
    torch.save({"ema_model": ema_state, "steps": 4}, ema_path)
    with pytest.raises(ValueError, match="checkpoint steps differ"):
        load_initial_weights(target, model_path, ema_path)
    broken = dict(source.state_dict())
    broken.pop("weight")
    torch.save({"model": broken}, model_path)
    with pytest.raises(RuntimeError, match="Missing key"):
        load_initial_weights(target, model_path)


def test_scheduler_horizon_boundary_is_finite():
    from trainer.lr_scheduler import CosineLRScheduler, WarmupConstantLRScheduler
    for scheduler_type in (CosineLRScheduler, WarmupConstantLRScheduler):
        parameter = torch.nn.Parameter(torch.ones(()))
        optimizer = torch.optim.AdamW([parameter], lr=.01)
        scheduler = scheduler_type(optimizer, total_steps=2, warmup_steps=2)
        for _ in range(4):
            parameter.grad = torch.ones_like(parameter)
            optimizer.step(); scheduler.step(); optimizer.zero_grad()
            assert np.isfinite(optimizer.param_groups[0]["lr"])


def test_actual_diffusion_head_to_ect_head_preserves_all_parameters(tmp_path):
    from models.diffloss import DiffusionHead_v2 as DiffusionHead
    from models.ectloss import DiffusionHead_v2 as ECTHead
    kwargs = dict(in_channels=4, model_channels=16, out_channels=4, z_channels=16,
                  num_res_blocks=1, head_dropout_p=.2)
    diffusion, ect = DiffusionHead(**kwargs), ECTHead(**kwargs)
    assert any(isinstance(module, torch.nn.Dropout) and module.p == .2 for module in ect.modules())
    checkpoint = tmp_path / "diffusion.pt"
    torch.save({"model": diffusion.state_dict()}, checkpoint)
    load_initial_weights(ect, checkpoint)
    for name, parameter in ect.named_parameters():
        assert torch.equal(parameter, dict(diffusion.named_parameters())[name])
    state = diffusion.state_dict()
    state["time_embed.freqs"] = state["time_embed.freqs"] + 1
    torch.save({"model": state}, checkpoint)
    with pytest.raises(ValueError, match="Nonstandard timestep"):
        load_initial_weights(ect, checkpoint)


def test_accelerate_checkpoint_restores_optimizer_ema_and_absolute_progress(tmp_path):
    from accelerate import Accelerator
    accelerator = Accelerator(cpu=True)
    model = torch.nn.Linear(2, 1)
    ema = deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.)
    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)
    for _ in range(2):
        loss = model(torch.ones(1, 2)).square().mean()
        accelerator.backward(loss)
        optimizer.step(); scheduler.step(); optimizer.zero_grad()
    expected = {key: value.clone() for key, value in model.state_dict().items()}
    args = SimpleNamespace(batch_per_gpu=1, resume_from_checkpoint=None, ema_ckpt_path=None,
                           diffusion_type="diffusion_v2", lr=.01)
    checkpoint = save_training_checkpoint(accelerator, model, ema, optimizer, tmp_path, args, 12, 3, 2, 100)
    with torch.no_grad():
        for parameter in model.parameters(): parameter.add_(10)
    args.resume_from_checkpoint = checkpoint
    assert restore_training_checkpoint(accelerator, ema, args, 100) == (12, 3, 2)
    # The first smoke checkpoint predates CLI lookahead/data-format switches.
    progress_path = Path(checkpoint) / "training_state.json"
    progress = json.loads(progress_path.read_text())
    progress["training_config"]["video_lookahead_frames"] = None
    progress["training_config"].pop("data_format")
    progress_path.write_text(json.dumps(progress))
    assert restore_training_checkpoint(accelerator, ema, args, 100) == (12, 3, 2)
    assert all(torch.equal(value, expected[key]) for key, value in model.state_dict().items())
    assert all(int(state["step"]) == 2 for state in optimizer.state.values())
    args.video_lookahead_frames = 4
    with pytest.raises(ValueError, match="video_lookahead_frames"):
        restore_training_checkpoint(accelerator, ema, args, 100)
    args.video_lookahead_frames = 0
    args.data_format = "files"
    with pytest.raises(ValueError, match="data_format"):
        restore_training_checkpoint(accelerator, ema, args, 100)
    args.data_format = "webdataset"
    args.diffusion_type = "ect"
    with pytest.raises(ValueError, match="configuration differs"):
        restore_training_checkpoint(accelerator, ema, args, 100)


@pytest.mark.parametrize("stage", ["diffusion", "ect"])
def test_entrypoint_release_defaults_and_training_only_cli(stage):
    from trainer.training import build_parser, validate_arguments
    parser = build_parser(stage)
    required = ["--train-csv-path", "train.csv", "--feature-dir", "features",
                "--z-stats-path", "stats.pt", "--experiment-dir", "run"]
    args = parser.parse_args(required)
    assert args.diffusion_type == ("ect" if stage == "ect" else "diffusion_v2")
    assert args.noise_augmentation and args.noise_aug_max == .3
    assert args.video_lookahead_frames == 0 and args.report_to == "none"
    assert args.data_format == "webdataset" and args.deepspeed_config is None
    with pytest.raises(SystemExit):
        parser.parse_args(required + ["--mixed-precision", "fp16"])
    unsupported = deepcopy(args)
    unsupported.mixed_precision = "fp16"
    with pytest.raises(ValueError, match="fp16 is not supported"):
        validate_arguments(unsupported)
    files = parser.parse_args(required + ["--data-format", "files", "--data-manifest", "manifest.json"])
    assert files.data_format == "files" and files.shard_dir == "features"
    if stage == "ect":
        assert (args.ect_q, args.ect_d_rate, args.train_transformer) == (2, 8, True)
        assert args.head_dropout_p == .2 and args.P_mean == -.8 and args.P_std == 1.6
        assert parser.parse_args(required + ["--ect-d-rate", "16"]).ect_d_rate == 16
    else:
        assert args.head_dropout_p == .1 and args.P_mean == -.4 and args.P_std == 1.
    with pytest.raises(ValueError, match="evaluation loop is not implemented"):
        validate_arguments(parser.parse_args(required + ["--no-skip-evaluation"]))


def test_actual_gnse_forward_accepts_ect_two_loss_contract_and_backpropagates():
    # Execute the actual shared method with lightweight projection/AR fixtures.
    tree = ast.parse((ROOT / "src/models/sound_engine.py").read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "GNSE")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "forward")
    scope = {"torch": torch, "Optional": Optional}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), "sound_engine.py", "exec"), scope)
    parameter = torch.nn.Parameter(torch.tensor(2.))
    fixture = SimpleNamespace(audio_pretraining=False, vision_aggregation=False, condition_merge=False,
                              video_proj=torch.nn.Identity(), audio_proj=torch.nn.Identity(),
                              transformer=lambda video, audio, **kwargs: video + audio,
                              forward_loss=lambda z, target: ((parameter * z - target).square().mean(), z.square().mean()),
                              diffusion_type="ect", disperse_lambda=0.)
    result = scope["forward"](fixture, video=torch.ones(1, 2, 2), audio=torch.ones(1, 2, 2), target=torch.zeros(1, 2, 2))
    assert len(result) == 5 and result[3].item() == 0
    result[0].backward()
    assert parameter.grad is not None and torch.isfinite(parameter.grad) and parameter.grad != 0


@pytest.mark.parametrize("stage", ["diffusion_v2", "ect"])
def test_actual_lookahead_training_backward_uses_valid_audio_prefix(stage):
    from models.sound_engine import GNSE, ModelArgs
    from models.sound_engine_lookahead import GNSELookahead
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(123)
        config = ModelArgs(d_model=32, num_heads=4, num_layers=1, seq_len=8,
                           audio_embed_dim=4, video_embed_dim=3, condition_merge=True,
                           multiple_of=16, type_drop_p=0, token_dropout_p=0,
                           attn_dropout_p=0, resid_dropout_p=0, ffn_dropout_p=0,
                           head_dropout_p=.2, drop_path_rate=0, diffusion_type=stage,
                           head_channel=32, num_head_block=1, diffusion_batch_mul=1,
                           vision_aggregation=True, d_aggregate=16, num_heads_aggregate=4,
                           num_layers_aggregate=1, grid_feature_length=4, spatial_ds_rate=2)
        model = GNSE(config).train()
        if stage == "ect":
            model.diffloss.update_schedule(2.)  # Exercise the second dropout-matched head call on CPU too.
        state = {key: value.clone() for key, value in model.state_dict().items()}
        baseline_type = type(model)
        configure_training_lookahead(model, SimpleNamespace(video_lookahead_frames=0))
        assert type(model) is baseline_type
        assert all(torch.equal(value, state[key]) for key, value in model.state_dict().items())
        configure_training_lookahead(model, SimpleNamespace(video_lookahead_frames=4))
        assert isinstance(model, GNSELookahead)
        assert all(torch.equal(value, state[key]) for key, value in model.state_dict().items())
        assert any(isinstance(module, torch.nn.Dropout) and module.p == .2
                   for module in model.diffloss.diffusion_head.modules())
        metadata = model_training_metadata(model)
        assert metadata["video_lookahead_frames"] == metadata["valid_audio_frames"] == 4
        assert metadata["model_config"]["video_lookahead_frames"] == 4
        received = {}
        def capture_inputs(module, positional, keywords):
            received.update({key: value.detach().clone() for key, value in keywords.items()})
        handle = model.diffloss.register_forward_pre_hook(capture_inputs, with_kwargs=True)
        audio = torch.randn(1, 8, 4)
        target = torch.arange(32, dtype=torch.float32).reshape(1, 8, 4) / 32
        losses = model(video=torch.randn(1, 8, 4, 4, 3), audio=audio, target=target)
        handle.remove()
        assert len(losses) == 5 and torch.isfinite(losses[0])
        assert received["z"].shape == (4, 64)
        torch.testing.assert_close(received["target"], target[:, :4].reshape(4, 4))
        losses[0].backward()
        gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
        assert any(torch.count_nonzero(gradient) for gradient in gradients)
    finally:
        torch.set_num_threads(threads)
