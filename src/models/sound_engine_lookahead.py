"""Lookahead model factories and append-only autoregressive diffusion sampling.

No parameters are added and the original modules remain untouched, preserving the
state dictionary of the training server's EMA checkpoints and the L=0 baseline.
"""

from contextlib import nullcontext
from dataclasses import asdict, dataclass
from functools import partial
from typing import Optional

import torch
from einops import rearrange

from .sound_engine import GNSE, GNSE_models as _BASE_MODELS, ModelArgs
from .transformer import StreamingTransformer
from .transformer_lookahead import StreamingTransformerLookahead, valid_audio_frame_count
from .lookahead_sampling_semantics import (
    train_aligned_bos_sampling, train_aligned_transformer_sampling,
)
from modules.blocks import concat_video_with_delta


@dataclass
class LookaheadModelArgs(ModelArgs):
    video_lookahead_frames: int = 0


# Compatibility with the name used by some training/evaluation integrations.
ModelArgsLookahead = LookaheadModelArgs


class GNSELookahead(GNSE):
    """GNSE with a cropped target; transformer changes are behavior-only."""

    video_lookahead_frames: int = 0

    def __init__(self, config: ModelArgs):
        # EMA integrations often recreate a module with type(model)(config).
        super().__init__(config)
        configure_lookahead(self, getattr(config, "video_lookahead_frames", 0))

    def forward_loss(self, z: torch.Tensor, target: torch.Tensor):
        if target is None or target.shape[1] < z.shape[1]:
            raise ValueError("Target audio must cover the valid T-L frame prefix")
        return super().forward_loss(z=z, target=target[:, : z.shape[1]])


def configure_lookahead(model: GNSE, lookahead_frames: int) -> GNSE:
    """Adapt an initialized GNSE without allocating or reinitializing parameters.

    L=0 retains the exact original GNSE/StreamingTransformer classes. All L values
    store the extended configuration so dataclass-based EMA recreation is safe.
    """
    valid_audio_frame_count(lookahead_frames + 1, lookahead_frames)
    if lookahead_frames > 0:
        config = model.config
        if not config.condition_merge or config.input_type != "interleave":
            raise ValueError("Positive lookahead requires condition_merge and interleave")
        if config.num_aggregated_tokens != 1 or config.per_frame_len != 1 or config.seq_len_per_frame != 1:
            raise ValueError("Positive lookahead requires one video token and audio slot per frame")
        if config.enable_rar or config.audio_pretraining:
            raise ValueError("Positive lookahead does not support RAR or audio pretraining")
        model.__class__ = GNSELookahead
        model.transformer.__class__ = StreamingTransformerLookahead
    elif isinstance(model, GNSELookahead):
        model.__class__ = GNSE
        model.transformer.__class__ = StreamingTransformer
    config_dict = asdict(model.config)
    config_dict["video_lookahead_frames"] = int(lookahead_frames)
    model.config = LookaheadModelArgs(**config_dict)
    model.video_lookahead_frames = int(lookahead_frames)
    model.transformer.video_lookahead_frames = int(lookahead_frames)
    return model


def create_lookahead_model(config: ModelArgs) -> GNSE:
    """Construct from the full saved model_config, retaining base initialization."""
    values = asdict(config)
    lookahead = values.pop("video_lookahead_frames", 0)
    return configure_lookahead(GNSE(ModelArgs(**values)), lookahead)


def _factory(base_factory, *, video_lookahead_frames=0, **kwargs):
    return configure_lookahead(base_factory(**kwargs), video_lookahead_frames)


GNSE_lookahead_models = {name: partial(_factory, factory) for name, factory in _BASE_MODELS.items()}
GNSE_models = GNSE_lookahead_models


def _sampling_precision(model: GNSE, device: torch.device):
    # EDM intentionally keeps its solver/noise/timesteps in FP32. Autocast makes
    # those operations compatible with checkpoints explicitly cast to BF16/FP16.
    if torch.is_autocast_enabled(device.type):
        return nullcontext()
    dtype = next(model.parameters()).dtype
    if dtype in (torch.bfloat16, torch.float16):
        return torch.autocast(device.type, dtype=dtype)
    return nullcontext()


def _aggregate_video(model: GNSE, cond: torch.Tensor, vision_aggregation: bool):
    if not vision_aggregation:
        return cond
    video = cond
    if not model.no_subtract:
        if model.grid_delta_fuse:
            video, _ = model.grid_delta_scaler(video)
        else:
            video = concat_video_with_delta(video)
    video = model.video_proj_3d(video.permute(0, 4, 1, 2, 3).contiguous())
    batch, channels, frames, _, _ = video.shape
    video = rearrange(video, "b c t h w -> (b t) (h w) c")
    if model.pre_tok_norm:
        video = model.pre_tok_norm(video)
    video = model.aggregate_transformer(
        video, model.aggregated_tokens.unsqueeze(0).expand(batch * frames, -1, -1)
    )
    video = video.reshape(batch, frames, model.num_aggregated_tokens, channels)
    if video.shape[2] != 1:
        raise ValueError("Lookahead sampling requires exactly one aggregated video token/frame")
    video = video.squeeze(2)
    if model.film_fuse:
        delta_tokens = video - torch.roll(video, 1, 1)
        delta_tokens[:, 0].zero_()
        video = model.video_film_fuse(video, delta_tokens)
    return video


@torch.no_grad()
def sample_valid_audio_prefix(
    model: GNSE,
    cond: torch.Tensor,
    max_new_tokens: Optional[int] = None,
    context_mode: str = "none",
    vision_aggregation: Optional[bool] = None,
    audio_pretraining: bool = False,
    trans_cfg_scale: float = 1.0,
    cfg_interval: int = -1,
    cfg_schedule: str = "constant",
    diff_cfg_scale: float = 1.0,
    temperature: float = 1.0,
    net_autoguidance=None,
    inference_noise: float = 0.2,
    sampling_semantics: str = "reference",
    **edm_kwargs,
) -> torch.Tensor:
    """Generate normalized audio latents of shape ``[B, T-L, audio_dim]``.

    The compatibility argument ``max_new_tokens`` must equal ``2*T-1`` when
    supplied. The sampler consumes BOS/V0..VL once, then generated audio and the
    next video; token positions increase monotonically and never wrap. Video
    tail is context only: no repeated/padded video or extra audio is generated.
    """
    if model.training:
        raise ValueError("Call model.eval() before lookahead inference")
    if sampling_semantics not in ("reference", "train-aligned"):
        raise ValueError("sampling_semantics must be reference or train-aligned")
    if not model.condition_merge or model.input_type != "interleave":
        raise ValueError("Sampling requires condition_merge with interleave tokens")
    if model.config.num_aggregated_tokens != 1 or model.config.per_frame_len != 1:
        raise ValueError("Sampling requires one video token and one audio slot/frame")
    if audio_pretraining or model.audio_pretraining or model.enable_rar:
        raise ValueError("Lookahead sampling does not support audio pretraining or RAR")
    if context_mode not in ("none", "pi", "ntk"):
        raise ValueError("Append-only sampling supports context_mode none/pi/ntk")
    if cfg_interval != -1:
        raise ValueError("cfg_interval is not supported by the common lookahead sampler")
    frames = cond.shape[1]
    lookahead = getattr(model, "video_lookahead_frames", getattr(model.config, "video_lookahead_frames", 0))
    valid_frames = valid_audio_frame_count(frames, lookahead)
    if max_new_tokens is not None and max_new_tokens != 2 * frames - 1:
        raise ValueError("max_new_tokens must be 2 * video_frames - 1")
    if vision_aggregation is None:
        vision_aggregation = model.vision_aggregation
    if vision_aggregation != model.vision_aggregation:
        raise ValueError("vision_aggregation must match the checkpoint configuration")
    device = cond.device
    if next(model.parameters()).device != device:
        raise ValueError("Condition features and model must be on the same device")
    batch = cond.shape[0]
    cfg_batch = batch * 2 if trans_cfg_scale > 1.0 else batch
    packed_length = frames + valid_frames
    transformer = model.transformer
    if context_mode in ("pi", "ntk"):
        transformer.set_context_extension(context_mode, factor=max(1.0, packed_length / transformer.seq_len))
    else:
        transformer.set_context_extension("none")

    with _sampling_precision(model, device):
        # The trainer rounds inputs before computing the temporal delta. Casting
        # only Conv3d's operands under autocast computes a different delta.
        input_dtype = model.video_proj[0].weight.dtype
        if sampling_semantics == "train-aligned" and torch.is_autocast_enabled(device.type):
            input_dtype = torch.get_autocast_dtype(device.type)
        cond = cond.to(dtype=input_dtype)
        video = _aggregate_video(model, cond, vision_aggregation)
        cache_dtype = torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) else next(model.parameters()).dtype
        with torch.device(device):
            transformer.setup_caches(max_batch_size=cfg_batch, max_seq_length=packed_length, dtype=cache_dtype)
        try:
            if sampling_semantics == "train-aligned":
                bos_sampling = partial(train_aligned_bos_sampling, model)
                transformer_sampling = partial(train_aligned_transformer_sampling, model)
                bos_batch = batch
            else:
                bos_sampling = model.bos_sampling
                transformer_sampling = model.transformer_sampling
                bos_batch = cfg_batch
            position = torch.zeros(1, dtype=torch.long, device=device)
            previous = bos_sampling(
                transformer.init_audio_token.expand(bos_batch, -1), type_id=1,
                input_pos=position, trans_cfg_scale=trans_cfg_scale,
                inference_noise=inference_noise,
            )
            # Each call appends exactly one token, including the warmup videos.
            current = previous
            for frame in range(lookahead + 1):
                position = position + 1
                previous = current
                current = transformer_sampling(
                    video[:, frame], type_id=0, input_pos=position,
                    trans_cfg_scale=trans_cfg_scale, inference_noise=inference_noise,
                )
            generated = []
            for frame in range(valid_frames):
                z = torch.cat((previous, current), dim=-1)
                token = model.diffusion_sampling(
                    z, cfg=diff_cfg_scale, cfg_schedule=cfg_schedule,
                    device=device, temperature=temperature,
                    net_autoguidance=net_autoguidance, **edm_kwargs,
                ).reshape(batch, 1, model.config.audio_embed_dim)
                generated.append(token)
                if frame + 1 < valid_frames:
                    position = position + 1
                    previous = transformer_sampling(
                        token, type_id=1, input_pos=position,
                        trans_cfg_scale=trans_cfg_scale, inference_noise=inference_noise,
                    )
                    position = position + 1
                    current = transformer_sampling(
                        video[:, frame + lookahead + 1], type_id=0, input_pos=position,
                        trans_cfg_scale=trans_cfg_scale, inference_noise=inference_noise,
                    )
            return torch.cat(generated, dim=1)
        finally:
            # Caches are ephemeral inference state, never checkpoint parameters.
            for layer in transformer.layers:
                layer.attention.kv_cache = None
