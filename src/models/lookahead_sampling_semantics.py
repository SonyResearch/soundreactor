"""Incremental lookahead token preparation matching the training forward path.

The caller owns token order, cache setup, positional indices and diffusion
sampling. These functions reuse the initialized transformer layers and weights.
All inputs use the original batch B, including BOS; CFG expansion happens here
*after* audio noise, so the two branches share the same audio history and RNG.
"""

import math
from numbers import Real

import torch


def _validate(model, input_token, type_id, input_pos, trans_cfg_scale,
              inference_noise, audio_pretraining):
    transformer = model.transformer
    if model.training or transformer.training:
        raise ValueError('Train-aligned sampling requires model.eval()')
    if audio_pretraining or getattr(model, 'audio_pretraining', False):
        raise ValueError('Train-aligned lookahead sampling requires video conditioning')
    if isinstance(type_id, bool) or not isinstance(type_id, int) or type_id not in (0, 1):
        raise ValueError('type_id must be 0 (video) or 1 (audio)')
    if (isinstance(trans_cfg_scale, bool) or not isinstance(trans_cfg_scale, Real)
            or not math.isfinite(trans_cfg_scale) or trans_cfg_scale < 1):
        raise ValueError('trans_cfg_scale must be finite and at least 1')
    if (isinstance(inference_noise, bool) or not isinstance(inference_noise, Real)
            or not math.isfinite(inference_noise) or not 0 <= inference_noise <= 1):
        raise ValueError('inference_noise must be finite and in [0, 1]')
    if (not isinstance(input_token, torch.Tensor) or not input_token.is_floating_point()
            or input_token.ndim not in (2, 3) or input_token.shape[0] < 1
            or (input_token.ndim == 3 and input_token.shape[1] != 1)):
        raise ValueError('input_token must be one floating-point [B,D] or [B,1,D] token')
    if (not isinstance(input_pos, torch.Tensor) or input_pos.dtype != torch.long
            or input_pos.shape != (1,) or input_pos.device != input_token.device):
        raise ValueError('input_pos must be a one-element int64 tensor on the token device')
    if input_token.device != next(model.parameters()).device:
        raise ValueError('Model and input token must be on the same device')
    cache_batch = input_token.shape[0] * (2 if trans_cfg_scale > 1 else 1)
    if (getattr(transformer, 'max_batch_size', -1) != cache_batch
            or not hasattr(transformer, 'causal_mask')
            or any(layer.attention.kv_cache is None for layer in transformer.layers)):
        raise ValueError('Initialize caches for B (CFG=1) or 2B (CFG>1); pass original B inputs')
    position = int(input_pos.item())
    if position < 0 or position >= transformer.causal_mask.shape[-1]:
        raise ValueError('input_pos is outside the initialized cache')
    if trans_cfg_scale > 1 and not hasattr(transformer, 'null_embedding'):
        raise ValueError('CFG requires the checkpoint null_embedding')
    return transformer


def _type_embedding(transformer, token, type_id):
    return transformer.type_emb(token, type_id) if transformer.type_emb is not None else token


def _audio_hidden(transformer, projected_audio, inference_noise, trans_cfg_scale):
    typed_audio = _type_embedding(transformer, projected_audio, 1)
    typed_audio = transformer.y_token_dropout(typed_audio)
    # Training noise_augment operates after type embedding and token dropout.
    # Draw only B noise values, then share the complete token across CFG branches.
    noise = torch.randn_like(typed_audio)
    hidden = inference_noise * noise + (1 - inference_noise) * typed_audio
    return torch.cat((hidden, hidden), dim=0) if trans_cfg_scale > 1 else hidden


def _cached_readout(transformer, hidden, input_pos, trans_cfg_scale):
    # Same layers, cache writes, causal mask, RoPE and normalization as inference().
    # Modality embedding/CFG preparation is already complete and is not repeated.
    # Full forward interleaves video with shifted audio containing learned BOS.
    # That concatenation promotes the complete packed stream to the BOS/type
    # embedding dtype. Preserve video rounding above, then reproduce promotion.
    bos = getattr(transformer, 'init_audio_token', None)
    packing_dtype = bos.dtype if bos is not None else next(transformer.parameters()).dtype
    if transformer.type_emb is not None:
        embedding_parameter = next(transformer.type_emb.parameters(), None)
        if embedding_parameter is not None:
            packing_dtype = torch.promote_types(packing_dtype, embedding_parameter.dtype)
    hidden = hidden.to(dtype=torch.promote_types(hidden.dtype, packing_dtype))
    mask = transformer.causal_mask[:hidden.shape[0], None, input_pos]
    transformer.freqs_cis = transformer.freqs_cis.to(hidden.device)
    freqs_cis = transformer.freqs_cis[input_pos]
    for layer in transformer.layers:
        hidden = layer(hidden, freqs_cis, input_pos, mask)
    hidden = transformer.output_norm(hidden)
    if trans_cfg_scale > 1:
        conditional, unconditional = hidden.chunk(2, dim=0)
        hidden = unconditional + (conditional - unconditional) * trans_cfg_scale
    return hidden


@torch.no_grad()
def train_aligned_bos_sampling(
    model, input_token, type_id, input_pos, trans_cfg_scale=1.0,
    inference_noise=0.2, audio_pretraining=False,
):
    """Consume the original B learned BOS tokens, returning guided [B,1,D].

    BOS is already in transformer space and bypasses the audio projection. The
    caller must not pre-expand BOS for CFG; caches themselves still require 2B.
    """
    transformer = _validate(model, input_token, type_id, input_pos, trans_cfg_scale,
                            inference_noise, audio_pretraining)
    if type_id != 1 or input_token.shape[-1] != transformer.d_model:
        raise ValueError('BOS must be an audio-type transformer-space token')
    projected = input_token.reshape(input_token.shape[0], 1, transformer.d_model)
    hidden = _audio_hidden(transformer, projected, inference_noise, trans_cfg_scale)
    return _cached_readout(transformer, hidden, input_pos, trans_cfg_scale)


@torch.no_grad()
def train_aligned_transformer_sampling(
    model, input_token, type_id, input_pos, trans_cfg_scale=1.0,
    inference_noise=0.2, audio_pretraining=False,
):
    """Consume one original B video/audio token, returning guided [B,1,D].

    Audio latents are rounded to the active autocast dtype before projection,
    matching the training loader. Video grid rounding belongs to the upstream
    video encoder, before temporal differences are computed.
    """
    transformer = _validate(model, input_token, type_id, input_pos, trans_cfg_scale,
                            inference_noise, audio_pretraining)
    batch = input_token.shape[0]
    if type_id == 1:
        input_dtype = (torch.get_autocast_dtype(input_token.device.type)
                       if torch.is_autocast_enabled(input_token.device.type)
                       else next(model.audio_proj.parameters()).dtype)
        projected = model.audio_proj(input_token.to(dtype=input_dtype))
        projected = projected.reshape(batch, 1, transformer.d_model)
        hidden = _audio_hidden(transformer, projected, inference_noise, trans_cfg_scale)
    else:
        projected = model.video_proj(input_token).reshape(batch, 1, transformer.d_model)
        hidden = _type_embedding(transformer, projected, 0)
        # Training writes typed/dropout video states into the projection buffer.
        hidden = transformer.x_token_dropout(hidden).to(dtype=projected.dtype)
        if trans_cfg_scale > 1:
            unconditional = transformer.null_embedding.expand(batch, 1, transformer.d_model)
            unconditional = unconditional.to(dtype=projected.dtype)
            hidden = torch.cat((hidden, unconditional), dim=0)
    return _cached_readout(transformer, hidden, input_pos, trans_cfg_scale)
