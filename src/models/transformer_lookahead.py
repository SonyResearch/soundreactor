"""Checkpoint-compatible causal video lookahead through token reordering.

The original transformer and its parameters are retained. Positive lookahead only
changes sequence packing and which hidden states are returned to the audio head.
"""

from numbers import Integral
from typing import Optional

import torch

from .transformer import StreamingTransformer
from utils.transformer_utils import noise_augment, precompute_freqs_cis


def valid_audio_frame_count(video_frames: int, lookahead_frames: int) -> int:
    """Return the non-padded audio prefix supported by the video context."""
    if not isinstance(lookahead_frames, Integral) or isinstance(lookahead_frames, bool):
        raise ValueError("lookahead_frames must be a non-negative integer")
    if lookahead_frames < 0:
        raise ValueError("lookahead_frames must be non-negative")
    if video_frames <= lookahead_frames:
        raise ValueError(
            f"Need more than {lookahead_frames} video frames; received {video_frames}"
        )
    return int(video_frames - lookahead_frames)


def pack_lookahead_tokens(
    audio: torch.Tensor, video: torch.Tensor, lookahead_frames: int
) -> torch.Tensor:
    """Pack already shifted audio slots and full video into causal token order.

    ``audio`` contains ``[BOS, A0, ..., A(N-2)]``, where N = T - L.
    The result is ``BOS, V0, ..., VL, A0, V(L+1), ...``.
    """
    if audio.ndim != 3 or video.ndim != 3:
        raise ValueError("audio and video must have shape [batch, frames, channels]")
    n = valid_audio_frame_count(video.shape[1], lookahead_frames)
    if audio.shape != (video.shape[0], n, video.shape[2]):
        raise ValueError(f"Expected shifted audio shape {(video.shape[0], n, video.shape[2])}, got {tuple(audio.shape)}")
    prefix = torch.cat((audio[:, :1], video[:, : lookahead_frames + 1]), dim=1)
    tail = torch.stack((audio[:, 1:], video[:, lookahead_frames + 1 :]), dim=2)
    return torch.cat((prefix, tail.flatten(1, 2)), dim=1)


class StreamingTransformerLookahead(StreamingTransformer):
    """Behavior-only subclass; create by switching an initialized base instance."""

    video_lookahead_frames: int = 0

    def forward(
        self,
        video: Optional[torch.Tensor] = None,
        audio: Optional[torch.Tensor] = None,
        input_pos: Optional[torch.Tensor] = None,
        targets=None,
        mask=None,
        valid=None,
        global_step=None,
        total_steps=None,
        perm_ratio=None,
        *args,
        **kwargs,
    ):
        lookahead = self.video_lookahead_frames
        if lookahead == 0:
            return super().forward(
                video, audio, input_pos, targets, mask, valid,
                global_step, total_steps, perm_ratio, *args, **kwargs,
            )
        if mask is not None or valid is not None:
            raise ValueError("Positive lookahead does not support custom attention masks")
        if self.enable_rar or self.audio_pretraining:
            raise ValueError("Positive lookahead does not support RAR or audio pretraining")
        if not self.condition_merge or self.input_type != "interleave" or self.num_aggregated_tokens != 1:
            raise ValueError("Positive lookahead requires condition-merge, interleave and one video token/frame")
        if video is None or audio is None:
            raise ValueError("video and audio are required")
        n = valid_audio_frame_count(video.shape[1], lookahead)
        if audio.shape[0] != video.shape[0] or audio.shape[1] < n:
            raise ValueError("Audio must contain at least T-L frames for each video")

        batch, _, channels = audio.shape
        audio = torch.cat((self.init_audio_token.expand(batch, 1, channels), audio[:, : n - 1]), dim=1)
        # Match the base transformer's modality embedding, CFG and augmentation.
        dummy_mask = video.abs().sum(dim=(-2, -1)) < 1e-6
        real_mask = ~dummy_mask
        video = video.clone()
        if real_mask.any():
            real_video = video[real_mask]
            if self.type_emb is not None:
                real_video = self.type_emb(real_video, 0)
            video[real_mask] = self.x_token_dropout(real_video).to(video.dtype)
        if dummy_mask.any() or self.trans_cfg_dropout_prob > 0:
            if not hasattr(self, "null_embedding"):
                raise ValueError("Dummy video/CFG requires the checkpoint's null_embedding")
            null_tokens = self.null_embedding.expand(1, video.shape[1], video.shape[2]).to(video.dtype)
            video[dummy_mask] = null_tokens
            if self.trans_cfg_dropout_prob > 0:
                drop_mask = torch.rand(batch, 1, 1, device=video.device) < self.trans_cfg_dropout_prob
                drop_mask &= real_mask.view(-1, 1, 1)
                video = torch.where(drop_mask, null_tokens.expand_as(video), video)
        if self.type_emb is not None:
            audio = self.type_emb(audio, 1)
        audio = self.y_token_dropout(audio)
        if self.noise_augmentation:
            audio = noise_augment(audio, self.k_max)

        hidden = pack_lookahead_tokens(audio, video, lookahead)
        if hidden.shape[1] > self.freqs_cis.shape[0]:
            self.freqs_cis = precompute_freqs_cis(
                hidden.shape[1], self.d_model // self.num_heads, self.max_period,
                rope_scaling=getattr(self, "rope_scaling", None), train_seq_len=self.seq_len,
            )
        self.freqs_cis = self.freqs_cis.to(hidden.device)
        if input_pos is None:
            freqs = self.freqs_cis[: hidden.shape[1]]
        else:
            if input_pos.numel() != hidden.shape[1]:
                raise ValueError("input_pos must cover the entire packed token sequence")
            freqs = self.freqs_cis[input_pos]
        for layer in self.layers:
            hidden = layer(hidden, freqs, input_pos, None)
        # The first readout pair is h(V[L-1]), h(V[L]); subsequent pairs
        # are h(A[t-1]), h(V[t+L]). Earlier video stays in causal attention.
        return self.output_norm(hidden)[:, lookahead:]
