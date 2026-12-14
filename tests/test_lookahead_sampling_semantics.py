"""Training-forward oracles for train-aligned incremental lookahead sampling."""
from contextlib import ExitStack
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from models.sound_engine_lookahead import LookaheadModelArgs, create_lookahead_model, _aggregate_video
from models.lookahead_sampling_semantics import (
    train_aligned_bos_sampling, train_aligned_transformer_sampling,
)
import models.transformer as transformer_module
import models.transformer_lookahead as lookahead_transformer_module


class _HeadInputCaptured(Exception):
    pass


def _model(lookahead):
    torch.manual_seed(623)
    config = LookaheadModelArgs(
        d_model=32, num_heads=4, num_layers=2, seq_len=8,
        audio_embed_dim=4, video_embed_dim=3, condition_merge=True,
        multiple_of=16, type_drop_p=0, token_dropout_p=0, attn_dropout_p=0,
        resid_dropout_p=0, ffn_dropout_p=0, head_dropout_p=0, drop_path_rate=0,
        trans_cfg_dropout_prob=.1, noise_augmentation=True,
        diffusion_type='diffusion_v2', head_channel=32, num_head_block=1,
        diffusion_batch_mul=1, vision_aggregation=True, d_aggregate=16,
        num_heads_aggregate=4, num_layers_aggregate=1,
        grid_feature_length=4, spatial_ds_rate=2,
        video_lookahead_frames=lookahead,
    )
    model = create_lookahead_model(config).eval()
    model.transformer.trans_cfg_dropout_prob = 0
    model.transformer.set_context_extension('none')
    return model


def _full_training_head_input(model, video, audio, alpha, epsilon, unconditional=False):
    """Run actual GNSE.forward, stopping only after it prepares diffusion input."""
    captured = []
    def capture(module, args, kwargs):
        captured.append(kwargs['z'].clone())
        raise _HeadInputCaptured
    def fixed_training_augmentation(hidden, maximum):
        if hidden.shape != epsilon.shape:
            raise AssertionError((hidden.shape, epsilon.shape))
        return alpha * epsilon.to(hidden) + (1 - alpha) * hidden
    transformer = model.transformer
    old_dropout, old_noise = transformer.trans_cfg_dropout_prob, transformer.noise_augmentation
    transformer.trans_cfg_dropout_prob = 1 if unconditional else 0
    transformer.noise_augmentation = True
    hook = model.diffloss.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(transformer_module, 'noise_augment', side_effect=fixed_training_augmentation))
            stack.enter_context(patch.object(lookahead_transformer_module, 'noise_augment', side_effect=fixed_training_augmentation))
            try:
                model(video=video.clone(), audio=audio.clone(), target=audio.clone())
            except _HeadInputCaptured:
                pass
    finally:
        hook.remove()
        transformer.trans_cfg_dropout_prob, transformer.noise_augmentation = old_dropout, old_noise
    if len(captured) != 1:
        raise AssertionError('GNSE.forward did not prepare exactly one diffusion input')
    count = video.shape[1] - model.video_lookahead_frames
    return captured[0].reshape(video.shape[0], count, 2 * transformer.d_model)


def _cached_ground_truth_history(model, video, audio, alpha, epsilon, cfg):
    """Feed real projected video and the known preceding GT latent at each step."""
    tr = model.transformer
    batch, frames = video.shape[:2]
    lookahead, count = model.video_lookahead_frames, frames - model.video_lookahead_frames
    encoded = _aggregate_video(model, video, True)
    schedule = [(tr.init_audio_token.expand(batch, -1), 1, True)]
    schedule.extend((encoded[:, frame], 0, False) for frame in range(lookahead + 1))
    for target in range(1, count):
        schedule.extend(((audio[:, target - 1], 1, False),
                         (encoded[:, target + lookahead], 0, False)))
    tr.setup_caches(batch * (2 if cfg > 1 else 1), len(schedule), torch.float32)
    noise_count = [0]
    def fixed_noise(token, *unused, **kwargs):
        if token.shape != (batch, 1, tr.d_model):
            raise AssertionError('Audio noise must be drawn for original B, including BOS')
        index = noise_count[0]
        noise_count[0] += 1
        return epsilon[:, index:index + 1].to(token)
    states = []
    with patch.object(torch, 'randn_like', side_effect=fixed_noise):
        for position, (token, type_id, bos) in enumerate(schedule):
            function = train_aligned_bos_sampling if bos else train_aligned_transformer_sampling
            states.append(function(model, token, type_id, torch.tensor([position]),
                                   trans_cfg_scale=cfg, inference_noise=alpha))
    packed = torch.cat(states, dim=1)[:, lookahead:]
    for layer in tr.layers:
        layer.attention.kv_cache = None
    return torch.cat((packed[:, ::2], packed[:, 1::2]), dim=-1), noise_count[0]


class LookaheadSamplingSemanticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    @torch.no_grad()
    def test_incremental_gt_history_matches_actual_training_head_input_without_noise(self):
        self._compare_full_and_incremental(alpha=0)

    @torch.no_grad()
    def test_fixed_post_type_noise_matches_actual_training_head_input(self):
        self._compare_full_and_incremental(alpha=.1)

    def _compare_full_and_incremental(self, alpha):
        torch.manual_seed(41)
        video, audio = torch.randn(2, 8, 3, 3, 3), torch.randn(2, 8, 4)
        for lookahead in (0, 1, 2, 4):
            model = _model(lookahead)
            epsilon = torch.randn(2, 8 - lookahead, 32)
            expected_cond = _full_training_head_input(model, video, audio, alpha, epsilon)
            expected_uncond = _full_training_head_input(model, video, audio, alpha, epsilon, unconditional=True)
            for cfg in (1., 3.):
                with self.subTest(lookahead=lookahead, cfg=cfg, alpha=alpha):
                    observed, draws = _cached_ground_truth_history(model, video, audio, alpha, epsilon, cfg)
                    expected = expected_uncond + (expected_cond - expected_uncond) * cfg
                    self.assertEqual(draws, 8 - lookahead)
                    torch.testing.assert_close(observed, expected, rtol=3e-4, atol=3e-5)

    @torch.no_grad()
    def test_bos_noise_is_shared_across_cfg_and_draw_count_is_cfg_independent(self):
        model = _model(0)
        prepared, rng = [], []
        for cfg in (1., 3.):
            model.transformer.setup_caches(2 if cfg == 1 else 4, 16, torch.float32)
            hook = model.transformer.layers[0].register_forward_pre_hook(
                lambda module, inputs: prepared.append(inputs[0].clone()))
            torch.manual_seed(733)
            train_aligned_bos_sampling(model, model.transformer.init_audio_token.expand(2, -1),
                                       1, torch.tensor([0]), trans_cfg_scale=cfg, inference_noise=.1)
            rng.append(torch.get_rng_state())
            hook.remove()
        self.assertTrue(torch.equal(prepared[1][:2], prepared[1][2:]))
        self.assertTrue(torch.equal(prepared[0], prepared[1][:2]))
        self.assertTrue(torch.equal(rng[0], rng[1]))

    @torch.no_grad()
    def test_bf16_video_is_rounded_before_full_stream_promotion(self):
        model = _model(0)
        tr = model.transformer
        tr.setup_caches(2, 16, torch.bfloat16)
        input_video = torch.randn(1, 16)
        prepared = []
        hook = tr.layers[0].register_forward_pre_hook(lambda module, args: prepared.append(args[0].clone()))
        with torch.autocast('cpu', dtype=torch.bfloat16):
            projected = model.video_proj(input_video).reshape(1, 1, 32)
            # Independent training boundary: indexed assignment rounds the typed
            # value into the BF16 video buffer; interleave with FP32 BOS promotes.
            training_buffer = projected.clone()
            training_buffer[:] = tr.type_emb(projected, 0)
            train_aligned_transformer_sampling(model, input_video, 0, torch.tensor([0]), trans_cfg_scale=3.)
        hook.remove()
        self.assertEqual(prepared[0].dtype, torch.float32)
        self.assertTrue(torch.equal(prepared[0][:1], training_buffer.float()))
        self.assertTrue(torch.equal(prepared[0][1:], tr.null_embedding.bfloat16().reshape(1, 1, 32).float()))

    def test_invalid_training_mode_type_cfg_and_preexpanded_bos_are_rejected(self):
        model = _model(0)
        tr = model.transformer
        tr.setup_caches(2, 16, torch.float32)
        bos, position = tr.init_audio_token, torch.tensor([0])
        with self.assertRaises(ValueError):
            train_aligned_bos_sampling(model, bos.expand(2, -1), 1, position, trans_cfg_scale=3.)
        with self.assertRaises(ValueError):
            train_aligned_bos_sampling(model, bos, 0, position)
        with self.assertRaises(ValueError):
            train_aligned_bos_sampling(model, bos, 1, position, trans_cfg_scale=float('nan'))
        with self.assertRaises(ValueError):
            train_aligned_bos_sampling(model, bos, 1, position, inference_noise=1.1)
        model.train()
        with self.assertRaises(ValueError):
            train_aligned_bos_sampling(model, bos, 1, position, trans_cfg_scale=3.)


if __name__ == '__main__':
    unittest.main()
