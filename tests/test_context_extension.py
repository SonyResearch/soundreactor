"""CPU checks for duration factors, RoPE, and actual sliding-window attention."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models.context_extension import configure_context_extension, context_extension_settings
from models.transformer import RingKVCache, StreamingMultiheadAttention, StreamingTransformer
from utils.transformer_utils import precompute_freqs_cis


def make_model():
    return StreamingTransformer(
        d_model=16, num_heads=2, num_layers=1, seq_len=240,
        condition_merge=True, multiple_of=8,
    ).eval()


class ContextExtensionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_factor_uses_generated_duration_and_original_eight_seconds(self):
        for mode in ("pi", "ntk"):
            for frames, expected in ((120, 1.0), (240, 1.0), (300, 1.25), (480, 2.0)):
                with self.subTest(mode=mode, frames=frames):
                    settings = context_extension_settings(mode, num_frames=frames)
                    self.assertEqual(settings["factor"], expected)
                    self.assertEqual(settings["generated_duration"], frames / 30)
                    self.assertEqual(settings["original_duration"], 8.0)
        self.assertEqual(context_extension_settings("pi", num_frames=400, frame_rate=25)["factor"], 2)

    def test_eight_seconds_pi_and_ntk_match_original_frequencies(self):
        original = precompute_freqs_cis(480, 8)
        for mode in ("pi", "ntk", "none"):
            with self.subTest(mode=mode):
                model = make_model()
                settings = configure_context_extension(model, mode, num_frames=240)
                model.setup_caches(1, 480, torch.float32)
                self.assertEqual(settings["factor"], 1.0)
                torch.testing.assert_close(model.freqs_cis, original, rtol=0, atol=0)

    def test_sixteen_seconds_pi_halves_positions(self):
        model = make_model()
        configure_context_extension(model, "PI", num_frames=480)
        model.setup_caches(1, 960, torch.float32)
        original = precompute_freqs_cis(480, 8)
        torch.testing.assert_close(model.freqs_cis[::2], original, rtol=0, atol=0)

    def test_sixteen_seconds_ntk_changes_base_by_factor_two(self):
        model = make_model()
        settings = configure_context_extension(model, "ntk", num_frames=480)
        model.setup_caches(1, 960, torch.float32)
        self.assertEqual(settings["factor"], 2.0)
        expected = precompute_freqs_cis(960, 8, base=10_000 * 2 ** (8 / 6))
        torch.testing.assert_close(model.freqs_cis, expected, rtol=0, atol=0)

    def test_none_extrapolates_without_rescaling_or_sliding(self):
        model = make_model()
        configure_context_extension(model, "pi", num_frames=480)
        settings = configure_context_extension(model, "none", num_frames=480)
        model.setup_caches(1, 960, torch.float32)
        self.assertEqual(settings["factor"], 1.0)
        self.assertIsNone(model.rope_scaling)
        self.assertIsNone(model.sliding_window)
        self.assertFalse(isinstance(model.layers[0].attention.kv_cache, RingKVCache))
        torch.testing.assert_close(model.freqs_cis, precompute_freqs_cis(960, 8), rtol=0, atol=0)

    def test_swa_uses_eight_seconds_of_interleaved_positions(self):
        model = make_model()
        settings = configure_context_extension(model, "SWA", num_frames=480)
        model.setup_caches(2, 960, torch.float32)
        self.assertEqual(settings["window_size"], 480)
        self.assertEqual(settings["mode"], "sliding")
        self.assertIsNone(model.rope_scaling)
        self.assertIsNone(model.causal_mask)
        for layer in model.layers:
            self.assertIsInstance(layer.attention.kv_cache, RingKVCache)
            self.assertEqual(layer.attention.kv_cache.k_cache.shape[-2], 480)
        with torch.no_grad():
            output = model.inference(torch.zeros(2, 16), 1, torch.tensor([0]))
        self.assertEqual(output.shape, (2, 1, 16))

    def test_swa_attention_excludes_old_tokens_after_ring_wrap(self):
        attention = StreamingMultiheadAttention(8, 2, resid_dropout_p=0).eval()
        attention.kv_cache = RingKVCache(2, 4, 2, 4, torch.float32)
        # Q=K=0 gives uniform attention. V=input exposes exactly which cached
        # tokens participate, including after several ring-buffer wraps.
        with torch.no_grad():
            attention.wqkv.weight.zero_()
            attention.wqkv.weight[16:].copy_(torch.eye(8))
            attention.wo.weight.copy_(torch.eye(8))
        freqs = precompute_freqs_cis(12, 4)
        original_sdpa = torch.nn.functional.scaled_dot_product_attention
        lengths = []

        def record_sdpa(query, key, value, **kwargs):
            lengths.append(key.shape[-2])
            self.assertIsNone(kwargs["attn_mask"])
            self.assertFalse(kwargs["is_causal"])
            return original_sdpa(query, key, value, **kwargs)

        with torch.no_grad(), patch("torch.nn.functional.scaled_dot_product_attention", side_effect=record_sdpa):
            for position in range(12):
                token = torch.full((2, 1, 8), float(position))
                token[1] += 100
                output = attention(token, freqs[position:position + 1], torch.tensor([position]))
                expected = torch.arange(max(0, position - 3), position + 1).float().mean()
                torch.testing.assert_close(output[0], expected.expand(1, 8))
                torch.testing.assert_close(output[1], (expected + 100).expand(1, 8))
        self.assertEqual(lengths, [1, 2, 3] + [4] * 9)

    def test_swa_to_none_recreates_full_causal_attention(self):
        model = make_model()
        configure_context_extension(model, "swa", num_frames=480)
        model.setup_caches(1, 960, torch.float32)
        configure_context_extension(model, "none", num_frames=240)
        model.setup_caches(1, 480, torch.float32)
        self.assertIsNone(model.sliding_window)
        self.assertEqual(model.causal_mask.shape, (1, 480, 480))
        self.assertFalse(isinstance(model.layers[0].attention.kv_cache, RingKVCache))

    def test_invalid_settings_fail_explicitly(self):
        for kwargs in (
            {"mode": "unknown", "num_frames": 240},
            {"mode": "none", "num_frames": 0},
            {"mode": "none", "num_frames": 1.5},
            {"mode": "pi", "num_frames": 240, "frame_rate": 0},
            {"mode": "pi", "num_frames": 240, "original_duration": float("nan")},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                context_extension_settings(**kwargs)
        model = make_model()
        for mode, kwargs in (("invalid", {}), ("pi", {"factor": 0.5}), ("ntk", {"factor": float("inf")}),
                             ("swa", {"window_size": 0}), ("swa", {"window_size": 1.5})):
            with self.subTest(mode=mode, kwargs=kwargs), self.assertRaises(ValueError):
                model.set_context_extension(mode, **kwargs)


if __name__ == "__main__":
    unittest.main()
