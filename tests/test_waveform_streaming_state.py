"""CPU regressions for token ownership and causal decoder warmup history."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models.waveform_streaming import OnlineCausalWaveformDecoder
from modules_2.stable_audio_tools.models.autoencoders import StreamingOobleckDecoder


class WaveformStreamingStateTests(unittest.TestCase):
    def test_denormalization_preserves_token_and_autoregressive_view(self):
        for method_name in ("push_token", "push_and_yield_cpu"):
            for dtype in (torch.bfloat16, torch.float32):
                with self.subTest(method=method_name, dtype=dtype):
                    token = torch.tensor([[1.0, 2.0, 3.0]], dtype=dtype)
                    original = token.clone()
                    autoregressive_view = token.view(1, 1, -1)
                    owner = SimpleNamespace(
                        B=1, ae=SimpleNamespace(latent_dim=3),
                        lat_dtype=dtype, dec_dtype=dtype, n_ch=1,
                        z_scale=torch.tensor([[[2.0, 3.0, 4.0]]], dtype=dtype),
                        z_mean=torch.tensor([[[10.0, 20.0, 30.0]]], dtype=dtype),
                        audio=torch.zeros(1, 1, 3, dtype=dtype),
                        emitted_samples=0,
                        _step=lambda latents: latents.transpose(1, 2),
                    )
                    result = getattr(OnlineCausalWaveformDecoder, method_name)(owner, token)
                    self.assertTrue(torch.equal(token, original))
                    self.assertTrue(torch.equal(autoregressive_view, original.view(1, 1, -1)))
                    expected = torch.tensor([[[12.0, 26.0, 42.0]]], dtype=dtype)
                    self.assertTrue(torch.equal(owner.audio, expected))
                    self.assertEqual(owner.emitted_samples, 3)
                    if method_name == "push_and_yield_cpu":
                        self.assertEqual(result.device.type, "cpu")
                        self.assertEqual(result.dtype, torch.float32)
                        self.assertTrue(torch.equal(result, expected.float()))
                    else:
                        self.assertEqual(result, 3)

    def test_dummy_warmup_restores_real_decoder_history(self):
        # Exercise the actual causal convolutions and graph wrapper's normal
        # warmup path. Only CUDA availability, allocation and sync are mocked;
        # all tensor computations remain on CPU and no graph is captured.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(37)
            decoder = StreamingOobleckDecoder(
                out_channels=2, channels=2, latent_dim=3,
                c_mults=[1], strides=[2], causal=True,
            ).eval()
        ae = SimpleNamespace(decoder=decoder, latent_dim=3,
                             downsampling_ratio=2, out_channels=2)
        online = OnlineCausalWaveformDecoder(
            ae, torch.zeros(1, 1, 3), torch.ones(1, 1, 3),
            batch_size=1, total_T=2, device=torch.device("cpu"),
            use_cuda_graph=False, dtype_latents=torch.float32,
        )
        try:
            latent = torch.tensor([[[0.4], [0.7], [1.1]]])
            with torch.no_grad():
                expected = decoder(latent).clone()
                decoder.reset_streaming()
                # Ensure this tiny real decoder detects the original defect:
                # feeding a dummy prefix changes its first real output.
                decoder(torch.zeros_like(latent))
                prefixed = decoder(latent).clone()
                self.assertFalse(torch.equal(prefixed, expected))
                decoder.reset_streaming()

            original_zeros = torch.zeros

            def cpu_zeros(*args, **kwargs):
                kwargs["device"] = "cpu"
                return original_zeros(*args, **kwargs)

            online.device = torch.device("cuda")
            online.use_cuda_graph = True
            with patch("torch.cuda.is_available", return_value=True), \
                 patch("torch.cuda.synchronize"), \
                 patch("torch.zeros", side_effect=cpu_zeros):
                # Initial setup and a subsequent reset must both discard
                # the dummy's history while retaining the warmup schedule.
                for attempt in range(2):
                    with self.subTest(attempt=attempt):
                        online._capture_graph()
                        self.assertEqual(online._step_graphed.warmup_steps, 2)
                        for state in decoder.get_streaming_state().values():
                            for field in ("previous", "partial"):
                                if hasattr(state, field):
                                    self.assertEqual(torch.count_nonzero(getattr(state, field)).item(), 0)
                            if hasattr(state, "first"):
                                self.assertTrue(state.first.all().item())
                        with torch.no_grad():
                            actual = online._step(latent).clone()
                        self.assertTrue(torch.equal(actual, expected))
        finally:
            online.finalize()


if __name__ == "__main__":
    unittest.main()
