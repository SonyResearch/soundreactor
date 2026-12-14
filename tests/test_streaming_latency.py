"""First-waveform and stage timing checks on the actual streaming method."""
import ast
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))


class Clock:
    def __init__(self): self.value = 0.
    def __call__(self): return self.value
    def advance(self, seconds): self.value += seconds


def streaming_method(decoder):
    path = ROOT/'src/models/sound_engine.py'
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'GNSE')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'online_sample_tokens_from_video')
    namespace = {'torch': torch, 'nn': torch.nn, 'time': __import__('time'),
                 'OnlineCausalWaveformDecoder': decoder}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),str(path),'exec'),namespace)
    return namespace[method.name]


def fixture(clock):
    class Transformer(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.parameter = torch.nn.Parameter(torch.zeros(1))
            self.init_audio_token = torch.zeros(1, 4)
        def set_context_extension(self, *a, **kw): clock.advance(.001)
        def setup_caches(self, **kw): clock.advance(.010)
    class Decoder:
        def __init__(self, *, total_T, batch_size, **kw):
            self.B = batch_size; self.ratio = 1600
            self.use_cuda_graph = kw['use_cuda_graph']; self.selected_modes = []
            self.reset_buffers(total_T)
        def reset_buffers(self, total_T):
            self.selected_modes.append(self.use_cuda_graph)
            clock.advance(.020); self.audio = torch.zeros(self.B, 2, total_T*1600); self.emitted_samples = 0
        def push_token(self, token):
            clock.advance(.005)
            self.audio[:, :, self.emitted_samples:self.emitted_samples+1600] = token[:, :, None]
            self.emitted_samples += 1600
        def finalize(self): clock.advance(.003)
    model = SimpleNamespace(transformer=Transformer(), config=SimpleNamespace(audio_embed_dim=2), vision_aggregation=True)
    def bos(value, **kw): clock.advance(.002); return torch.zeros(value.shape[0], 4)
    def ar(value, **kw): clock.advance(.003); return torch.zeros(value.shape[0], 4)
    def vision(**kw): clock.advance(.004); return torch.zeros(1,4), None
    def diffusion(value, **kw): clock.advance(.006); return torch.rand(value.shape[0],2)
    model.bos_sampling, model.transformer_sampling = bos, ar
    model._build_cond_token_for_frame, model.diffusion_sampling = vision, diffusion
    return model, streaming_method(Decoder)


class StreamingTimingTests(unittest.TestCase):
    def run_pipeline(self, mode, frames=2):
        clock=Clock(); model, method=fixture(clock)
        torch.manual_seed(5031)
        with patch('utils.streaming_latency.time.perf_counter', clock):
            result=method(model, torch.zeros(1,frames,3,2,2,dtype=torch.uint8), None,
                          stage1_model=None, device=torch.device('cpu'), z_mean=torch.zeros(2), z_std=torch.ones(2),
                          latency_mode=mode, measure_latency=True)
        return result

    def test_single_frame_is_counted_with_setup_and_first_waveform(self):
        for mode in ('e2e','breakdown'):
            with self.subTest(mode=mode):
                seq,wave,lat=self.run_pipeline(mode,1)
                self.assertEqual(len(lat['frame_ms']),1)
                self.assertEqual(wave.shape,(1,2,1600))
                self.assertAlmostEqual(lat['setup_ms'],31)
                self.assertAlmostEqual(lat['frame_ms'][0],20)
                self.assertAlmostEqual(lat['ttfa_ms'],51)
                self.assertAlmostEqual(lat['wall_s'],.054)
                self.assertEqual(lat['throughput']['tokens'],1)
                self.assertEqual(lat['throughput']['audio_samples'],1600)

    def test_all_four_stages_account_for_both_ar_steps(self):
        _,_,lat=self.run_pipeline('breakdown')
        expected={'before_ar':[4,4], 'ar':[5,6], 'diffusion':[6,6], 'vae':[5,5]}
        for key,values in expected.items():
            for a,b in zip(lat['stage_ms'][key],values): self.assertAlmostEqual(a,b)
        for value in lat['overhead_ms']: self.assertAlmostEqual(value,0)
        self.assertAlmostEqual(lat['wall_s'],.075)
        self.assertAlmostEqual(lat['setup_ms']+sum(lat['frame_ms'])+lat['finalize_ms'],lat['wall_s']*1000)

    def test_breakdown_does_not_change_output_or_random_draws(self):
        seq1,wave1,lat1=self.run_pipeline('e2e')
        seq2,wave2,lat2=self.run_pipeline('breakdown')
        self.assertTrue(torch.equal(seq1,seq2))
        self.assertTrue(torch.equal(wave1,wave2))
        self.assertEqual(lat1['stage_ms'],{})
        self.assertEqual(len(lat2['frame_ms']),2)

    def test_default_generation_skips_timing_and_preserves_audio(self):
        for frames in (1, 2):
            with self.subTest(frames=frames):
                clock = Clock(); model, method = fixture(clock)
                torch.manual_seed(5031)
                with patch('time.perf_counter', side_effect=AssertionError('Unexpected timer')), \
                     patch('torch.cuda.synchronize', side_effect=AssertionError('Unexpected timing sync')), \
                     patch('utils.streaming_latency.StreamingLatencyRecorder', side_effect=AssertionError('Unexpected recorder')):
                    seq, wave = method(
                        model, torch.zeros(1, frames, 3, 2, 2, dtype=torch.uint8), None,
                        stage1_model=None, device=torch.device('cpu'),
                        z_mean=torch.zeros(2), z_std=torch.ones(2))
                measured_seq, measured_wave, _ = self.run_pipeline('e2e', frames)
                self.assertTrue(torch.equal(seq, measured_seq))
                self.assertTrue(torch.equal(wave, measured_wave))
                self.assertEqual(wave.shape, (1, 2, frames * 1600))

    def test_latency_mode_requires_measurement_to_be_enabled(self):
        clock = Clock(); model, method = fixture(clock)
        with self.assertRaisesRegex(ValueError, 'measure_latency=True'):
            method(model, torch.zeros(1, 1, 3, 2, 2, dtype=torch.uint8), None,
                   stage1_model=None, device=torch.device('cpu'),
                   z_mean=torch.zeros(2), z_std=torch.ones(2), latency_mode='e2e')

    def test_decoder_graph_option_can_change_between_reused_requests(self):
        clock = Clock(); model, method = fixture(clock)
        for enabled in (False, True, False):
            with patch('utils.streaming_latency.time.perf_counter', clock):
                method(model, torch.zeros(1, 2, 3, 2, 2, dtype=torch.uint8), None,
                       stage1_model=None, device=torch.device('cpu'),
                       z_mean=torch.zeros(2), z_std=torch.ones(2),
                       latency_mode='e2e', measure_latency=True, decoder_use_cuda_graph=enabled)
        self.assertEqual(model._online_dec.selected_modes, [False, True, False])

    def test_invalid_timing_mode_rejected(self):
        with self.assertRaises(ValueError): self.run_pipeline('unknown')

if __name__=='__main__': unittest.main()
