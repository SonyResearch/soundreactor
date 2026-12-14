"""Wall-clock streaming timings with explicit CUDA synchronization boundaries.

E2E synchronizes at completed waveform segments only. Breakdown additionally
synchronizes around each stage, and must be measured in a separate pass.
"""
from __future__ import annotations
import time
import torch

STAGES = ('before_ar', 'ar', 'diffusion', 'vae')


class StreamingLatencyRecorder:
    def __init__(self, mode, device):
        if mode not in ('e2e', 'breakdown'):
            raise ValueError('latency_mode must be e2e or breakdown')
        self.mode = mode
        self.device = torch.device(device)
        self.frames = []
        self.stages = {key: [] for key in STAGES} if mode == 'breakdown' else {}
        self.overhead = []
        self.ttfa_ms = None
        self._sync()
        self.started = time.perf_counter()

    def _sync(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def finish_setup(self):
        self._sync()
        self.setup_ms = (time.perf_counter() - self.started) * 1000

    def start_frame(self):
        self.frame_started = time.perf_counter()
        self.current = {key: 0.0 for key in STAGES}

    def start_stage(self, name):
        if self.mode == 'breakdown':
            if name not in STAGES:
                raise ValueError(f'Unknown stage: {name}')
            self._sync()
            self.stage_started = time.perf_counter()
            self.active_stage = name

    def end_stage(self):
        if self.mode == 'breakdown':
            self._sync()
            self.current[self.active_stage] += (time.perf_counter() - self.stage_started) * 1000

    def end_frame(self):
        self._sync()
        now = time.perf_counter()
        elapsed = (now - self.frame_started) * 1000
        self.frames.append(elapsed)
        if self.ttfa_ms is None:
            self.ttfa_ms = (now - self.started) * 1000
        if self.mode == 'breakdown':
            for key in STAGES:
                self.stages[key].append(self.current[key])
            self.overhead.append(elapsed - sum(self.current.values()))
        self.last_frame_ended = now

    def finish(self, *, audio_samples, ratio, sample_rate, context):
        self._sync()
        ended = time.perf_counter()
        wall_s = ended - self.started
        duration = audio_samples / sample_rate
        return dict(
            schema_version=2, mode=self.mode, frame_ms=self.frames,
            ttfa_ms=self.ttfa_ms, setup_ms=self.setup_ms,
            finalize_ms=(ended-self.last_frame_ended)*1000,
            wall_s=wall_s, stage_ms=self.stages, overhead_ms=self.overhead,
            context=context,
            throughput=dict(wall_s=wall_s, tokens=len(self.frames),
                            frames_per_sec=len(self.frames)/wall_s,
                            audio_samples=int(audio_samples), ratio=int(ratio),
                            generated_audio_seconds=duration, rtf=wall_s/duration),
            timing_scope='Predecoded CPU frames to GPU waveform; includes per-stream cache/decoder setup, frame 0, all subsequent frames and finalize; excludes model load, warmup, video decode, output CPU copy and file saving',
            ttfa_scope='Request start before cache/decoder setup to first GPU waveform segment completed and synchronized',
            breakdown_note='Stage-synchronized wall times include CPU dispatch and GPU work. Profiled totals are not an uninstrumented E2E benchmark; use the separate e2e pass.',
        )
