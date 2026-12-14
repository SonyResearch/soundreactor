import numpy as np
import torch

class PCMChunkPacker:
    def __init__(
        self, *, 
        sample_rate: int = 48000, channels: int = 2, 
        frame_ms: int = 20, use_async_copy: bool = True
    ):
        self.sr = int(sample_rate)
        self.ch = int(channels)
        self.frame = self.sr * frame_ms // 1000
        self.use_async = bool(use_async_copy)
        self.buf_cpu = np.zeros((self.ch, 0), dtype=np.float32)

    def _emit_many(self, sink, chunks_f32: np.ndarray):
        C, L = chunks_f32.shape
        N = L // self.frame
        if N <= 0:
            return
        arr = chunks_f32.reshape(C, N, self.frame)
        for i in range(N):
            f = arr[:, i, :]
            f16 = np.clip(f, -1.0, 1.0)
            f16 = (f16 * 32767.0).astype(np.int16, copy=False)
            sink(f16)

    def feed(self, y: torch.Tensor, sink):
        """
        y: torch Tensor [B,C,L_step] (GPU/CPU どちらでもOK)
        sink: callable(np.int16[C,frame]) -> None
        """
        assert y.dim() == 3 and y.shape[0] == 1
        C = y.shape[1]
        assert C == self.ch, f"channels mismatch: {C} vs {self.ch}"

        y_cpu = y.detach().to(device='cpu', dtype=torch.float32)
        y_np = y_cpu.squeeze(0).numpy()

        self.buf_cpu = np.concatenate([self.buf_cpu, y_np], axis=1)
        total = self.buf_cpu.shape[1]
        emit_len = (total // self.frame) * self.frame
        if emit_len > 0:
            ready = self.buf_cpu[:, :emit_len]
            self._emit_many(sink, ready)
            self.buf_cpu = self.buf_cpu[:, emit_len:]

    def flush(self, sink):
        if self.buf_cpu.shape[1] > 0:
            self.buf_cpu = np.zeros((self.ch, 0), dtype=np.float32)
