import torch
from typing import Optional, Tuple
import math 
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass

@dataclass
class AnnealSchedule:
    """0-25%:1.0, 25-75%:linear→0, 75-100%:0"""
    def __call__(self, *, global_step: int, total_steps: int, perm_ratio: Optional[float]) -> float:
        if perm_ratio is not None:
            return float(perm_ratio)
        assert total_steps is not None and total_steps > 0
        p = float(global_step) / float(total_steps)
        if p < 0.25:  
            return 1.0
        if p < 0.75:  
            return (0.75 - p) / 0.5
        return 0.0

def build_pair_perm(
    B: int, L: int, alpha: float, device: torch.device,
    *, g: Optional[torch.Generator] = None, anchor0: bool = False
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    assert L % 2 == 0, "Sequence length must be even for (v,a) pairing."
    T = L // 2
    if alpha <= 0.0:
        pair_perm = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
        return pair_perm, None, None

    rand_cut = int(alpha * T)
    idx_base = torch.arange(T, device=device)
    if rand_cut == 0:
        pair_perm = idx_base.unsqueeze(0).expand(B, -1)
        return pair_perm, None, None
    if anchor0:
        head_fixed = idx_base[:1].unsqueeze(0).expand(B, -1)               # (B,1)
        tail_fixed = idx_base[-1:].unsqueeze(0).expand(B, -1)               # (B,1)
        
        prefix_ids = idx_base[1: min(rand_cut, T-1)]                              # (K,)
        K = prefix_ids.numel()
        scores = torch.rand(B, K, device=device, generator=g)              # (B,K)
        perm_idx = torch.argsort(scores, dim=1)                            # (B,K)
        prefix = prefix_ids.unsqueeze(0).expand(B, -1).gather(1, perm_idx) # (B,K)
        tail_rest = idx_base[min(rand_cut, T-1):T-1].unsqueeze(0).expand(B, -1)        # (B, T - (K+1))
        pair_perm = torch.cat([head_fixed, prefix, tail_rest, tail_fixed], dim=1) 
    else:
        prefix_ids = idx_base[:rand_cut]                                   # (K,)
        K = rand_cut
        scores = torch.rand(B, K, device=device, generator=g)              # (B,K)
        perm_idx = torch.argsort(scores, dim=1)                            # (B,K)
        prefix = prefix_ids.unsqueeze(0).expand(B, -1).gather(1, perm_idx) # (B,K)
        tail   = idx_base[rand_cut:].unsqueeze(0).expand(B, -1)            # (B, T-K)
        pair_perm = torch.cat([prefix, tail], dim=1)  
    perm_tokens = torch.stack([pair_perm * 2, pair_perm * 2 + 1], dim=-1).reshape(B, -1)   # [B,2T]
    inv_perm = torch.empty_like(perm_tokens)
    base_tok = torch.arange(L, device=device).unsqueeze(0).expand(B, -1)                    # [B,2T]
    inv_perm.scatter_(1, perm_tokens, base_tok)
    return pair_perm, perm_tokens, inv_perm

def apply_perm(x: torch.Tensor, perm_tokens: Optional[torch.Tensor]) -> torch.Tensor:
    if perm_tokens is None:
        return x
    return x.gather(1, perm_tokens.unsqueeze(-1).expand_as(x))

def compute_tape_delta_next(
    L: int, B: int, device: torch.device,
    perm_tokens: Optional[torch.Tensor],
    # *, tail_mode: str = "zero"
) -> torch.Tensor:
    canonical_pos = torch.arange(L, device=device).unsqueeze(0).expand(B, -1)     # [B,L]
    if perm_tokens is not None:
        canonical_pos = canonical_pos.gather(1, perm_tokens)
    canonical_next = torch.empty_like(canonical_pos)
    canonical_next[:, :-1] = canonical_pos[:, 1:]
    canonical_next[:, -1] = L
    input_idx = torch.arange(L, device=device).unsqueeze(0).expand(B, -1)         # [B,L]
    delta_next = canonical_next - input_idx
    return delta_next



def sinusoidal(max_len: int, dim: int, base: int = 10000, *, device=None) -> torch.Tensor:
    """Generates a sinusoidal positional embedding table on the CPU."""
    device = torch.device('cpu') if device is None else device
    half = dim // 2
    freq = torch.exp(
        torch.arange(half, device=device) * -(math.log(base) / half)
    )                       # (half,)
    pos  = torch.arange(max_len, device=device).unsqueeze(1).float()
    emb = pos * freq    # (..., half)
    sincos = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)  # (..., dim or dim-1)
    if dim % 2 == 1:
        sincos = F.pad(sincos, (0, 1))
    return sincos.type_as(pos)                              # (..., dim)


class TargetAwarePE(nn.Module):
    def __init__(
        self, 
        d_model: int, 
        dropout: float = 0.1,
        max_len: int = 8192,
        base: int = 10_000
    ):
        super().__init__()
        self.d_model = d_model
        self.dropout = nn.Dropout(dropout)
        
        self.proj = nn.Linear(d_model, d_model, bias=False)  
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(d_model))
        self.scale = nn.Parameter(torch.tensor(0.0))

        self.register_buffer(
            "_sin_table", 
            sinusoidal(max_len, d_model, base), 
            persistent=False
        )
        self._max_len = max_len
        self._base = base
        
    @torch.no_grad()
    def _extend_table(self, new_len: int, device):
        if new_len <= self._max_len:
            return
        add_table = sinusoidal(
            new_len, 
            self.d_model, 
            self._base,
            device=device
            )
        self.register_buffer("_sin_table", add_table, persistent=False)
        self._max_len = new_len
        
    def forward(self, delta_pos: torch.Tensor) -> torch.Tensor:
        
        abs_pos = delta_pos.abs()
        max_needed = int(abs_pos.max().item())
        if max_needed + 1 > self._max_len:
            self._extend_table(max_needed + 1, delta_pos.device)

        emb = self._sin_table[:max_needed + 1].to(delta_pos.device)
        emb = emb[abs_pos]                         # (B,L,D)

        half = self.d_model // 2
        neg_mask = (delta_pos < 0).unsqueeze(-1)   # (B,L,1)
        emb_sin  = torch.where(neg_mask, -emb[..., :half], emb[..., :half])
        emb_cos  = emb[..., half:]
        emb = torch.cat([emb_sin, emb_cos], dim=-1)

        out = F.linear(emb, self.proj.weight) * self.scale            # (B,L,D)
        return self.dropout(out)