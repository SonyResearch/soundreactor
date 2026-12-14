import torch
import torch.nn as nn
from torch.nn import functional as F


def concat_video_with_delta(video: torch.Tensor) -> torch.Tensor:
    """
    Args:
        video: Tensor of shape [batch, time, height, width, dimension].
    Returns:
        video_concat: 
        Tensor of shape [batch, time, height, width, dimension * 2],
        where the last dimension is concatenation of the original video feature 
        and the temporal difference features.
        For t=0, delta is video[0] - 0; for t>=1, delta is video[t] - video[t-1].
    """
    B, T, H, W, D = video.shape

    # zero_frame = torch.zeros(B, 1, H, W, D, device=video.device, dtype=video.dtype)
    # video_shift = torch.cat([zero_frame, video[:, :-1]], dim=1)
    # video_delta = video - video_shift
    # video_concat = torch.cat([video, video_delta], dim=-1)
    video_shift = torch.roll(video, shifts=1, dims=1)
    video_shift[:, 0] = 0
    video_concat  = torch.cat([video, video - video_shift], dim=-1)  # [B, T, H, W, 2D]
    
    return video_concat


class FiLMGatedFuse(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_hidden: int | None = None,
        gamma_max: float = 1.5,
        beta_max : float = 1.0,
        init_delta_scale: float = 2.0,
        dropout_p: float = 0.05,
    ):
        super().__init__()
        d_hidden = d_hidden or max(256, d_model // 2)
        self.drop_delta = nn.Dropout(dropout_p)
        
        self.norm_delta = nn.RMSNorm(d_model)
        self.delta_scale = nn.Parameter(torch.tensor(init_delta_scale))

        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, 2 * d_model)
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

        # self.proj_delta = nn.Linear(d_model, d_model, bias=False)
        # self.gate_delta = nn.Linear(d_model, 1)
        # nn.init.constant_(self.gate_delta.bias, -2.0)

        self.gamma_max = gamma_max
        self.beta_max  = beta_max
        self.post_norm = nn.RMSNorm(d_model)

    def forward(self, v_t: torch.Tensor, delta_t: torch.Tensor) -> torch.Tensor:
        delta_n = self.norm_delta(delta_t) * self.delta_scale
        delta_n = self.drop_delta(delta_n)

        gamma_raw, beta_raw = self.mlp(delta_n).chunk(2, dim=-1)
        gamma = F.softplus(gamma_raw)               
        gamma = gamma.clamp(max=self.gamma_max)

        beta  = torch.tanh(beta_raw) * self.beta_max

        # delta_res = torch.sigmoid(self.gate_delta(delta_n)) * self.proj_delta(delta_n)

        fused = (1.0 + gamma) * v_t + beta 
        # fused = (1.0 + gamma) * v_t + beta + delta_res
        fused = self.post_norm(fused)
        return fused

class GridDeltaScaler(nn.Module):
    def __init__(
        self,
        d_embed: int,
        hidden_ratio: float = 0.5,
        gamma_max: float = 2.0, 
        init_bias: float = -1.0
    ):
        super().__init__()
        hidden = max(32, int(d_embed * hidden_ratio))
        self.rms_grid = nn.RMSNorm(d_embed, eps=1e-5)
        self.rms_delta = nn.RMSNorm(d_embed, eps=1e-5)
        self.mlp = nn.Sequential(
            nn.Linear(2 * d_embed, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1)
        )
        nn.init.constant_(self.mlp[-1].bias, init_bias)
        self.gamma_max = gamma_max

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        """
        video: [B, T, H, W, D]
        return: concat(grid, γ_t·Δ_grid)  [B,T,H,W,2D]
        """
        B, T, H, W, D = video.shape
        
        video_shift = torch.roll(video, shifts=1, dims=1)
        video_shift[:, 0] = 0
        delta = video - video_shift    
        
        video_n = self.rms_grid(video)
        delta_n = self.rms_delta(delta)
        
        grid_mean = video_n.mean(dim=(2, 3))           # [B,T,D]
        delta_mean = delta_n.mean(dim=(2, 3))  # [B,T,D]
        
        x = torch.cat([grid_mean, delta_mean], dim=-1) # [B,T,2D]
        gamma = torch.sigmoid(self.mlp(x)) * self.gamma_max  # [B,T,1]

        delta_scaled = delta_n * gamma.view(B, T, 1, 1, 1)     # [B,T,H,W,D]
        video_concat = torch.cat([video_n, delta_scaled], dim=-1)  # [B,T,H,W,2D]
        return video_concat, gamma
