import torch
from typing import Union
import torch.nn as nn
import torch.nn.functional as F



def frame_disperse_loss(video: torch.Tensor) -> torch.Tensor:
    if video.ndim != 3:
        raise ValueError(f"Input must be 3D [B, T, C], but got {video.ndim}D")
    time_steps = video.shape[1]
    losses = [_calculate_disperse_loss(video[:, t, :]) for t in range(time_steps)]

    return torch.stack(losses).mean()

def _calculate_disperse_loss(
    z: torch.Tensor, 
    normalize: bool,
    temperature: float
) -> torch.Tensor:
    # InfoNCE with l2 distance. https://arxiv.org/pdf/2506.09027
    # 
    if z.shape[0] <= 1:
        return torch.tensor(0.0, device=z.device)
    z_float32 = z.to(torch.float32)
    if normalize:
        z_float32 = F.normalize(z_float32, p=2, dim=1)
        
    # diff_sq = F.pdist(z_float32, p=2).pow(2) / z_float32.shape[1]
    diff_sq = F.pdist(z_float32, p=2).pow(2)
    scaled_diff_sq = diff_sq / temperature
    
    num_pairs = diff_sq.numel()
    
    loss = torch.logsumexp(-scaled_diff_sq, dim=0) - torch.log(torch.tensor(num_pairs, device=z.device))
    
    return loss.to(z.dtype)

def segment_disperse_loss(
    video: torch.Tensor, 
    segment_size: int = 10, 
    normalize: bool = True,
    temperature: float = 1.0
) -> torch.Tensor:
    if video.ndim != 3:
        raise ValueError(f"Input must be 3D [B, T, C], but got {video.ndim}D")
    
    batch_size, time_steps, channels = video.shape
    if time_steps % segment_size != 0:
        raise ValueError(f"time_steps ({time_steps}) must be divisible by segment_size ({segment_size})")

    num_segments = time_steps // segment_size
    
    video_reshaped = video.view(batch_size, num_segments, segment_size, channels)
    
    # NOTE: this can be neural network like conv1d
    video_segmented = video_reshaped.mean(dim=2)
    
    losses = [
        _calculate_disperse_loss(
            video_segmented[:, t, :], 
            normalize=normalize,
            temperature=temperature
        ) for t in range(num_segments)]

    return torch.stack(losses).mean()


def lambda_schedule(
    step: int,
    total_steps: int,
    lam_max: float,
    warmup_pct: float = 0.05,
    ramp_pct: float = 0.20,
    decay_start: float = 0.80,
    decay_ratio: float = 0.3
) -> float:
    pct: float = step / total_steps
    if pct < warmup_pct:                  # 0–5 %: 0
        return 0.0
    elif pct < ramp_pct:                  # 5–20 %: linear 0→λmax
        return lam_max * (pct - warmup_pct) / (ramp_pct - warmup_pct)
    elif pct < decay_start:               # 20–80 %: λmax
        return lam_max
    else:                                 # 80–100 %: λmax→0.3λmax
        t: float = (pct - decay_start) / (1 - decay_start)
        return lam_max * (1 - (1 - decay_ratio) * t)