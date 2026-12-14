import torch
import torch.nn as nn
# import torch.nn.functional as F
import torch.func as func
# import numpy as np
import math
from typing import Callable, Tuple, Optional
from functools import partial

class TimeStepSampler:
    def __init__(
        self, 
        noise_dist: str = "logit_normal",
        p_mean: float = -0.4, 
        p_std: float = 1.0,
        data_proportion: float = 1.0,
    ):
        self.noise_dist = noise_dist
        self.p_mean = p_mean
        self.p_std = p_std
        self.data_proportion = data_proportion
        if not (0.0 <= data_proportion <= 1.0):
            raise ValueError("data_proportion must be in [0, 1]")

        self._dist_map: dict[str, Callable[[int], torch.Tensor]] = {
            "logit_normal": self._logit_normal_dist,
            "uniform": self._uniform_dist,
        }
        if self.noise_dist not in self._dist_map:
            raise ValueError(f"Unknown noise distribution: {self.noise_dist}")
        
    def _logit_normal_dist(
        self, bz: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        eps = torch.randn((bz, 1), device=device, dtype=dtype)
        logit = eps * self.p_std + self.p_mean
        return torch.sigmoid(logit)

    def _uniform_dist(
        self, bz: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        return torch.rand((bz, 1), device=device, dtype=dtype)

    def sample_tr(
        self, 
        batch_size: int,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        batch_size : int
        device : str or torch.device, optional
        dtype : torch.dtype, optional

        Returns
        -------
        t, r : torch.Tensor shape (B, 1)
        """
        
        device = torch.device(device)
        dist_fn = self._dist_map[self.noise_dist]
        
        t = dist_fn(batch_size, device=device, dtype=dtype)
        r = dist_fn(batch_size, device=device, dtype=dtype)
        
        t, r = torch.maximum(t, r), torch.minimum(t, r)
        n_same = int(batch_size * self.data_proportion)
        if n_same > 0:
            same_mask = torch.arange(batch_size, device=device) < n_same
            same_mask = same_mask.reshape(batch_size, 1)
            r = torch.where(same_mask, t, r)
        return t, r

class MeanFlowLoss(nn.Module):
    """MeanFlow Loss for MAR"""
    def __init__(
        self, 
        target_channels: int, 
        z_channels: int, 
        num_res_blocks: int, 
        model_channels: int, 
        seq_len_per_frame: int = 1, 
        P_mean: float = -0.4, 
        P_std: float = 1.0,
        mf_loss_c: float = 1e-3, 
        mf_loss_p: float = 0.5, 
        data_proportion: float = 0.25,
        noise_dist: str = "logit_normal",
        label_drop_prob: float = 0.0,
        initializer_range: float = 0.02,
        label_balance: float = 0.5,
        condition_merge: bool = False,
        head_dropout_p: float = 0.1,
    ):
        super(MeanFlowLoss, self).__init__()
        self.in_channels = target_channels
        
        self.time_sampler = TimeStepSampler(
            noise_dist=noise_dist,
            p_mean=P_mean,
            p_std=P_std,
            data_proportion=data_proportion
        )


        self.loss_c = mf_loss_c
        self.loss_p = mf_loss_p
        
        self.diffusion_head = MeanFlowHead(
            in_channels=target_channels,
            model_channels=model_channels,
            out_channels=target_channels,
            z_channels=z_channels,
            seq_len_per_frame=seq_len_per_frame,
            num_res_blocks=num_res_blocks,
            # sigma_data=sigma_data,
            label_drop_prob=label_drop_prob,
            initializer_range=initializer_range,
            label_balance=label_balance,
            # naive_mar_mlp=naive_mar_mlp,
            condition_merge=condition_merge,
            head_dropout_p=head_dropout_p,
        )
        
    # TODO implement CFG stuff if needed

    def forward(self, target: torch.Tensor, z: torch.Tensor):
        # MeanFlow
        cond = z # condition
        
        t, r = self.time_sampler.sample_tr(
            batch_size=target.shape[0],
            device=target.device,
            dtype=target.dtype
        ) 
        
        noise = torch.randn_like(target) # \epsilon
        
        z_t = (torch.ones_like(t) - t) * target + t * noise 
        velocity = noise - target
        
        # for JVP
        # u = model(z_t, t, r, cond=c)
        model_partial = partial(self.diffusion_head, cond=cond)
        jvp_args = (
            lambda z_t, t, r: model_partial(z_t, t, r),
            (z_t, t, r),
            (velocity, torch.ones_like(t), torch.zeros_like(r)),
        )
        
        ### MeanFlow loss
        net_pred, dudt = func.jvp(*jvp_args)
        u_tgt = velocity - torch.clamp(t - r, min=0.0, max=1.0) * dudt
        error = net_pred - u_tgt.detach()
        
        # Adaptive weighting
        sq_err = (error ** 2).sum(dim=-1, keepdim=True)  # sum over channels
        adp_wt = (sq_err + self.loss_c) ** self.loss_p
        loss = (sq_err / adp_wt.detach()).mean()
        
        # Velocity loss, monitoring only
        v_loss = (net_pred - velocity) ** 2
        v_loss = v_loss.sum(dim=-1, keepdim=True)  
        v_loss = v_loss.detach().mean()

        return loss, v_loss, torch.zeros_like(loss) # adjust to edm2 loss. mainloss, velocity, dummy loss

    def sample(
        self, 
        z: torch.Tensor,
        temperature: float = 1.0,
        cfg: float = 1.0, 
        device: torch.device = 'cuda',
        net_autoguidance: nn.Module = None,
        mid_t: Optional[torch.Tensor] = None,
        num_steps: int = 20, 
        sigma_min: float = 0.002, 
        sigma_max: float = 80, 
        rho: float = 7, 
        S_churn: int = 0,
        S_min: int = 0, 
        S_max: float = float('inf'), 
        S_noise: int = 1, 
    ) -> torch.Tensor:
        dtype = z.dtype
        noise = torch.randn(z.shape[0], self.in_channels, dtype=dtype).to(device)
        # mid_t = [1.0, 0.75, 0.5, 0.25] # 1.0 -> 0.75 -> 0.5 -> 0.25
        mid_t = [1.0, 0.6, 0.3, 0.1] # 1.0 -> 0.75 -> 0.5 -> 0.25
        t_steps = torch.tensor(list(mid_t), dtype=dtype, device=device)
        
        t_steps = torch.cat([t_steps, torch.zeros_like(t_steps[:1])]).to(dtype)
    
        x_next = noise.to(dtype) * t_steps[0]
        for i, (t, r) in enumerate(zip(t_steps[:-1], t_steps[1:])):
            x_next = x_next - (t - r) * self.diffusion_head.inference(x_next, sigma_t=t, sigma_r=r, cond=z)
        return x_next

class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element. These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size).to(dtype=t.dtype)
        t_emb = self.mlp(t_freq)
        return t_emb


def mp_sum(a: torch.Tensor, b: torch.Tensor, t: float = 0.5) -> torch.Tensor:
    """
    Magnitude-preserving sum of two tensors (Equation 88).
    Performs a linear interpolation (lerp) between a and b with factor t,
    and then divides by sqrt((1-t)^2 + t^2).
    """
    denom = math.sqrt((1 - t) ** 2 + t ** 2)
    return a.lerp(b, t) / denom

def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class ResBlockv2(nn.Module):
    """
    A residual block that can optionally change the number of channels.
    :param channels: the number of input channels.
    """

    def __init__(
        self,
        channels: int,
        head_dropout_p: float = 0.0,
        adaDN: bool = False
    ):
        super().__init__()
        self.channels = channels

        self.in_rms = nn.RMSNorm(channels, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels, bias=True),
            nn.SiLU(),
            nn.Dropout(head_dropout_p),
            nn.Linear(channels, channels, bias=True),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(channels, 3 * channels, bias=True)
        )
        self.pixel_norm = PixelNorm() if adaDN else None

    def forward(self, x, y):
        shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(y).chunk(3, dim=-1)
        if self.pixel_norm is not None:
            shift_mlp = self.pixel_norm(shift_mlp)
            scale_mlp = self.pixel_norm(scale_mlp)
        h = modulate(self.in_rms(x), shift_mlp, scale_mlp)
        h = self.mlp(h)
        return x + gate_mlp * h

class PixelNorm(nn.Module):
    def __init__(self, eps: float = 1e-8):
        """Normalize each feature vector (pixel) by its L2 norm across channels."""
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # normalize over channels
        mean_sq = x.pow(2).mean(dim=-1, keepdim=True)
        x_norm = x * torch.rsqrt(mean_sq + self.eps)
        return x_norm

class FinalLayerv2(nn.Module):
    """
    Final projection layer with optional adaptive double nomalization (from TrigFlow).
    - Applies non-affine LayerNorm
    - Computes scale & shift via a small MLP (SiLU + Linear)
    - Optionally PixelNorms the modulation vectors for stability
    - Applies modulation and a final linear map
    """
    def __init__(self, model_channels: int, out_channels: int, adaDN: bool = False, head_dropout_p: float = 0.0):
        super().__init__()
        self.norm_final = nn.RMSNorm(model_channels, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(model_channels, out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(model_channels, 2 * model_channels, bias=True)
        )
        self.pixel_norm = PixelNorm() if adaDN else None
        self.dropout = nn.Dropout(head_dropout_p) 
    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        if self.pixel_norm is not None:
            shift = self.pixel_norm(shift)
            scale = self.pixel_norm(scale)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.dropout(x)
        return self.linear(x)

class MeanFlowHead(nn.Module):
    def __init__(
        self,
        in_channels: int,
        model_channels: int,
        out_channels: int,
        z_channels: int,
        num_res_blocks: int,
        seq_len_per_frame: int = 1,
        # logvar_channels: int = 128,
        # sigma_data: float = 0.5,
        label_drop_prob: float = 0.0,
        initializer_range: float = 0.02,
        label_balance: float = 0.5,
        # naive_mar_mlp: bool = False,
        condition_merge: bool = False,
        head_dropout_p: float = 0.0,
    ):
        super().__init__()
        assert seq_len_per_frame == 1, "Only seq_len_per_frame=1 is supported at this point."
        
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.initializer_range = initializer_range

        self.label_drop_prob = label_drop_prob
        if label_drop_prob > 0:
            self.fake_latent = nn.Parameter(torch.zeros(1, model_channels))

        self.input_proj = nn.Sequential(
            nn.Linear(in_channels, model_channels),
            nn.Dropout(head_dropout_p)
        )
        res_blocks = []
        for i in range(num_res_blocks):
            res_blocks.append(ResBlockv2(
                model_channels,
                head_dropout_p,
                adaDN=False
            ))
        self.res_blocks = nn.ModuleList(res_blocks)
        self.final_layer = FinalLayerv2(
            model_channels, 
            out_channels, 
            adaDN=False, 
            head_dropout_p=head_dropout_p
        )
        
        self.time_embed_t = TimestepEmbedder(model_channels)
        self.time_embed_r = TimestepEmbedder(model_channels)
        if not condition_merge:
            self.cond_embed = nn.Linear(z_channels, model_channels)
        else:
            self.cond_embed = nn.Sequential(
                nn.Linear(z_channels, model_channels),
                nn.SiLU(),
                nn.Linear(model_channels, model_channels),
            )
        self.label_balance = label_balance
        self.initialize_weights()

    def initialize_weights(self):
        def _init_linear(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        self.input_proj.apply(_init_linear)
        self.cond_embed.apply(_init_linear)
        self.time_embed_t.mlp.apply(_init_linear)
        self.time_embed_r.mlp.apply(_init_linear)
        for block in self.res_blocks:
            block.apply(_init_linear)
            nn.init.zeros_(block.adaLN_modulation[-1].weight)
            nn.init.zeros_(block.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].bias)
        self.final_layer.linear.apply(_init_linear)
        
    def forward(self, x: torch.Tensor, sigma_t: torch.Tensor, sigma_r: torch.Tensor, cond: torch.Tensor):
        sigma_t = sigma_t.reshape(-1, 1) # [(bsz x seq), 1]
        sigma_r = sigma_r.reshape(-1, 1) # [(bsz x seq), 1]
        c_noise_t = sigma_t.flatten()  # [(bsz x seq)]
        c_noise_r = sigma_r.flatten() # [(bsz x seq)]

        t = self.time_embed_t(c_noise_t)
        r = self.time_embed_r(c_noise_r)
        
        time_cond = t + r

        cond = self.cond_embed(cond)
        if self.training and self.label_drop_prob > 0:
            drop_latent_mask = torch.rand(cond.shape[0], dtype=cond.dtype, device=cond.device) < self.label_drop_prob
            drop_latent_mask = drop_latent_mask.unsqueeze(-1)
            cond = drop_latent_mask * self.fake_latent.to(cond.dtype) + (~drop_latent_mask) * cond
        y = mp_sum(time_cond, cond, t=self.label_balance)

        x_in = x
        x_in = self.input_proj(x_in)  # [(bsz x seq), model_channels]
        for block in self.res_blocks:
            x_in = block(x_in, y)
            
        F_x = self.final_layer(x_in, y)
        return F_x
    
    
    def inference(self, x: torch.Tensor, sigma_t: torch.Tensor, sigma_r: torch.Tensor, cond: torch.Tensor):
        """
        Apply the model to an input batch.
        :param x: [(bsz x seq), latent_dim] Tensor of inputs.
        :param t: a 1-D batch of timesteps.
        :param cond: conditioning from AR transformer. [(bsz x seq), latent_dim]
        :param cond_2: conditioning from AR transformer. [(bsz x seq), latent_dim]
        :return: [(bsz x seq), latent_dim] Tensor of outputs.
        """
        
        x_in = x
        # conditioning part     
        sigma_t = sigma_t.reshape(-1, 1) # [(bsz x seq), 1]
        sigma_r = sigma_r.reshape(-1, 1) # [(bsz x seq), 1]
        c_noise_t = sigma_t.flatten()  # [(bsz x seq)]
        c_noise_r = sigma_r.flatten()
        
        t = self.time_embed_t(c_noise_t)
        r = self.time_embed_r(c_noise_r)
        
        time_cond = t + r
        cond = cond.view(x.size(0), -1)
        cond = self.cond_embed(cond)
        y = mp_sum(time_cond, cond, t=self.label_balance)
        
        ### network part
        x_in = self.input_proj(x_in)  # [(bsz x seq), model_channels]
        for block in self.res_blocks:
            x_in = block(x_in, y)
        F_x = self.final_layer(x_in, y)
        
        return F_x