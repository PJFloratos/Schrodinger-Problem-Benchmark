from src.models.components import (
    SinusoidalTimeEmbedding,
    FourierFeatures,
    MLPResBlock,
    EnergyMLPResBlock,
)
import torch
from torch import nn

import math


class VelocityMLP(nn.Module):
    def __init__(
        self,
        d=2,
        hidden=768,
        time_dim=128,
        model_type="sde",
        fourier_scale=0.5,
        use_fourier=True,
        num_blocks=6,
        dropout=0.1,
    ):
        super().__init__()
        self.model_type = model_type
        self.use_fourier = use_fourier and (model_type == "iam")

        # 1. Time Embedding & Encoder
        if model_type == "iam":
            self.time_embed = SinusoidalTimeEmbedding(
                dim=time_dim, scale=10.0, max_period=10.0
            )
        else:
            # self.time_embed = SinusoidalTimeEmbedding(dim=time_dim)
            self.time_embed = SinusoidalTimeEmbedding(
                dim=time_dim, scale=1000.0, max_period=10000.0
            )

        self.time_encoder = nn.Sequential(
            nn.Linear(time_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )

        # 2. Input Projection (scale Fourier frequencies by sqrt(2 / d) for high-d stability)
        if self.use_fourier:
            fourier_dim = 32
            scaled_fourier = fourier_scale * math.sqrt(2.0 / max(d, 1))
            self.fourier = FourierFeatures(
                in_features=d,
                mapping_size=fourier_dim,
                scale=scaled_fourier,
            )
            x_in_dim = d + fourier_dim * 2
        else:
            self.fourier = None
            x_in_dim = d

        self.in_proj = nn.Linear(x_in_dim, hidden)

        # 3. Residual Backbone with Per-Block Time Conditioning
        self.blocks = nn.ModuleList(
            [
                MLPResBlock(dim=hidden, time_emb_dim=hidden, dropout=dropout)
                for _ in range(num_blocks)
            ]
        )

        # 4. Output Head
        # self.out_norm = nn.LayerNorm(hidden)
        self.out_act = nn.SiLU()
        self.out_proj = nn.Linear(hidden, 1 if model_type == "iam" else d)

    def forward(self, x, t):
        x_in = torch.cat([x, self.fourier(x)], dim=-1) if self.use_fourier else x
        h = self.in_proj(x_in)
        temb = self.time_encoder(self.time_embed(t))

        for block in self.blocks:
            h = block(h, temb)

        # return self.out_proj(self.out_act(self.out_norm(h)))
        return self.out_proj(self.out_act(h))


class EnergyMLP(nn.Module):
    """Models a time-independent scalar potential: R^d -> R"""

    def __init__(
        self,
        d: int = 2,
        hidden: int = 768,
        time_dim: int = 64,  # Accepted for Pipeline kwargs compatibility; unused
        model_type: str = "ebm",
        fourier_scale: float = 0.5,
        fourier_dim: int = 64,
        use_fourier: bool = True,
        num_blocks: int = 6,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.model_type = model_type
        self.use_fourier = bool(use_fourier)

        # 1. Input Projection (concatenate raw x + scaled Fourier features for global + local resolution)
        if self.use_fourier:
            scaled_fourier = fourier_scale * math.sqrt(2.0 / max(d, 1))
            self.fourier = FourierFeatures(
                in_features=d,
                mapping_size=fourier_dim,
                scale=scaled_fourier,
            )
            x_in_dim = d + fourier_dim * 2
        else:
            self.fourier = None
            x_in_dim = d

        self.in_proj = nn.Linear(x_in_dim, hidden)

        # 2. Time-Independent Pre-Norm Residual Backbone
        res_scale = 1.0 / math.sqrt(max(num_blocks, 1))
        self.blocks = nn.ModuleList(
            [
                EnergyMLPResBlock(dim=hidden, dropout=dropout, res_scale=res_scale)
                for _ in range(num_blocks)
            ]
        )

        # 3. Scalar Potential Output Head
        self.out_act = nn.SiLU()
        self.out_proj = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor, t: torch.Tensor = None) -> torch.Tensor:
        # Accepts `t` purely for API compatibility with time-conditioned solvers/hooks
        x_in = torch.cat([x, self.fourier(x)], dim=-1) if self.use_fourier else x
        h = self.in_proj(x_in)

        for block in self.blocks:
            h = block(h)

        return self.out_proj(self.out_act(h))
