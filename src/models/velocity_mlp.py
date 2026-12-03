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
        hidden=512,
        time_dim=128,
        model_type="sde",
        fourier_scale=0.5,
        use_fourier=True,
        num_blocks=4,
        dropout=0.0,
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
            self.time_embed = SinusoidalTimeEmbedding(dim=time_dim)

        self.time_encoder = nn.Sequential(
            nn.Linear(time_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, time_dim * 2),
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
        self.out_norm = nn.LayerNorm(hidden)
        self.out_act = nn.SiLU()
        self.out_proj = nn.Linear(hidden, 1 if model_type == "iam" else d)

        # self.x_encoder = nn.Sequential(
        #     nn.Linear(x_in_dim, hidden),
        #     nn.SiLU(),
        #     nn.Linear(hidden, time_dim * 2),
        #     nn.SiLU(),
        # )

        # # 3. Decoder Network
        # self.net = nn.Sequential(
        #     nn.Linear(time_dim * 4, hidden),
        #     nn.SiLU(),
        #     nn.Linear(hidden, hidden),
        #     nn.SiLU(),
        #     nn.Linear(hidden, 1 if model_type == "iam" else d),
        # )

    # def forward(self, x, t):
    #     x_in = torch.cat([x, self.fourier(x)], dim=-1) if self.use_fourier else x
    #     xemb = self.x_encoder(x_in)
    #
    #     t_emb = self.time_embed(t)
    #     temb = self.time_encoder(t_emb)
    #
    #     h = torch.cat([xemb, temb], dim=-1)
    #     out = self.net(h)
    #
    #     return out
    def forward(self, x, t):
        x_in = torch.cat([x, self.fourier(x)], dim=-1) if self.use_fourier else x
        h = self.in_proj(x_in)
        temb = self.time_encoder(self.time_embed(t))

        for block in self.blocks:
            h = block(h, temb)

        return self.out_proj(self.out_act(self.out_norm(h)))


class EnergyMLP(nn.Module):
    """Models a time-independent scalar potential: R^d -> R"""

    def __init__(self, d=2, hidden=128, time_dim=64, model_type="ebm"):
        super().__init__()
        self.model_type = model_type

        if model_type == "ebm":
            fourier_dim = 64
            # We scale the frequencies up slightly so it can catch the thin gap between spiral arms
            self.fourier = FourierFeatures(
                in_features=d,
                mapping_size=fourier_dim,
                scale=0.5,
                # scale=0.3,
            )
            _dim = fourier_dim * 2
        else:
            _dim = d

        # 1. Spatial Encoder (Identical geometry to VelocityMLP for fair comparison)
        self.x_encoder = nn.Sequential(
            nn.Linear(_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )

        # 2. Scalar Potential Decoder
        self.net = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),  # Scalar output
        )

    def forward(self, x, t=None):
        # Accepts 't' purely for API compatibility with solvers, but ignores it
        if self.model_type == "ebm":
            features = self.fourier(x)
            return self.net(self.x_encoder(features))

        return self.net(self.x_encoder(x))
