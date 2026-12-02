from src.models.components import SinusoidalTimeEmbedding, ResBlock, EnergyResBlock

import torch
import torch.nn as nn

from typing import Optional


class SimpleUNet(nn.Module):
    """Time-conditioned U-Net for image drift/velocity fields (and scalar IAM heads)"""

    def __init__(
        self,
        channels: int = 1,
        image_size: int = 28,
        base: int = 64,
        time_dim: int = 256,
        model_type: str = "sde",
    ):
        super().__init__()

        assert image_size % 4 == 0, "image_size must be divisible by 4"

        self.model_type = model_type
        self.channels = channels
        self.image_size = image_size

        # 1. Time Embedding & Encoder (matches VelocityMLP conventions)
        if model_type == "iam":
            time_embed = SinusoidalTimeEmbedding(
                dim=time_dim, scale=10.0, max_period=10.0
            )
        else:
            time_embed = SinusoidalTimeEmbedding(dim=time_dim)

        self.time_mlp = nn.Sequential(
            time_embed,
            nn.Linear(time_dim, time_dim * 2),
            nn.SiLU(),
            nn.Linear(time_dim * 2, time_dim),
        )

        # 2. Encoder / Decoder Blocks
        c1, c2 = base * 2, base * 4
        self.conv0 = nn.Conv2d(channels, base, 3, padding=1)
        self.down1 = ResBlock(base, c1, time_dim)
        self.down2 = ResBlock(c1, c2, time_dim)

        if model_type == "iam":
            self.iam_head = nn.Sequential(
                nn.GroupNorm(8, c2),
                nn.SiLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(c2, 1),
            )
            nn.init.zeros_(self.iam_head[-1].weight)
            nn.init.zeros_(self.iam_head[-1].bias)

        else:
            self.up1 = ResBlock(c2, c1, time_dim, up=True)
            self.up2 = ResBlock(c1 * 2, base, time_dim, up=True)

            self.out_norm = nn.GroupNorm(8, base * 2)
            self.out_act = nn.SiLU()
            self.out = nn.Conv2d(base * 2, channels, 3, padding=1)

            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        is_flat = x.ndim == 2
        if is_flat:
            x = x.view(x.shape[0], self.channels, self.image_size, self.image_size)

        t_emb = self.time_mlp(t)

        x0 = self.conv0(x)
        x1 = self.down1(x0, t_emb)
        x2 = self.down2(x1, t_emb)

        if self.model_type == "iam":
            return self.iam_head(x2)

        h = self.up1(x2, t_emb)
        h = self.up2(torch.cat([h, x1], dim=1), t_emb)
        out = self.out(self.out_act(self.out_norm(torch.cat([h, x0], dim=1))))

        return out.flatten(1) if is_flat else out


class EnergyUNet(nn.Module):
    """Scalar potential R^{C x H x W} -> R built as a U-Net (mirrors EnergyMLP)."""

    def __init__(
        channels: int = 1,
        image_size: int = 28,
        base: int = 32,
        reduce: str = "sum",
        model_type: str = "ebm",
    ):
        super().__init__()

        assert image_size % 4 == 0, "image_size must be divisible by 4"
        assert reduce in ("sum", "mean")

        self.model_type = model_type
        self.channels = channels
        self.image_size = image_size
        self.reduce = reduce

        c1, c2 = base * 2, base * 4
        self.conv0 = nn.Conv2d(channels, base, 3, padding=1)
        self.down1 = EnergyResBlock(base, c1, "down")
        self.down2 = EnergyResBlock(c1, c2, "down")
        self.mid = EnergyResBlock(c2, c2)
        self.up1 = EnergyResBlock(c2, c1, "up")
        self.up2 = EnergyResBlock(c1 * 2, base, "up")

        self.out_norm = nn.GroupNorm(8, base * 2)
        self.out_act = nn.SiLU()
        self.out = nn.Conv2d(base * 2, 1, 3, padding=1)

        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, t=None):
        # `t` is accepted for API compatibility with solvers and ignored.
        if x.ndim == 2:
            x = x.view(x.shape[0], self.channels, self.image_size, self.image_size)

        x0 = self.conv0(x)
        x1 = self.down1(x0)
        x2 = self.mid(self.down2(x1))

        h = self.up1(x2)
        h = self.up2(torch.cat([h, x1], dim=1))
        e = self.out(self.out_act(self.out_norm(torch.cat([h, x0], dim=1))))

        # Reduce in fp32 so AMP doesn't overflow when summing H*W values.
        e = e.float().flatten(1)
        return (
            e.sum(1, keepdim=True) if self.reduce == "sum" else e.mean(1, keepdim=True)
        )
