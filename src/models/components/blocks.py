import torch
import torch.nn as nn

import math


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim, up=False):
        super().__init__()
        self.time_mlp = nn.Linear(time_emb_dim, out_ch)

        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)

        if up:
            self.transform = nn.ConvTranspose2d(out_ch, out_ch, 4, 2, 1)
        else:
            self.transform = nn.Conv2d(out_ch, out_ch, 4, 2, 1)

        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)

        self.norm1 = nn.GroupNorm(8, in_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.act = nn.SiLU()

        self.shortcut = (
            nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        )

    def forward(self, x, t):
        # First layer
        h = self.conv1(self.act(self.norm1(x)))

        # Add time embedding
        time_emb = self.act(self.time_mlp(t))
        time_emb = time_emb[(...,) + (None,) * 2]
        h = h + time_emb

        # Second layer
        h = self.conv2(self.act(self.norm2(h)))

        # Residual connection + spatial transform
        return self.transform(h + self.shortcut(x))


class MLPResBlock(nn.Module):
    """1D counterpart to ResBlock: pre-norm residual MLP block with per-block time injection."""

    def __init__(self, dim: int, time_emb_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        # self.time_mlp = nn.Linear(time_emb_dim, dim)
        self.time_mlp = nn.Linear(time_emb_dim, dim * 2)
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.fc2 = nn.Linear(dim, dim)
        self.act = nn.SiLU()

        # Zero-init output projection so blocks start as identity mappings
        # nn.init.zeros_(self.fc2.weight)
        nn.init.normal_(self.fc2.weight, std=1e-3)
        nn.init.zeros_(self.fc2.bias)

    # def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
    #     h = self.fc1(self.act(self.norm1(x)))
    #     h = h + self.act(self.time_mlp(t_emb))
    #     h = self.fc2(self.dropout(self.act(self.norm2(h))))
    #     return x + h
    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.fc1(self.act(self.norm1(x)))
        scale, shift = self.time_mlp(self.act(t_emb)).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + scale) + shift
        h = self.fc2(self.dropout(self.act(h)))
        return x + h


class EnergyResBlock(nn.Module):
    """Time-independent residual block (ResBlock without the time embedding)."""

    def __init__(self, in_ch, out_ch, resample=None):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.act = nn.SiLU()
        self.shortcut = (
            nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        )
        if resample == "down":
            self.resample = nn.Conv2d(out_ch, out_ch, 4, 2, 1)
        elif resample == "up":
            self.resample = nn.ConvTranspose2d(out_ch, out_ch, 4, 2, 1)
        else:
            self.resample = nn.Identity()

    def forward(self, x):
        h = self.conv1(self.act(self.norm1(x)))
        h = self.conv2(self.act(self.norm2(h)))
        return self.resample(h + self.shortcut(x))


class EnergyMLPResBlock(nn.Module):
    """1D time-independent residual MLP block without normalization (preserves global energy slope)."""

    def __init__(self, dim: int, dropout: float = 0.0, res_scale: float = 0.5):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.fc2 = nn.Linear(dim, dim)
        self.res_scale = float(res_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc2(self.dropout(self.act(self.fc1(x))))
        return x + self.res_scale * h


class FourierFeatures(nn.Module):
    """
    Projects low-dimensional coordinates into a high-dimensional
    frequency space to overcome neural network spectral bias.
    """

    def __init__(self, in_features=2, mapping_size=64, scale=1.0):
        super().__init__()
        # A static random projection matrix (Gaussian)
        B = torch.randn((in_features, mapping_size)) * scale
        # Register as buffer so it moves to device with the model but isn't updated by the optimizer
        self.register_buffer("B", B)

    def forward(self, x):
        # Project and multiply by 2*pi
        projected = x @ self.B * 2.0 * math.pi
        # Return concatenated sines and cosines
        return torch.cat([torch.sin(projected), torch.cos(projected)], dim=-1)
