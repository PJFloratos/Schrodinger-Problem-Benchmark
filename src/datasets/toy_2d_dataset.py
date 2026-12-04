import torch
from torch.utils.data import Dataset

import numpy as np
from sklearn.datasets import make_moons, make_swiss_roll
from sklearn.preprocessing import StandardScaler

import math
from typing import Tuple, Union, Iterable, Optional


class Toy2DDataset(Dataset):
    """
    2D toy target distribution for Schrödinger-bridge / generative solvers.

    Normalization:
      1. Standardizes raw coordinates via empirical (mu_emp, sigma_emp) so
         E||x_unit||^2 / d = 1.
      2. Applies optional affine target shift/scale:
         x_out = target_mean + target_std * x_unit.

    Both steps are folded into (self.mean, self.scale) so `stats=train.stats`
    and `inverse_transform()` remain exact for any (target_mean, target_std)
    """

    def __init__(
        self,
        n_samples: int = 10000,
        dataset_type: str = "moons",
        seed: int = 0,
        normalize: Optional[bool] = None,
        stats: Optional[Tuple[Union[np.ndarray, torch.Tensor], float]] = None,
        target_mean: Optional[Iterable[float]] = None,
        target_std: Optional[float] = None,
        # gaussian_mu: Tuple[float, float] = (-5.0, 5.0),
        gaussian_mu: Tuple[float, float] = (0.0, 0.0),
        gaussian_var: float = 0.002,
    ) -> None:
        super().__init__()

        has_custom_target = target_mean is not None or target_std is not None
        if normalize is False and has_custom_target:
            raise ValueError(
                "Cannot specify `target_mean`/`target_std` when `normalize=False`."
            )
        if stats is not None and has_custom_target:
            raise ValueError(
                "Do not pass `target_mean`/`target_std` alongside `stats`; "
                "`stats` already encodes the full affine transform."
            )

        rng = np.random.default_rng(seed)
        self.dataset_type = dataset_type
        self.n_samples = n_samples

        if dataset_type == "moons":
            X, _ = make_moons(n_samples=n_samples, noise=0.05, random_state=seed)

        elif dataset_type == "swiss_roll":
            X, _ = make_swiss_roll(n_samples=n_samples, noise=0.5, random_state=seed)
            X = X[:, [0, 2]]  # drop the height axis -> 2D spiral

        elif dataset_type == "checkerboard":
            # Sample exactly n_samples: pick an allowed unit cell, then a uniform point in it
            cells = np.array(
                [(i, j) for i in range(4) for j in range(4) if (i + j) % 2 == 0]
            )
            idx = rng.integers(0, len(cells), size=n_samples)
            X = cells[idx] + rng.uniform(0.0, 1.0, size=(n_samples, 2))

        elif dataset_type == "gaussian":
            self.mu = np.asarray(gaussian_mu, dtype=np.float64)
            self.var = float(gaussian_var)
            X = self.mu + math.sqrt(self.var) * rng.standard_normal((n_samples, 2))

        elif dataset_type == "8gaussians":
            r = 2.0
            angles = np.arange(8) * (2 * np.pi / 8)
            centers = r * np.stack([np.cos(angles), np.sin(angles)], axis=1)
            idx = rng.integers(0, 8, size=n_samples)
            X = centers[idx] + 0.15 * rng.standard_normal((n_samples, 2))

        else:
            raise ValueError(f"Unknown dataset type: {dataset_type}")

        # Resolve target shift and scale (default: zero mean, unit per-dim variance)
        if target_std is not None:
            if float(target_std) <= 0.0:
                raise ValueError(f"`target_std` must be positive, got {target_std}.")
            t_std = float(target_std)
        else:
            t_std = 1.0

        if target_mean is not None:
            t_mean = torch.as_tensor(list(target_mean), dtype=torch.float32).reshape(-1)
            if t_mean.numel() != X.shape[1]:
                raise ValueError(
                    f"`target_mean` must have length {X.shape[1]}, got {t_mean.numel()}."
                )
        else:
            t_mean = torch.zeros(X.shape[1], dtype=torch.float32)

        # self.normalize = bool(normalize)
        self.normalize = (
            bool(normalize)
            if normalize is not None
            else (stats is not None or has_custom_target)
        )

        if self.normalize:
            if stats is None:
                emp_mean_np = X.mean(axis=0)
                emp_scale = float(
                    np.sqrt(((X - emp_mean_np) ** 2).sum(axis=1).mean() / X.shape[1])
                )
                emp_mean = torch.tensor(emp_mean_np, dtype=torch.float32)

                scale = emp_scale / t_std
                mean = emp_mean - scale * t_mean
            else:
                mean = torch.as_tensor(stats[0], dtype=torch.float32).reshape(-1)
                scale = float(stats[1])
        else:
            mean = torch.zeros(X.shape[1], dtype=torch.float32)
            scale = 1.0

        self.mean: torch.Tensor = mean  # 1D tensor of shape (2,)
        self.scale: float = scale  # isotropic scalar float
        self.data = (torch.tensor(X, dtype=torch.float32) - self.mean) / self.scale

    ############################################################
    # Coordinate Mapping
    ############################################################

    @property
    def stats(self) -> Tuple[torch.Tensor, float]:
        return self.mean, self.scale

    def inverse_transform(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale + self.mean.to(device=x.device, dtype=x.dtype)

    ############################################################
    # Dataset API
    ############################################################

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.data[index]

    def __len__(self) -> int:
        return self.n_samples

    def __str__(self) -> str:
        return (
            f"Toy2DDataset(type={self.dataset_type}, samples={len(self)}, "
            f"normalize={self.normalize}, scale={self.scale:.3f})"
        )
