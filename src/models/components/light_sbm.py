from src.dynamics.references import ReferenceProcess, TimeLike
from src.dynamics.utils import randn_like_with_gen

import torch
import torch.nn as nn
from torch.utils.data import Dataset

import math
from typing import Optional


class LightSBM(nn.Module):
    """
    Generalized Light Schrodinger Bridge Matching (LightSB-M) parameterization
    for affine linear SDE reference processes:
        dX_t = (alpha(t) X_t + beta(t)) dt + sigma(t) dW_t

    Parameterizes the adjusted terminal potential v_theta(x_1) as a K-component
    Gaussian mixture with covariances V_{01} S_k, yielding closed-form analytical
    control drift u_theta(t, x) and exact one-step conditional sampling pi_theta(x_1 | x_0).
    """

    def __init__(
        self,
        dim: int,
        reference: ReferenceProcess,
        n_potentials: int = 50,
        model_type: str = "lightsbm",
        S_diagonal_init: float = 0.1,
        max_S_scale: Optional[float] = None,
        eps_t: float = 1e-5,
    ):
        super().__init__()
        self.model_type = model_type
        self.reference = reference
        self.dim = int(dim)
        self.n_potentials = int(n_potentials)
        self.eps_t = float(eps_t)
        self.max_log_S = (
            math.log(float(max_S_scale)) if max_S_scale is not None else None
        )

        # 1. Mixture weights (a_k): parameterized in log-space
        self.log_alpha = nn.Parameter(
            torch.log(torch.ones(n_potentials) / n_potentials)
        )

        # 2. Component means (r_k)
        self.r = nn.Parameter(torch.randn(n_potentials, self.dim))

        # 3. Diagonal covariance scales (S_k): parameterized in log-space
        self.S_log_diagonal_matrix = nn.Parameter(
            torch.log(S_diagonal_init * torch.ones(n_potentials, self.dim))
        )

    @staticmethod
    def _to_1d(val: TimeLike, batch_size: int, device: torch.device) -> torch.Tensor:
        """Normalizes a scalar or 0D/1D tensor into a (B,) float32 tensor."""
        if not isinstance(val, torch.Tensor):
            return torch.full(
                (batch_size,), float(val), device=device, dtype=torch.float32
            )
        val = val.to(device=device, dtype=torch.float32)
        if val.ndim == 0:
            return val.expand(batch_size)
        return val.reshape(batch_size)

    def _S_log_diag(self) -> torch.Tensor:
        s_log = self.S_log_diagonal_matrix.float()
        if self.max_log_S is not None:
            s_log = s_log.clamp(max=self.max_log_S)
        return s_log

    def init_from_dataset(
        self,
        dataset: Dataset,
        gen: Optional[torch.Generator] = None,
    ) -> None:
        """Initializes mixture component means r_k from target dataset samples."""
        n = len(dataset)
        if n < self.n_potentials:
            raise ValueError(
                f"Dataset has {n} samples, fewer than n_potentials={self.n_potentials}."
            )

        if gen is None:
            indices = range(self.n_potentials)
        else:
            indices = torch.randperm(n, generator=gen)[: self.n_potentials].tolist()

        samples = []
        for idx in indices:
            item = dataset[idx]
            x = item[0] if isinstance(item, (list, tuple)) else item
            samples.append(x.detach().reshape(-1))

        init_samples = torch.stack(samples, dim=0).to(
            device=self.r.device, dtype=self.r.dtype
        )
        self.r.data.copy_(init_samples)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Computes the exact analytical Doob h-transform control drift u_theta(t, x):
            u_theta(t, x) = (sigma_t^2 A_{t1} / V_{t1}) * (
                -mu_{t1}(x) + sum_k Omega_k(t, x) (A_k^t)^{-1} h_k(t, x)
            )
        """
        orig_shape = x.shape
        orig_dtype = x.dtype
        B = orig_shape[0]
        device = x.device

        # Clamp t away from 1.0 to keep V_{t1} strictly positive
        t_1d = (
            t.reshape(-1)
            .to(device=device, dtype=torch.float32)
            .clamp(0.0, 1.0 - self.eps_t)
        )
        if t_1d.numel() == 1 and B > 1:
            t_1d = t_1d.expand(B)

        # 1. Reference transition primitives in float32 for numerical stability
        v01 = self._to_1d(self.reference.V(0.0, 1.0), B, device).clamp_min(1e-12)
        v0t = self._to_1d(self.reference.V(0.0, t_1d), B, device).clamp_min(0.0)
        v_t1 = self._to_1d(self.reference.V(t_1d, 1.0), B, device).clamp_min(1e-12)
        a_t1 = self._to_1d(self.reference.A(t_1d, 1.0), B, device)
        sigma_sq_t = self._to_1d(self.reference.sigma_sq(t_1d), B, device)

        # Forward transition mean mu_{t1}(x) = A_{t1} x + B_{t1}, flattened to (B, D)
        mu_t1 = self.reference.mu(x.float(), t_1d, 1.0).reshape(B, self.dim)

        # 2. Mixture parameters in float32
        S_diag = torch.exp(self.S_log_diagonal_matrix.float())  # (K, D)
        S_inv = 1.0 / S_diag  # (K, D)
        r = self.r.float()  # (K, D)
        log_alpha = self.log_alpha.float()  # (K,)
        S_log_det = self.S_log_diagonal_matrix.float().sum(dim=-1)  # (K,)

        # 3. Precision matrix A_k^t = ((A_{t1}^2 V_{0t}) / (V_{01} V_{t1})) I + (1 / V_{01}) S_k^{-1}
        # Cancellation-free form of (1 / V_{t1} - 1 / V_{01})
        precision_shift = (a_t1.pow(2) * v0t) / (v01 * v_t1)  # (B,)
        A_diag = precision_shift[:, None, None] + (
            S_inv[None, :, :] / v01[:, None, None]
        )  # (B, K, D)
        A_log_det = torch.log(A_diag).sum(dim=-1)  # (B, K)
        A_inv = 1.0 / A_diag  # (B, K, D)

        # 4. Shifted vector h_k(t, x) = mu_{t1}(x) / V_{t1} + S_k^{-1} r_k / V_{01}
        h = (mu_t1 / v_t1[:, None])[:, None, :] + (
            (r * S_inv)[None, :, :] / v01[:, None, None]
        )  # (B, K, D)

        # 5. Log-weights and softmax responsibilities Omega_k(t, x)
        r_S_inv_r = (r * S_inv * r).sum(dim=-1)[None, :] / v01[:, None]  # (B, K)
        h_A_inv_h = (h * A_inv * h).sum(dim=-1)  # (B, K)

        exp_arg = (
            log_alpha[None, :]
            - 0.5 * S_log_det[None, :]
            - 0.5 * A_log_det
            - 0.5 * r_S_inv_r
            + 0.5 * h_A_inv_h
        )  # (B, K)
        omega = torch.softmax(exp_arg, dim=-1)  # (B, K)

        # 6. Analytical control drift u_theta(t, x)
        weighted_mean = torch.sum(omega.unsqueeze(-1) * (A_inv * h), dim=1)  # (B, D)
        drift_scale = (sigma_sq_t * a_t1 / v_t1)[:, None]  # (B, 1)
        u_theta = drift_scale * (-mu_t1 + weighted_mean)  # (B, D)

        return u_theta.reshape(orig_shape).to(dtype=orig_dtype)

    @torch.no_grad()
    def sample_x1(
        self,
        x0: torch.Tensor,
        gen: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """
        Samples exact terminal points x_1 ~ pi_theta(x_1 | x_0) in closed form
        without SDE discretization:
            pi_theta(x_1 | x_0) = sum_k Omega_k(x_0) N(r_k + S_k mu_{01}(x_0), V_{01} S_k)
        """
        orig_shape = x0.shape
        orig_dtype = x0.dtype
        B = orig_shape[0]
        device = x0.device

        v01 = self._to_1d(self.reference.V(0.0, 1.0), B, device).clamp_min(
            1e-12
        )  # (B,)
        mu_01 = self.reference.mu(x0.float(), 0.0, 1.0).reshape(B, self.dim)  # (B, D)

        S_diag = torch.exp(self.S_log_diagonal_matrix.float())  # (K, D)
        r = self.r.float()  # (K, D)
        log_alpha = self.log_alpha.float()  # (K,)

        # 1. State-dependent log mixture weights:
        #    log a_k + (mu_{01}(x_0)^T S_k mu_{01}(x_0) + 2 r_k^T mu_{01}(x_0)) / (2 V_{01})
        mu_S_mu = (mu_01[:, None, :] * S_diag[None, :, :] * mu_01[:, None, :]).sum(
            dim=-1
        )  # (B, K)
        mu_r = (mu_01[:, None, :] * r[None, :, :]).sum(dim=-1)  # (B, K)
        log_tilde_alpha = (mu_S_mu + 2.0 * mu_r) / (2.0 * v01[:, None]) + log_alpha[
            None, :
        ]  # (B, K)

        # 2. Sample mixture component per batch element
        probs = torch.softmax(log_tilde_alpha, dim=-1)  # (B, K)
        if gen is not None and gen.device != probs.device:
            mix_idx = (
                torch.multinomial(probs.to(gen.device), 1, generator=gen)
                .to(device=device)
                .squeeze(-1)
            )
        else:
            mix_idx = torch.multinomial(probs, 1, generator=gen).squeeze(-1)  # (B,)

        # 3. Sample from chosen conditional Gaussian N(r_k + S_k mu_{01}(x_0), V_{01} S_k)
        S_chosen = S_diag[mix_idx]  # (B, D)
        r_chosen = r[mix_idx]  # (B, D)

        mean_chosen = r_chosen + S_chosen * mu_01  # (B, D)
        noise = randn_like_with_gen(mean_chosen, gen=gen)
        x1 = mean_chosen + torch.sqrt(v01[:, None] * S_chosen) * noise

        return x1.reshape(orig_shape).to(dtype=orig_dtype)
