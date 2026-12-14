from src.dynamics.base_dynamics import BaseDynamics
from src.dynamics.references import ReferenceProcess
from src.dynamics.utils import (
    euler_maruyama_step,
    fill_normal_,
    sin2_time_grid,
    uniform_time_grid,
)

import torch
from torch import nn

from typing import Any, Optional, Tuple


class IMFDynamics(BaseDynamics):
    """
    Diffusion Schrodinger Bridge Matching (DSBM / IMF) dynamics parameterized
    by a general affine linear `ReferenceProcess`:
        dX_t = (alpha(t) X_t + beta(t)) dt + sigma(t) dW_t.

    Both forward control u_theta(t, x) and backward control u_phi(t, x) are
    indexed by physical time t in [0, 1].
    """

    name: str = "imf"

    def __init__(
        self,
        reference: ReferenceProcess,
        steps: int = 100,
        t_end: float = 1.0,
        eps: float = 1e-4,
        schedule: str = "uniform",
    ) -> None:
        super().__init__(reference=reference, steps=steps, t_end=t_end)
        if not (0.0 < eps < 0.5):
            raise ValueError(f"eps must be in (0, 0.5), got {eps}")
        if schedule not in ("uniform", "sin2"):
            raise ValueError(f"schedule must be 'uniform' or 'sin2', got {schedule!r}")

        self.eps = float(eps)
        self.schedule = schedule

    # ------------------------------------------------------------------
    # Bridge Interpolation, Targets & Loss Weights
    # ------------------------------------------------------------------

    def get_interpolant_and_target(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        t: torch.Tensor,
        gen: Optional[torch.Generator] = None,
        direction: str = "b",
        memory_format: torch.memory_format = torch.contiguous_format,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Draws bridge state x_t ~ R_{t|01}(. | x0, x1) and computes the exact
        reparameterized regression target and variance-normalized loss weight:
            weight_b(t) = (1 / sigma^2(t)) * [1 + sigma^4(t) V_{t1} / (V_{0t} V_{01})]^{-1}
            weight_f(t) = (1 / sigma^2(t)) * [1 + sigma^4(t) A_{t1}^4 V_{0t} / (V_{t1} V_{01})]^{-1}
        """
        if direction not in ("f", "b"):
            raise ValueError(f"direction must be 'f' or 'b', got {direction!r}")

        B = x0.shape[0]
        t_col = t.view(B, 1).to(device=x0.device, dtype=x0.dtype)

        x_t, eps = self.reference.sample_bridge(
            x0=x0,
            x1=x1,
            t=t_col,
            gen=gen,
            memory_format=memory_format,
            return_noise=True,
        )

        # # Broadcast reference transition primitives to (B, 1, ..., 1)
        sigma_sq_t = self.reference._time(
            self.reference.sigma_sq(t_col), x0, min_val=1e-12
        )
        a_t1 = self.reference._time(self.reference.A(t_col, 1.0), x0)
        v01 = self.reference._time(self.reference.V(0.0, 1.0), x0, min_val=1e-12)
        v0t = self.reference._time(self.reference.V(0.0, t_col), x0, min_val=1e-12)
        vt1 = self.reference._time(self.reference.V(t_col, 1.0), x0, min_val=1e-12)

        mu01 = self.reference.mu(x0, 0.0, 1.0)
        signal = (sigma_sq_t * a_t1 / v01) * (x1 - mu01)

        if direction == "f":
            noise_scale = sigma_sq_t * (a_t1**2) * torch.sqrt(v0t / (vt1 * v01))
            target_u = signal - noise_scale * eps
            snr_inv = (sigma_sq_t**2) * (a_t1**4) * v0t / (vt1 * v01)
        else:
            noise_scale = sigma_sq_t * torch.sqrt(vt1 / (v0t * v01))
            target_u = -signal - noise_scale * eps
            snr_inv = (sigma_sq_t**2) * vt1 / (v0t * v01)

        weight = 1.0 / (sigma_sq_t * (1.0 + snr_inv))
        return x_t, target_u, weight

    def compute_loss(
        self,
        model: nn.Module,
        x0: torch.Tensor,
        x1: torch.Tensor,
        gen: Optional[torch.Generator] = None,
        direction: str = "b",
        memory_format: torch.memory_format = torch.contiguous_format,
        t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Evaluates the weighted bridge-matching objective for `direction` ('f' or 'b')."""
        B = x0.shape[0]
        if t is None:
            u = torch.rand((B, 1), device=x0.device, dtype=x0.dtype, generator=gen)
            t_col = self.eps + (1.0 - 2.0 * self.eps) * u
        else:
            t_col = t.view(B, 1).to(device=x0.device, dtype=x0.dtype)

        x_t, target_u, weight = self.get_interpolant_and_target(
            x0=x0,
            x1=x1,
            t=t_col,
            gen=gen,
            direction=direction,
            memory_format=memory_format,
        )

        pred_u = model(x_t, t_col)

        # Compute squared residual in fp32 to avoid fp16 overflow near endpoints
        sq_err = (pred_u.float() - target_u.float()).pow(2)
        return torch.mean(weight.float() * sq_err)

    def validation_loss(
        self,
        model: nn.Module,
        z_batch: torch.Tensor,
        gen: torch.Generator,
        direction: str = "b",
        memory_format: torch.memory_format = torch.contiguous_format,
    ) -> Optional[torch.Tensor]:
        """Lightweight validation bridge-matching loss against independent reference prior."""
        x0 = z_batch.contiguous(memory_format=memory_format)
        x1 = self.sample_prior(
            batch_size=x0.shape[0],
            shape=tuple(x0.shape[1:]),
            device=x0.device,
            gen=gen,
            memory_format=memory_format,
        )
        return self.compute_loss(
            model=model,
            x0=x0,
            x1=x1,
            gen=gen,
            direction=direction,
            memory_format=memory_format,
        )

    # ------------------------------------------------------------------
    # Forward & Backward SDE Integration
    # ------------------------------------------------------------------

    def _sample_batch(
        self,
        model: nn.Module,
        shape: Tuple[int, ...],
        x_init: Optional[torch.Tensor],
        n_samples: int,
        device: torch.device,
        is_forward: bool,
        drop_last_noise: bool,
        is_channels_last: bool,
        amp_dtype: torch.dtype,
        use_amp: bool,
        g_init: Optional[torch.Generator],
        g_step: Optional[torch.Generator],
        pbar: Optional[Any] = None,
        **solver_kwargs: Any,
    ) -> torch.Tensor:
        """
        Integrates the learned forward or backward DSBM SDE via Euler-Maruyama:
            Forward  (t: 0 -> 1):   dX_t = (f_t(X_t) + u_theta(t, X_t)) dt + sigma(t) dW_t
            Backward (tau: 0 -> 1): dY_tau = (-f_{1-tau}(Y_tau) + u_phi(1-tau, Y_tau)) dtau + sigma(1-tau) dW_tau
        """
        mem_fmt = torch.channels_last if is_channels_last else torch.contiguous_format
        steps = max(1, int(solver_kwargs.get("steps", self.steps) * self.t_end))
        schedule = solver_kwargs.get("schedule", self.schedule)

        if is_forward:
            if x_init is None:
                raise ValueError(
                    "Forward IMF simulation (`is_forward=True`) requires `x_init` (source samples at t=0)."
                )
            x = x_init.contiguous(memory_format=mem_fmt)
        else:
            if x_init is not None:
                x = x_init.contiguous(memory_format=mem_fmt)
            else:
                x = self.sample_prior(
                    batch_size=n_samples,
                    shape=shape,
                    device=device,
                    gen=g_init,
                    memory_format=mem_fmt,
                )

        # Precompute time grid on CPU to avoid per-step CUDA syncs from .item()
        cpu_dev = torch.device("cpu")
        if schedule == "sin2":
            grid_list = sin2_time_grid(steps, device=cpu_dev, reverse=False).tolist()
        else:
            grid_list = uniform_time_grid(
                steps, device=cpu_dev, t_end=1.0, reverse=False
            ).tolist()

        B = x.shape[0]
        noise_buf = torch.empty_like(x)
        t_batch = torch.empty((B, 1), device=device, dtype=x.dtype)

        for k in range(steps):
            h = grid_list[k + 1] - grid_list[k]
            t_eval = grid_list[k] if is_forward else (1.0 - grid_list[k])
            t_batch.fill_(t_eval)

            is_last = k == steps - 1
            noise = (
                None
                if (drop_last_noise and is_last)
                else fill_normal_(noise_buf, g_step)
            )

            if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()

            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp
            ):
                u_pred = model(x, t_batch)

            u_pred = u_pred.to(dtype=x.dtype)
            f_ref = self.reference.drift(x, t_eval)
            drift = (f_ref + u_pred) if is_forward else (-f_ref + u_pred)
            sigma_t = self.reference._time(self.reference.sigma(t_eval), x)

            x = euler_maruyama_step(x, drift, h, noise=noise, sigma=sigma_t)

            if pbar is not None:
                pbar.update(1)

        return x
