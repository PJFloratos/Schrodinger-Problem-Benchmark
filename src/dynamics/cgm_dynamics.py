from src.dynamics.base_dynamics import BaseDynamics
from src.dynamics.references import ReferenceProcess
from src.dynamics.utils import (
    couple_minibatch,
    euler_maruyama_step,
    randn_like_with_gen,
    uniform_time_grid,
)

import torch
from torch import nn

import math
from typing import Any, Optional, Tuple


class CGMDynamics(BaseDynamics):
    """
    Conditional Generator Matching (CGM) / Bridge Matching Dynamics under an
    arbitrary homogeneous linear SDE `ReferenceProcess` R:
        dX_t = (f_t(X_t) + u_theta(t, X_t)) dt + sigma(t) dW_t,   X_0 ~ R_0.

    Supports both:
    - `coupling="independent"`: Exact analytical marginalization over R_0 = N(r0_mean, r0_std^2 I),
      sampling x_t ~ N(M_t(x_1), S_t I_d) directly.
    - `coupling="minibatch"`: Minibatch Optimal Transport pairing under the
      reference transition cost ||x_1 - mu_{01}(x_0)||^2 followed by bridge sampling
      x_t ~ R_{t|01}(. | x_0, x_1).
    """

    name: str = "cgm"

    def __init__(
        self,
        reference: ReferenceProcess,
        coupling: str = "independent",
        ot_method: str = "exact",
        time_weighting: str = "bridge_score",
        t_eps: float = 1e-3,
        steps: int = 100,
        t_end: float = 1.0,
    ) -> None:
        super().__init__(reference=reference, steps=steps, t_end=t_end)

        self.coupling = coupling.lower()
        if self.coupling not in ("independent", "minibatch"):
            raise ValueError(
                f"Unknown coupling {coupling!r}. Expected 'independent' or 'minibatch'."
            )

        self.ot_method = ot_method
        self.time_weighting = time_weighting
        self.t_eps = float(t_eps)

    # ------------------------------------------------------------------
    # Conditional Path Sampling & Analytical Target Drift
    # ------------------------------------------------------------------
    def _sample_independent_state(
        self,
        x1: torch.Tensor,
        t: torch.Tensor,
        gen: torch.Generator,
        memory_format: torch.memory_format = torch.contiguous_format,
    ) -> torch.Tensor:
        """
        Samples x_t ~ p_{t|1}(. | x_1) = N(M_t(x_1), S_t I_d) for R_0 = N(r0_mean, r0_std^2 I_d):
            M_t(x_1) = mu_{0t}(m_0) + (A_{t1} V_{0t} / V_{01}) (x_1 - mu_{01}(m_0))
            S_t      = V_{t1} (V_{0t} V_{01} + sigma_0^2 A_{0t}^2 V_{t1}) / V_{01}^2
        """
        ref = self.reference
        a0t = ref._time(ref.A(0.0, t), x1)
        at1 = ref._time(ref.A(t, 1.0), x1)
        v0t = ref._time(ref.V(0.0, t), x1)
        vt1 = ref._time(ref.V(t, 1.0), x1)
        v01 = ref._time(ref.V(0.0, 1.0), x1)

        m0 = ref._to(ref.r0_mean, x1).expand_as(x1)
        mu0t_m0 = ref.mu(m0, 0.0, t)
        mu01_m0 = ref.mu(m0, 0.0, 1.0)

        mean_t = mu0t_m0 + ((at1 * v0t) / v01) * (x1 - mu01_m0)

        sigma0_sq = ref.r0_std**2
        var_t = (vt1 * (v0t * v01 + sigma0_sq * (a0t**2) * vt1)) / (v01**2)
        std_t = (
            torch.sqrt(var_t.clamp_min(1e-12))
            if isinstance(var_t, torch.Tensor)
            else math.sqrt(max(var_t, 1e-12))
        )

        eps = randn_like_with_gen(x1, gen, memory_format)

        return mean_t + std_t * eps

    def _sample_ot_state(
        self,
        x1: torch.Tensor,
        t: torch.Tensor,
        gen: torch.Generator,
        memory_format: torch.memory_format = torch.contiguous_format,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Draws x_0 ~ R_0, solves minibatch OT under the reference transition cost
        ||x_1 - mu_{01}(x_0)||^2, and samples x_t ~ R_{t|01}(. | x_0, x_1).
        """
        B = x1.shape[0]
        x0 = self.reference.sample_prior(
            batch_size=B,
            shape=tuple(x1.shape[1:]),
            device=x1.device,
            gen=gen,
            memory_format=memory_format,
        ).to(dtype=x1.dtype)

        mu01_x0 = self.reference.mu(x0, 0.0, 1.0)
        x0_paired, x1_paired = couple_minibatch(
            x0=x0,
            x1=x1,
            method=self.ot_method,
            cost_x0=mu01_x0,
        )

        x_t = self.reference.sample_bridge(
            x0=x0_paired,
            x1=x1_paired,
            t=t,
            gen=gen,
            memory_format=memory_format,
            return_noise=False,
        )
        return x_t, x1_paired

    def conditional_target(
        self,
        x_t: torch.Tensor,
        x1: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes the exact analytical conditional control drift target:
            u_t(x_t | x_1) = (sigma^2(t) * A_{t1} / V_{t1}) * (x_1 - mu_{t1}(x_t)).
        """
        ref = self.reference
        sigma_t_sq = ref._time(ref.sigma_sq(t), x_t)
        at1 = ref._time(ref.A(t, 1.0), x_t)
        vt1 = ref._time(ref.V(t, 1.0), x_t)
        vt1 = vt1.clamp_min(1e-12) if isinstance(vt1, torch.Tensor) else max(vt1, 1e-12)

        return ((sigma_t_sq * at1) / vt1) * (x1 - ref.mu(x_t, t, 1.0))

    def _time_weight(self, t: torch.Tensor, ref_tensor: torch.Tensor) -> Any:
        """Evaluates weighting schedule lambda(t) to balance the t -> 1 score singularity."""
        ref = self.reference

        if self.time_weighting == "bridge_score":
            vt1 = ref.V(t, 1.0)
            at1 = ref.A(t, 1.0)
            sigma_t_sq = ref.sigma_sq(t)
            w = vt1 / (sigma_t_sq * (at1**2))
            return ref._time(w, ref_tensor)

        if self.time_weighting == "x1_pred":
            vt1 = ref.V(t, 1.0)
            at1 = ref.A(t, 1.0)
            sigma_t_sq = ref.sigma_sq(t)
            w = (vt1 / (sigma_t_sq * at1)) ** 2
            return ref._time(w, ref_tensor)

        if self.time_weighting == "kl":
            return ref._time(1.0 / ref.sigma_sq(t), ref_tensor)

        if self.time_weighting == "none":
            return 1.0

        raise ValueError(f"Unknown time_weighting: {self.time_weighting!r}")

    # ------------------------------------------------------------------
    # Training & Validation Objectives
    # ------------------------------------------------------------------
    def compute_loss(
        self,
        model: nn.Module,
        z_batch: torch.Tensor,
        gen: torch.Generator,
        memory_format: torch.memory_format = torch.contiguous_format,
    ) -> torch.Tensor:
        """Computes empirical weighted Conditional Generator Matching loss."""
        B = z_batch.shape[0]
        t = torch.rand(B, 1, device=z_batch.device, generator=gen) * (1.0 - self.t_eps)

        if self.coupling == "minibatch":
            x_t, x1 = self._sample_ot_state(z_batch, t, gen, memory_format)
        else:
            x_t, x1 = (
                self._sample_independent_state(z_batch, t, gen, memory_format),
                z_batch,
            )

        target_u = self.conditional_target(x_t, x1, t)
        pred_u = model(x_t, t)

        weight = self._time_weight(t, pred_u)

        return torch.mean(weight * (pred_u - target_u).pow(2))

    def validation_loss(
        self,
        model: nn.Module,
        z_batch: torch.Tensor,
        gen: torch.Generator,
        direction: str = "b",
        memory_format: torch.memory_format = torch.contiguous_format,
    ) -> Optional[torch.Tensor]:
        if direction != "b":
            return None

        return self.compute_loss(
            model=model,
            z_batch=z_batch,
            gen=gen,
            memory_format=memory_format,
        )

    # ------------------------------------------------------------------
    # Forward Controlled SDE Integration: R_0 -> Data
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
        Integrates dX_t = (f_t(X_t) + u_theta(t, X_t)) dt + sigma(t) dW_t from t=0 to t=t_end.
        """
        memory_format = (
            torch.channels_last if is_channels_last else torch.contiguous_format
        )
        steps = int(solver_kwargs.get("steps", self.steps))
        n_steps = max(1, int(steps * self.t_end))
        t_grid = uniform_time_grid(
            n_steps, device=device, t_end=self.t_end, reverse=False
        )

        if x_init is not None:
            x = x_init.to(device=device, memory_format=memory_format)
        else:
            x = self.sample_prior(
                batch_size=n_samples,
                shape=shape,
                device=device,
                gen=g_init,
                memory_format=memory_format,
            )

        t_tensor = torch.empty(n_samples, 1, device=device, dtype=x.dtype)
        noise_buf = torch.empty_like(x)

        for i in range(n_steps):
            t_curr = float(t_grid[i].item())
            dt = float(t_grid[i + 1].item()) - t_curr
            t_tensor.fill_(t_curr)

            if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()

            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=use_amp,
            ):
                u_ctrl = model(x, t_tensor)

            u_ctrl = u_ctrl.to(x.dtype)
            total_drift = self.reference.drift(x, t_curr) + u_ctrl
            sigma_t = self.reference.sigma(t_curr)

            skip_noise = drop_last_noise and (i == n_steps - 1)
            if skip_noise:
                x = euler_maruyama_step(x, total_drift, dt)
            else:
                if g_step is None:
                    noise_buf.normal_()
                elif g_step.device != x.device:
                    noise_buf.copy_(
                        torch.randn(
                            x.shape,
                            device=g_step.device,
                            dtype=x.dtype,
                            generator=g_step,
                        ).to(device=x.device)
                    )
                else:
                    noise_buf.normal_(generator=g_step)

                x = euler_maruyama_step(x, total_drift, dt, noise_buf, sigma_t)

            if pbar is not None:
                pbar.update(1)

        return x
