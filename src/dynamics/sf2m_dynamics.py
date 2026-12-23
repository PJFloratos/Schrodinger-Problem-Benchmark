from src.dynamics.base_dynamics import BaseDynamics
from src.dynamics.references import ReferenceProcess, ScalarOrTensor, TimeLike
from src.dynamics.utils import (
    couple_minibatch,
    euler_maruyama_step,
    fill_normal_,
    randn_like_with_gen,
    uniform_time_grid,
)

import torch
from torch import nn

import math
from contextlib import nullcontext
from typing import Any, Optional, Tuple


class SF2MDynamics(BaseDynamics):
    """
    Simulation-Free Score and Flow Matching ([SF]^2M) dynamics under an arbitrary
    affine linear SDE ReferenceProcess on t in [0, 1].
    """

    name: str = "sf2m"

    def __init__(
        self,
        reference: ReferenceProcess,
        steps: int = 20,
        t_end: float = 1.0,
        ot_method: str = "sinkhorn",  # 'sinkhorn' | 'exact' ('minibatch') | 'greedy'
        sinkhorn_iters: int = 200,
        eps: float = 1e-4,
    ) -> None:
        super().__init__(reference=reference, steps=steps, t_end=t_end)
        if ot_method not in ("sinkhorn", "exact", "minibatch", "greedy"):
            raise ValueError(f"Unsupported ot_method: {ot_method!r}")
        if not (0.0 < eps < 0.5):
            raise ValueError(f"eps must be in (0, 0.5), got {eps}")
        if sinkhorn_iters < 1:
            raise ValueError(f"sinkhorn_iters must be >= 1, got {sinkhorn_iters}")

        self.ot_method = ot_method
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.eps = float(eps)

    # ------------------------------------------------------------------
    # Minibatch (Entropic) OT Coupling under Transition Cost
    # ------------------------------------------------------------------

    @torch.no_grad()
    def couple_endpoints(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        gen: Optional[torch.Generator] = None,
        method: Optional[str] = None,
        sinkhorn_iters: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pairs (x0, x1) under C_ij = ||x1_j - mu_{01}(x0_i)||^2 (log-domain Sinkhorn uses reg = 2 * V_{01})."""
        ot_method = self.ot_method if method is None else method
        cost_x0 = self.reference.mu(x0, 0.0, 1.0)

        if ot_method != "sinkhorn":
            if ot_method not in ("exact", "minibatch", "greedy"):
                raise ValueError(f"Unsupported ot_method: {ot_method!r}")
            return couple_minibatch(x0, x1, method=ot_method, cost_x0=cost_x0)

        B = x0.shape[0]
        C = torch.cdist(cost_x0.reshape(B, -1), x1.reshape(B, -1), p=2).pow(2)
        reg = max(2.0 * float(self.reference.V(0.0, 1.0)), 1e-12)

        log_b = -math.log(B)
        f = torch.zeros(B, device=C.device, dtype=C.dtype)
        g = torch.zeros(B, device=C.device, dtype=C.dtype)
        iters = self.sinkhorn_iters if sinkhorn_iters is None else int(sinkhorn_iters)
        for _ in range(iters):
            f = -reg * torch.logsumexp((g[None, :] - C) / reg + log_b, dim=1)
            g = -reg * torch.logsumexp((f[:, None] - C) / reg + log_b, dim=0)

        # Row-conditional sampling preserves the x0 marginal (every x0 used once).
        probs = torch.softmax((g[None, :] - C) / reg, dim=1)
        gen_dev = gen.device if gen is not None else probs.device
        col = (
            torch.multinomial(probs.to(gen_dev), 1, generator=gen)
            .squeeze(1)
            .to(probs.device)
        )
        return x0, x1[col]

    # ------------------------------------------------------------------
    # Stabilized Conditional Bridge & Targets
    # ------------------------------------------------------------------

    def sample_bridge_and_targets(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        t: torch.Tensor,
        gen: Optional[torch.Generator] = None,
        memory_format: torch.memory_format = torch.contiguous_format,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Draws x_t ~ R_{t|01}(. | x0, x1) and returns (x_t, d_t mu_t, eps)."""
        ref = self.reference
        t_safe = (
            t.to(device=x0.device, dtype=x0.dtype)
            .reshape(x0.shape[0], 1)
            .clamp(self.eps, 1.0 - self.eps)
        )

        c1, v_t = ref.bridge_params(t_safe)
        c1_b = ref._time(c1, x0)
        s_t = ref._time(v_t, x0, min_val=1e-12) ** 0.5

        residual = x1 - ref.mu(x0, 0.0, 1.0)
        mu_t = ref.mu(x0, 0.0, t_safe) + c1_b * residual

        at1 = ref._time(ref.A(t_safe, 1.0), x0)
        v01 = ref._time(ref.V(0.0, 1.0), x0, min_val=1e-12)
        sig2 = ref._time(ref.sigma_sq(t_safe), x0)
        v_target = ref.drift(mu_t, t_safe) + (sig2 * at1 / v01) * residual

        eps_noise = randn_like_with_gen(x0, gen, memory_format)
        x_t = (mu_t + s_t * eps_noise).contiguous(memory_format=memory_format)

        return x_t, v_target, eps_noise

    # ------------------------------------------------------------------
    # Drift Reconstruction from Bounded (u, s) Heads
    # ------------------------------------------------------------------

    def drift_coeff(
        self,
        t: TimeLike,
        x_ref: torch.Tensor,
        direction: str = "b",
        use_ode: bool = False,
    ) -> ScalarOrTensor:
        """
        Coefficient multiplying eps_hat in the reconstructed SF2M drift at t in [0, 1]:
          - Forward SDE (direction='b', t: 0 -> 1):
              alpha(t) S_t - (sigma^2(t) A_{t1}^2 / sqrt(V_{01})) * sqrt(V_{0t} / V_{t1})
          - Reverse SDE (direction='f', t: 1 -> 0):
              -alpha(t) S_t - (sigma^2(t) / sqrt(V_{01})) * sqrt(V_{t1} / V_{0t})
          - PF-ODE (use_ode=True):
              +d_t S_t for 'b', -d_t S_t for 'f'.
        """
        if direction not in ("b", "f"):
            raise ValueError(f"direction must be 'b' or 'f', got {direction!r}")

        ref = self.reference
        # Zero-copy for fp32/fp64; avoids fp16/bf16 underflow against min_val=1e-12.
        ref_buf = (
            x_ref.new_empty(
                x_ref.shape[0], *([1] * (x_ref.ndim - 1)), dtype=torch.float32
            )
            if x_ref.dtype in (torch.float16, torch.bfloat16)
            else x_ref
        )

        t_safe = torch.as_tensor(t, device=ref_buf.device, dtype=ref_buf.dtype).reshape(
            -1
        )
        if t_safe.numel() == 1:
            t_safe = t_safe.expand(ref_buf.shape[0])
        t_safe = t_safe.reshape(ref_buf.shape[0], 1).clamp(self.eps, 1.0 - self.eps)

        alpha_t = ref._time(ref.alpha(t_safe), ref_buf)
        sig2_t = ref._time(ref.sigma_sq(t_safe), ref_buf)
        v01 = ref._time(ref.V(0.0, 1.0), ref_buf, min_val=1e-12)
        v0t = ref._time(ref.V(0.0, t_safe), ref_buf, min_val=1e-12)
        vt1 = ref._time(ref.V(t_safe, 1.0), ref_buf, min_val=1e-12)

        inv_sqrt_v01 = v01**-0.5
        s_t = (v0t**0.5) * (vt1**0.5) * inv_sqrt_v01

        if use_ode:
            at1 = ref._time(ref.A(t_safe, 1.0), ref_buf)
            dt_s = alpha_t * s_t + 0.5 * sig2_t * inv_sqrt_v01 * (
                (vt1 / v0t) ** 0.5 - (at1**2) * (v0t / vt1) ** 0.5
            )
            return dt_s if direction == "b" else -dt_s

        if direction == "b":
            at1 = ref._time(ref.A(t_safe, 1.0), ref_buf)
            return alpha_t * s_t - sig2_t * (at1**2) * inv_sqrt_v01 * (v0t / vt1) ** 0.5

        return -alpha_t * s_t - sig2_t * inv_sqrt_v01 * (vt1 / v0t) ** 0.5

    def reconstruct_drift(
        self,
        model: nn.Module,
        x: torch.Tensor,
        t: TimeLike,
        direction: str = "b",
        use_ode: bool = False,
    ) -> torch.Tensor:
        """Reconstructs the SDE (or PF-ODE) drift from a model exposing `.u` and `.s`."""
        if not (hasattr(model, "u") and hasattr(model, "s")):
            raise ValueError("SF2MDynamics requires a model exposing `.u` and `.s`.")
        if direction not in ("b", "f"):
            raise ValueError(f"direction must be 'b' or 'f', got {direction!r}")

        calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        t_safe = torch.as_tensor(t, device=x.device, dtype=calc_dtype).reshape(-1)
        if t_safe.numel() == 1:
            t_safe = t_safe.expand(x.shape[0])
        t_safe = t_safe.reshape(x.shape[0], 1).clamp(self.eps, 1.0 - self.eps)

        t_in = t_safe.to(dtype=x.dtype)
        v_hat = model.u(x, t_in).to(calc_dtype)
        eps_hat = model.s(x, t_in).to(calc_dtype)
        kappa = self.drift_coeff(t_safe, x, direction=direction, use_ode=use_ode)
        sign = -1.0 if direction == "f" else 1.0

        return (sign * v_hat + kappa * eps_hat).to(dtype=x.dtype)

    # ------------------------------------------------------------------
    # Training & Validation Objectives
    # ------------------------------------------------------------------

    def _draw_times(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        gen: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        gen_dev = gen.device if gen is not None else device
        u = torch.rand(batch_size, 1, device=gen_dev, dtype=dtype, generator=gen).to(
            device
        )
        return u * (1.0 - 2.0 * self.eps) + self.eps

    def compute_loss(
        self,
        model: nn.Module,
        x0: torch.Tensor,
        x1: torch.Tensor,
        gen: Optional[torch.Generator] = None,
        memory_format: torch.memory_format = torch.contiguous_format,
        s_model: Optional[nn.Module] = None,
        t: Optional[torch.Tensor] = None,
        use_amp: Optional[bool] = None,
        amp_dtype: torch.dtype = torch.float16,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns separate (loss_v, loss_eps) MSEs for the flow and noise heads."""
        if s_model is not None:
            u_net, s_net = model, s_model
        elif hasattr(model, "u") and hasattr(model, "s"):
            u_net, s_net = model.u, model.s
        else:
            raise ValueError("Provide `s_model` or a wrapper exposing `.u` and `.s`.")

        t = (
            self._draw_times(x0.shape[0], x0.device, x0.dtype, gen=gen)
            if t is None
            else t.to(device=x0.device, dtype=x0.dtype)
        )
        x_t, v_target, eps_target = self.sample_bridge_and_targets(
            x0=x0, x1=x1, t=t, gen=gen, memory_format=memory_format
        )

        if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
            torch.compiler.cudagraph_mark_step_begin()

        amp_ctx = (
            torch.autocast(
                device_type=x_t.device.type, dtype=amp_dtype, enabled=use_amp
            )
            if use_amp is not None
            else nullcontext()
        )
        with amp_ctx:
            v_pred = u_net(x_t, t)
            eps_pred = s_net(x_t, t)

        loss_v = torch.mean((v_pred.to(v_target.dtype) - v_target) ** 2)
        loss_eps = torch.mean((eps_pred.to(eps_target.dtype) - eps_target) ** 2)

        return loss_v, loss_eps

    @torch.no_grad()
    def validation_loss(
        self,
        model: nn.Module,
        z_batch: torch.Tensor,
        gen: torch.Generator,
        direction: str = "b",
        memory_format: torch.memory_format = torch.contiguous_format,
    ) -> Optional[torch.Tensor]:
        if not (hasattr(model, "u") and hasattr(model, "s")):
            return None
        x0 = self.sample_prior(
            batch_size=z_batch.shape[0],
            shape=tuple(z_batch.shape[1:]),
            device=z_batch.device,
            gen=gen,
            memory_format=memory_format,
        )
        x0, x1 = self.couple_endpoints(x0, z_batch, gen=gen)
        loss_v, loss_eps = self.compute_loss(
            model=model, x0=x0, x1=x1, gen=gen, memory_format=memory_format
        )
        return loss_v + loss_eps

    @torch.no_grad()
    def probe_loss(
        self,
        model: nn.Module,
        probe_tensors: Tuple[torch.Tensor, ...],
        idx: torch.Tensor,
        t: torch.Tensor,
        phase: str,
        gen: Optional[torch.Generator] = None,
        memory_format: torch.memory_format = torch.contiguous_format,
    ) -> torch.Tensor:
        """Fixed-draw loss used by BaseTrainer._probe_loss for cache-staleness tracking."""
        x0, x1 = probe_tensors[0][idx], probe_tensors[1][idx]
        loss_v, loss_eps = self.compute_loss(
            model=model,
            x0=x0,
            x1=x1,
            t=t,
            gen=gen,
            memory_format=memory_format,
            use_amp=None,
        )
        return loss_v + loss_eps

    # ------------------------------------------------------------------
    # SDE / PF-ODE Sampling
    # ------------------------------------------------------------------

    def _total_progress_steps(
        self, n_samples: int, batch_size: int, **solver_kwargs: Any
    ) -> int:
        steps = int(solver_kwargs.get("steps", self.steps))
        return math.ceil(n_samples / batch_size) * max(1, steps)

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
        Integrates on physical bridge time:
          - is_forward=False / direction='b' (Prior -> Data): t in [0, t_end]
          - is_forward=True  / direction='f' (Data -> Prior): t in [t_end, 0]
        """
        steps = int(solver_kwargs.get("steps", self.steps))
        t_end = float(solver_kwargs.get("t_end", self.t_end))
        use_ode = bool(solver_kwargs.get("use_ode", False))

        direction = solver_kwargs.get("direction", "f" if is_forward else "b")
        if direction not in ("b", "f"):
            raise ValueError(f"direction must be 'b' or 'f', got {direction!r}")
        is_reverse = direction == "f"

        memory_format = (
            torch.channels_last if is_channels_last else torch.contiguous_format
        )
        x = (
            x_init.contiguous(memory_format=memory_format)
            if x_init is not None
            else self.sample_prior(n_samples, shape, device, g_init, memory_format)
        )

        t_grid = uniform_time_grid(
            steps, device=device, t_end=t_end, reverse=is_reverse
        )
        t_tensor = torch.empty(n_samples, 1, device=device, dtype=x.dtype)
        noise = None if use_ode else torch.empty_like(x)

        for i in range(steps):
            t_curr = float(t_grid[i].item())
            dt = abs(float(t_grid[i + 1].item()) - t_curr)
            t_safe = t_tensor.fill_(t_curr).clamp(self.eps, 1.0 - self.eps)

            if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()

            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp
            ):
                drift = self.reconstruct_drift(
                    model, x, t_safe, direction=direction, use_ode=use_ode
                )

            drift = drift.to(x.dtype)
            if use_ode or (drop_last_noise and i == steps - 1):
                x = euler_maruyama_step(x, drift, dt)
            else:
                t_sigma = min(max(t_curr, self.eps), 1.0 - self.eps)
                sigma_t = self.reference._time(self.reference.sigma(t_sigma), x)
                fill_normal_(noise, g_step)
                x = euler_maruyama_step(x, drift, dt, noise, sigma_t)

            if pbar is not None:
                pbar.update(1)

        return x
