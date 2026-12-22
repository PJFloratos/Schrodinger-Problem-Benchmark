from src.dynamics.base_dynamics import BaseDynamics
from src.dynamics.references import ReferenceProcess
from src.dynamics.utils import (
    euler_maruyama_step,
    quadratic_time_grid,
    randn_like_with_gen,
    ScalarOrTensor,
)

import torch
from torch import nn

import math
from typing import Any, Callable, Optional, Tuple, Union


class FBSDEDynamics(BaseDynamics):
    """
    Likelihood-training Forward-Backward SDE (FB-SDE) dynamics parameterized by
    any spatially homogeneous linear `ReferenceProcess`:
        dX_t = f_t(X_t) dt + sigma_t dW_t

    Networks parameterize the scaled optimal control policies (physical forward time t):
        Z_{theta_1}(t, x) ≈ sigma_t * grad_x log Psi(t, x)      (forward)
        Z_{theta_2}(t, x) ≈ sigma_t * grad_x log Psi_hat(t, x)  (backward)
    """

    name: str = "fbsde"

    def __init__(
        self,
        reference: ReferenceProcess,
        steps: int = 20,
        t_end: float = 1.0,
        t0: float = 1e-4,
        schedule: str = "quadratic",
        include_endpoint: bool = False,
        exact_divergence: bool = False,
    ) -> None:
        super().__init__(reference=reference, steps=steps, t_end=t_end)

        if schedule not in ("quadratic", "uniform"):
            raise ValueError(
                f"Unsupported schedule {schedule!r}; expected 'quadratic' or 'uniform'."
            )
        if not (0.0 <= t0 < self.t_end):
            raise ValueError(f"Expected 0.0 <= t0 < t_end ({self.t_end}), got t0={t0}.")

        self.t0 = float(t0)
        self.schedule = schedule
        self.include_endpoint = bool(include_endpoint)
        self.exact_divergence = bool(exact_divergence)

        # Mean bin width (for diagnostics / reference, matching IPFDynamics.h)
        ts_cpu = self.time_grid(torch.device("cpu"), reverse=False)
        self.h = float(self.bin_widths(ts_cpu).mean().item())

    # ------------------------------------------------------------------
    # Time Grid & Quadrature Helpers
    # ------------------------------------------------------------------
    def time_grid(
        self,
        device: torch.device,
        reverse: bool = False,
        steps: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Builds the discretization grid on [t0, t_end].
        Uses `t0 > 0` to avoid evaluating the score directly on raw, zero-noise data.
        """
        n_steps = int(self.steps if steps is None else steps)
        n_pts = n_steps + 1 if self.include_endpoint else n_steps
        if n_pts < 2:
            raise ValueError(
                f"Need at least 2 time grid points for FB-SDE, got {n_pts}."
            )

        if self.schedule == "quadratic":
            if self.t_end == 1.0:
                return quadratic_time_grid(
                    steps=n_steps,
                    device=device,
                    reverse=reverse,
                    include_endpoint=self.include_endpoint,
                    t0=self.t0,
                )
            u = torch.linspace(0.0, 1.0, n_pts, device=device)
            grid = self.t0 + (self.t_end - self.t0) * (u**2)
            return torch.flip(grid, dims=[0]) if reverse else grid

        # Uniform grid anchored at t0 to avoid t=0 score singularity
        grid = torch.linspace(self.t0, self.t_end, n_pts, device=device)
        return torch.flip(grid, dims=[0]) if reverse else grid

    @staticmethod
    def bin_widths(grid: torch.Tensor) -> torch.Tensor:
        """Trapezoidal quadrature weights summing strictly to |grid[-1] - grid[0]|."""
        gaps = (grid[1:] - grid[:-1]).abs()
        return torch.cat(
            [0.5 * gaps[:1], 0.5 * (gaps[:-1] + gaps[1:]), 0.5 * gaps[-1:]]
        )

    # ------------------------------------------------------------------
    # SDE Drift & Transition Kernels
    # ------------------------------------------------------------------
    def controlled_drift(
        self,
        x: torch.Tensor,
        t: ScalarOrTensor,
        z: torch.Tensor,
        is_forward: bool = True,
    ) -> torch.Tensor:
        """
        Forward drift (a^F):   f_t(x) + sigma_t * z
        Backward drift (a^B): -f_t(x) + sigma_t * z
        """
        f_t = self.reference.drift(x, t)
        sigma_t = self.reference._time(self.reference.sigma(t), x)
        return (f_t + sigma_t * z) if is_forward else (-f_t + sigma_t * z)

    def initial_forward_step(
        self,
        x0: torch.Tensor,
        control_fn: Optional[
            Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
        ] = None,
        gen: Optional[torch.Generator] = None,
        memory_format: torch.memory_format = torch.contiguous_format,
    ) -> torch.Tensor:
        """
        Pushes raw source samples x_0 from t=0 to t=t0 so divergence is never evaluated
        at zero noise. Uses the exact transition R_{t0|0} when `control_fn is None`.
        """
        if self.t0 <= 0.0:
            return x0

        if control_fn is None:
            return self.reference.sample_conditional(
                x_s=x0,
                s=0.0,
                t=self.t0,
                gen=gen,
                memory_format=memory_format,
            )

        t0_tensor = torch.full(
            (x0.shape[0], 1), self.t0, device=x0.device, dtype=x0.dtype
        )
        z0 = control_fn(x0, t0_tensor)
        drift_0 = self.controlled_drift(x0, t0_tensor, z0, is_forward=True)
        sigma_0 = self.reference._time(self.reference.sigma(t0_tensor), x0)
        dw0 = randn_like_with_gen(x0, gen, memory_format)

        return euler_maruyama_step(x0, drift_0, self.t0, dw0, sigma=sigma_0)

    def simulate_step(
        self,
        x: torch.Tensor,
        t_curr: float,
        t_next: float,
        z_impt: Optional[torch.Tensor] = None,
        is_forward: bool = True,
        drop_noise: bool = False,
        gen: Optional[torch.Generator] = None,
        memory_format: torch.memory_format = torch.contiguous_format,
    ) -> torch.Tensor:
        """
        Advances `x` from `t_curr` to `t_next` under (a^F) or (a^B).
        When `z_impt is None` (iteration-1 forward reference rollout), uses the exact
        linear SDE transition R_{t_next | t_curr}(. | x).
        """
        if z_impt is None:
            if not is_forward:
                raise ValueError(
                    "Exact reference transition (z_impt=None) is only valid for forward simulation."
                )
            if drop_noise:
                return self.reference.mu(x, t_curr, t_next)
            return self.reference.sample_conditional(
                x_s=x,
                s=t_curr,
                t=t_next,
                gen=gen,
                memory_format=memory_format,
            )

        h_step = abs(float(t_next) - float(t_curr))
        if h_step <= 0.0:
            return x

        t_tensor = torch.full(
            (x.shape[0], 1), float(t_curr), device=x.device, dtype=x.dtype
        )
        drift = self.controlled_drift(x, t_tensor, z_impt, is_forward=is_forward)
        sigma_t = self.reference._time(self.reference.sigma(t_tensor), x)
        noise = None if drop_noise else randn_like_with_gen(x, gen, memory_format)

        return euler_maruyama_step(x, drift, h_step, noise=noise, sigma=sigma_t)

    # ------------------------------------------------------------------
    # Divergence & FB-SDE Likelihood Objectives
    # ------------------------------------------------------------------
    @staticmethod
    def compute_div_gz(
        z: torch.Tensor,
        x: torch.Tensor,
        g_t: ScalarOrTensor,
        gen: Optional[torch.Generator] = None,
        exact: bool = True,
        create_graph: bool = True,
    ) -> torch.Tensor:
        """
        Computes div_x (g_t * Z(t, x)) = g_t * div_x Z(t, x) for arbitrary tensor
        shapes (B, *shape), either exactly (O(d) JVPs/VJPs) or via Hutchinson's
        Rademacher trace estimator (O(1)). Requires `x.requires_grad == True`.
        """
        B = x.shape[0]

        if exact:
            div_z = torch.zeros(B, device=x.device, dtype=x.dtype)
            z_flat = z.reshape(B, -1)
            d = z_flat.shape[1]
            for i in range(d):
                grad_z = torch.autograd.grad(
                    outputs=z_flat[:, i].sum(),
                    inputs=x,
                    create_graph=create_graph,
                    retain_graph=(create_graph or i < d - 1),
                )[0]
                div_z = div_z + grad_z.reshape(B, -1)[:, i]
        else:
            if gen is not None and gen.device != x.device:
                e = (
                    torch.randint(0, 2, x.shape, device=gen.device, generator=gen).to(
                        device=x.device, dtype=x.dtype
                    )
                    * 2.0
                    - 1.0
                )
            elif gen is not None:
                e = (
                    torch.randint(0, 2, x.shape, device=x.device, generator=gen).to(
                        x.dtype
                    )
                    * 2.0
                    - 1.0
                )
            else:
                e = (
                    torch.randint(0, 2, x.shape, device=x.device).to(x.dtype) * 2.0
                    - 1.0
                )

            e_dzdx = torch.autograd.grad(
                outputs=z,
                inputs=x,
                grad_outputs=e,
                create_graph=create_graph,
                retain_graph=create_graph,
            )[0]
            div_z = (e_dzdx * e).reshape(B, -1).sum(dim=1)

        if isinstance(g_t, torch.Tensor):
            g_t_1d = g_t.to(device=div_z.device, dtype=div_z.dtype)
            if g_t_1d.ndim > 0:
                g_t_1d = g_t_1d.reshape(B)
        else:
            g_t_1d = float(g_t)

        return div_z * g_t_1d

    @staticmethod
    def compute_sbfbsde_loss(
        z_opt: torch.Tensor,
        z_impt: torch.Tensor,
        div_gz: torch.Tensor,
        h: ScalarOrTensor,
        weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Evaluates J^B(theta_2) or J^F(theta_1):
            E[ h * ( 0.5 ||z_opt||^2 + z_opt^T z_impt + sigma_t * div_x(z_opt) ) ]
        """
        B = z_opt.shape[0]
        inner = (z_opt * (0.5 * z_opt + z_impt)).reshape(B, -1).sum(dim=1)
        h_term = (
            h.to(device=inner.device, dtype=inner.dtype).reshape(-1)
            if isinstance(h, torch.Tensor)
            else float(h)
        )
        per = (inner + div_gz) * h_term
        if weights is not None:
            per = per * weights.to(device=per.device, dtype=per.dtype).reshape(-1)

        return per.mean()

    def compute_loss(
        self,
        model: nn.Module,
        x_t: torch.Tensor,
        t: torch.Tensor,
        z_impt: torch.Tensor,
        h: ScalarOrTensor,
        gen: Optional[torch.Generator] = None,
        exact: Optional[bool] = None,
        create_graph: bool = True,
        weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Computes the FB-SDE divergence objective strictly in FP32 to prevent FP16
        subnormal zeroing during double autograd. Toggles `model.eval()` for the
        Jacobian/divergence forward pass and restores the prior training mode.
        """
        if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
            torch.compiler.cudagraph_mark_step_begin()

        use_exact = self.exact_divergence if exact is None else bool(exact)
        was_training = model.training

        with torch.enable_grad():
            with torch.autocast(device_type=x_t.device.type, enabled=False):
                x_fp32 = x_t.detach().float().requires_grad_(True)
                t_fp32 = t.detach().float()
                z_impt_fp32 = z_impt.detach().float()
                g_t = self.reference.sigma(t_fp32)

                model.eval()
                try:
                    z_opt = model(x_fp32, t_fp32)
                    div_gz = self.compute_div_gz(
                        z=z_opt,
                        x=x_fp32,
                        g_t=g_t,
                        gen=gen,
                        exact=use_exact,
                        create_graph=create_graph,
                    )
                finally:
                    model.train(was_training)

                return self.compute_sbfbsde_loss(
                    z_opt=z_opt,
                    z_impt=z_impt_fp32,
                    div_gz=div_gz,
                    h=h,
                    weights=weights,
                )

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
        """
        Cache-staleness probe hook for `BaseTrainer._probe_loss`.
        Ignores the randomly sampled `t` argument because cached trajectories carry
        their exact discretization times `t_cache`.
        """
        x_cache, t_cache, z_impt_cache, h_cache = probe_tensors
        loss = self.compute_loss(
            model=model,
            x_t=x_cache[idx],
            t=t_cache[idx],
            z_impt=z_impt_cache[idx],
            h=h_cache[idx],
            gen=gen,
            create_graph=False,
        )

        return loss.detach()

    def compute_dsm_target(
        self,
        x_t: torch.Tensor,
        x0: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes the exact Stage-1 denoising score-matching target (when Z_f = 0):
            sigma_t * grad_{x_t} log R_{t|0}(x_t | x_0).
        """
        cond_score = self.reference.conditional_score(x_t=x_t, x_s=x0, s=0.0, t=t)
        sigma_t = self.reference._time(self.reference.sigma(t), x_t)
        return sigma_t * cond_score

    @staticmethod
    def compute_dsm_loss(
        model: nn.Module,
        x_t: torch.Tensor,
        t: torch.Tensor,
        target_z: torch.Tensor,
        h: ScalarOrTensor,
        weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Stage-1 denoising score-matching objective (same gradient scale as
        `compute_sbfbsde_loss` when Z_f = 0, without Hutchinson variance):
            E[ h * 0.5 * ||Z_{theta_2}(t, X_t) - sigma_t * grad_x log R_{t|0}(X_t | X_0)||^2 ]
        """
        if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
            torch.compiler.cudagraph_mark_step_begin()

        with torch.autocast(device_type=x_t.device.type, enabled=False):
            x_fp32 = x_t.detach().float()
            t_fp32 = t.detach().float()
            target_fp32 = target_z.detach().float()

            z_pred = model(x_fp32, t_fp32)
            B = x_fp32.shape[0]
            err_sq = (z_pred - target_fp32).reshape(B, -1).pow(2).sum(dim=1)
            h_term = (
                h.to(device=err_sq.device, dtype=err_sq.dtype).reshape(-1)
                if isinstance(h, torch.Tensor)
                else float(h)
            )
            per = 0.5 * err_sq * h_term
            if weights is not None:
                per = per * weights.to(device=per.device, dtype=per.dtype).reshape(-1)

            return per.mean()

    # ------------------------------------------------------------------
    # Unified Generation Entrypoint
    # ------------------------------------------------------------------
    def _total_progress_steps(
        self, n_samples: int, batch_size: int, **solver_kwargs: Any
    ) -> int:
        n_batches = math.ceil(n_samples / batch_size)
        steps = int(solver_kwargs.get("steps", self.steps))
        n_transitions = steps if self.include_endpoint else max(1, steps - 1)
        return n_batches * n_transitions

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
        memory_format = (
            torch.channels_last if is_channels_last else torch.contiguous_format
        )

        def _get_control(x_in: torch.Tensor, t_in: torch.Tensor) -> torch.Tensor:
            if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()
            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp
            ):
                return model(x_in, t_in).to(dtype=x_in.dtype)

        if x_init is not None:
            x = x_init
        elif is_forward:
            raise ValueError("Forward generation requires `x_init` sampled from rho_0.")
        else:
            x = self.sample_prior(
                batch_size=n_samples,
                shape=shape,
                device=device,
                gen=g_init,
                memory_format=memory_format,
            )

        if is_forward and self.t0 > 0.0:
            x = self.initial_forward_step(
                x0=x,
                control_fn=_get_control,
                gen=g_step,
                memory_format=memory_format,
            )

        steps = int(solver_kwargs.get("steps", self.steps))
        grid = self.time_grid(device=device, reverse=not is_forward, steps=steps)
        n_transitions = grid.shape[0] - 1

        for i in range(n_transitions):
            t_curr = float(grid[i].item())
            t_next = float(grid[i + 1].item())
            t_tensor = torch.full((x.shape[0], 1), t_curr, device=device, dtype=x.dtype)
            z = _get_control(x, t_tensor)

            skip_noise = drop_last_noise and (i == n_transitions - 1)
            x = self.simulate_step(
                x=x,
                t_curr=t_curr,
                t_next=t_next,
                z_impt=z,
                is_forward=is_forward,
                drop_noise=skip_noise,
                gen=g_step,
                memory_format=memory_format,
            )

            if pbar is not None:
                pbar.update(1)

        return x
