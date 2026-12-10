from src.dynamics.base_dynamics import BaseDynamics
from src.dynamics.references import ReferenceProcess
from src.dynamics.utils import (
    ScalarOrTensor,
    euler_maruyama_step,
    randn_like_with_gen,
    sin2_time_grid,
    uniform_time_grid,
    quadratic_time_grid,
)

import torch
from torch import nn

import math
from typing import Any, Callable, Optional, Tuple


class IPFDynamics(BaseDynamics):
    """
    Diffusion Schrodinger Bridge (DSB / Iterative Proportional Fitting) dynamics
    parameterized by a linear `ReferenceProcess`:
        dX_t = (alpha(t) X_t + beta(t)) dt + sigma(t) dW_t,   t in [0, t_end].

    Conventions:
      - Both forward (`f`) and backward (`b`) networks accept physical forward
        time t in [0, t_end] and output drift per unit time.
      - t = 0 corresponds to the source/data distribution rho_0.
      - t = t_end corresponds to the target/prior distribution rho_1 (defaulting to R_0).
    """

    name: str = "ipf"

    def __init__(
        self,
        reference: ReferenceProcess,
        steps: int = 20,
        t_end: float = 1.0,
        t0: float = 0.0,
        schedule: str = "uniform",
    ) -> None:
        super().__init__(reference=reference, steps=steps, t_end=t_end)
        if schedule not in ("uniform", "sin2", "quadratic"):
            raise ValueError(
                f"Unsupported time schedule {schedule!r}; expected 'uniform' or 'sin2' or 'quadratic'"
            )
        self.schedule = schedule
        self.t0 = float(t0)
        self.h = self.t_end / max(self.steps, 1)

    # ------------------------------------------------------------------
    # Time Grid & Reference Primitives
    # ------------------------------------------------------------------

    def _time_grid(
        self,
        device: torch.device,
        reverse: bool = False,
        steps: Optional[int] = None,
    ) -> torch.Tensor:
        """Builds the 1D physical time grid [0, ..., t_end] (or reversed)."""
        n_steps = int(steps) if steps is not None else self.steps
        if self.schedule == "sin2":
            return sin2_time_grid(n_steps, device=device, reverse=reverse) * self.t_end

        if self.schedule == "quadratic":
            return (
                quadratic_time_grid(
                    n_steps,
                    device=device,
                    t0=self.t0,
                    reverse=reverse,
                    include_endpoint=True,
                )
                * self.t_end
            )

        return uniform_time_grid(
            n_steps, device=device, t_end=self.t_end, reverse=reverse
        )

    def _sigma_at(self, t: ScalarOrTensor, x: torch.Tensor) -> ScalarOrTensor:
        """Evaluates reference volatility sigma(t) broadcast-compatible with `x`."""
        sig = self.reference.sigma(t)
        if isinstance(sig, torch.Tensor):
            if sig.ndim == 0:
                return sig.to(device=x.device, dtype=x.dtype)
            return self.reference._time(sig, x)
        return float(sig)

    def reference_drift(self, x: torch.Tensor, t: ScalarOrTensor) -> torch.Tensor:
        """Evaluates forward reference drift f_t^{(0)}(x) = alpha(t) x + beta(t)."""
        return self.reference.drift(x, t)

    # ------------------------------------------------------------------
    # DSB Transition & Mean-Matching Target
    # ------------------------------------------------------------------

    @staticmethod
    def step_target(
        drift_next: torch.Tensor,
        noise: torch.Tensor,
        dt: float,
        sigma: ScalarOrTensor,
    ) -> torch.Tensor:
        """
        Computes the variance-stabilized DSB regression target for the opposite policy:
            u_target = -drift_next - (sigma / sqrt(dt)) * z.
        """
        return -drift_next - (sigma / math.sqrt(dt)) * noise

    def simulate_step(
        self,
        x: torch.Tensor,
        drift_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        t_curr: float,
        t_next: float,
        gen: Optional[torch.Generator] = None,
        memory_format: torch.memory_format = torch.contiguous_format,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Executes a single Euler-Maruyama transition from physical time `t_curr` to
        `t_next` under `drift_fn` and constructs the regression pair (x_next, t_next, target)
        for the opposite direction's network.
        """
        dt = abs(t_next - t_curr)
        b_size = x.shape[0]

        t_curr_tensor = torch.full((b_size, 1), t_curr, device=x.device, dtype=x.dtype)
        t_next_tensor = torch.full((b_size, 1), t_next, device=x.device, dtype=x.dtype)
        sigma_curr = self._sigma_at(t_curr_tensor, x)

        drift_curr = drift_fn(x, t_curr_tensor)
        z = randn_like_with_gen(x, gen, memory_format)
        x_next = euler_maruyama_step(x, drift_curr, dt, noise=z, sigma=sigma_curr)

        # Evaluate current policy at x_next with timestamp t_curr per J_b / J_f objectives
        drift_next = drift_fn(x_next, t_curr_tensor)
        target = self.step_target(drift_next, z, dt, sigma_curr)

        return x_next, t_next_tensor, target

    # ------------------------------------------------------------------
    # Training, Validation & Probe Objectives
    # ------------------------------------------------------------------

    def compute_loss(
        self,
        model: nn.Module,
        x_t: torch.Tensor,
        t: torch.Tensor,
        target_u: torch.Tensor,
        dt: Optional[ScalarOrTensor] = None,
    ) -> torch.Tensor:
        """
        Computes the variance-stabilized DSB objective:
            J = E[ dt * || model(x_t, t) - target_u ||^2 ].
        """
        pred_u = model(x_t, t)
        raw_loss = (pred_u - target_u) ** 2
        step_dt = self.h if dt is None else dt

        if isinstance(step_dt, torch.Tensor):
            dt_b = self.reference._time(step_dt, raw_loss)
            return torch.mean(dt_b * raw_loss)

        return torch.mean(raw_loss) * float(step_dt)

    def probe_loss(
        self,
        model: nn.Module,
        probe_tensors: Tuple[torch.Tensor, ...],
        idx: torch.Tensor,
        t: torch.Tensor,
        phase: str,
        gen: torch.Generator,
        memory_format: torch.memory_format = torch.contiguous_format,
    ) -> torch.Tensor:
        """Evaluates cache-staleness probe loss on fixed cached transition tuples."""
        x_t = probe_tensors[0][idx]
        t_net = probe_tensors[1][idx]
        target_u = probe_tensors[2][idx]
        dt = probe_tensors[3][idx] if len(probe_tensors) > 3 else self.h

        return self.compute_loss(
            model=model,
            x_t=x_t,
            t=t_net,
            target_u=target_u,
            dt=dt,
        )

    def validation_loss(
        self,
        model: nn.Module,
        z_batch: torch.Tensor,
        gen: torch.Generator,
        direction: str = "b",
        memory_format: torch.memory_format = torch.contiguous_format,
    ) -> Optional[torch.Tensor]:
        """
        Computes a single-trajectory-batch DSB validation loss when both policies
        are packed in `IterWrapper`; returns None for standalone single-policy eval.
        """
        if not (hasattr(model, "f") and hasattr(model, "b")):
            return None

        is_forward = direction == "f"
        grid = self._time_grid(z_batch.device, reverse=not is_forward)

        if is_forward:
            # Train/eval forward policy `f` using backward rollouts from R_0
            x = self.sample_prior(
                batch_size=z_batch.shape[0],
                shape=tuple(z_batch.shape[1:]),
                device=z_batch.device,
                gen=gen,
                memory_format=memory_format,
            )
            source_fn = model.b
            target_model = model.f
        else:
            # Train/eval backward policy `b` using forward rollouts from data x_0
            x = z_batch
            source_fn = model.f
            target_model = model.b

        total_loss = torch.zeros((), device=z_batch.device, dtype=torch.float32)
        for i in range(self.steps):
            t_curr = float(grid[i].item())
            t_next = float(grid[i + 1].item())
            dt = abs(t_next - t_curr)

            with torch.no_grad():
                x_next, t_next_tensor, target = self.simulate_step(
                    x=x,
                    drift_fn=source_fn,
                    t_curr=t_curr,
                    t_next=t_next,
                    gen=gen,
                    memory_format=memory_format,
                )
            total_loss = (
                total_loss
                + self.compute_loss(
                    model=target_model,
                    x_t=x_next,
                    t=t_next_tensor,
                    target_u=target,
                    dt=dt,
                ).float()
            )
            x = x_next

        return total_loss / max(self.steps, 1)

    # ------------------------------------------------------------------
    # Bidirectional SDE Simulation
    # ------------------------------------------------------------------

    def _total_progress_steps(
        self, n_samples: int, batch_size: int, **solver_kwargs: Any
    ) -> int:
        n_batches = math.ceil(n_samples / batch_size)
        steps = int(solver_kwargs.get("steps", self.steps))
        return n_batches * max(1, steps)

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
        mem_fmt = torch.channels_last if is_channels_last else torch.contiguous_format
        steps = int(solver_kwargs.get("steps", self.steps))
        grid = self._time_grid(device, reverse=not is_forward, steps=steps)

        # Select matching policy if an IterWrapper is passed
        if hasattr(model, "f") and hasattr(model, "b"):
            policy = model.f if is_forward else model.b
        else:
            policy = model

        if x_init is not None:
            x = x_init.to(device=device, memory_format=mem_fmt)
        else:
            if is_forward:
                raise ValueError(
                    "Forward DSB sampling (`is_forward=True`) requires `x_init`."
                )
            x = self.sample_prior(
                batch_size=n_samples,
                shape=shape,
                device=device,
                gen=g_init,
                memory_format=mem_fmt,
            )

        for i in range(steps):
            t_curr = float(grid[i].item())
            t_next = float(grid[i + 1].item())
            dt = abs(t_next - t_curr)

            t_tensor = torch.full((n_samples, 1), t_curr, device=device, dtype=x.dtype)
            sigma_curr = self._sigma_at(t_tensor, x)

            if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()

            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp
            ):
                drift = policy(x, t_tensor).to(dtype=x.dtype)

            is_last = i == steps - 1
            z = (
                None
                if (drop_last_noise and is_last)
                else randn_like_with_gen(x, g_step, mem_fmt)
            )
            x = euler_maruyama_step(x, drift, dt, noise=z, sigma=sigma_curr)

            if pbar is not None:
                pbar.update(1)

        return x
