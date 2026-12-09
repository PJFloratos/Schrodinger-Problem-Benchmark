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


class LightSBMDynamics(BaseDynamics):
    """
    Training objective and sampling physics for Light Schrodinger Bridge Matching
    (LightSB-M) under a general affine linear SDE ReferenceProcess.
    """

    name: str = "lightsbm"

    def __init__(
        self,
        reference: ReferenceProcess,
        steps: int = 100,
        t_end: float = 1.0,
        use_ot: bool = True,
        ot_method: str = "exact",
        eps_t: float = 1e-4,
        exact_sample: bool = False,
    ) -> None:
        super().__init__(reference=reference, steps=steps, t_end=t_end)
        self.use_ot = bool(use_ot)
        self.ot_method = str(ot_method)
        self.eps_t = float(eps_t)
        self.exact_sample = bool(exact_sample)

    def compute_loss(
        self,
        model: nn.Module,
        z_batch: torch.Tensor,
        gen: torch.Generator,
        memory_format: torch.memory_format = torch.contiguous_format,
        x0_batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Computes the stabilized LightSB-M bridge-matching objective:
            J(theta) = E[ (V_{t1} / V_{01}) * || u_theta(t, x_t) - u_t(x_t | x_0, x_1) ||^2 ]
        """
        x1 = z_batch
        B = x1.shape[0]
        shape = tuple(x1.shape[1:])
        device = x1.device

        # 1. Sample source batch x_0 ~ R_0 (unless explicit source batch x0_batch is given)
        if x0_batch is None:
            x0 = self.sample_prior(
                batch_size=B,
                shape=shape,
                device=device,
                gen=gen,
                memory_format=memory_format,
            )
        else:
            x0 = x0_batch

        # 2. Optional minibatch EOT coupling under reference ground cost ||x_1 - mu_{01}(x_0)||^2
        if self.use_ot:
            mu_01_cost = self.reference.mu(x0, 0.0, 1.0)
            x0, x1 = couple_minibatch(x0, x1, method=self.ot_method, cost_x0=mu_01_cost)

        # 3. Sample time t ~ U[eps_t, 1 - eps_t] and bridge state x_t ~ R_{t|01}(. | x_0, x_1)
        u = torch.rand(B, device=device, dtype=torch.float32, generator=gen)
        t = self.eps_t + (1.0 - 2.0 * self.eps_t) * u

        x_t, eps = self.reference.sample_bridge(
            x0=x0,
            x1=x1,
            t=t,
            gen=gen,
            memory_format=memory_format,
            return_noise=True,
        )

        # 4. Evaluate reparameterized conditional control drift target:
        #    u_t(x_t | x_0, x_1) = (sigma_t^2 A_{t1} / V_{01}) (x_1 - mu_{01}(x_0))
        #                          - sigma_t^2 A_{t1}^2 sqrt(V_{0t} / (V_{01} V_{t1})) eps
        v01 = self.reference._time(self.reference.V(0.0, 1.0), x_t)
        v0t = self.reference._time(self.reference.V(0.0, t), x_t)
        v_t1 = self.reference._time(self.reference.V(t, 1.0), x_t)
        a_t1 = self.reference._time(self.reference.A(t, 1.0), x_t)
        sigma_sq_t = self.reference._time(self.reference.sigma_sq(t), x_t)

        mu_01 = self.reference.mu(x0, 0.0, 1.0)
        noise_scale = torch.sqrt((v0t / (v01 * v_t1)).clamp_min(0.0))

        u_target = (sigma_sq_t * a_t1 / v01) * (x1 - mu_01) - (
            sigma_sq_t * (a_t1**2) * noise_scale
        ) * eps

        # 5. Predict analytical control drift u_theta(t, x_t) and weight by lambda(t) = V_{t1} / V_{01}
        u_pred = model(x_t, t)
        lam = v_t1 / v01

        sq_err = (u_pred.float() - u_target.float()).pow(2)
        return torch.mean(lam.float() * sq_err)

    def validation_loss(
        self,
        model: nn.Module,
        z_batch: torch.Tensor,
        gen: torch.Generator,
        direction: str = "b",
        memory_format: torch.memory_format = torch.contiguous_format,
    ) -> Optional[torch.Tensor]:
        """Evaluates the stabilized LightSB-M bridge-matching loss on a validation batch."""
        return self.compute_loss(
            model=model,
            z_batch=z_batch,
            gen=gen,
            memory_format=memory_format,
        )

    def _total_progress_steps(
        self, n_samples: int, batch_size: int, **solver_kwargs: Any
    ) -> int:
        n_batches = math.ceil(n_samples / batch_size)
        if solver_kwargs.get("exact_sample", self.exact_sample):
            return n_batches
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
        """
        Generates samples by integrating the controlled forward SDE:
            dX_t = (f_t(X_t) + u_theta(t, X_t)) dt + sigma(t) dW_t,   t in [0, 1 - delta]
        Pass `exact_sample=True` to bypass SDE discretization and sample x_1 ~ pi_theta(x_1 | x_0)
        directly in one step.
        """
        mem_fmt = torch.channels_last if is_channels_last else torch.contiguous_format
        exact_sample = bool(solver_kwargs.get("exact_sample", self.exact_sample))
        steps = int(solver_kwargs.get("steps", self.steps))
        clip_delta = float(solver_kwargs.get("eps_t", self.eps_t))

        # 1. Initialize X_0 ~ R_0 (or use provided x_init)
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

        # 2. Optional exact one-step conditional sampling x_1 ~ pi_theta(x_1 | x_0)
        if exact_sample:
            base_model = getattr(model, "_orig_mod", model)
            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp
            ):
                x = base_model.sample_x1(x, gen=g_step)
            if pbar is not None:
                pbar.update(1)
            return x

        # 3. Euler-Maruyama trajectory integration over [0, min(t_end, 1 - clip_delta)]
        effective_t_end = min(self.t_end, 1.0 - clip_delta)
        grid = uniform_time_grid(
            steps=steps, device=device, t_end=effective_t_end, reverse=False
        )
        B = x.shape[0]
        t_batch = torch.empty(B, device=device, dtype=torch.float32)

        for i in range(steps):
            t_curr = grid[i]
            h = float((grid[i + 1] - t_curr).item())
            t_batch.fill_(t_curr)

            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp
            ):
                u_theta = model(x, t_batch)

            total_drift = self.reference.drift(x, t_batch) + u_theta
            sigma_t = self.reference._to(self.reference.sigma(t_batch), x)

            if drop_last_noise and (i == steps - 1):
                noise = None
            else:
                noise = randn_like_with_gen(x, gen=g_step, memory_format=mem_fmt)

            x = euler_maruyama_step(
                x=x,
                drift=total_drift,
                h=h,
                noise=noise,
                sigma=sigma_t,
            )

            if pbar is not None:
                pbar.update(1)

        return x
