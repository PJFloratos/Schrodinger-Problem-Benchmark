from src.dynamics.base_dynamics import BaseDynamics
from src.dynamics.references import ReferenceProcess
from src.dynamics.utils import run_ula

import torch
from torch import nn

import math
from typing import Any, Optional, Tuple


class EBMDynamics(BaseDynamics):
    """
    Neural Static Schrödinger Bridge via Energy-Based Modeling (Semi-Dual).

    Models the induced coupling conditional:
        pi_theta(dy | x) \propto exp(psi_theta(y)) R_{01}(dy | x)
    under an arbitrary linear SDE `ReferenceProcess` R (e.g., Brownian or VP-OU),
    using Unadjusted Langevin Algorithm (ULA) with exact reference transition score:
        nabla_y log R_{01}(y | x) = (mu_{01}(x) - y) / V_{01}.
    """

    name: str = "ebm"

    def __init__(
        self,
        reference: ReferenceProcess,
        ula_steps: int = 50,
        ula_step_size: float = 1e-3,
        eta_min: float = 1e-4,
        infer_steps: int = 1000,
        eta_max_infer: Optional[float] = None,
        eta_min_infer: Optional[float] = None,
        spatial_clip: float = 10.0,
        l2_reg: float = 1e-4,
        gp_weight: float = 0.0,
        t_end: float = 1.0,
    ) -> None:
        super().__init__(reference=reference, steps=infer_steps, t_end=t_end)

        # Training ULA parameters (short-run persistent chains)
        self.ula_steps = int(ula_steps)
        self.ula_step_size = float(ula_step_size)
        self.eta_min = float(eta_min)

        # Inference ULA parameters (long-run sampling)
        self.infer_steps = int(infer_steps)
        self.eta_max_infer = float(
            eta_max_infer if eta_max_infer is not None else ula_step_size
        )
        self.eta_min_infer = float(
            eta_min_infer if eta_min_infer is not None else eta_min
        )

        # Regularization & gradient clipping
        self.spatial_clip = float(spatial_clip)
        self.l2_reg = float(l2_reg)
        self.gp_weight = float(gp_weight)

    # ------------------------------------------------------------------
    # Conditional ULA Sampling
    # ------------------------------------------------------------------
    def sample_conditional_ula(
        self,
        model: nn.Module,
        x: torch.Tensor,
        y_init: Optional[torch.Tensor] = None,
        steps: Optional[int] = None,
        eta_max: Optional[float] = None,
        eta_min: Optional[float] = None,
        gen: Optional[torch.Generator] = None,
        drop_last_noise: bool = False,
        memory_format: torch.memory_format = torch.contiguous_format,
        use_amp: bool = False,
        amp_dtype: torch.dtype = torch.float16,
        pbar: Optional[Any] = None,
    ) -> torch.Tensor:
        """
        Runs annealed ULA targeting pi_theta(. | x) \\propto exp(psi_theta(y)) R_{1|0}(y | x).
        """
        if y_init is None:
            g = gen if gen is not None else torch.Generator(device=x.device)
            y_init = self.reference.sample_conditional(
                x_s=x,
                s=0.0,
                t=1.0,
                gen=g,
                memory_format=memory_format,
            )

        n_steps = int(steps if steps is not None else self.ula_steps)
        lr_max = float(eta_max if eta_max is not None else self.ula_step_size)
        lr_min = float(eta_min if eta_min is not None else self.eta_min)

        mu_01 = self.reference.mu(x, 0.0, 1.0)
        v_01 = self.reference._time(self.reference.V(0.0, 1.0), x)

        return run_ula(
            potential_fn=model,
            ref_score_fn=lambda y_curr: self.reference.conditional_score(
                x_t=y_curr, x_s=x, s=0.0, t=1.0
            ),
            y_init=y_init,
            steps=n_steps,
            eta_max=lr_max,
            eta_min=lr_min,
            gen=gen,
            drop_last_noise=drop_last_noise,
            spatial_clip=self.spatial_clip,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            pbar=pbar,
        )

    # ------------------------------------------------------------------
    # Semi-Dual Contrastive Objective
    # ------------------------------------------------------------------
    def compute_loss(
        self,
        model: nn.Module,
        y_real: torch.Tensor,
        y_fake: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes empirical semi-dual EBM loss:
            J_hat(theta) = E[psi_theta(y_fake)] - E[psi_theta(y_real)]
                         + l2_reg * (E[psi_theta(y_real)^2] + E[psi_theta(y_fake)^2])
                         + gp_weight * (E[||nabla psi_theta(y_real)||^2] + E[||nabla psi_theta(y_fake)||^2])
        """
        use_gp = self.gp_weight > 0.0 and torch.is_grad_enabled()

        y_real_in = y_real.detach().requires_grad_(use_gp)
        y_fake_in = y_fake.detach().requires_grad_(use_gp)

        psi_real = model(y_real_in)
        psi_fake = model(y_fake_in)

        # Semi-dual contrastive divergence (minimization form)
        loss = psi_fake.mean() - psi_real.mean()

        # Two-sided quadratic potential anchor
        if self.l2_reg > 0.0:
            loss = loss + self.l2_reg * (
                psi_real.pow(2).mean() + psi_fake.pow(2).mean()
            )

        # Two-sided full-space gradient penalty
        if use_gp:
            grad_real = torch.autograd.grad(
                outputs=psi_real.sum(),
                inputs=y_real_in,
                create_graph=True,
                retain_graph=True,
            )[0]
            grad_fake = torch.autograd.grad(
                outputs=psi_fake.sum(),
                inputs=y_fake_in,
                create_graph=True,
                retain_graph=True,
            )[0]

            gp_real = grad_real.flatten(1).pow(2).sum(dim=1).mean()
            gp_fake = grad_fake.flatten(1).pow(2).sum(dim=1).mean()
            loss = loss + self.gp_weight * (gp_real + gp_fake)

        return loss

    # ------------------------------------------------------------------
    # Inference / Generation
    # ------------------------------------------------------------------
    def _total_progress_steps(
        self, n_samples: int, batch_size: int, **solver_kwargs: Any
    ) -> int:
        n_batches = math.ceil(n_samples / batch_size)
        n_steps = int(
            solver_kwargs.get(
                "ebm_steps", solver_kwargs.get("infer_steps", self.infer_steps)
            )
        )
        return n_batches * max(1, n_steps)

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

        if x_init is not None:
            x = x_init.to(device=device, memory_format=memory_format)
            y0 = None  # sample_conditional_ula draws y0 ~ R_{1|0}(. | x)
        else:
            x, y0 = self.sample_reference_endpoints(
                batch_size=n_samples,
                shape=shape,
                device=device,
                gen=g_init,
                memory_format=memory_format,
            )

        n_steps = int(
            solver_kwargs.get(
                "ebm_steps", solver_kwargs.get("infer_steps", self.infer_steps)
            )
        )
        eta_max = float(solver_kwargs.get("eta_max_infer", self.eta_max_infer))
        eta_min = float(solver_kwargs.get("eta_min_infer", self.eta_min_infer))

        return self.sample_conditional_ula(
            model=model,
            x=x,
            y_init=y0,
            steps=n_steps,
            eta_max=eta_max,
            eta_min=eta_min,
            gen=g_step,
            drop_last_noise=drop_last_noise,
            memory_format=memory_format,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            pbar=pbar,
        )
