from src.dynamics.base_dynamics import BaseDynamics
from src.dynamics.references import ReferenceProcess
from src.dynamics.utils import fill_normal_, run_ula

import torch
from torch import nn

import math
from typing import Any, Optional, Tuple, Union


class SCONEDynamics(BaseDynamics):
    """
    Full-Dual Neural Schrödinger Bridge via Joint Energy-Based Modeling (SCONE).

    Models the induced joint coupling:
        pi_{theta_1, theta_2}(dx, dy) \\propto exp(phi_{theta_1}(x) + psi_{theta_2}(y)) R_{01}(dx, dy)
    under an arbitrary linear SDE `ReferenceProcess` R (e.g., Brownian, VP-OU, Matched-OU),
    using coupled Unadjusted Langevin Algorithm (ULA) with exact joint reference scores:
        nabla_x log R_{01}(x, y) = (A_{01} / V_{01})(y - mu_{01}(x)) + nabla_x log R_0(x)
        nabla_y log R_{01}(x, y) = -(1 / V_{01})(y - mu_{01}(x)).
    """

    name: str = "scone"

    def __init__(
        self,
        reference: ReferenceProcess,
        ula_steps: int = 100,
        ula_step_size: float = 5e-3,
        eta_min: float = 1e-4,
        infer_steps: int = 1000,
        eta_max_infer: Optional[float] = None,
        eta_min_infer: Optional[float] = None,
        spatial_clip: float = 10.0,
        l2_reg: float = 1e-5,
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

        # Regularization & spatial gradient clipping
        self.spatial_clip = float(spatial_clip)
        self.l2_reg = float(l2_reg)
        self.gp_weight = float(gp_weight)

    @staticmethod
    def _unpack_potentials(model: Any) -> Tuple[nn.Module, nn.Module]:
        """Extracts (phi_model, psi_model) from a SCONEWrapper or 2-tuple of modules."""
        if hasattr(model, "phi") and hasattr(model, "psi"):
            return model.phi, model.psi
        if hasattr(model, "phi_model") and hasattr(model, "psi_model"):
            return model.phi_model, model.psi_model
        if isinstance(model, (tuple, list)) and len(model) == 2:
            return model[0], model[1]
        raise TypeError(
            "SCONEDynamics expects a wrapper with `.phi`/`.psi` attributes "
            f"or a (phi, psi) pair, got {type(model).__name__}."
        )

    # ------------------------------------------------------------------
    # Coupled Joint ULA Sampling: (x, y) ~ pi_{theta_1, theta_2}
    # ------------------------------------------------------------------
    def sample_joint_ula(
        self,
        phi_model: nn.Module,
        psi_model: nn.Module,
        x_init: Optional[torch.Tensor] = None,
        y_init: Optional[torch.Tensor] = None,
        batch_size: Optional[int] = None,
        shape: Optional[Tuple[int, ...]] = None,
        device: Optional[Union[str, torch.device]] = None,
        steps: Optional[int] = None,
        eta_max: Optional[float] = None,
        eta_min: Optional[float] = None,
        gen: Optional[torch.Generator] = None,
        drop_last_noise: bool = False,
        memory_format: torch.memory_format = torch.contiguous_format,
        use_amp: bool = False,
        amp_dtype: torch.dtype = torch.float16,
        pbar: Optional[Any] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Runs coupled annealed ULA targeting the joint coupling:
            pi_{theta_1, theta_2}(x, y) \\propto exp(phi_{theta_1}(x) + psi_{theta_2}(y)) R_{01}(x, y).
        """
        if x_init is None or y_init is None:
            if batch_size is None or shape is None:
                raise ValueError(
                    "Must provide `batch_size` and `shape` when `x_init` or `y_init` is None."
                )
            dev = torch.device(device if device is not None else "cpu")
            g = gen if gen is not None else torch.Generator(device=dev)
            x0, y0 = self.sample_reference_endpoints(
                batch_size=batch_size,
                shape=shape,
                device=dev,
                gen=g,
                memory_format=memory_format,
            )
            x = x0 if x_init is None else x_init
            y = y0 if y_init is None else y_init
        else:
            x = x_init
            y = y_init

        n_steps = int(steps if steps is not None else self.ula_steps)
        lr_max = float(eta_max if eta_max is not None else self.ula_step_size)
        lr_min = float(eta_min if eta_min is not None else self.eta_min)

        noise_x = torch.empty_like(x)
        noise_y = torch.empty_like(y)
        dev_type = x.device.type

        for i in range(n_steps):
            progress = i / max(1, n_steps - 1)
            current_eta = lr_max * ((lr_min / lr_max) ** progress)
            skip_noise = drop_last_noise and (i == n_steps - 1)

            if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()

            x = x.detach().requires_grad_(True)
            y = y.detach().requires_grad_(True)

            with torch.enable_grad():
                with torch.autocast(
                    device_type=dev_type,
                    dtype=amp_dtype,
                    enabled=use_amp,
                ):
                    phi_val = phi_model(x)
                    psi_val = psi_model(y)

                grad_phi = torch.autograd.grad(
                    outputs=phi_val.sum(),
                    inputs=x,
                    create_graph=False,
                )[0]
                grad_psi = torch.autograd.grad(
                    outputs=psi_val.sum(),
                    inputs=y,
                    create_graph=False,
                )[0]

            if self.spatial_clip > 0.0:
                grad_phi = grad_phi.clamp(-self.spatial_clip, self.spatial_clip)
                grad_psi = grad_psi.clamp(-self.spatial_clip, self.spatial_clip)

            ref_score_x, ref_score_y = self.reference.joint_scores_01(
                x.detach(), y.detach()
            )

            drift_x = grad_phi + ref_score_x
            drift_y = grad_psi + ref_score_y

            x = x.detach() + 0.5 * current_eta * drift_x
            y = y.detach() + 0.5 * current_eta * drift_y

            if not skip_noise:
                fill_normal_(noise_x, gen)
                fill_normal_(noise_y, gen)
                step_std = math.sqrt(current_eta)
                x = x + step_std * noise_x
                y = y + step_std * noise_y

            if pbar is not None:
                pbar.update(1)

        return x.detach(), y.detach()

    # ------------------------------------------------------------------
    # Conditional ULA Sampling: y ~ pi_{theta_1, theta_2}(. | x)
    # ------------------------------------------------------------------
    def sample_conditional_ula(
        self,
        psi_model: nn.Module,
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
        Runs annealed ULA targeting the conditional transport kernel for fixed x:
            pi_{theta_1, theta_2}(y | x) \\propto exp(psi_{theta_2}(y)) R_{1|0}(y | x).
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

        return run_ula(
            potential_fn=psi_model,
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
    # Reverse Conditional ULA Sampling: x ~ pi_{theta_1, theta_2}(. | y)
    # ------------------------------------------------------------------
    def sample_reverse_conditional_ula(
        self,
        phi_model: nn.Module,
        y: torch.Tensor,
        x_init: Optional[torch.Tensor] = None,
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
        Runs annealed ULA targeting the reverse conditional kernel for fixed data y:
            pi_{theta_1, theta_2}(x | y) \\propto exp(phi_{theta_1}(x)) R_{01}(x, y).
        """
        if x_init is None:
            g = gen if gen is not None else torch.Generator(device=y.device)
            x_init = self.reference.sample_reverse_posterior_01(
                x1=y,
                gen=g,
                memory_format=memory_format,
            )

        n_steps = int(steps if steps is not None else self.ula_steps)
        lr_max = float(eta_max if eta_max is not None else self.ula_step_size)
        lr_min = float(eta_min if eta_min is not None else self.eta_min)

        return run_ula(
            potential_fn=phi_model,
            ref_score_fn=lambda x_curr: self.reference.joint_scores_01(x_curr, y)[0],
            y_init=x_init,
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
    # Full-Dual Contrastive Objective
    # ------------------------------------------------------------------
    @staticmethod
    def _gradient_penalty(
        potential: nn.Module, x_real: torch.Tensor, x_fake: torch.Tensor
    ) -> torch.Tensor:
        x_r = x_real.detach().requires_grad_(True)
        x_f = x_fake.detach().requires_grad_(True)

        val_r = potential(x_r)
        val_f = potential(x_f)

        grad_r = torch.autograd.grad(
            outputs=val_r.sum(),
            inputs=x_r,
            create_graph=True,
            retain_graph=True,
        )[0]
        grad_f = torch.autograd.grad(
            outputs=val_f.sum(),
            inputs=x_f,
            create_graph=True,
            retain_graph=True,
        )[0]

        gp_r = grad_r.flatten(1).pow(2).sum(dim=1).mean()
        gp_f = grad_f.flatten(1).pow(2).sum(dim=1).mean()
        return gp_r + gp_f

    def compute_loss(
        self,
        phi_model: nn.Module,
        psi_model: nn.Module,
        x_real: torch.Tensor,
        y_real: torch.Tensor,
        x_fake: torch.Tensor,
        y_fake: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Computes empirical full-dual SCONE losses (minimization form):
            J_phi = E[phi(x_fake)] - E[phi(x_real)] + reg(phi)
            J_psi = E[psi(y_fake)] - E[psi(y_real)] + reg(psi)
        """
        x_r = x_real.detach()
        y_r = y_real.detach()
        x_f = x_fake.detach()
        y_f = y_fake.detach()

        phi_real = phi_model(x_r)
        phi_fake = phi_model(x_f)
        loss_phi = phi_fake.mean() - phi_real.mean()

        psi_real = psi_model(y_r)
        psi_fake = psi_model(y_f)
        loss_psi = psi_fake.mean() - psi_real.mean()

        if self.l2_reg > 0.0:
            loss_phi = loss_phi + self.l2_reg * (
                phi_real.pow(2).mean() + phi_fake.pow(2).mean()
            )
            loss_psi = loss_psi + self.l2_reg * (
                psi_real.pow(2).mean() + psi_fake.pow(2).mean()
            )

        if self.gp_weight > 0.0 and torch.is_grad_enabled():
            loss_phi = loss_phi + self.gp_weight * self._gradient_penalty(
                phi_model, x_r, x_f
            )
            loss_psi = loss_psi + self.gp_weight * self._gradient_penalty(
                psi_model, y_r, y_f
            )

        return loss_phi, loss_psi

    # ------------------------------------------------------------------
    # Inference / Generation
    # ------------------------------------------------------------------
    def _total_progress_steps(
        self, n_samples: int, batch_size: int, **solver_kwargs: Any
    ) -> int:
        n_batches = math.ceil(n_samples / batch_size)
        n_steps = int(
            solver_kwargs.get(
                "scone_steps", solver_kwargs.get("infer_steps", self.infer_steps)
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
        phi_model, psi_model = self._unpack_potentials(model)
        memory_format = (
            torch.channels_last if is_channels_last else torch.contiguous_format
        )

        n_steps = int(
            solver_kwargs.get(
                "scone_steps", solver_kwargs.get("infer_steps", self.infer_steps)
            )
        )
        eta_max = float(solver_kwargs.get("eta_max_infer", self.eta_max_infer))
        eta_min = float(solver_kwargs.get("eta_min_infer", self.eta_min_infer))

        if x_init is not None:
            x_cond = x_init.to(device=device, memory_format=memory_format)
            if is_forward:
                # Data -> Prior R_0: x ~ pi_{theta_1, theta_2}(. | y)
                return self.sample_reverse_conditional_ula(
                    phi_model=phi_model,
                    y=x_cond,
                    x_init=None,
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
            # Source R_0 -> Data: y ~ pi_{theta_1, theta_2}(. | x)
            return self.sample_conditional_ula(
                psi_model=psi_model,
                x=x_cond,
                y_init=None,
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

        # # Unconditional joint sampling (x, y) ~ pi_{theta_1, theta_2}, returning y
        # x0, y0 = self.sample_reference_endpoints(
        #     batch_size=n_samples,
        #     shape=shape,
        #     device=device,
        #     gen=g_init,
        #     memory_format=memory_format,
        # )
        # _, y_gen = self.sample_joint_ula(
        #     phi_model=phi_model,
        #     psi_model=psi_model,
        #     x_init=x0,
        #     y_init=y0,
        #     steps=n_steps,
        #     eta_max=eta_max,
        #     eta_min=eta_min,
        #     gen=g_step,
        #     drop_last_noise=drop_last_noise,
        #     memory_format=memory_format,
        #     use_amp=use_amp,
        #     amp_dtype=amp_dtype,
        #     pbar=pbar,
        # )
        # return y_gen

        x0 = self.sample_prior(
            batch_size=n_samples,
            shape=shape,
            device=device,
            gen=g_init,
            memory_format=memory_format,
        )

        return self.sample_conditional_ula(
            psi_model=psi_model,
            x=x0,
            y_init=None,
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
