from src.dynamics.ipf_dynamics import IPFDynamics
from src.models.components import EMAHelper, IterWrapper
from src.training.base_trainer import BaseTrainer
from src.utils import save_model, text_logger
from src.utils.seed import derive_seed

import torch
from torch import nn

import math
import time
from tqdm import tqdm
from typing import Any, Callable, Optional, Union


class IPFTrainer(BaseTrainer):
    """
    Iterative Proportional Fitting (Diffusion Schrodinger Bridge) Trainer.

    Conventions (identical for both forward `f` and backward `b` networks):
      - Both networks take physical forward time t in [0, t_end] as input.
      - Both networks output a drift per unit time.
      - Forward chain (t: 0 -> t_end):
            x_{k} = x_{k-1} + f(x_{k-1}, t_{k-1}) * dt_k + sigma(t_{k-1}) * sqrt(dt_k) * z_k
      - Backward chain (t: t_end -> 0):
            x_{k-1} = x_{k} + b(x_{k}, t_{k}) * dt_k + sigma(t_{k}) * sqrt(dt_k) * z_bar_k
    """

    logger = text_logger(__name__)

    def __init__(
        self,
        forward_model: nn.Module,
        backward_model: nn.Module,
        dataset: torch.utils.data.Dataset,
        forward_opt: torch.optim.Optimizer,
        backward_opt: torch.optim.Optimizer,
        dynamics: IPFDynamics,
        device: torch.device,
        metric_logger: Any,
        seed: int,
        batch_size: int = 256,
        num_cache_batches: int = 10,  # Number of dataset batches to cache per iteration
        refresh_every: int = 500,  # Regenerate the cache every N gradient steps
        grad_clip: float = 2.0,
        ema_mu: float = 0.999,
        lr_decay: bool = True,  # Cosine decay inside each inner training phase
        lr_final_ratio: float = 0.05,  # final_lr = ratio * base_lr
        use_amp: bool = True,
        use_ema: bool = True,
        use_compile: bool = True,
    ):
        super().__init__(
            dataset=dataset,
            batch_size=batch_size,
            seed=seed,
            device=device,
            metric_logger=metric_logger,
            dynamics=dynamics,
            use_amp=use_amp,
            use_scheduler=False,  # IPF manages per-phase cosine LR decay directly
        )

        self.model_type = "ipf"
        self.dynamics: IPFDynamics = dynamics

        self.f_opt = forward_opt
        self.b_opt = backward_opt
        self.sde_steps = dynamics.steps
        self.h = dynamics.h
        self.num_cache_batches = num_cache_batches
        self.refresh_every = refresh_every
        self.grad_clip = grad_clip
        self.lr_decay = lr_decay
        self.lr_final_ratio = lr_final_ratio
        self.use_ema = use_ema

        # Cache-simulation noise: one continuous stream, touched by nothing else.
        self.noise_gen = torch.Generator(device=self.device)
        self.noise_gen.manual_seed(derive_seed(self.seed, "ipf_cache_noise"))

        # Minibatch permutation stream inside each cache.
        self.perm_gen = torch.Generator(device=self.device)
        self.perm_gen.manual_seed(derive_seed(self.seed, "ipf_cache_perm"))

        self._init_cache_dataloader("ipf_shuffle")

        # Cache-staleness probe generator (re-seeded identically before/after refresh).
        self.probe_gen = torch.Generator(device=self.device)

        # AMP GradScalers for forward and backward models
        self.f_scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.b_scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        # Model setup (base, compiled, EMA, persistent cache sampler)
        self.f_model_base, self.f_model, self.f_ema, self.f_sampler = self._setup_model(
            model=forward_model,
            ema_mu=ema_mu,
            use_ema=use_ema,
            create_sampler=True,
            use_compile=use_compile,
        )
        self.b_model_base, self.b_model, self.b_ema, self.b_sampler = self._setup_model(
            model=backward_model,
            ema_mu=ema_mu,
            use_ema=use_ema,
            create_sampler=True,
            use_compile=use_compile,
        )

    def _make_iter_wrapper(
        self,
        f_model: nn.Module,
        b_model: nn.Module,
        direction: str,
    ) -> IterWrapper:
        """Builds an `IterWrapper` populated with metadata from `self.dynamics.reference`."""
        ref = self.dynamics.reference
        return IterWrapper(
            f_model=f_model,
            b_model=b_model,
            sigma=float(ref.sigma(0.0)),
            gamma=float(getattr(ref, "gamma", 1.0)),
            direction=direction,
            model_type=self.model_type,
            reference=ref.name,
        )

    # ------------------------------------------------------------------
    # Cache Generation
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _simulate_and_cache(
        self,
        source_model: nn.Module,
        src_ema: Optional[EMAHelper],
        sampler: nn.Module,
        direction: str,
        ipf_iteration: int,
    ):
        """
        Simulates trajectories of `source_model` along `direction` ('f' or 'b') and
        caches regression pairs (x_{next}, t_{next}, u_target) for the opposite policy.

        At iteration 1 in the forward direction (`l = 0`), trajectories follow the
        analytical forward reference drift f_t^{(0)}(x) = alpha(t) x + beta(t).
        """
        use_reference = ipf_iteration == 1 and direction == "f"
        is_forward = direction == "f"
        is_uniform = self.dynamics.schedule == "uniform"

        if not use_reference:
            if src_ema is not None:
                src_ema.copy_to(sampler)
            else:
                getattr(sampler, "_orig_mod", sampler).load_state_dict(
                    source_model.state_dict()
                )
            sampler.eval()

        def _get_drift(x_in: torch.Tensor, t_in: torch.Tensor) -> torch.Tensor:
            if use_reference:
                return self.dynamics.reference_drift(x_in, t_in)

            if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()

            with torch.autocast(
                device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
            ):
                return sampler(x_in, t_in).to(dtype=x_in.dtype)

        grid = self.dynamics._time_grid(self.device, reverse=not is_forward)

        # Pre-allocate contiguous cache buffers
        total_samples = self.num_cache_batches * self.batch_size * self.sde_steps
        X_cache = torch.empty(
            (total_samples, *self.data_shape),
            device=self.device,
            memory_format=self.memory_format,
        )
        T_cache = torch.empty((total_samples, 1), device=self.device)
        U_cache = torch.empty(
            (total_samples, *self.data_shape),
            device=self.device,
            memory_format=self.memory_format,
        )
        DT_cache = (
            None if is_uniform else torch.empty((total_samples, 1), device=self.device)
        )

        idx = 0
        for _ in tqdm(
            range(self.num_cache_batches),
            ascii=True,
            leave=False,
            position=0,
            desc=f"Simulating {direction.upper()} Cache",
        ):
            if is_forward:
                x0 = self._next_data()
                x = x0
            else:
                x0 = None
                x = self.dynamics.sample_prior(
                    batch_size=self.batch_size,
                    shape=self.data_shape,
                    device=self.device,
                    gen=self.noise_gen,
                    memory_format=self.memory_format,
                )

            b_size = x.shape[0]
            for i in range(self.sde_steps):
                t_curr = float(grid[i].item())
                t_next = float(grid[i + 1].item())

                if use_reference:
                    t_next_tensor = torch.full(
                        (b_size, 1), t_next, device=x.device, dtype=x.dtype
                    )
                    x_next = self.dynamics.reference.sample_conditional(
                        x_s=x,
                        s=t_curr,
                        t=t_next,
                        gen=self.noise_gen,
                        memory_format=self.memory_format,
                    )
                    cond_score = self.dynamics.reference.conditional_score(
                        x_t=x_next,
                        x_s=x0,
                        s=0.0,
                        t=t_next_tensor,
                    )
                    sigma_sq = self.dynamics.reference._time(
                        self.dynamics.reference.sigma_sq(t_next_tensor), x_next
                    )
                    target = (
                        -self.dynamics.reference_drift(x_next, t_next_tensor)
                        + sigma_sq * cond_score
                    )
                else:
                    x_next, t_next_tensor, target = self.dynamics.simulate_step(
                        x=x,
                        drift_fn=_get_drift,
                        t_curr=t_curr,
                        t_next=t_next,
                        gen=self.noise_gen,
                        memory_format=self.memory_format,
                    )

                X_cache[idx : idx + b_size] = x_next
                T_cache[idx : idx + b_size] = t_next_tensor
                U_cache[idx : idx + b_size] = target
                if DT_cache is not None:
                    DT_cache[idx : idx + b_size] = abs(t_next - t_curr)

                x = x_next
                idx += b_size

        if DT_cache is None:
            self._probe_tensors = (X_cache[:idx], T_cache[:idx], U_cache[:idx])
            return self._cache_iterator(X_cache[:idx], T_cache[:idx], U_cache[:idx])

        self._probe_tensors = (
            X_cache[:idx],
            T_cache[:idx],
            U_cache[:idx],
            DT_cache[:idx],
        )
        return self._cache_iterator(
            X_cache[:idx], T_cache[:idx], U_cache[:idx], DT_cache[:idx]
        )

    # ------------------------------------------------------------------
    # Inner Training Loop
    # ------------------------------------------------------------------
    def _train_cache(
        self,
        target_model: nn.Module,
        opt: torch.optim.Optimizer,
        ema_helper: Optional[EMAHelper],
        make_cache: Callable,
        direction: str,
        num_iter: int,
        ipf_iter: int,
    ) -> float:
        target_model.train()
        scaler = self.b_scaler if direction == "b" else self.f_scaler
        base_lrs = [g["lr"] for g in opt.param_groups]

        cache_iter = make_cache()
        if direction == "f":
            phase = "forward"
            desc = "Training Forward Model"
        else:
            phase = "backward"
            desc = "Training Backward Model"

        total_loss = torch.tensor(0.0, device=self.device)

        for it in tqdm(range(num_iter), ascii=True, desc=desc):
            if self.lr_decay:
                r = self.lr_final_ratio
                scale = r + (1.0 - r) * 0.5 * (1.0 + math.cos(math.pi * it / num_iter))
                for g, lr0 in zip(opt.param_groups, base_lrs):
                    g["lr"] = lr0 * scale

            if it > 0 and self.refresh_every and it % self.refresh_every == 0:
                pre_loss = self._probe_loss(target_model, self.model_type, phase)
                cache_iter = make_cache()
                post_loss = self._probe_loss(target_model, self.model_type, phase)
                self.track_cache_staleness(
                    pre_loss, post_loss, self.total_gradient_steps
                )

            batch = next(cache_iter)
            x_batch, t_batch, u_batch = batch[0], batch[1], batch[2]
            dt_batch = batch[3] if len(batch) > 3 else self.h

            opt.zero_grad(set_to_none=True)

            if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()

            with torch.autocast(
                device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
            ):
                loss = self.dynamics.compute_loss(
                    model=target_model,
                    x_t=x_batch,
                    t=t_batch,
                    target_u=u_batch,
                    dt=dt_batch,
                )

            self._optimize_step(
                target_model,
                opt,
                scaler,
                loss,
                ema_helper,
                log=True,
                phase=phase,
                epoch=ipf_iter,
            )

            total_loss += loss.detach().float()

        for g, lr0 in zip(opt.param_groups, base_lrs):
            g["lr"] = lr0

        return (total_loss / max(num_iter, 1)).item()

    @torch.no_grad()
    def _run_iter1_diagnostic(
        self,
        b_eval: nn.Module,
        save_dir: Optional[str] = None,
    ) -> None:
        """
        Iteration-1 diagnostic separating:
          1. Test A vs Test B: in-distribution X_1^{(0)} (radius ~17) vs prior N(0, I_d) (radius ~12)
          2. Time- & PCA-sliced drift variance explained across [0, 1] and PCs [0:20] vs [20:d]
        """
        import os
        from torchvision.utils import save_image

        b_eval.eval()
        ref = self.dynamics.reference
        n_diag = min(64, self.batch_size)
        out_dir = save_dir if save_dir is not None else "."
        os.makedirs(out_dir, exist_ok=True)

        # 1. Sample real whitened PCA vectors X_0 (expected L2 norm ~ sqrt(d) = 12.0)
        x0_real = self._next_data()[:n_diag]
        real_norm = x0_real.flatten(1).norm(dim=1).mean().item()

        # 2. Test A: Start reverse SDE from in-distribution forward endpoints X_1^{(0)} ~ R_{1|0}(. | X_0)
        x1_from_data = ref.sample_conditional(
            x_s=x0_real,
            s=0.0,
            t=self.dynamics.t_end,
            gen=self.probe_gen,
            memory_format=self.memory_format,
        )
        rec_in_dist = self.dynamics.generate(
            model=b_eval,
            x_init=x1_from_data,
            is_forward=False,
            device=self.device,
            batch_size=n_diag,
            verbose=False,
            step_seed=derive_seed(self.seed, "diag_test_a"),
            use_amp=self.use_amp,
        )

        # 3. Test B: Start reverse SDE from standard prior R_0 = N(0, I_d)
        x1_prior = self.dynamics.sample_prior(
            batch_size=n_diag,
            shape=self.data_shape,
            device=self.device,
            gen=self.probe_gen,
            memory_format=self.memory_format,
        )
        rec_prior = self.dynamics.generate(
            model=b_eval,
            x_init=x1_prior,
            is_forward=False,
            device=self.device,
            batch_size=n_diag,
            verbose=False,
            step_seed=derive_seed(self.seed, "diag_test_b"),
            use_amp=self.use_amp,
        )

        # 4. Quantitative shell radii & denoising MSE diagnostics
        x1_data_norm = x1_from_data.flatten(1).norm(dim=1).mean().item()
        x1_prior_norm = x1_prior.flatten(1).norm(dim=1).mean().item()
        rec_a_norm = rec_in_dist.flatten(1).norm(dim=1).mean().item()
        rec_b_norm = rec_prior.flatten(1).norm(dim=1).mean().item()

        mse_before = (x1_from_data - x0_real).pow(2).mean().item()
        mse_test_a = (rec_in_dist - x0_real).pow(2).mean().item()

        self.logger.info(
            f"[Diag Iter 1] Norms | Real X0: {real_norm:.2f} | "
            f"X1_data: {x1_data_norm:.2f} -> RecA: {rec_a_norm:.2f} (coord MSE {mse_before:.3f} -> {mse_test_a:.3f}) | "
            f"X1_prior: {x1_prior_norm:.2f} -> RecB: {rec_b_norm:.2f}"
        )

        # 5. Save side-by-side decoded image grids if dataset supports decode()
        if hasattr(self.dataset, "decode"):
            save_image(
                self.dataset.decode(x0_real),
                os.path.join(out_dir, "diag_iter1_real.png"),
                nrow=8,
            )
            save_image(
                self.dataset.decode(rec_in_dist),
                os.path.join(out_dir, "diag_iter1_testA_in_dist.png"),
                nrow=8,
            )
            save_image(
                self.dataset.decode(rec_prior),
                os.path.join(out_dir, "diag_iter1_testB_prior.png"),
                nrow=8,
            )

        # 6. Check drift target variance explained (1 - MSE / E[||u*||^2]) across time & PCA slices
        # For b_model == 0, gain = 0.0; for optimal Gaussian drift under Brownian(1), gain = t / (1 + t).
        for t_val in (0.02, 0.30, 0.85):
            t_tensor = torch.full(
                (n_diag, 1), t_val, device=self.device, dtype=x0_real.dtype
            )
            x_t = ref.sample_conditional(
                x_s=x0_real, s=0.0, t=t_val, gen=self.probe_gen
            )
            cond_score = ref.conditional_score(x_t=x_t, x_s=x0_real, s=0.0, t=t_tensor)
            sigma_sq = ref._time(ref.sigma_sq(t_tensor), x_t)
            u_star = (
                -self.dynamics.reference_drift(x_t, t_tensor) + sigma_sq * cond_score
            )

            with torch.autocast(
                device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
            ):
                u_pred = b_eval(x_t, t_tensor).float()

            err_sq = (u_pred - u_star).pow(2)
            ref_sq = u_star.pow(2)
            gain_all = (
                1.0
                - (
                    err_sq.sum(dim=1).mean() / ref_sq.sum(dim=1).mean().clamp_min(1e-8)
                ).item()
            )
            gain_top20 = (
                1.0
                - (
                    err_sq[:, :20].sum(dim=1).mean()
                    / ref_sq[:, :20].sum(dim=1).mean().clamp_min(1e-8)
                ).item()
            )
            gain_tail = (
                1.0
                - (
                    err_sq[:, 20:].sum(dim=1).mean()
                    / ref_sq[:, 20:].sum(dim=1).mean().clamp_min(1e-8)
                ).item()
            )

            self.logger.info(
                f"[Diag Iter 1] t={t_val:.2f} Drift Gain | All: {gain_all:+.3f} | "
                f"PCs 0..20: {gain_top20:+.3f} | PCs 20..144: {gain_tail:+.3f} "
                f"(Gaussian baseline: {t_val / (1.0 + t_val):.3f})"
            )

    # ------------------------------------------------------------------
    # Outer IPF Loop
    # ------------------------------------------------------------------
    def fit(
        self,
        ipf_iterations: int,
        inner_iterations: int = 5000,
        save_per: Optional[int] = None,
        save_path: Optional[str] = None,
        eval_per: Optional[int] = None,
        eval_callback: Optional[Callable] = None,
        use_wrapper: bool = False,
        eval_forward: bool = False,
    ):
        f_eval = self.f_ema.model if self.use_ema else self.f_model_base
        b_eval = self.b_ema.model if self.use_ema else self.b_model_base

        f_metrics = {}
        b_metrics = {}

        for n in range(1, ipf_iterations + 1):
            IPFTrainer.logger.debug(f"\n--- IPF Iteration {n}/{ipf_iterations} ---")

            # ==========================================
            # Phase 1: Simulate Forward -> Train Backward
            # ==========================================
            phase_start = time.time()
            b_loss = self._train_cache(
                self.b_model,
                self.b_opt,
                self.b_ema,
                lambda: self._simulate_and_cache(
                    self.f_model_base, self.f_ema, self.f_sampler, "f", n
                ),
                "b",
                inner_iterations,
                n,
            )
            b_time = time.time() - phase_start

            train_nfes = self.num_cache_batches * self.batch_size * self.sde_steps
            self.total_nfes += train_nfes

            b_metrics = {
                "loss": b_loss,
                "phase_time_sec": b_time,
                "train_nfes": train_nfes,
            }

            _run_eval = (
                eval_callback is not None
                and eval_per is not None
                and (n % eval_per == 0)
            )
            if _run_eval:
                _model_b = (
                    self._make_iter_wrapper(f_eval, b_eval, direction="b")
                    if use_wrapper
                    else b_eval
                )

                with self._isolated_global_rng(
                    derive_seed(self.seed, f"{self.model_type}_eval")
                ):
                    b_metrics.update(eval_callback(_model_b, direction="b", epoch=n))

                _log = self.logger.info
            else:
                _log = self.logger.debug

            self.log_phase_end("backward", n, b_metrics)

            qual_str = self._format_eval_str(b_metrics, _run_eval, prefix="B-")
            _log(f"Iteration {n} (Backward) | B-Loss: {b_loss:.4f} | {qual_str}")

            if n == 1:
                self._run_iter1_diagnostic(b_eval, save_dir=save_path)

            # ==========================================
            # Phase 2: Simulate Backward -> Train Forward
            # ==========================================
            phase_start = time.time()
            f_loss = self._train_cache(
                self.f_model,
                self.f_opt,
                self.f_ema,
                lambda: self._simulate_and_cache(
                    self.b_model_base, self.b_ema, self.b_sampler, "b", n
                ),
                "f",
                inner_iterations,
                n,
            )
            f_time = time.time() - phase_start
            self.total_nfes += train_nfes

            f_metrics = {
                "loss": f_loss,
                "phase_time_sec": f_time,
                "train_nfes": train_nfes,
            }
            if _run_eval and eval_forward:
                _model_f = (
                    self._make_iter_wrapper(f_eval, b_eval, direction="f")
                    if use_wrapper
                    else f_eval
                )

                with self._isolated_global_rng(
                    derive_seed(self.seed, f"{self.model_type}_eval")
                ):
                    f_metrics.update(eval_callback(_model_f, direction="f"))

            self.log_phase_end("forward", n, f_metrics)

            qual_str = self._format_eval_str(f_metrics, _run_eval, prefix="F-")
            _log(f"Iteration {n} (Forward) | F-Loss: {f_loss:.4f} | {qual_str}")

            # --- Outer-Loop Diagnostics ---
            self.track_parameter_drift(self.b_model, ipf_iter=n)
            self.track_path_consistency(self.f_model, self.b_model, ipf_iter=n)

            # --- Intermediate Checkpoint Saving ---
            _save_model = (
                save_per is not None and save_path is not None and (n % save_per == 0)
            )
            if _save_model:
                save_model(
                    b_eval,
                    f"{save_path}/{self.b_model_base.__class__.__name__}_backward_checkpoint_{n}.pth",
                )

        self.logger.debug(("-" * 100))

        if self.use_ema:
            self.f_ema.copy_to(self.f_model_base)
            self.b_ema.copy_to(self.b_model_base)

        self.log_compute_cost([self.f_model_base, self.b_model_base])

        if save_path:
            save_model(
                self.b_model_base,
                f"{save_path}/{self.b_model_base.__class__.__name__}_backward_final.pth",
            )
            save_model(
                self.f_model_base,
                f"{save_path}/{self.f_model_base.__class__.__name__}_forward_final.pth",
            )

        _model = (
            self._make_iter_wrapper(self.f_model_base, self.b_model_base, direction="b")
            if use_wrapper
            else self.b_model_base
        )

        return _model, {"f_metrics": f_metrics, "b_metrics": b_metrics}
