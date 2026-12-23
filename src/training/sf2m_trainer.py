from src.dynamics.sf2m_dynamics import SF2MDynamics
from src.models.components import SF2MInferenceWrapper
from src.training.base_trainer import BaseTrainer
from src.utils import save_model, text_logger
from src.utils.seed import derive_seed

import torch
from torch import nn

import time
from tqdm import tqdm
from typing import Any, Callable, Iterator, Optional, Tuple, Union, Dict


class SF2MTrainer(BaseTrainer):
    """
    Simulation-Free Score and Flow Matching ([SF]^2M) trainer backed by `SF2MDynamics`.
    """

    logger = text_logger(__name__)

    def __init__(
        self,
        u_model: nn.Module,
        s_model: nn.Module,
        dataset: torch.utils.data.Dataset,
        u_opt: torch.optim.Optimizer,
        s_opt: torch.optim.Optimizer,
        dynamics: SF2MDynamics,
        device: torch.device,
        metric_logger: Any,
        seed: int,
        batch_size: int = 256,
        num_cache_batches: Optional[int] = None,
        refresh_every: Optional[int] = None,
        grad_clip: float = 2.0,
        ema_mu: float = 0.999,
        use_scheduler: bool = True,
        warmup_steps: int = 500,
        min_lr_ratio: float = 0.01,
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
            use_scheduler=use_scheduler,
            warmup_steps=warmup_steps,
            min_lr_ratio=min_lr_ratio,
        )

        self.u_opt = u_opt
        self.s_opt = s_opt
        self.eps = dynamics.eps  # Read by BaseTrainer._probe_loss
        self.grad_clip = grad_clip
        self.use_ema = use_ema
        self.use_compile = bool(use_compile)

        if num_cache_batches is None:
            num_cache_batches = max(1, len(dataset) // batch_size)
        self.num_cache_batches = num_cache_batches
        self.refresh_every = refresh_every

        # Dedicated RNG streams
        self.noise_gen = torch.Generator(device=self.device).manual_seed(
            derive_seed(self.seed, "sf2m_cache_noise")
        )
        self.perm_gen = torch.Generator(device=self.device).manual_seed(
            derive_seed(self.seed, "sf2m_cache_perm")
        )
        self.bridge_gen = torch.Generator(device=self.device).manual_seed(
            derive_seed(self.seed, "sf2m_bridge_noise")
        )

        self._init_cache_dataloader("sf2m_shuffle")

        self.u_scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.s_scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.u_model_base, self.u_model, self.ema_u, self.u_sampler = self._setup_model(
            model=u_model,
            ema_mu=ema_mu,
            use_ema=use_ema,
            use_compile=self.use_compile,
            create_sampler=True,
        )
        self.s_model_base, self.s_model, self.ema_s, self.s_sampler = self._setup_model(
            model=s_model,
            ema_mu=ema_mu,
            use_ema=use_ema,
            use_compile=self.use_compile,
            create_sampler=True,
        )

    # ------------------------------------------------------------------
    # UTILS
    # ------------------------------------------------------------------
    def _run_eval_callback(
        self,
        eval_callback: Callable,
        u_eval: nn.Module,
        s_eval: nn.Module,
        epoch_tag: Optional[int] = None,
    ) -> Dict[str, Any]:
        u_eval.eval()
        s_eval.eval()
        with self._isolated_global_rng(derive_seed(self.seed, "sf2m_eval")):
            wrapper = SF2MInferenceWrapper(u_eval, s_eval)
            return eval_callback(wrapper, direction="b", epoch=epoch_tag, verbose=False)

    # ------------------------------------------------------------------
    # COUPLINGS
    # ------------------------------------------------------------------
    def _ot_iterator(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        """Infinite generator for online (entropic) OT coupling under the reference transition cost."""
        while True:
            x1 = self._next_data()
            x0 = self.dynamics.sample_prior(
                batch_size=x1.shape[0],
                shape=tuple(x1.shape[1:]),
                device=x1.device,
                gen=self.noise_gen,
                memory_format=self.memory_format,
            )
            yield self.dynamics.couple_endpoints(x0, x1, gen=self.perm_gen)

    # ------------------------------------------------------------------
    # SIMULATION AND CACHE
    # ------------------------------------------------------------------
    def _refresh_cache_with_probe(
        self, u_eval: nn.Module, s_eval: nn.Module
    ) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        u_eval.eval()
        s_eval.eval()
        probe_model = SF2MInferenceWrapper(u_eval, s_eval)
        has_prev = self._probe_tensors is not None
        pre_loss = self._probe_loss(probe_model, "sf2m", "sf2m") if has_prev else None
        cache_iter = self._build_cache()
        if has_prev:
            post_loss = self._probe_loss(probe_model, "sf2m", "sf2m")
            self.track_cache_staleness(pre_loss, post_loss, self.total_gradient_steps)
        return cache_iter

    def _sync_samplers(self) -> None:
        u_s = getattr(self.u_sampler, "_orig_mod", self.u_sampler)
        s_s = getattr(self.s_sampler, "_orig_mod", self.s_sampler)
        if self.use_ema:
            self.ema_u.copy_to(u_s)
            self.ema_s.copy_to(s_s)
        else:
            u_s.load_state_dict(self.u_model_base.state_dict())
            s_s.load_state_dict(self.s_model_base.state_dict())
        self.u_sampler.eval()
        self.s_sampler.eval()

    @torch.no_grad()
    def _build_cache(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Outer iterations >= 2: half of every cache batch is built from real data
        (x1 = data, x0_hat = reverse-time SDE endpoint at t=0); the other half from
        fresh prior samples x0 ~ R_0 (x1_hat = forward-time SDE endpoint at t=1).
        """
        n_total = self.num_cache_batches * self.batch_size
        X0 = torch.empty(
            (n_total, *self.data_shape),
            device=self.device,
            memory_format=self.memory_format,
        )
        X1 = torch.empty_like(X0)

        self._sync_samplers()
        sampler_model = SF2MInferenceWrapper(self.u_sampler, self.s_sampler)

        idx = 0
        for _ in tqdm(
            range(self.num_cache_batches),
            ascii=True,
            leave=False,
            position=0,
            desc="Building SF2M Cache",
        ):
            x1_real = self._next_data()
            b_size = x1_real.shape[0]
            half = b_size // 2

            x0_parts, x1_parts = [], []

            if half > 0:
                x1_b = x1_real[:half]
                x0_b = self.dynamics.generate(
                    model=sampler_model,
                    x_init=x1_b,
                    batch_size=x1_b.shape[0],
                    is_forward=True,
                    step_seed=self.noise_gen,
                    drop_last_noise=False,
                    use_amp=self.use_amp,
                    verbose=False,
                )
                x0_parts.append(x0_b)
                x1_parts.append(x1_b)

            n_fwd = b_size - half
            if n_fwd > 0:
                x0_f = self.dynamics.sample_prior(
                    batch_size=n_fwd,
                    shape=self.data_shape,
                    device=self.device,
                    gen=self.noise_gen,
                    memory_format=self.memory_format,
                )
                x1_f = self.dynamics.generate(
                    model=sampler_model,
                    x_init=x0_f,
                    batch_size=x0_f.shape[0],
                    is_forward=False,
                    step_seed=self.noise_gen,
                    drop_last_noise=False,
                    use_amp=self.use_amp,
                    verbose=False,
                )
                x0_parts.append(x0_f)
                x1_parts.append(x1_f)

            X0[idx : idx + b_size] = torch.cat(x0_parts, dim=0)
            X1[idx : idx + b_size] = torch.cat(x1_parts, dim=0)
            idx += b_size

        X0, X1 = X0[:idx], X1[:idx]
        if not (torch.isfinite(X0).all() and torch.isfinite(X1).all()):
            raise RuntimeError(
                "Non-finite values in the SF2M cache: the simulated SDE diverged."
            )

        self._probe_tensors = (X0, X1)
        return self._cache_iterator(X0, X1)

    # ------------------------------------------------------------------
    # TRAINING LOOP
    # ------------------------------------------------------------------
    def _train_inner_loop(
        self,
        cache_iter: Iterator[Tuple[torch.Tensor, torch.Tensor]],
        inner_iters: int,
        outer_idx: int,
        u_eval: nn.Module,
        s_eval: nn.Module,
        eval_callback: Optional[Callable] = None,
        eval_inner_per: Optional[int] = None,
        will_eval_at_end: bool = False,
    ) -> Tuple[float, float, float]:
        self.u_model.train()
        self.s_model.train()
        tot_u = torch.zeros((), device=self.device)
        tot_s = torch.zeros((), device=self.device)

        u_base_lrs = [g["lr"] for g in self.u_opt.param_groups]
        s_base_lrs = [g["lr"] for g in self.s_opt.param_groups]
        u_sched = self._build_scheduler(self.u_opt, inner_iters)
        s_sched = self._build_scheduler(self.s_opt, inner_iters)

        with tqdm(
            total=inner_iters,
            ascii=True,
            dynamic_ncols=True,
            desc="Training SF2M Inner Loop",
        ) as pbar:
            for it in range(inner_iters):
                if (
                    outer_idx > 1
                    and self.refresh_every is not None
                    and self.refresh_every > 0
                    and it > 0
                    and (it % self.refresh_every == 0)
                ):
                    pbar.clear()
                    cache_iter = self._refresh_cache_with_probe(u_eval, s_eval)
                    if not pbar.disable:
                        pbar.fp.write("\r")
                        pbar.fp.flush()

                    # Restore train mode (important when use_ema=False, where eval == base)
                    self.u_model.train()
                    self.s_model.train()
                    pbar.refresh()

                x_prior, x_data = next(cache_iter)

                loss_v, loss_eps = self.dynamics.compute_loss(
                    model=self.u_model,
                    x0=x_prior,
                    x1=x_data,
                    s_model=self.s_model,
                    gen=self.bridge_gen,
                    memory_format=self.memory_format,
                    use_amp=self.use_amp,
                    amp_dtype=self.amp_dtype,
                )

                self._optimize_step(
                    base_model=self.u_model_base,
                    opt=self.u_opt,
                    scaler=self.u_scaler,
                    loss=loss_v,
                    ema=self.ema_u,
                    log=True,
                    phase="sf2m",
                    epoch=outer_idx,
                    scheduler=u_sched,
                )

                self._optimize_step(
                    base_model=self.s_model_base,
                    opt=self.s_opt,
                    scaler=self.s_scaler,
                    loss=loss_eps,
                    ema=self.ema_s,
                    log=False,
                    scheduler=s_sched,
                )

                tot_u += loss_v.detach()
                tot_s += loss_eps.detach()
                pbar.update(1)

                step = it + 1
                run_inner_eval = (
                    eval_callback is not None
                    and eval_inner_per is not None
                    and eval_inner_per > 0
                    and (step % eval_inner_per == 0)
                    and not (will_eval_at_end and step == inner_iters)
                )
                if run_inner_eval:
                    pbar.clear()
                    _inner_epoch = step  # None
                    inner_metrics = self._run_eval_callback(
                        eval_callback, u_eval, s_eval, _inner_epoch
                    )
                    if not pbar.disable:
                        pbar.fp.write("\r")
                        pbar.fp.flush()

                    self.u_model.train()
                    self.s_model.train()

                    if hasattr(self.metric_logger, "log"):
                        payload = {
                            f"sf2m_inner/{k}": (
                                v.item() if isinstance(v, torch.Tensor) else v
                            )
                            for k, v in inner_metrics.items()
                        }
                        payload["global_step"] = self.total_gradient_steps
                        payload["ipf_iteration"] = outer_idx
                        payload["inner_step"] = step
                        self.metric_logger.log(payload)

                    avg_u = float((tot_u / step).item())
                    avg_s = float((tot_s / step).item())
                    qual_str = self._format_eval_str(inner_metrics, run_eval=True)
                    self.logger.info(
                        f"Outer {outer_idx} | Step {step}/{inner_iters} "
                        f"| Loss: {avg_u + avg_s:.4f} (u={avg_u:.4f}, s={avg_s:.4f}) | {qual_str}"
                    )
                    pbar.refresh()

        # Reset peak LRs for the next outer iteration
        if self.use_scheduler:
            for g, lr0 in zip(self.u_opt.param_groups, u_base_lrs):
                g["lr"] = lr0
                g.pop("initial_lr", None)
            for g, lr0 in zip(self.s_opt.param_groups, s_base_lrs):
                g["lr"] = lr0
                g.pop("initial_lr", None)

        l_u, l_s = (torch.stack([tot_u, tot_s]) / inner_iters).tolist()
        return l_u + l_s, l_u, l_s

    def fit(
        self,
        outer_iterations: int,
        inner_iterations: int = 5000,
        save_per: Optional[int] = None,
        save_path: Optional[str] = None,
        eval_per: Optional[int] = None,
        eval_callback: Optional[Callable] = None,
        eval_inner_per: Optional[int] = None,
    ):
        u_eval = self.ema_u.model if self.use_ema else self.u_model_base
        s_eval = self.ema_s.model if self.use_ema else self.s_model_base
        metrics = {}

        for n in range(1, outer_iterations + 1):
            self.logger.debug(f"\n--- SF2M Outer Iteration {n}/{outer_iterations} ---")
            phase_start = time.time()

            if n == 1:
                cache_iter = self._ot_iterator()
            else:
                cache_iter = self._refresh_cache_with_probe(u_eval, s_eval)

            _run_eval = (
                eval_callback is not None
                and eval_per is not None
                and (n % eval_per == 0)
            )
            loss, loss_u, loss_s = self._train_inner_loop(
                cache_iter=cache_iter,
                inner_iters=inner_iterations,
                outer_idx=n,
                u_eval=u_eval,
                s_eval=s_eval,
                eval_callback=eval_callback,
                eval_inner_per=eval_inner_per,
                will_eval_at_end=_run_eval,
            )
            del cache_iter

            metrics = {
                "loss": loss,
                "loss_u": loss_u,
                "loss_s": loss_s,
                "phase_time_sec": time.time() - phase_start,
            }

            _run_eval = (
                eval_callback is not None
                and eval_per is not None
                and (n % eval_per == 0)
            )
            if _run_eval:
                metrics.update(
                    self._run_eval_callback(eval_callback, u_eval, s_eval, epoch_tag=n)
                )
                _log = self.logger.info
            else:
                _log = self.logger.debug

            self.log_phase_end("sf2m", n, metrics)
            self.track_parameter_drift(self.u_model_base, ipf_iter=n)

            qual_str = self._format_eval_str(metrics, _run_eval)
            _log(f"Outer Loop {n} | Loss: {loss:.4f} | {qual_str}")

            if save_per is not None and save_path is not None and (n % save_per == 0):
                save_model(u_eval, f"{save_path}/SF2M_u_checkpoint_{n}.pth")
                save_model(s_eval, f"{save_path}/SF2M_s_checkpoint_{n}.pth")

        self.logger.debug("-" * 100)

        if self.use_ema:
            self.ema_u.copy_to(self.u_model_base)
            self.ema_s.copy_to(self.s_model_base)

        self.log_compute_cost([self.u_model_base, self.s_model_base])

        if save_path:
            save_model(
                self.u_model_base,
                f"{save_path}/{self.u_model_base.__class__.__name__}_backward_final.pth",
            )
            save_model(
                self.s_model_base,
                f"{save_path}/{self.s_model_base.__class__.__name__}_forward_final.pth",
            )

        final_wrapper = SF2MInferenceWrapper(self.u_model_base, self.s_model_base)

        return final_wrapper, {"metrics": metrics}
