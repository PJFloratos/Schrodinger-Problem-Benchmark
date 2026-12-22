from src.dynamics.fbsde_dynamics import FBSDEDynamics
from src.models.components import EMAHelper
from src.training.ipf_trainer import IPFTrainer
from src.utils.log import text_logger
from src.utils.seed import derive_seed

import torch
from torch import nn

import math
from tqdm import tqdm
from typing import Any, Callable, Optional


class FBSDETrainer(IPFTrainer):
    """
    Likelihood Training of Forward-Backward SDEs (SB-FBSDE).
    Inherits outer-loop orchestration (`fit`) from `IPFTrainer`, overriding cache
    simulation and inner training loops to delegate SDE physics and divergence
    objectives to `FBSDEDynamics`.
    """

    logger = text_logger(__name__)

    def __init__(
        self,
        forward_model: nn.Module,
        backward_model: nn.Module,
        dataset: torch.utils.data.Dataset,
        forward_opt: torch.optim.Optimizer,
        backward_opt: torch.optim.Optimizer,
        dynamics: FBSDEDynamics,
        device: torch.device,
        metric_logger: Any,
        seed: int,
        batch_size: int = 256,
        num_cache_batches: int = 10,
        refresh_every: int = 500,
        grad_clip: float = 2.0,
        ema_mu: float = 0.999,
        lr_decay: bool = True,
        lr_final_ratio: float = 0.05,
        use_amp: bool = True,
        use_ema: bool = True,
        use_compile: bool = False,  # Default False for double-autograd safety
        use_dsm_warmup: bool = True,
        stage1_b_iters: Optional[int] = None,
    ):
        # Skip IPFTrainer.__init__ and call BaseTrainer.__init__ directly
        super(IPFTrainer, self).__init__(
            dataset=dataset,
            batch_size=batch_size,
            seed=seed,
            device=device,
            metric_logger=metric_logger,
            dynamics=dynamics,
            use_amp=use_amp,
            use_scheduler=False,  # Per-phase cosine LR decay managed in _train_cache
        )

        self.model_type = "fbsde"
        self.dynamics: FBSDEDynamics = dynamics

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
        self.use_dsm_warmup = bool(use_dsm_warmup)
        self.stage1_b_iters = (
            int(stage1_b_iters) if stage1_b_iters is not None else None
        )

        # Cache-simulation noise stream
        self.noise_gen = torch.Generator(device=self.device)
        self.noise_gen.manual_seed(derive_seed(self.seed, "sbfbsde_cache_noise"))

        # Minibatch permutation stream inside each cache
        self.perm_gen = torch.Generator(device=self.device)
        self.perm_gen.manual_seed(derive_seed(self.seed, "sbfbsde_cache_perm"))

        self._init_cache_dataloader("sbfbsde_shuffle")

        # Keep GradScalers disabled because _train_cache runs strictly in FP32
        # (AMP remains active for no-grad cache simulation and generation).
        self.f_scaler = torch.amp.GradScaler("cuda", enabled=False)
        self.b_scaler = torch.amp.GradScaler("cuda", enabled=False)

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
        is_forward = direction == "f"
        use_reference = ipf_iteration == 1 and is_forward

        if not use_reference:
            if src_ema is not None:
                src_ema.copy_to(sampler)
            else:
                getattr(sampler, "_orig_mod", sampler).load_state_dict(
                    source_model.state_dict()
                )
            sampler.eval()

        def _get_control(x_in: torch.Tensor, t_in: torch.Tensor) -> torch.Tensor:
            if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()
            with torch.autocast(
                device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
            ):
                return sampler(x_in, t_in).to(dtype=x_in.dtype)

        ts = self.dynamics.time_grid(self.device, reverse=False)
        hs = self.dynamics.bin_widths(ts)
        n_pts = ts.shape[0]
        order = range(n_pts) if is_forward else range(n_pts - 1, -1, -1)

        total_samples = self.num_cache_batches * self.batch_size * n_pts
        X_cache = torch.empty(
            (total_samples, *self.data_shape),
            device=self.device,
            memory_format=self.memory_format,
        )
        T_cache = torch.empty((total_samples, 1), device=self.device)
        Z_impt_cache = torch.empty(
            (total_samples, *self.data_shape),
            device=self.device,
            memory_format=self.memory_format,
        )
        H_cache = torch.empty((total_samples, 1), device=self.device)

        # if use_reference:
        #     Z_impt_cache.zero_()
        write_dsm = use_reference and self.use_dsm_warmup
        if use_reference and not write_dsm:
            Z_impt_cache.zero_()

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
                x = self.dynamics.initial_forward_step(
                    x0=x0,
                    control_fn=None if use_reference else _get_control,
                    gen=self.noise_gen,
                    memory_format=self.memory_format,
                )
            else:
                x = self.dynamics.sample_prior(
                    batch_size=self.batch_size,
                    shape=self.data_shape,
                    device=self.device,
                    gen=self.noise_gen,
                    memory_format=self.memory_format,
                )

            b_size = x.shape[0]
            for k in order:
                t_curr = float(ts[k].item())
                t_tensor = torch.full(
                    (b_size, 1), t_curr, device=self.device, dtype=x.dtype
                )

                # Cache BEFORE stepping at the exact physical time t_curr
                X_cache[idx : idx + b_size] = x
                T_cache[idx : idx + b_size] = t_tensor
                H_cache[idx : idx + b_size] = hs[k]

                # if use_reference:
                #     z_impt = None
                # else:
                #     z_impt = _get_control(x, t_tensor)
                #     Z_impt_cache[idx : idx + b_size] = z_impt
                if use_reference:
                    if write_dsm:
                        Z_impt_cache[idx : idx + b_size] = (
                            self.dynamics.compute_dsm_target(
                                x_t=x,
                                x0=x0,
                                t=t_tensor,
                            )
                        )
                    z_impt = None
                else:
                    z_impt = _get_control(x, t_tensor)
                    Z_impt_cache[idx : idx + b_size] = z_impt

                # Advance only when a next grid point exists in the traversal direction
                if is_forward and k < n_pts - 1:
                    t_next = float(ts[k + 1].item())
                    x = self.dynamics.simulate_step(
                        x=x,
                        t_curr=t_curr,
                        t_next=t_next,
                        z_impt=z_impt,
                        is_forward=True,
                        gen=self.noise_gen,
                        memory_format=self.memory_format,
                    )
                elif not is_forward and k > 0:
                    t_next = float(ts[k - 1].item())
                    x = self.dynamics.simulate_step(
                        x=x,
                        t_curr=t_curr,
                        t_next=t_next,
                        z_impt=z_impt,
                        is_forward=False,
                        gen=self.noise_gen,
                        memory_format=self.memory_format,
                    )

                idx += b_size

        self._probe_tensors = (
            X_cache[:idx],
            T_cache[:idx],
            Z_impt_cache[:idx],
            H_cache[:idx],
        )

        return self._cache_iterator(
            X_cache[:idx],
            T_cache[:idx],
            Z_impt_cache[:idx],
            H_cache[:idx],
        )

    @torch.no_grad()
    def _probe_dsm_loss(self, model: nn.Module) -> float:
        """Staleness probe for Stage-1 DSM warmup (avoids calling divergence probe on DSM targets)."""
        if self._probe_tensors is None:
            return 0.0

        was_training = model.training
        model.eval()
        try:
            gen = self.probe_gen
            gen.manual_seed(derive_seed(self.seed, "probe_noise"))
            x_cache, t_cache, target_z_cache, h_cache = self._probe_tensors
            idx = torch.randint(
                0,
                x_cache.shape[0],
                (self.batch_size,),
                device=self.device,
                generator=gen,
            )
            loss = self.dynamics.compute_dsm_loss(
                model=model,
                x_t=x_cache[idx],
                t=t_cache[idx],
                target_z=target_z_cache[idx],
                h=h_cache[idx],
            )
            return float(loss.item())
        finally:
            model.train(was_training)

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

        # cache_iter = make_cache()
        # phase = "forward" if direction == "f" else "backward"
        # desc = f"Training {phase.capitalize()} Model"
        #
        # total_loss = torch.tensor(0.0, device=self.device)
        #
        # for it in tqdm(range(num_iter), ascii=True, desc=desc):
        #     if self.lr_decay:
        #         r = self.lr_final_ratio
        #         scale = r + (1.0 - r) * 0.5 * (
        #             1.0 + math.cos(math.pi * it / max(num_iter, 1))
        #         )
        #         for g, lr0 in zip(opt.param_groups, base_lrs):
        #             g["lr"] = lr0 * scale
        #
        #     if it > 0 and self.refresh_every and it % self.refresh_every == 0:
        #         pre_loss = self._probe_loss(target_model, self.model_type, phase)
        #         cache_iter = make_cache()
        #         post_loss = self._probe_loss(target_model, self.model_type, phase)
        #         self.track_cache_staleness(
        #             pre_loss, post_loss, self.total_gradient_steps
        #         )
        #
        #     x_batch, t_batch, z_impt_batch, h_batch = next(cache_iter)
        #
        #     loss = self.dynamics.compute_loss(
        #         model=target_model,
        #         x_t=x_batch,
        #         t=t_batch,
        #         z_impt=z_impt_batch,
        #         h=h_batch,
        #         gen=self.noise_gen,
        #     )
        #
        #     self._optimize_step(
        #         target_model,
        #         opt,
        #         scaler,
        #         loss,
        #         ema_helper,
        #         log=True,
        #         phase=phase,
        #         epoch=ipf_iter,
        #     )
        #
        #     total_loss += loss.detach().float()
        #
        # for g, lr0 in zip(opt.param_groups, base_lrs):
        #     g["lr"] = lr0
        #
        # return (total_loss / max(num_iter, 1)).item()

        use_dsm = self.use_dsm_warmup and (ipf_iter == 1) and (direction == "b")
        effective_iter = (
            self.stage1_b_iters
            if (use_dsm and self.stage1_b_iters is not None)
            else num_iter
        )

        cache_iter = make_cache()
        phase = "forward" if direction == "f" else "backward"
        desc = (
            "Training Backward Model (DSM Warmup)"
            if use_dsm
            else f"Training {phase.capitalize()} Model"
        )

        total_loss = torch.tensor(0.0, device=self.device)

        for it in tqdm(range(effective_iter), ascii=True, desc=desc):
            if self.lr_decay:
                r = self.lr_final_ratio
                scale = r + (1.0 - r) * 0.5 * (
                    1.0 + math.cos(math.pi * it / max(effective_iter, 1))
                )
                for g, lr0 in zip(opt.param_groups, base_lrs):
                    g["lr"] = lr0 * scale

            if it > 0 and self.refresh_every and it % self.refresh_every == 0:
                if use_dsm:
                    pre_loss = self._probe_dsm_loss(target_model)
                    cache_iter = make_cache()
                    post_loss = self._probe_dsm_loss(target_model)
                else:
                    pre_loss = self._probe_loss(target_model, self.model_type, phase)
                    cache_iter = make_cache()
                    post_loss = self._probe_loss(target_model, self.model_type, phase)
                self.track_cache_staleness(
                    pre_loss, post_loss, self.total_gradient_steps
                )

            x_batch, t_batch, z_impt_batch, h_batch = next(cache_iter)

            if use_dsm:
                loss = self.dynamics.compute_dsm_loss(
                    model=target_model,
                    x_t=x_batch,
                    t=t_batch,
                    target_z=z_impt_batch,
                    h=h_batch,
                )
            else:
                loss = self.dynamics.compute_loss(
                    model=target_model,
                    x_t=x_batch,
                    t=t_batch,
                    z_impt=z_impt_batch,
                    h=h_batch,
                    gen=self.noise_gen,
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

        return (total_loss / max(effective_iter, 1)).item()
