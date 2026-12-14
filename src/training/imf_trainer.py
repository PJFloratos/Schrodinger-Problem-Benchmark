from src.dynamics.imf_dynamics import IMFDynamics
from src.models.components import EMAHelper, IterWrapper
from src.training.base_trainer import BaseTrainer
from src.utils import save_model, text_logger
from src.utils.seed import derive_seed

import torch
from torch import nn

import math
import time
from tqdm import tqdm
from typing import Any, Callable, Optional, Tuple, Union


class IMFTrainer(BaseTrainer):
    """
    Iterative Markovian Fitting (IMF / DSBM) trainer supporting general affine
    linear reference processes via `IMFDynamics`.

    Cache stores endpoint pairs (x0, x1) only:
      - Phase 'b' (backward network u_phi): x0 ~ data, x1 ~ forward SDE from x0
      - Phase 'f' (forward network u_theta): x1 ~ prior R_0, x0 ~ backward SDE from x1

    Initialization (`first_coupling` at iteration 1, phase 'b'):
      - 'ind': exact independent coupling (x0, x1) ~ rho_0 x R_0 in Pi(rho_0, rho_1).
      - 'ref': IPF-style warm start (x0, x1) ~ rho_0 x R_{1|0}(. | x0), where the
               x1-marginal approximates rho_1 = R_0 (exact when R_1 == R_0).
    """

    logger = text_logger(__name__)

    def __init__(
        self,
        forward_model: nn.Module,
        backward_model: nn.Module,
        dataset: torch.utils.data.Dataset,
        forward_opt: torch.optim.Optimizer,
        backward_opt: torch.optim.Optimizer,
        dynamics: IMFDynamics,
        device: torch.device,
        metric_logger: Any,
        seed: int,
        batch_size: int = 256,
        num_cache_batches: int = 10,
        refresh_every: int = 500,
        first_coupling: str = "ref",
        symmetric_init: bool = False,
        grad_clip: float = 2.0,
        ema_mu: float = 0.999,
        lr_decay: bool = True,
        lr_final_ratio: float = 0.05,
        use_amp: bool = True,
        use_ema: bool = True,
        use_compile: bool = True,
    ):
        if first_coupling not in ("ind", "ref"):
            raise ValueError(
                f"first_coupling must be 'ind' or 'ref', got {first_coupling!r}"
            )

        super().__init__(
            dataset=dataset,
            batch_size=batch_size,
            seed=seed,
            device=device,
            metric_logger=metric_logger,
            dynamics=dynamics,
            use_amp=use_amp,
            use_scheduler=False,  # LR decay is managed per-phase inside _train_phase
        )

        self.model_type = "imf"
        self.dynamics: IMFDynamics = dynamics
        self.reference = dynamics.reference

        self.f_opt = forward_opt
        self.b_opt = backward_opt
        self.sde_steps = dynamics.steps
        self.h = 1.0 / self.sde_steps
        self.eps = dynamics.eps
        self.num_cache_batches = num_cache_batches
        self.refresh_every = refresh_every
        self.first_coupling = first_coupling
        self.symmetric_init = bool(symmetric_init)
        self.grad_clip = grad_clip
        self.lr_decay = lr_decay
        self.lr_final_ratio = lr_final_ratio
        self.use_ema = use_ema

        # Compatibility attributes for IterWrapper / Evaluator
        self.sigma = float(self.reference.sigma(0.0))
        self.gamma = float(getattr(self.reference, "gamma", 1.0))

        # Dedicated RNG streams
        self.shuffle_gen = torch.Generator()
        self.shuffle_gen.manual_seed(derive_seed(self.seed, "imf_shuffle"))

        self.noise_gen = torch.Generator(device=self.device)
        self.noise_gen.manual_seed(derive_seed(self.seed, "imf_pair_noise"))

        self.perm_gen = torch.Generator(device=self.device)
        self.perm_gen.manual_seed(derive_seed(self.seed, "imf_pair_perm"))

        self.bridge_gen = torch.Generator(device=self.device)
        self.bridge_gen.manual_seed(derive_seed(self.seed, "imf_bridge_noise"))

        self._init_cache_dataloader("imf_shuffle")

        self.f_scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.b_scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        # Model setup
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
    # COUPLING GENERATION
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _make_pairs(
        self, phase: str, imf_iter: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generates endpoint couplings (X0, X1) for training `phase` ('b' or 'f'):
          - Iteration 1 initial coupling:
              * 'ref': (x0, x1) ~ rho_0 * R_{1|0}(. | x0)
              * 'ind': (x0, x1) ~ rho_0 * R_0
          - Subsequent iterations:
              * phase 'b': x0 ~ data,      x1 ~ forward SDE from x0
              * phase 'f': x1 ~ prior R_0, x0 ~ backward SDE from x1
        """
        use_first = imf_iter == 1 and (
            phase == "b" or (self.first_coupling == "ind" and self.symmetric_init)
        )

        if not use_first:
            src_base, src_ema, sampler = (
                (self.f_model_base, self.f_ema, self.f_sampler)
                if phase == "b"
                else (self.b_model_base, self.b_ema, self.b_sampler)
            )

            if src_ema is not None:
                src_ema.copy_to(sampler)
            else:
                getattr(sampler, "_orig_mod", sampler).load_state_dict(
                    src_base.state_dict()
                )
            sampler.eval()

        total_samples = self.num_cache_batches * self.batch_size
        X0_cache = torch.empty(
            (total_samples, *self.data_shape),
            device=self.device,
            memory_format=self.memory_format,
        )
        X1_cache = torch.empty(
            (total_samples, *self.data_shape),
            device=self.device,
            memory_format=self.memory_format,
        )

        idx = 0
        for _ in tqdm(
            range(self.num_cache_batches),
            ascii=True,
            leave=False,
            position=0,
            desc=f"Building {phase.upper()} couplings",
        ):
            if use_first:
                x0 = self._next_data()
                if self.first_coupling == "ref":
                    x1 = self.reference.sample_conditional(
                        x_s=x0,
                        s=0.0,
                        t=1.0,
                        gen=self.noise_gen,
                        memory_format=self.memory_format,
                    )
                else:
                    x1 = self.dynamics.sample_prior(
                        batch_size=x0.shape[0],
                        shape=self.data_shape,
                        device=self.device,
                        gen=self.noise_gen,
                        memory_format=self.memory_format,
                    )
            elif phase == "b":
                x0 = self._next_data()
                x1 = self.dynamics.generate(
                    model=sampler,
                    x_init=x0,
                    batch_size=self.batch_size,
                    is_forward=True,
                    step_seed=self.noise_gen,
                    drop_last_noise=False,
                    verbose=False,
                    use_amp=self.use_amp,
                )
                self.total_nfes += x0.shape[0] * self.sde_steps
            else:
                x1 = self.dynamics.sample_prior(
                    batch_size=self.batch_size,
                    shape=self.data_shape,
                    device=self.device,
                    gen=self.noise_gen,
                    memory_format=self.memory_format,
                )
                x0 = self.dynamics.generate(
                    model=sampler,
                    x_init=x1,
                    batch_size=self.batch_size,
                    is_forward=False,
                    step_seed=self.noise_gen,
                    drop_last_noise=False,
                    verbose=False,
                    use_amp=self.use_amp,
                )
                self.total_nfes += x1.shape[0] * self.sde_steps

            b_size = x0.shape[0]
            X0_cache[idx : idx + b_size] = x0
            X1_cache[idx : idx + b_size] = x1
            idx += b_size

        self._probe_tensors = (X0_cache[:idx], X1_cache[:idx])
        return self._cache_iterator(X0_cache, X1_cache)

    @torch.no_grad()
    def _imf_probe_loss(self, model: nn.Module, phase: str) -> float:
        """Evaluates reference-general bridge-matching loss on cached probe pairs."""
        if self._probe_tensors is None:
            return 0.0
        x0, x1 = self._probe_tensors
        n = min(self.batch_size, x0.shape[0])
        self.probe_gen.manual_seed(derive_seed(self.seed, "imf_probe"))
        with torch.autocast(
            device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
        ):
            loss = self.dynamics.compute_loss(
                model=model,
                x0=x0[:n],
                x1=x1[:n],
                gen=self.probe_gen,
                direction=phase,
                memory_format=self.memory_format,
            )
        return float(loss.detach().float().item())

    # ------------------------------------------------------------------
    # TRAINING LOOP
    # ------------------------------------------------------------------
    def _train_phase(
        self,
        model: nn.Module,
        opt: torch.optim.Optimizer,
        ema_helper: Optional[EMAHelper],
        make_cache: Callable,
        phase: str,
        num_iter: int,
        imf_iter: int,
    ) -> float:
        model.train()
        scaler = self.f_scaler if phase == "f" else self.b_scaler
        base_lrs = [g["lr"] for g in opt.param_groups]

        cache_iter = make_cache()

        if phase == "f":
            log_phase, desc = "forward", "Training Forward Model"
        else:
            log_phase, desc = "backward", "Training Backward Model"

        total_loss = torch.tensor(0.0, device=self.device)
        for it in tqdm(range(num_iter), ascii=True, desc=desc):
            if self.lr_decay:
                r = self.lr_final_ratio
                scale = r + (1.0 - r) * 0.5 * (1.0 + math.cos(math.pi * it / num_iter))
                for g, lr0 in zip(opt.param_groups, base_lrs):
                    g["lr"] = lr0 * scale

            if it > 0 and self.refresh_every and it % self.refresh_every == 0:
                pre_loss = self._imf_probe_loss(model, phase)
                cache_iter = make_cache()
                post_loss = self._imf_probe_loss(model, phase)
                self.track_cache_staleness(
                    pre_loss, post_loss, self.total_gradient_steps
                )

            x0, x1 = next(cache_iter)

            if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()

            with torch.autocast(
                device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
            ):
                loss = self.dynamics.compute_loss(
                    model=model,
                    x0=x0,
                    x1=x1,
                    gen=self.bridge_gen,
                    direction=phase,
                    memory_format=self.memory_format,
                )

            self._optimize_step(
                model,
                opt,
                scaler,
                loss,
                ema_helper,
                log=True,
                phase=log_phase,
                epoch=imf_iter,
            )

            total_loss += loss.detach().float()

        for g, lr0 in zip(opt.param_groups, base_lrs):
            g["lr"] = lr0

        return (total_loss / num_iter).item()

    def fit(
        self,
        imf_iterations: int,
        inner_iterations: int = 5000,
        save_per: Union[int, None] = None,
        save_path: Union[str, None] = None,
        eval_per: Optional[int] = None,
        eval_callback: Optional[Callable] = None,
        use_wrapper: bool = False,
        eval_forward: bool = False,
    ):
        f_eval = self.f_ema.model if self.use_ema else self.f_model_base
        b_eval = self.b_ema.model if self.use_ema else self.b_model_base

        for n in range(1, imf_iterations + 1):
            IMFTrainer.logger.debug(f"\n--- IMF Iteration {n}/{imf_iterations} ---")

            # ==========================================
            # Phase 1: Train Backward Model (prior -> data)
            # ==========================================
            nfes_before, phase_start = self.total_nfes, time.time()
            b_loss = self._train_phase(
                self.b_model,
                self.b_opt,
                self.b_ema,
                lambda: self._make_pairs("b", n),
                "b",
                inner_iterations,
                n,
            )

            b_metrics = {
                "loss": b_loss,
                "phase_time_sec": time.time() - phase_start,
                "train_nfes": self.total_nfes - nfes_before,
            }
            _run_eval = (
                eval_callback is not None
                and eval_per is not None
                and (n % eval_per == 0)
            )
            if _run_eval:
                if use_wrapper:
                    _model_b = IterWrapper(
                        f_model=f_eval,
                        b_model=b_eval,
                        sigma=self.sigma,
                        gamma=self.gamma,
                        direction="b",
                        model_type=self.model_type,
                        reference=self.reference.name,
                    )
                else:
                    _model_b = b_eval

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

            # ==========================================
            # Phase 2: Train Forward Model (data -> prior)
            # ==========================================
            nfes_before, phase_start = self.total_nfes, time.time()
            f_loss = self._train_phase(
                self.f_model,
                self.f_opt,
                self.f_ema,
                lambda: self._make_pairs("f", n),
                "f",
                inner_iterations,
                n,
            )
            f_metrics = {
                "loss": f_loss,
                "phase_time_sec": time.time() - phase_start,
                "train_nfes": self.total_nfes - nfes_before,
            }
            if _run_eval and eval_forward:
                if use_wrapper:
                    _model_f = IterWrapper(
                        f_model=f_eval,
                        b_model=b_eval,
                        sigma=self.sigma,
                        gamma=self.gamma,
                        direction="f",
                        model_type=self.model_type,
                        reference=self.reference.name,
                    )
                else:
                    _model_f = f_eval

                with self._isolated_global_rng(
                    derive_seed(self.seed, f"{self.model_type}_eval")
                ):
                    f_metrics.update(eval_callback(_model_f, direction="f", epoch=n))

                _log = self.logger.info
            else:
                _log = self.logger.debug

            self.log_phase_end("forward", n, f_metrics)
            qual_str = self._format_eval_str(f_metrics, _run_eval, prefix="F-")
            _log(f"Iteration {n} (Forward) | F-Loss: {f_loss:.4f} | {qual_str}")

            self.track_parameter_drift(self.b_model, ipf_iter=n)
            self.track_path_consistency(self.f_model, self.b_model, ipf_iter=n)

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

        if use_wrapper:
            _model = IterWrapper(
                f_model=self.f_model_base,
                b_model=self.b_model_base,
                sigma=self.sigma,
                gamma=self.gamma,
                direction="b",
                model_type=self.model_type,
                reference=self.reference.name,
            )
        else:
            _model = self.b_model_base

        return _model, {"f_metrics": f_metrics, "b_metrics": b_metrics}
