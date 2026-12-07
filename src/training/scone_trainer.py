from src.dynamics.scone_dynamics import SCONEDynamics
from src.dynamics.utils import randn_like_with_gen
from src.models.components import SCONEWrapper
from src.training.base_trainer import BaseTrainer
from src.utils import save_model, text_logger
from src.utils.seed import derive_seed

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split

import contextlib
import time
from tqdm import tqdm
from typing import Any, Callable, Dict, Optional, Tuple, Union


class SCONETrainer(BaseTrainer):
    """
    Full-Dual Neural Schrödinger Bridge Trainer (SCONE).
    Delegates reference sampling, coupled ULA chains, and full-dual contrastive
    losses to `SCONEDynamics`.
    """

    logger = text_logger(__name__)

    def __init__(
        self,
        phi_model: nn.Module,
        psi_model: nn.Module,
        dataset: Dataset,
        batch_size: int,
        phi_opt: torch.optim.Optimizer,
        psi_opt: torch.optim.Optimizer,
        metric_logger: Any,
        seed: int,
        dynamics: SCONEDynamics,
        buffer_size: int = 10000,
        cold_start: float = 0.02,
        train_prop: float = 0.8,
        grad_clip: Optional[float] = 1.0,
        device: torch.device = torch.device("cpu"),
        ema_mu: float = 0.96,  # 0.999,
        use_ema: bool = True,
        use_amp: bool = True,
        use_compile: bool = False,  # Disabled by default: ULA autograd loops clash with CUDA Graphs
        use_scheduler: bool = True,
        warmup_steps: int = 500,
        min_lr_ratio: float = 0.01,
    ) -> None:
        if not isinstance(dynamics, SCONEDynamics):
            raise TypeError(
                f"SCONETrainer requires a `SCONEDynamics` instance, got {type(dynamics).__name__}."
            )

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

        self.dynamics: SCONEDynamics = dynamics
        self.phi_opt = phi_opt
        self.psi_opt = psi_opt
        self.train_prop = float(train_prop)
        self.grad_clip = grad_clip
        self.buffer_size = int(buffer_size)
        self.cold_start = float(cold_start)

        self.train_gen = torch.Generator(device=self.device).manual_seed(
            derive_seed(self.seed, "scone_train_noise")
        )
        self.valid_gen = torch.Generator(device=self.device).manual_seed(
            derive_seed(self.seed, "scone_valid_noise")
        )

        # Setup Dual Models
        self.phi_base, self.phi_model, self.phi_ema, _ = self._setup_model(
            model=phi_model,
            ema_mu=ema_mu,
            use_ema=use_ema,
            create_sampler=False,
            use_compile=use_compile,
        )
        self.psi_base, self.psi_model, self.psi_ema, _ = self._setup_model(
            model=psi_model,
            ema_mu=ema_mu,
            use_ema=use_ema,
            create_sampler=False,
            use_compile=use_compile,
        )

        self.phi_scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.psi_scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.phi_scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None
        self.psi_scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None

        self.replay_buffer_x: Optional[torch.Tensor] = None
        self.replay_buffer_y: Optional[torch.Tensor] = None
        self._init_replay_buffer(self.data_shape)

    @contextlib.contextmanager
    def _freeze_weights(self, *models: nn.Module):
        """Temporarily disables parameter gradients during ULA sampling."""
        try:
            for m in models:
                for p in m.parameters():
                    p.requires_grad_(False)
            yield
        finally:
            for m in models:
                for p in m.parameters():
                    p.requires_grad_(True)

    def _init_replay_buffer(
        self,
        sample_shape: Tuple[int, ...],
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """Initializes the persistent joint MCMC replay buffer from R_{01}."""
        g_init = torch.Generator(device=self.device).manual_seed(
            derive_seed(self.seed, "scone_buffer_init")
        )

        x0, y0 = self.dynamics.sample_reference_endpoints(
            batch_size=self.buffer_size,
            shape=sample_shape,
            device=self.device,
            gen=g_init,
            memory_format=self.memory_format,
        )

        self.replay_buffer_x = x0.to(dtype=dtype, memory_format=self.memory_format)
        self.replay_buffer_y = y0.to(dtype=dtype, memory_format=self.memory_format)

    @torch.no_grad()
    def _generate_joint_samples(
        self,
        batch_size: int,
        gen: torch.Generator,
        x_real: torch.Tensor,
        y_real: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Draws persistent buffer chains, refreshes cold-start particles, and runs coupled ULA."""
        idx = torch.randperm(self.buffer_size, device=self.device, generator=gen)[
            :batch_size
        ]
        x_fake = self.replay_buffer_x[idx].clone()
        y_fake = self.replay_buffer_y[idx].clone()

        # Cold-start refresh from R_{01} with short burn-in to stabilize PCD
        if self.cold_start > 0.0:
            cold_mask = (
                torch.rand(batch_size, device=self.device, generator=gen)
                < self.cold_start
            )
            n_cold = int(cold_mask.sum())
            if n_cold > 0:
                xc, yc = self.dynamics.sample_reference_endpoints(
                    batch_size=n_cold,
                    shape=self.data_shape,
                    device=self.device,
                    gen=gen,
                    memory_format=self.memory_format,
                )
                # xc, yc = self.dynamics.sample_joint_ula(
                #     phi_model=self.phi_model,
                #     psi_model=self.psi_model,
                #     x_init=xc,
                #     y_init=yc,
                #     gen=gen,
                #     drop_last_noise=False,
                #     memory_format=self.memory_format,
                #     use_amp=False,
                #     amp_dtype=self.amp_dtype,
                # )
                x_fake[cold_mask] = xc.to(dtype=x_fake.dtype)
                y_fake[cold_mask] = yc.to(dtype=y_fake.dtype)

        # Coupled joint ULA step
        x_fake, y_fake = self.dynamics.sample_joint_ula(
            phi_model=self.phi_model,
            psi_model=self.psi_model,
            x_init=x_fake,
            y_init=y_fake,
            gen=gen,
            drop_last_noise=False,
            memory_format=self.memory_format,
            use_amp=self.use_amp,
            amp_dtype=self.amp_dtype,
        )

        # Dynamic escape / NaN guard (reduced across all spatial/channel dimensions)
        batch_max_x = x_real.abs().max()
        batch_max_y = y_real.abs().max()
        dynamic_safe_radius = torch.max(batch_max_x, batch_max_y) * 1.5

        x_flat = x_fake.flatten(1)
        y_flat = y_fake.flatten(1)
        escaped = (
            (x_flat.abs() > dynamic_safe_radius).any(dim=1)
            | (y_flat.abs() > dynamic_safe_radius).any(dim=1)
            | x_flat.isnan().any(dim=1)
            | y_flat.isnan().any(dim=1)
            | x_flat.isinf().any(dim=1)
            | y_flat.isinf().any(dim=1)
        )

        n_escaped = int(escaped.sum())
        if n_escaped > 0:
            idx_reset = torch.randperm(batch_size, device=self.device, generator=gen)[
                :n_escaped
            ]
            x_reset = x_real[idx_reset]
            y_reset = y_real[idx_reset]
            x_fake[escaped] = x_reset + 0.1 * randn_like_with_gen(
                x_reset, gen, self.memory_format
            )
            y_fake[escaped] = y_reset + 0.1 * randn_like_with_gen(
                y_reset, gen, self.memory_format
            )

        return x_fake, y_fake, idx

    def _process_train_loader(self, dl: DataLoader, epoch: int) -> Tuple[float, float]:
        total_loss_phi = torch.tensor(0.0, device=self.device)
        total_loss_psi = torch.tensor(0.0, device=self.device)

        gen = self.train_gen
        phase = "train"

        for y_real in tqdm(dl, ascii=True, desc=f"              {phase}"):
            if isinstance(y_real, (list, tuple)):
                y_real = y_real[0]
            y_real = y_real.to(
                self.device, non_blocking=True, memory_format=self.memory_format
            )
            batch_size = y_real.shape[0]

            if self.replay_buffer_x is None or self.replay_buffer_y is None:
                self._init_replay_buffer(y_real.shape[1:], y_real.dtype)

            # Real prior batch x_real ~ R_0
            x_real = self.dynamics.sample_prior(
                batch_size=batch_size,
                shape=self.data_shape,
                device=self.device,
                gen=gen,
                memory_format=self.memory_format,
            ).to(dtype=y_real.dtype)

            # Negative phase: coupled ULA with frozen parameter weights
            with self._freeze_weights(self.phi_model, self.psi_model):
                x_fake, y_fake, idx = self._generate_joint_samples(
                    batch_size=batch_size,
                    gen=gen,
                    x_real=x_real,
                    y_real=y_real,
                )

            self.replay_buffer_x[idx] = x_fake.detach()
            self.replay_buffer_y[idx] = y_fake.detach()

            # Positive phase: full-dual contrastive loss
            with torch.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.use_amp,
            ):
                loss_phi, loss_psi = self.dynamics.compute_loss(
                    phi_model=self.phi_model,
                    psi_model=self.psi_model,
                    x_real=x_real,
                    y_real=y_real,
                    x_fake=x_fake,
                    y_fake=y_fake,
                )

            # Optimize Phi potential
            self._optimize_step(
                base_model=self.phi_base,
                opt=self.phi_opt,
                scaler=self.phi_scaler,
                loss=loss_phi,
                ema=self.phi_ema,
                log=False,
                phase=phase,
                epoch=epoch,
                scheduler=self.phi_scheduler,
            )

            # Optimize Psi potential
            self._optimize_step(
                base_model=self.psi_base,
                opt=self.psi_opt,
                scaler=self.psi_scaler,
                loss=loss_psi,
                ema=self.psi_ema,
                log=False,
                phase=phase,
                epoch=epoch,
                scheduler=self.psi_scheduler,
            )

            self.total_gradient_steps += 1
            total_loss_phi += loss_phi.detach().float()
            total_loss_psi += loss_psi.detach().float()

        num_batches = len(dl)
        return (total_loss_phi / num_batches).item(), (
            total_loss_psi / num_batches
        ).item()

    def fit(
        self,
        epochs: int,
        save_per: Optional[int] = None,
        save_path: Optional[str] = None,
        eval_per: Optional[int] = None,
        eval_callback: Optional[Callable] = None,
        plot_epoch: bool = False,
    ) -> Tuple[SCONEWrapper, Dict[str, Any]]:
        train_dl = self._get_loader(shuffle_context="scone_train_loader")

        total_steps = epochs * len(train_dl)
        self.phi_scheduler = self._build_scheduler(self.phi_opt, total_steps)
        self.psi_scheduler = self._build_scheduler(self.psi_opt, total_steps)

        metrics: Dict[str, Any] = {}

        for epoch in range(1, epochs + 1):
            self.logger.debug(f"-> Epoch: {epoch}/{epochs}")
            phase_start = time.time()

            self.phi_model.train()
            self.psi_model.train()
            train_phi, train_psi = self._process_train_loader(train_dl, epoch)

            self.phi_model.eval()
            self.psi_model.eval()

            phi_eval = self.phi_ema.model if self.phi_ema else self.phi_base
            psi_eval = self.psi_ema.model if self.psi_ema else self.psi_base

            metrics = {
                "train_loss_phi": train_phi,
                "train_loss_psi": train_psi,
                "lr_phi": self.phi_opt.param_groups[0]["lr"],
                "lr_psi": self.psi_opt.param_groups[0]["lr"],
                "phase_time_sec": time.time() - phase_start,
            }

            _run_eval = (
                eval_callback is not None
                and eval_per is not None
                and (epoch % eval_per == 0)
            )
            if _run_eval:
                eval_wrapper = SCONEWrapper(phi_eval, psi_eval)
                with self._isolated_global_rng(derive_seed(self.seed, "scone_eval")):
                    _epoch = epoch if plot_epoch else None
                    metrics.update(
                        eval_callback(eval_wrapper, direction="b", epoch=_epoch)
                    )
                _log = self.logger.info
            else:
                _log = self.logger.debug

            self.log_phase_end("epoch", epoch, metrics)
            qual_str = self._format_eval_str(metrics, _run_eval)

            _log(
                f"     Epoch {epoch} | Phi Loss: {train_phi:.4f} | Psi Loss: {train_psi:.4f} | {qual_str}"
            )

            _save_model = (
                save_per is not None
                and save_path is not None
                and (epoch % save_per == 0)
            )
            if _save_model:
                save_model(
                    phi_eval,
                    f"{save_path}/{self.phi_base.__class__.__name__}_phi_checkpoint_{epoch}.pth",
                )
                save_model(
                    psi_eval,
                    f"{save_path}/{self.psi_base.__class__.__name__}_psi_checkpoint_{epoch}.pth",
                )

            self.logger.debug("-" * 100)

        self.log_compute_cost([self.phi_base, self.psi_base])
        self.logger.debug("Training Process Completed Successfully.")

        phi_eval = self.phi_ema.model if self.phi_ema else self.phi_base
        psi_eval = self.psi_ema.model if self.psi_ema else self.psi_base
        eval_wrapper = SCONEWrapper(phi_eval, psi_eval)

        if save_path:
            save_model(
                phi_eval,
                f"{save_path}/{self.phi_base.__class__.__name__}_phi_checkpoint_final.pth",
            )
            save_model(
                psi_eval,
                f"{save_path}/{self.psi_base.__class__.__name__}_psi_checkpoint_final.pth",
            )

        return eval_wrapper, metrics
