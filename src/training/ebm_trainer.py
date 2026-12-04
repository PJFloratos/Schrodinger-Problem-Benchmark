from src.dynamics.ebm_dynamics import EBMDynamics
from src.training.trainer import Trainer
from src.utils.seed import derive_seed

import torch
from torch import nn

import contextlib
from tqdm import tqdm
from typing import Optional, Tuple


class EBMTrainer(Trainer):
    """
    Neural Static Schrödinger Bridge via Energy-Based Modeling (Semi-Dual).
    Delegates reference endpoint sampling, ULA chains, and contrastive/GP losses
    to `EBMDynamics`.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        dataset: torch.utils.data.Dataset,
        batch_size: int,
        opt: torch.optim.Optimizer,
        metric_logger,
        seed: int,
        dynamics: EBMDynamics,
        buffer_size: int = 10000,
        ula_steps: int = 50,
        cold_start: float = 0.02,
        train_prop: float = 0.8,
        grad_clip: Optional[float] = 1.0,
        device: torch.device = torch.device("cpu"),
        ema_mu: float = 0.999,
        use_ema: bool = True,
        use_amp: bool = True,
        use_compile: bool = False,  # Disabled by default: ULA loops + higher-order GP clash with CUDA Graphs
        use_scheduler: bool = True,
        warmup_steps: int = 500,
        min_lr_ratio: float = 0.01,
    ) -> None:
        if not isinstance(dynamics, EBMDynamics):
            raise TypeError(
                f"EBMTrainer requires an `EBMDynamics` instance, got {type(dynamics).__name__}."
            )

        super().__init__(
            model=model,
            dataset=dataset,
            batch_size=batch_size,
            opt=opt,
            metric_logger=metric_logger,
            seed=seed,
            dynamics=dynamics,
            train_prop=train_prop,
            grad_clip=grad_clip,
            device=device,
            ema_mu=ema_mu,
            use_ema=use_ema,
            use_amp=use_amp,
            use_compile=use_compile,
            use_scheduler=use_scheduler,
            warmup_steps=warmup_steps,
            min_lr_ratio=min_lr_ratio,
        )

        self.buffer_size = int(buffer_size)
        self.cold_start = float(cold_start)
        self.replay_buffer_x: Optional[torch.Tensor] = None
        self.replay_buffer_y: Optional[torch.Tensor] = None

        self._init_replay_buffer(self.data_shape)

    def _init_replay_buffer(
        self,
        sample_shape: Tuple[int, ...],
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """Initializes the persistent persistent MCMC replay buffer."""
        g_init = torch.Generator(device=self.device).manual_seed(
            derive_seed(self.seed, "ebm_buffer_init")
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
    def _generate_fake_samples(
        self,
        model: torch.nn.Module,
        batch_size: int,
        sample_shape: torch.Size,
        gen: torch.Generator,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Draws persistent buffer chains, refreshes cold-start particles, and runs ULA."""

        # 1. Fetch from Replay Buffer
        idx = torch.randperm(self.buffer_size, device=self.device, generator=gen)[
            :batch_size
        ]
        x_fake = self.replay_buffer_x[idx].clone()
        y_fake = self.replay_buffer_y[idx].clone()

        if self.cold_start > 0.0:
            cold_mask = (
                torch.rand(batch_size, device=self.device, generator=gen)
                < self.cold_start
            )
            n_cold = int(cold_mask.sum())
            if n_cold > 0:
                xc, yc = self.dynamics.sample_reference_endpoints(
                    batch_size=n_cold,
                    shape=sample_shape,
                    device=self.device,
                    gen=gen,
                    memory_format=self.memory_format,
                )
                # Transport cold-start particles across the bridge before joining equilibrated chains
                yc = self.dynamics.sample_conditional_ula(
                    model=model,
                    x=xc,
                    y_init=yc,
                    steps=self.dynamics.ula_steps,
                    eta_max=self.dynamics.ula_step_size,
                    eta_min=self.dynamics.eta_min,
                    gen=gen,
                    drop_last_noise=False,
                    memory_format=self.memory_format,
                    use_amp=False,
                    amp_dtype=self.amp_dtype,
                )
                x_fake[cold_mask] = xc
                y_fake[cold_mask] = yc

        y_fake = self.dynamics.sample_conditional_ula(
            model=model,
            x=x_fake,
            y_init=y_fake,
            gen=gen,
            drop_last_noise=False,
            memory_format=self.memory_format,
            use_amp=self.use_amp,
            amp_dtype=self.amp_dtype,
        )

        return x_fake, y_fake, idx

    def _process_data_loaders(
        self, dl: torch.utils.data.DataLoader, epoch: int, model: torch.nn.Module
    ) -> float:
        total_loss = torch.tensor(0.0, device=self.device)
        training = model.training
        phase = "train" if training else "valid"
        gen = self.train_gen if training else self.valid_gen

        for y_batch in tqdm(dl, ascii=True, desc=f"              {phase}"):
            y_batch = y_batch.to(
                self.device, non_blocking=True, memory_format=self.memory_format
            )
            batch_size = y_batch.shape[0]
            sample_shape = y_batch.shape[1:]

            # 1. Initialize buffer on the very first batch
            if self.replay_buffer_x is None:
                self._init_replay_buffer(sample_shape)

            # 1. Negative phase (conditional ULA under current potential)
            x_fake, y_fake, idx = self._generate_fake_samples(
                model=model,
                batch_size=batch_size,
                sample_shape=sample_shape,
                gen=gen,
            )

            # 3. Update Persistent Chains
            if training:
                self.replay_buffer_x[idx] = x_fake.detach()
                self.replay_buffer_y[idx] = y_fake.detach()

            # 4. Positive Phase (Loss Computation)
            cm = contextlib.nullcontext() if training else torch.no_grad()
            with cm:
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=self.use_amp,
                ):
                    loss = self.dynamics.compute_loss(
                        model=model,
                        y_real=y_batch,
                        y_fake=y_fake,
                    )

            # 5. Model Optimization
            if training:
                self._optimize_step(
                    base_model=self.model_base,
                    opt=self.opt,
                    scaler=self.scaler,
                    loss=loss,
                    ema=self.ema,
                    log=True,
                    phase=phase,
                    epoch=epoch,
                    scheduler=self.scheduler,
                )

            total_loss += loss.detach().float()

        return (total_loss / len(dl)).item()

    def _validation_step(
        self, valid_dl: torch.utils.data.DataLoader, epoch: int, model: torch.nn.Module
    ) -> float:
        """
        Contrastive Divergence loss on a validation set is mathematically uninformative
        because the partition function is intractable. Running 50 steps of MCMC per
        validation batch wastes massive compute. We bypass it entirely.
        """
        return None
