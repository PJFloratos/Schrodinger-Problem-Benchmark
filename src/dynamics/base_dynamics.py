from src.dynamics.references import ReferenceProcess
from src.dynamics.utils import resolve_generator

import torch
from torch import nn

import math
from abc import ABC, abstractmethod
from tqdm import tqdm
from typing import Any, Optional, Tuple, Union


class BaseDynamics(ABC):
    """
    Base class encapsulating solver-specific training objectives, validation
    objectives, and sampling physics parameterized by a `ReferenceProcess`.
    """

    name: str = "base"

    def __init__(
        self,
        reference: ReferenceProcess,
        steps: int = 100,
        t_end: float = 1.0,
    ) -> None:
        self.reference = reference
        self.steps = int(steps)
        self.t_end = float(t_end)

    # ------------------------------------------------------------------
    # Reference Measure Sampling Helpers (Shared Across Solvers/Trainers)
    # ------------------------------------------------------------------

    def sample_prior(
        self,
        batch_size: int,
        shape: Tuple[int, ...],
        device: torch.device,
        gen: Optional[torch.Generator] = None,
        memory_format: torch.memory_format = torch.contiguous_format,
    ) -> torch.Tensor:
        """Draws x_0 ~ R_0 from the reference prior."""
        return self.reference.sample_prior(
            batch_size=batch_size,
            shape=shape,
            device=device,
            gen=gen,
            memory_format=memory_format,
        )

    def sample_reference_endpoints(
        self,
        batch_size: int,
        shape: Tuple[int, ...],
        device: torch.device,
        gen: Optional[torch.Generator] = None,
        memory_format: torch.memory_format = torch.contiguous_format,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Draws joint endpoint pairs (x_0, x_1) ~ R_{01} = R_0 * R_{1|0}(. | x_0)."""
        return self.reference.sample_joint_01(
            batch_size=batch_size,
            shape=shape,
            device=device,
            gen=gen,
            memory_format=memory_format,
        )

    # ------------------------------------------------------------------
    # Training & Validation Objectives

    @abstractmethod
    def compute_loss(self, model: nn.Module, *args: Any, **kwargs: Any) -> Any:
        """Computes the solver-specific training objective."""

    def validation_loss(
        self,
        model: nn.Module,
        z_batch: torch.Tensor,
        gen: torch.Generator,
        direction: str = "b",
        memory_format: torch.memory_format = torch.contiguous_format,
    ) -> Optional[torch.Tensor]:
        """
        Lightweight validation objective for `Evaluator`.
        Returns None by default for solvers requiring MCMC or double autograd.
        """
        return None

    # ------------------------------------------------------------------
    # Unified Generation Entrypoint
    # ------------------------------------------------------------------

    def _total_progress_steps(
        self, n_samples: int, batch_size: int, **solver_kwargs: Any
    ) -> int:
        """Returns total tqdm ticks across all batches (override for custom step counts)."""
        n_batches = math.ceil(n_samples / batch_size)
        steps = int(solver_kwargs.get("steps", self.steps) * self.t_end)

        return n_batches * max(1, steps)

    @abstractmethod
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
        """Executes solver-specific simulation on a single batch."""

    @torch.no_grad()
    def generate(
        self,
        model: nn.Module,
        shape: Optional[Tuple[int, ...]] = None,
        x_init: Optional[torch.Tensor] = None,
        n_samples: int = 64,
        device: Union[str, torch.device] = "cpu",
        batch_size: int = 512,
        drop_last_noise: Optional[bool] = None,
        verbose: bool = True,
        init_seed: Optional[Union[int, torch.Generator]] = None,
        step_seed: Optional[Union[int, torch.Generator]] = None,
        use_amp: bool = True,
        **solver_kwargs: Any,
    ) -> torch.Tensor:
        """
        Unified sampling entrypoint across all SB solvers. Handles direction/device
        resolution, RNG stream setup, batching, progress bars, and memory layouts.
        """
        is_forward = bool(solver_kwargs.pop("is_forward", x_init is not None))
        if x_init is not None:
            dev = x_init.device
            n_samples = x_init.shape[0]
            shape = tuple(x_init.shape[1:])
            is_channels_last = x_init.is_contiguous(memory_format=torch.channels_last)
        else:
            if shape is None:
                raise ValueError("Must provide either `x_init` or `shape`.")
            dev = torch.device(device)
            is_channels_last = False

        if drop_last_noise is None:
            drop_last_noise = not is_forward

        on_cuda = dev.type == "cuda"
        effective_amp = bool(use_amp and on_cuda)
        amp_dtype = torch.float16 if on_cuda else torch.bfloat16

        g_init = resolve_generator(init_seed, dev)
        g_step = resolve_generator(step_seed, dev)

        desc = "    Forward Sim" if is_forward else "    Generating Samples"
        total_steps = self._total_progress_steps(
            n_samples=n_samples, batch_size=batch_size, **solver_kwargs
        )
        pbar = (
            tqdm(total=total_steps, ascii=True, desc=desc, leave=False, position=0)
            if (verbose and total_steps > 0)
            else None
        )

        out = []
        for start in range(0, n_samples, batch_size):
            n = min(batch_size, n_samples - start)
            x_batch = x_init[start : start + n].clone() if x_init is not None else None

            y_batch = self._sample_batch(
                model=model,
                shape=shape,
                x_init=x_batch,
                n_samples=n,
                device=dev,
                is_forward=is_forward,
                drop_last_noise=drop_last_noise,
                is_channels_last=is_channels_last,
                amp_dtype=amp_dtype,
                use_amp=effective_amp,
                g_init=g_init,
                g_step=g_step,
                pbar=pbar,
                **solver_kwargs,
            )
            out.append(y_batch)

        if pbar is not None:
            pbar.close()

        res = torch.cat(out, dim=0)
        if is_channels_last:
            return res.contiguous(memory_format=torch.channels_last)

        return res.contiguous()
