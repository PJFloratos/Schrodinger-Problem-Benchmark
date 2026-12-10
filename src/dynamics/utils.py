import torch
from scipy.optimize import linear_sum_assignment

import math
from typing import Any, Callable, Optional, Tuple, Union


ScalarOrTensor = Union[float, torch.Tensor]


# ======================================================================
# Random Number Generation & Memory Layout Helpers
# ======================================================================


def resolve_generator(
    seed_input: Optional[Union[int, torch.Generator]],
    device: Union[str, torch.device],
) -> Optional[torch.Generator]:
    """Resolves an integer seed or existing Generator into a device-matched Generator."""
    if isinstance(seed_input, torch.Generator):
        return seed_input

    if seed_input is not None:
        dev = torch.device(device)
        try:
            return torch.Generator(device=dev).manual_seed(int(seed_input))
        except RuntimeError as e:
            if dev.type == "cuda":
                return torch.Generator(device="cpu").manual_seed(int(seed_input))
            raise e

    return None


def randn_like_with_gen(
    ref: torch.Tensor,
    gen: Optional[torch.Generator] = None,
    memory_format: torch.memory_format = torch.contiguous_format,
) -> torch.Tensor:
    """
    Draws standard normal noise matching `ref` shape, dtype, and device, safely
    handling CPU fallback generators when `ref` is on CUDA.
    """
    if gen is None:
        return torch.randn(ref.shape, device=ref.device, dtype=ref.dtype).contiguous(
            memory_format=memory_format
        )

    if gen.device != ref.device:
        z = torch.randn(
            ref.shape, device=gen.device, dtype=ref.dtype, generator=gen
        ).to(device=ref.device)
        return z.contiguous(memory_format=memory_format)

    return torch.randn(
        ref.shape, device=ref.device, dtype=ref.dtype, generator=gen
    ).contiguous(memory_format=memory_format)


def fill_normal_(
    buf: torch.Tensor,
    gen: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """In-place N(0, I) fill into a pre-allocated buffer with safe generator device handling."""
    if gen is None:
        return buf.normal_()

    if gen.device != buf.device:
        z = torch.randn(
            buf.shape, device=gen.device, dtype=buf.dtype, generator=gen
        ).to(device=buf.device)
        return buf.copy_(z)

    return buf.normal_(generator=gen)


# ======================================================================
# Time Discretization Grids
# ======================================================================


def uniform_time_grid(
    steps: int,
    device: torch.device,
    t_end: float = 1.0,
    reverse: bool = False,
) -> torch.Tensor:
    grid = torch.linspace(0.0, t_end, steps + 1, device=device)
    return torch.flip(grid, dims=[0]) if reverse else grid


def sin2_time_grid(
    steps: int,
    device: torch.device,
    reverse: bool = False,
) -> torch.Tensor:
    """Graded sin^2 schedule clustering discretization points near t=0 and t=1."""
    u = torch.linspace(0.0, 1.0, steps + 1, device=device)
    grid = torch.sin(0.5 * math.pi * u).pow(2)
    return torch.flip(grid, dims=[0]) if reverse else grid


def quadratic_time_grid(
    steps: int,
    device: torch.device,
    reverse: bool = True,
    include_endpoint: bool = False,
    t0: float = 1e-4,
) -> torch.Tensor:
    """Quadratic schedule clustering points near t0 (descending by default for SB-FBSDE)"""
    n_pts = steps + 1 if include_endpoint else steps
    u = torch.linspace(0.0, 1.0, n_pts, device=device)
    grid = t0 + (1.0 - t0) * (u**2)
    return torch.flip(grid, dims=[0]) if reverse else grid


# ======================================================================
# SDE / ODE & Langevin MCMC Integration Kernels
# ======================================================================


def euler_maruyama_step(
    x: torch.Tensor,
    drift: torch.Tensor,
    h: float,
    noise: Optional[torch.Tensor] = None,
    sigma: ScalarOrTensor = 1.0,
) -> torch.Tensor:
    """Computes a single forward Euler-Maruyama SDE or deterministic ODE step."""
    if noise is not None:
        return x + h * drift + sigma * math.sqrt(h) * noise
    return x + h * drift


def run_ula(
    potential_fn: Callable[[torch.Tensor], torch.Tensor],
    ref_score_fn: Callable[[torch.Tensor], torch.Tensor],
    y_init: torch.Tensor,
    steps: int,
    eta_max: float,
    eta_min: float,
    gen: Optional[torch.Generator] = None,
    drop_last_noise: bool = False,
    spatial_clip: Optional[float] = None,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
    pbar: Optional[Any] = None,
) -> torch.Tensor:
    """
    Runs annealed Unadjusted Langevin Algorithm (ULA) updates for target density
    proportional to exp(potential(y)) * R(y):
        y_{k+1} = y_k + 0.5 * eta_k * [nabla_y potential(y_k) + ref_score(y_k)] + sqrt(eta_k) * z_k
    """
    y = y_init
    noise_buffer = torch.empty_like(y)
    dev_type = y.device.type

    for i in range(steps):
        progress = i / max(1, steps - 1)
        current_eta = eta_max * ((eta_min / eta_max) ** progress)
        skip_noise = drop_last_noise and (i == steps - 1)

        if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
            torch.compiler.cudagraph_mark_step_begin()

        y = y.detach().requires_grad_(True)
        with torch.enable_grad():
            with torch.autocast(
                device_type=dev_type,
                dtype=amp_dtype,
                enabled=use_amp,
            ):
                psi = potential_fn(y)

            grad_psi = torch.autograd.grad(
                outputs=psi.sum(),
                inputs=y,
                create_graph=False,
            )[0]

        if spatial_clip is not None and spatial_clip > 0.0:
            grad_psi = grad_psi.clamp(-spatial_clip, spatial_clip)

        drift = grad_psi + ref_score_fn(y.detach())
        y = y.detach() + 0.5 * current_eta * drift

        if not skip_noise:
            fill_normal_(noise_buffer, gen)
            y = y + math.sqrt(current_eta) * noise_buffer

        if pbar is not None:
            pbar.update(1)

    return y.detach()


# ======================================================================
# Minibatch Optimal Transport Assignment
# ======================================================================


def exact_ot_assignment_cpu(
    cost_matrix: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact bipartite matching via Scipy's Hungarian algorithm."""
    cost_np = cost_matrix.detach().cpu().numpy()
    row_ind, col_ind = linear_sum_assignment(cost_np)
    device = cost_matrix.device
    return (
        torch.tensor(row_ind, dtype=torch.long, device=device),
        torch.tensor(col_ind, dtype=torch.long, device=device),
    )


def greedy_assignment_gpu(
    cost_matrix: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure-GPU greedy approximation of minibatch Optimal Transport."""
    B = cost_matrix.shape[0]
    device = cost_matrix.device
    row_ind = torch.arange(B, device=device)
    col_ind = torch.zeros(B, dtype=torch.long, device=device)

    flat_cost = cost_matrix.clone().flatten()
    for _ in range(B):
        min_idx = torch.argmin(flat_cost)
        r, c = min_idx // B, min_idx % B
        col_ind[r] = c
        flat_cost[r * B : (r + 1) * B] = float("inf")
        flat_cost[c::B] = float("inf")

    return row_ind, col_ind


def couple_minibatch(
    x0: torch.Tensor,
    x1: torch.Tensor,
    method: str = "exact",
    cost_x0: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Pairs batches (x0, x1) under squared Euclidean cost ||x1 - cost_x0||^2.
    When `cost_x0` is omitted, defaults to `x0`.
    """
    B = x0.shape[0]
    src = cost_x0 if cost_x0 is not None else x0
    cost_matrix = torch.cdist(src.reshape(B, -1), x1.reshape(B, -1), p=2).pow(2)

    if method == "greedy":
        row_ind, col_ind = greedy_assignment_gpu(cost_matrix)
    else:
        row_ind, col_ind = exact_ot_assignment_cpu(cost_matrix)

    return x0[row_ind], x1[col_ind]
