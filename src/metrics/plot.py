from src.dynamics.base_dynamics import BaseDynamics
from src.utils.seed import derive_seed
from src.utils import text_logger

import torch
from torchvision.utils import make_grid

import matplotlib.pyplot as plt

import os
from omegaconf import DictConfig
from typing import Dict, Tuple, Optional


logger = text_logger(__name__)


def _unwrap_dataset(
    dataset: Optional[torch.utils.data.Dataset],
) -> Optional[torch.utils.data.Dataset]:
    """Unwraps torch.utils.data.Subset wrappers to access underlying dataset hooks."""
    while dataset is not None and hasattr(dataset, "dataset"):
        dataset = dataset.dataset

    return dataset


def _prepare_for_plot(
    x: torch.Tensor,
    dataset: Optional[torch.utils.data.Dataset] = None,
) -> torch.Tensor:
    """Maps reference-space samples back to real/image space for plotting."""
    base_ds = _unwrap_dataset(dataset)
    if base_ds is not None:
        if hasattr(base_ds, "inverse_transform"):
            x = base_ds.inverse_transform(x)
        if hasattr(base_ds, "to_images"):
            x = base_ds.to_images(x)
    return x


def plot_samples(
    x_gen: torch.Tensor,
    metrics: Dict[str, float],
    path: str,
    title: str,
    nrow: int = 8,
    zero_one_range: bool = False,
) -> None:
    """Save a large grid of generated images with evaluation metrics as a caption."""
    imgs = x_gen.detach().cpu()
    if not zero_one_range:
        imgs = (imgs + 1) / 2
    imgs = imgs.clamp(0, 1)

    grid = make_grid(imgs, nrow=nrow, padding=2, pad_value=1.0)[0]

    fig, ax = plt.subplots(figsize=(10, 10.5))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.06)
    ax.imshow(grid.numpy(), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.axis("off")
    ax.set_title(title, fontsize=18, pad=14)

    metrics_text = "   |   ".join(
        f"{name.replace('_', ' ')}: {value:.4g}" for name, value in metrics.items()
    )
    fig.text(
        0.5,
        0.01,
        metrics_text,
        ha="center",
        va="bottom",
        fontsize=14,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.9),
    )

    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _sample_shape(cfg: DictConfig) -> Tuple[int, ...]:
    """Per-sample shape for the solver based on the active dataset configuration."""
    if "input_dim" in cfg.dataset:
        return (cfg.dataset.input_dim,)
    if "input_channels" in cfg.dataset:
        return (
            cfg.dataset.input_channels,
            cfg.dataset.image_size,
            cfg.dataset.image_size,
        )
    raise ValueError(
        "Dataset configuration must specify either 'input_dim' or 'input_channels'."
    )


def _build_experiment_signature(cfg: DictConfig) -> str:
    """Constructs a unified, dynamic filename based on the active experiment parameters."""
    parts = []
    m_type = cfg.model.type
    ref_name = str(cfg.get("reference", "brownian")).lower()

    # 1. Reference measure parameters
    if ref_name == "brownian":
        parts.append(f"bm_{cfg.get('sigma', 1.0)}sig")
    elif ref_name == "ou":
        parts.append(f"ou_{cfg.get('gamma', 1.0)}gam")
    elif ref_name == "matched_ou":
        parts.append(f"mou_{cfg.get('gamma', 1.0)}gam")
    else:
        parts.append(ref_name)

    # 2. Training epochs
    parts.append(f"{cfg.epochs}ep")

    # 3. Solver / model-specific parameters
    sim_steps = cfg.model.get("sim_steps", cfg.model.get("ula_steps", 0))

    if m_type in ["cgm", "cgm_ot"]:
        parts.append(f"{sim_steps}ss")
    elif m_type == "sf2m":
        parts.append(f"{cfg.model.get('ot_method', 'minibatch')}")
        parts.append(f"{cfg.model.get('num_iter', 0)}it")
        parts.append(f"{sim_steps}ss")
    elif m_type in ["ipf", "imf", "fbsde", "iam"]:
        parts.append(f"{cfg.model.get('num_iter', 0)}it")
        parts.append(f"{sim_steps}ss")
    elif m_type == "lightsbm":
        parts.append(f"{cfg.model.get('n_potentials', 0)}p")
        if cfg.model.get("exact_sample", False):
            parts.append("exact")
        else:
            parts.append(f"{sim_steps}ss")
    elif m_type in ["ebm", "scone"]:
        parts.append(f"{cfg.model.get('ula_steps', 0)}ula")
        parts.append(f"{cfg.model.get('ula_step_size', 0)}ss")
    elif m_type == "enot":
        parts.append(f"{cfg.model.get('inner_iters', 0)}is")
        parts.append(f"{cfg.model.get('integration_steps', 0)}ss")

    return "_".join(parts)


@torch.no_grad()
def _generate(
    generative_model: torch.nn.Module,
    dynamics: BaseDynamics,
    cfg: DictConfig,
    n_samples: int,
    dataset: Optional[torch.utils.data.Dataset] = None,
) -> torch.Tensor:
    """Samples in reference coordinates via `dynamics.sample` and maps to real space."""
    device = next(generative_model.parameters()).device

    solver_kwargs = {}
    if cfg.model.type == "fbsde":
        solver_kwargs = {
            "r_snr": cfg.model.get("r_snr", 0.16),
            "n_corrector": cfg.model.get("n_corrector", 1),
        }
    elif cfg.model.type == "sf2m" and "use_ode" in cfg.model:
        solver_kwargs = {"use_ode": bool(cfg.model.use_ode)}

    use_amp = bool(cfg.model.get("use_amp", cfg.use_amp)) and device.type == "cuda"

    x_gen = dynamics.generate(
        model=generative_model,
        shape=_sample_shape(cfg),
        n_samples=n_samples,
        device=device,
        is_forward=False,
        steps=cfg.eval_sim_steps,
        use_amp=use_amp,
        init_seed=derive_seed(cfg.eval_seed, "plot_solver_init"),
        step_seed=derive_seed(cfg.eval_seed, "plot_solver_step"),
        **solver_kwargs,
    )

    base_ds = _unwrap_dataset(dataset)
    if base_ds is not None:
        if hasattr(base_ds, "inverse_transform"):
            x_gen = base_ds.inverse_transform(x_gen)
        if hasattr(base_ds, "to_images"):
            x_gen = base_ds.to_images(x_gen)

    return x_gen


def generate_and_plot(
    generative_model: torch.nn.Module,
    dynamics: BaseDynamics,
    eval_res: Dict[str, float],
    cfg: DictConfig,
    dataset: Optional[torch.utils.data.Dataset] = None,
    epoch: Optional[int] = None,
    n_samples: Optional[int] = None,
    x_gen: Optional[torch.Tensor] = None,
    verbose: bool = True,
) -> None:
    """Handles dataset-specific generation and routing to the correct plotter."""
    if verbose:
        logger.debug("Simulating trajectories for plot...")
    generative_model.eval()

    # Build the experiment-aware save path
    signature = _build_experiment_signature(cfg)
    if epoch:
        save_path = os.path.join(cfg.plots_path, f"{epoch}__{signature}.png")
    else:
        save_path = os.path.join(cfg.plots_path, f"{signature}.png")

    base_ds = _unwrap_dataset(dataset)
    has_image_decoder = base_ds is not None and hasattr(base_ds, "to_images")
    is_image = ("input_channels" in cfg.dataset) or has_image_decoder

    if not is_image:
        if n_samples is None:
            n_samples = cfg.get("eval_gen_samples", 2000)

        if x_gen is not None:
            x_plot = _prepare_for_plot(x_gen[:n_samples], dataset=dataset)
        else:
            x_plot = _generate(
                generative_model, dynamics, cfg, n_samples=n_samples, dataset=dataset
            )
        # x_np = x_gen.detach().cpu().numpy()
        x_np = x_plot.detach().cpu().numpy()

        metrics_text = (
            f"Loss: {eval_res.get('eval_loss', 0):.4f}\n"
            f"MMD: {eval_res.get('eval_MMD', 0):.6f}"
        )

        if dataset is not None:
            n_ref = min(len(dataset), len(x_np))
            ref_gen = torch.Generator().manual_seed(
                derive_seed(cfg.eval_seed, "plot_ref_subset")
            )
            ref_idx = torch.randperm(len(dataset), generator=ref_gen)[:n_ref]

            if hasattr(dataset, "data") and isinstance(dataset.data, torch.Tensor):
                x_ref = dataset.data[ref_idx].detach().cpu()
            else:
                items = [dataset[int(i)] for i in ref_idx]
                x_ref = torch.stack(
                    [it[0] if isinstance(it, (tuple, list)) else it for it in items]
                ).cpu()

            if base_ds is not None and hasattr(base_ds, "inverse_transform"):
                x_ref = base_ds.inverse_transform(x_ref)
            x_ref_np = x_ref.numpy()

            fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), sharex=True, sharey=True)

            axes[0].scatter(
                x_ref_np[:, 0], x_ref_np[:, 1], s=3, alpha=0.55, color="dimgray"
            )
            axes[0].set_title(f"{cfg.dataset.name} Target ($\\pi_1$)")
            axes[0].set_aspect("equal", adjustable="box")

            axes[1].scatter(x_np[:, 0], x_np[:, 1], s=3, alpha=0.55, color="royalblue")
            axes[1].set_title(f"{cfg.dataset.name} Generated ($t=1$)")
            axes[1].set_aspect("equal", adjustable="box")

            axes[1].text(
                0.96,
                0.96,
                metrics_text,
                transform=axes[1].transAxes,
                fontsize=10,
                verticalalignment="top",
                horizontalalignment="right",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
            )
        else:
            fig, ax = plt.subplots(figsize=(8, 8))
            ax.scatter(x_np[:, 0], x_np[:, 1], s=3, alpha=0.55, color="royalblue")
            ax.set_title(f"{cfg.dataset.name} Generated Distribution ($t=1$)")
            ax.set_aspect("equal", adjustable="box")
            ax.text(
                0.96,
                0.96,
                metrics_text,
                transform=ax.transAxes,
                fontsize=10,
                verticalalignment="top",
                horizontalalignment="right",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
            )

        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        # Standard 8x8 grid for image domains
        if x_gen is not None and x_gen.shape[0] >= 64:
            x_plot = _prepare_for_plot(x_gen[:64], dataset=dataset)
        else:
            x_plot = _generate(
                generative_model, dynamics, cfg, n_samples=64, dataset=dataset
            )

        is_zero_one = has_image_decoder or str(cfg.dataset.type).lower() in (
            "mnist",
            "mnist_pca",
        )

        plot_samples(
            # x_gen,
            x_plot,
            eval_res,
            path=save_path,
            title=f"{cfg.dataset.name} Generated Samples (t=1)",
            zero_one_range=is_zero_one,
        )

    if verbose:
        logger.debug(f"Plot successfully saved to {save_path}.")


@torch.no_grad()
def visualize_energy_landscape(model, real_data, buffer_data, device, save_path):
    # Create a dense 2D grid covering the Swiss Roll domain
    all_pts = torch.cat([real_data.detach().cpu(), buffer_data.detach().cpu()], dim=0)
    mins = all_pts.min(dim=0).values - 0.5
    maxs = all_pts.max(dim=0).values + 0.5

    grid_size = 100
    x = torch.linspace(float(mins[0]), float(maxs[0]), grid_size)
    y = torch.linspace(float(mins[1]), float(maxs[1]), grid_size)

    xx, yy = torch.meshgrid(x, y, indexing="ij")
    grid = torch.stack([xx.flatten(), yy.flatten()], dim=-1).to(device)

    # Enable gradients strictly for the grid to extract the vector field
    grid.requires_grad_(True)
    with torch.enable_grad():
        psi = model(grid)
        grad_psi = torch.autograd.grad(outputs=psi.sum(), inputs=grid)[0]

    psi = psi.detach().cpu().reshape(grid_size, grid_size)
    grad_psi = grad_psi.detach().cpu().reshape(grid_size, grid_size, 2)

    plt.figure(figsize=(10, 8))

    # 1. Plot the scalar potential landscape
    contour = plt.contourf(
        xx.numpy(), yy.numpy(), psi.numpy(), levels=50, cmap="viridis", alpha=0.6
    )
    plt.colorbar(contour, label="Learned Potential $\psi_\\theta$")

    # 2. Overlay the vector field
    skip = 4
    plt.quiver(
        xx.numpy()[::skip, ::skip],
        yy.numpy()[::skip, ::skip],
        grad_psi[:, :, 0].numpy()[::skip, ::skip],
        grad_psi[:, :, 1].numpy()[::skip, ::skip],
        color="white",
        alpha=0.5,
    )

    # 3. Overlay the exact locations of the real data and the trapped MCMC particles
    plt.scatter(
        real_data[:, 0].cpu(),
        real_data[:, 1].cpu(),
        c="red",
        s=1,
        alpha=0.5,
        label="Target (Real)",
    )
    plt.scatter(
        buffer_data[:, 0].cpu(),
        buffer_data[:, 1].cpu(),
        c="blue",
        s=1,
        alpha=0.5,
        label="MCMC (Fake)",
    )

    plt.legend()
    plt.title("Energy Landscape & MCMC Particle Distribution")

    # Ensure the directory exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Save and close
    plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close()

    logger.debug(f"Plot successfully saved to {save_path}.")


@torch.no_grad()
def visualize_enot_landscape(
    potential_model,
    drift_model,
    real_data,
    generated_data,
    device,
    save_path,
    t_val=0.99,
):
    # Create a dense 2D grid covering the Swiss Roll domain
    grid_size = 100
    x = torch.linspace(-2.5, 2.5, grid_size)
    y = torch.linspace(-2.5, 2.5, grid_size)
    xx, yy = torch.meshgrid(x, y, indexing="ij")
    grid = torch.stack([xx.flatten(), yy.flatten()], dim=-1).to(device)

    # 1. Evaluate the Discriminator Potential (beta) over the space
    beta_grid = potential_model(grid).squeeze(-1)
    beta_grid = beta_grid.cpu().reshape(grid_size, grid_size)

    # 2. Evaluate the Generator Drift Field at terminal time (t ~ 1.0)
    # We use 0.99 to avoid any potential SDE endpoint singularities
    t_tensor = torch.full((grid.shape[0], 1), t_val, device=device)
    drift_grid = drift_model(grid, t_tensor)
    drift_grid = drift_grid.cpu().reshape(grid_size, grid_size, 2)

    plt.figure(figsize=(10, 8))

    # Plot the Discriminator's scalar potential landscape
    contour = plt.contourf(
        xx.numpy(), yy.numpy(), beta_grid.numpy(), levels=50, cmap="viridis", alpha=0.6
    )
    plt.colorbar(contour, label="Discriminator Potential $\\beta_\\phi(y)$")

    # Overlay the Generator's vector field (Drift at t_val)
    skip = 4
    plt.quiver(
        xx.numpy()[::skip, ::skip],
        yy.numpy()[::skip, ::skip],
        drift_grid[:, :, 0].numpy()[::skip, ::skip],
        drift_grid[:, :, 1].numpy()[::skip, ::skip],
        color="white",
        alpha=0.5,
        label=f"Drift $f_\\theta$ at t={t_val}",
    )

    # Overlay the exact locations of the real data and the terminal MCMC particles
    plt.scatter(
        real_data[:, 0].cpu(),
        real_data[:, 1].cpu(),
        c="red",
        s=1,
        alpha=0.5,
        label="Target (Real $Y$)",
    )
    plt.scatter(
        generated_data[:, 0].cpu(),
        generated_data[:, 1].cpu(),
        c="blue",
        s=1,
        alpha=0.5,
        label="Generated ($X_N$)",
    )

    plt.legend()
    plt.title("ENOT Discriminator Landscape & Terminal Drift")

    # Ensure the directory exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Save and close
    plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close()

    logger.debug(f"Plot successfully saved to {save_path}.")
