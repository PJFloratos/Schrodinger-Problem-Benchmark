from src.datasets.data_utils import get_dataset
from src.datasets.sb_benchmark import SBBenchmarkDataset
from src.dynamics.references import (
    MatchedOUReference,
    BrownianReference,
    OUReference,
    ReferenceProcess,
)
from src.utils.paths import get_ref_dir
from src.utils.log import text_logger
from src.utils.save import save_config_snapshot

import torch
from torchvision.utils import make_grid

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

import logging
import hydra
from omegaconf import DictConfig, OmegaConf
import math
from typing import Optional, Tuple, Union


RUN_ORACLE = True


def build_reference(cfg: DictConfig) -> ReferenceProcess:
    """
    Instantiate the baseline linear SDE reference process from Hydra config.

    Supports 'brownian', 'ou', and 'matched_ou'. Note that MatchedOUReference
    is returned unfitted and populated later from training data inside
    src/datasets/data_utils.py (get_dataset).
    """
    ref_type = str(cfg.get("reference", "brownian")).lower()

    if ref_type == "ou":
        return OUReference(gamma=float(cfg.get("gamma", 1.0)))
    if ref_type == "matched_ou":
        return MatchedOUReference(gamma=float(cfg.get("gamma", 1.0)))
    if ref_type == "brownian":
        return BrownianReference(sigma=float(cfg.get("sigma", 1.0)))

    raise ValueError(f"Unknown reference process: {ref_type}")


def _fit_exact_pca(
    pts: torch.Tensor, n_components: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute exact PCA components and explained variance ratios.

    Uses covariance eigendecomposition when N >= d and thin SVD of the centered
    data matrix when N < d. Returns (evr_pct, mean, components) with shapes
    (n_components,), (1, d), and (n_components, d).
    """
    N, d = pts.shape
    mean = pts.mean(dim=0, keepdim=True)
    centered = pts - mean

    if N >= d:
        cov = (centered.T @ centered) / max(N - 1, 1)
        eigvals, eigvecs = torch.linalg.eigh(cov)
        eigvals = eigvals.flip(0).clamp_min(0.0)
        components = eigvecs.flip(1)[:, :n_components].T
    else:
        _, S, Vh = torch.linalg.svd(centered, full_matrices=False)
        eigvals = (S**2) / max(N - 1, 1)
        components = Vh[:n_components]

    evr_pct = (eigvals[:n_components] / eigvals.sum().clamp_min(1e-12)) * 100.0

    return evr_pct, mean, components


def check_sb_benchmark(
    cfg: DictConfig,
    train: SBBenchmarkDataset,
    test: SBBenchmarkDataset,
    logger: Optional[logging.Logger] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Run statistical, structural, expressivity, and oracle sanity checks.

    Validates split independence, analytical prior variance, endpoint drift/bridge
    stability, PCA spectral decay, posterior mode perplexity K_eff(x), and
    ground-truth cBW_2^2-UVP self-consistency (when RUN_ORACLE is enabled).
    Returns CPU tensors (pca_mean, pca_components) for downstream plotting.
    """
    log = logger.info if logger is not None else print
    deb = logger.debug if logger is not None else print
    bridge = train.bridge
    d = bridge.d
    x_tr, y_tr = train.x, train.y
    x_te, y_te = test.x, test.y

    log(
        f"=== Inspecting {cfg.dataset.name} (ref={bridge.ref.name}, K={bridge.K}, d={d}, cov={bridge.cov_type}) ==="
    )

    def report(label: str, pts: torch.Tensor) -> None:
        m2 = (pts**2).sum(dim=1).mean().item() / d
        mean_str = np.array2string(pts.mean(dim=0)[:4].cpu().numpy(), precision=3)
        log(
            f"  {label:10s} | n={len(pts):6d} | E[|x|^2]/d={m2:7.4f} | "
            f"min={pts.min().item():6.2f} | max={pts.max().item():6.2f} | mean[:4]={mean_str}"
        )

    report("train.x", x_tr)
    report("train.y", y_tr)
    report("test.x", x_te)
    report("test.y", y_te)
    deb("")

    # 1. Split integrity & independence
    assert (
        train.bridge is test.bridge
    ), "Train and test must share the exact same bridge"
    assert len(train) == cfg.dataset.train_samples
    assert len(test) == cfg.dataset.test_samples
    n_chk = min(len(y_tr), len(y_te), 100)
    assert not torch.equal(
        y_tr[:n_chk], y_te[:n_chk]
    ), "Train and test target samples are identical!"

    # 2. Prior variance check: Var(X_0) == prior_std^2 (or r0_std^2)
    if bridge.prior_std is not None:
        prior_mean = torch.zeros((1, 1), device=x_tr.device, dtype=x_tr.dtype)
        expected_prior_var = float(bridge.prior_std**2)
    else:
        prior_mean = torch.as_tensor(
            bridge.ref.r0_mean, device=x_tr.device, dtype=x_tr.dtype
        ).reshape(1, -1)
        expected_prior_var = float(
            torch.as_tensor(bridge.ref.r0_std, dtype=torch.float64).pow(2).mean().item()
        )

    emp_prior_var = ((x_tr - prior_mean) ** 2).sum(dim=1).mean().item() / d
    tol = 5.0 * expected_prior_var / math.sqrt(len(x_tr) * d) + 1e-2
    assert (
        abs(emp_prior_var - expected_prior_var) < tol
    ), f"Prior variance mismatch: empirical={emp_prior_var:.4f} vs analytic={expected_prior_var:.4f}"

    # 3. Optimal drift & bridge trajectory numerical stability near t=0 and t=1
    probe_x = x_te[:32]
    probe_y = y_te[:32]
    for t_val in [1e-5, 0.5, 1.0 - 1e-5]:
        v_xt = bridge.optimal_drift(probe_x, t=t_val)
        x_mid = bridge.sample_bridge_trajectory(probe_x, probe_y, t=t_val)
        assert (
            v_xt.shape == (32, d) and torch.isfinite(v_xt).all()
        ), f"Non-finite drift at t={t_val}"
        assert (
            x_mid.shape == (32, d) and torch.isfinite(x_mid).all()
        ), f"Non-finite bridge at t={t_val}"

    # 4. Expressivity & Conditioning Diagnostics (PCA Spectrum & Effective Mode Count K_eff)
    n_pcs = min(10, d)
    pca_fit_n = min(20_000, len(y_tr))
    evr_pct_t, pca_mean, pca_components = _fit_exact_pca(y_tr[:pca_fit_n], n_pcs)
    evr_pct = evr_pct_t.cpu().numpy()
    evr_str = np.array2string(evr_pct, precision=1, separator=", ")
    top2_var = float(evr_pct[: min(2, n_pcs)].sum())
    top8_var = float(evr_pct[: min(8, n_pcs)].sum())
    pca_summary = f"top-2={top2_var:.1f}%"
    if d >= 8:
        pca_summary += f", top-8={top8_var:.1f}%"
    log(f"  PCA Spectrum ({pca_summary}): {evr_str}%")
    deb("")

    k_eff = bridge.effective_num_modes(x_te, chunk_size=512)

    assert torch.isfinite(k_eff).all(), "Non-finite posterior perplexity K_eff(x)!"
    assert (k_eff >= 1.0 - 1e-3).all() and (
        k_eff <= bridge.K + 1e-3
    ).all(), f"K_eff(x) out of bounds [1, {bridge.K}]"

    keff_mean = k_eff.mean().item()
    keff_med = k_eff.median().item()
    keff_p10 = torch.quantile(k_eff, 0.10).item()
    keff_p90 = torch.quantile(k_eff, 0.90).item()

    if bridge.K == 1:
        regime_tag = "unimodal Gaussian (linear drift)"
    elif keff_mean < 1.5:
        regime_tag = "near-deterministic OT limit"
    elif keff_mean > 0.7 * bridge.K:
        regime_tag = "weak conditioning (near-independent coupling)"
    else:
        regime_tag = "nonlinear multi-mode stochastic branching"

    log(
        f"  Posterior K_eff(x): mean={keff_mean:.2f} | median={keff_med:.2f} | "
        f"[p10, p90]=[{keff_p10:.2f}, {keff_p90:.2f}]\n      (K={bridge.K} -> {regime_tag})"
    )
    deb("")

    # 5. Self-consistency check: Ground-truth oracle against itself must yield ~0% cBW_2^2-UVP
    if RUN_ORACLE:
        orig_device = bridge.device
        eval_device = (
            torch.device("cuda")
            if orig_device.type == "cpu" and torch.cuda.is_available()
            else orig_device
        )
        bridge.to(eval_device)

        try:
            gen = torch.Generator(device=eval_device).manual_seed(cfg.eval_seed)

            def oracle_sampler(x_batch: torch.Tensor, n_cond_s: int) -> torch.Tensor:
                return bridge.sample_conditional_batch(x_batch, n_cond_s, gen=gen)

            n_test_x = 8 if d >= 1000 else (64 if d >= 100 else 200)
            n_cond = 4000 if d >= 1000 else (2000 if d >= 100 else 1000)
            self_uvp = bridge.compute_cbw2_uvp(
                solver_sampler=oracle_sampler,
                n_test_x=n_test_x,
                n_cond_samples=n_cond,
                n_target_var_samples=10_000,
                gen=gen,
            )
        finally:
            bridge.to(orig_device)

        max_expected_uvp = 1.5 + 45.0 * (d / n_cond)
        log(
            f"  Oracle Self-Check cBW_2^2-UVP: {self_uvp:.4f}% (Wishart ceiling: <{max_expected_uvp:.2f}%)"
        )
        assert (
            self_uvp < max_expected_uvp
        ), f"Oracle self-UVP unexpectedly high: {self_uvp:.4f}%"

    deb("")
    log("All assertions passed.")

    return pca_mean.cpu(), pca_components[: min(2, n_pcs)].cpu()


def plot_2d_diagnostics(
    cfg: DictConfig, train: SBBenchmarkDataset, test: SBBenchmarkDataset, save_path: str
) -> None:
    """
    Render and save a 6-panel diagnostic figure for 2D benchmarks.

    Visualizes prior/target marginals, optimal coupling chords, exact stochastic
    bridge trajectories, the optimal drift field at t=0.5, and conditional plans
    pi*(. | x*) with analytical 2-sigma covariance ellipses.
    """
    bridge = train.bridge
    gen = torch.Generator(device=bridge.device).manual_seed(cfg.eval_seed)

    x0 = test.x.cpu()
    x1 = test.y.cpu()
    means = bridge.means.cpu()

    all_pts = torch.cat([x0, x1, means], dim=0)
    lim = float(all_pts.abs().max()) * 1.12

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))

    # Panel 1: Prior mu
    ax = axes[0, 0]
    ax.scatter(x0[:, 0], x0[:, 1], s=3, alpha=0.45, color="steelblue")
    ax.set_title(r"1. Prior $\rho_0$ ($X_0$)")

    # Panel 2: Target Marginal nu + GMM Means
    ax = axes[0, 1]
    ax.scatter(
        x1[:, 0], x1[:, 1], s=3, alpha=0.45, color="darkorange", label=r"$Y \sim \nu$"
    )
    if bridge.K <= 250:
        ax.scatter(
            means[:, 0],
            means[:, 1],
            s=18,
            c="black",
            marker="x",
            linewidths=1.0,
            label=r"Centers $\mu_k$",
        )
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(r"2. Target Marginal $\rho_1$ ($X_1$)")

    # Panel 3: Optimal Coupling pi*(x, y)
    ax = axes[0, 2]
    n_pairs = min(120, len(x0))
    for i in range(n_pairs):
        ax.plot(
            [x0[i, 0], x1[i, 0]],
            [x0[i, 1], x1[i, 1]],
            color="purple",
            alpha=0.22,
            linewidth=0.8,
        )
    ax.scatter(
        x0[:n_pairs, 0], x0[:n_pairs, 1], s=10, color="steelblue", label=r"$X_0$"
    )
    ax.scatter(
        x1[:n_pairs, 0], x1[:n_pairs, 1], s=10, color="darkorange", label=r"$X_1$"
    )
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(r"3. Ground-Truth Coupling $(X_0, X_1) \sim \pi^*$")

    # Panel 4: Exact Stochastic Bridge Paths R_{t|0,1}
    ax = axes[1, 0]
    n_traj = 25
    ts = torch.linspace(0.0, 1.0, 25)
    x_curr = x0[:n_traj].to(bridge.device)
    x_end = x1[:n_traj].to(bridge.device)
    traj = [x0[:n_traj]]
    for idx in range(len(ts) - 2):
        t_s = float(ts[idx])
        t_next = float(ts[idx + 1])
        v_st = float(bridge.ref.V(t_s, t_next))
        v_t1 = float(bridge.ref.V(t_next, 1.0))
        a_t1 = float(bridge.ref.A(t_next, 1.0))
        v_s1 = (a_t1**2) * v_st + v_t1
        c1 = (a_t1 * v_st) / v_s1
        v_step = (v_st * v_t1) / v_s1

        mu_st = bridge.ref.mu(x_curr, t_s, t_next)
        mu_s1 = bridge.ref.mu(x_curr, t_s, 1.0)
        z = torch.randn(
            x_curr.shape, device=bridge.device, dtype=bridge.dtype, generator=gen
        )
        x_curr = mu_st + c1 * (x_end - mu_s1) + math.sqrt(v_step) * z
        traj.append(x_curr.cpu())
    traj.append(x1[:n_traj])
    traj_arr = torch.stack(traj, dim=0).numpy()
    for i in range(n_traj):
        ax.plot(traj_arr[:, i, 0], traj_arr[:, i, 1], alpha=0.55, linewidth=1.0)
    ax.scatter(x0[:n_traj, 0], x0[:n_traj, 1], s=18, color="steelblue", zorder=3)
    ax.scatter(x1[:n_traj, 0], x1[:n_traj, 1], s=18, color="darkorange", zorder=3)
    ax.set_title(r"4. Exact Bridge Paths $X_t \sim P^*_{t|0,1}$")

    # Panel 5: Closed-Form Optimal Drift Field v*(x, t=...)
    ax = axes[1, 1]
    grid_1d = torch.linspace(-lim, lim, 16)
    gx, gy = torch.meshgrid(grid_1d, grid_1d, indexing="xy")
    grid_pts = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1).to(bridge.device)

    t_start, t_end = 0.05, 0.95
    drift_start = bridge.optimal_drift(grid_pts, t=t_start).cpu()
    drift_end = bridge.optimal_drift(grid_pts, t=t_end).cpu()

    pts_np = grid_pts.cpu().numpy()
    ax.scatter(x1[:, 0], x1[:, 1], s=2, alpha=0.15, color="darkorange")
    ax.quiver(
        pts_np[:, 0],
        pts_np[:, 1],
        drift_start[:, 0].numpy(),
        drift_start[:, 1].numpy(),
        color="magenta",
        alpha=0.55,
        label=rf"$t={t_start}$",
    )
    ax.quiver(
        pts_np[:, 0],
        pts_np[:, 1],
        drift_end[:, 0].numpy(),
        drift_end[:, 1].numpy(),
        color="teal",
        alpha=0.85,
        label=rf"$t={t_end}$",
    )
    ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
    ax.set_title(rf"5. Optimal Drift $v^*(x, t)$ ($t={t_start}$ vs $t={t_end}$)")

    # Panel 6: Conditional Plans pi*(. | x*) & Analytical Moments (mu*(x*), Sigma*(x*))
    ax = axes[1, 2]
    ax.scatter(x1[:, 0], x1[:, 1], s=2, alpha=0.12, color="gray")
    prior_scale = (
        bridge.prior_std if bridge.prior_std is not None else bridge.ref.r0_std
    )
    prior_center = (
        torch.zeros((1, 2), device=bridge.device, dtype=bridge.dtype)
        if bridge.prior_std is not None
        else bridge.ref.r0_mean.to(device=bridge.device, dtype=bridge.dtype).reshape(
            1, -1
        )
    )
    anchors = (
        prior_center
        + torch.tensor([[-0.8, 0.8], [0.0, 0.0], [0.8, -0.8]], device=bridge.device)
        * prior_scale
    )
    mu_cond, cov_cond = bridge.conditional_moments(anchors)
    colors = ["crimson", "royalblue", "forestgreen"]

    for idx, col in enumerate(colors):
        anchor = anchors[idx : idx + 1]
        y_cond = bridge.sample_conditional(anchor.repeat(400, 1), gen=gen).cpu().numpy()
        ax.scatter(y_cond[:, 0], y_cond[:, 1], s=4, alpha=0.35, color=col)
        ax.scatter(
            anchor[0, 0].cpu(),
            anchor[0, 1].cpu(),
            s=90,
            marker="*",
            color=col,
            edgecolor="black",
            zorder=5,
        )
        eigvals, eigvecs = torch.linalg.eigh(cov_cond[idx].cpu())
        angle = math.degrees(math.atan2(eigvecs[1, 1].item(), eigvecs[0, 1].item()))
        h, w = 4.0 * torch.sqrt(eigvals.clamp_min(1e-8)).numpy()
        ell = Ellipse(
            xy=mu_cond[idx].cpu().numpy(),
            width=w,
            height=h,
            angle=angle,
            edgecolor=col,
            fc="none",
            lw=2.0,
            linestyle="--",
        )
        ax.add_patch(ell)
    ax.set_title(r"6. Conditional $\pi^*(\cdot|x^*)$ & $2\sigma$ Ellipses")

    for ax in axes.flat:
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.grid(alpha=0.25)

    fig.suptitle(
        f"{cfg.dataset.name} | ref={bridge.ref.name} | K={bridge.K} | cov={bridge.cov_type}",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_highd_diagnostics(
    cfg: DictConfig,
    train: SBBenchmarkDataset,
    test: SBBenchmarkDataset,
    save_path: str,
    pca_mean: torch.Tensor,
    pca_components: torch.Tensor,
) -> None:
    """
    Render and save diagnostic plots for high-dimensional (d > 2) benchmarks.

    Saves an 8x8 image grid of (X_0, X_1, centroids) for MNIST (d=784) and
    CIFAR-10 (d=3072), or a Top-2 PCA projection and radial norm histogram
    for generic high-dimensional spaces.
    """
    bridge = train.bridge
    d = bridge.d
    x0 = test.x.cpu()
    x1 = test.y.cpu()
    means = bridge.means.cpu()

    mode = str(cfg.dataset.sb.get("mode", "synthetic")).lower()
    base_type = (
        str(cfg.dataset.sb.base_dataset.type).lower() if mode == "empirical" else ""
    )

    img_shape = None
    if d == 784 and base_type == "mnist":
        img_shape = (1, 28, 28)
    elif d == 3072 and base_type == "cifar10":
        img_shape = (3, 32, 32)

    if img_shape is not None:
        is_neg_one_to_one = float(means.min()) < -0.1
        dev, dt = bridge.device, bridge.dtype
        plot_gen = torch.Generator(device=dev).manual_seed(0)

        def to_img(flat: torch.Tensor) -> torch.Tensor:
            imgs = flat.detach().cpu().float().view(-1, *img_shape)
            if is_neg_one_to_one:
                imgs = (imgs + 1.0) / 2.0
            return imgs.clamp(0.0, 1.0)

        n_eval = min(2000, x0.shape[0])
        x0_dev = x0[:n_eval].to(device=dev, dtype=dt)
        x1_dev = x1[:n_eval].to(device=dev, dtype=dt)

        # 1. Marginal component mass & posterior K_eff(x_0)
        mu_01 = bridge.ref.mu(x0_dev, 0.0, 1.0)
        marg_probs = (
            bridge._posterior_weights(mu_01, bridge.ref.V(0.0, 1.0)).mean(dim=0).cpu()
        )
        active_modes = int((marg_probs > 0.1 / bridge.K).sum().item())
        k_eff_vals = bridge.effective_num_modes(x0_dev).cpu()

        # 2. Exact Bridge Paths: 8 trajectories x 8 time steps (8x8 grid)
        t_grid = torch.linspace(0.0, 1.0, steps=8).tolist()
        n_traj = 8
        traj_states = [
            (
                x0_dev[:n_traj]
                if t == 0.0
                else (
                    x1_dev[:n_traj]
                    if t == 1.0
                    else bridge.sample_bridge_trajectory(
                        x0_dev[:n_traj], x1_dev[:n_traj], t, gen=plot_gen
                    )
                )
            )
            for t in t_grid
        ]
        traj_grid = to_img(torch.stack(traj_states, dim=1).reshape(-1, bridge.d))

        # 3. Stratified Conditional Branching: 8 seeds (low -> high K_eff) x 8 draws (8x8 grid)
        sorted_idx = torch.argsort(k_eff_vals)
        seed_idx = sorted_idx[torch.linspace(0, n_eval - 1, steps=8).long()]
        seed_keff = k_eff_vals[seed_idx].tolist()
        cond_draws = bridge.sample_conditional_batch(
            x0_dev[seed_idx], n_samples=8, gen=plot_gen
        )
        cond_grid = to_img(cond_draws.reshape(-1, bridge.d))

        # Pixel centers for row/column labels on 8x8 grids
        _, h, w = img_shape
        pad = 2
        col_centers = [pad + c * (w + pad) + w / 2.0 for c in range(8)]
        row_centers = [pad + r * (h + pad) + h / 2.0 for r in range(8)]

        # 4. Assemble 3-top / 2-bottom figure with compact bottom diagnostics
        fig = plt.figure(figsize=(16, 7.8))
        gs = fig.add_gridspec(2, 3, height_ratios=[1.95, 1.0], wspace=0.28, hspace=0.32)

        # Top-Left: Target Marginal X_1
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(
            make_grid(to_img(x1[:64]), nrow=8, pad_value=0.5).permute(1, 2, 0).numpy()
        )
        ax1.set_xticks([])
        ax1.set_yticks([])
        ax1.set_title(r"1. Target Marginal $X_1 \sim \nu$")

        # Top-Center: Exact Bridge Paths X_t
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.imshow(make_grid(traj_grid, nrow=8, pad_value=0.5).permute(1, 2, 0).numpy())
        ax2.set_xticks(col_centers)
        ax2.set_xticklabels([f"{t:.2f}" for t in t_grid], fontsize=8)
        ax2.set_yticks([])
        ax2.set_xlabel("Time $t$")
        ax2.set_title(r"2. Exact Bridge Paths $X_t \sim P^*_{t \mid 0,1}$")

        # Top-Right: Conditional Branching pi*(. | x_0)
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.imshow(make_grid(cond_grid, nrow=8, pad_value=0.5).permute(1, 2, 0).numpy())
        ax3.set_xticks([])
        ax3.set_yticks(row_centers)
        ax3.set_yticklabels([f"{v:.1f}" for v in seed_keff], fontsize=8)
        ax3.set_ylabel(r"Seed $K_{\mathrm{eff}}(x_0)$  (low $\rightarrow$ high)")
        ax3.set_xlabel("8 Independent Draws per Prior Seed $x_0$")
        ax3.set_title(r"3. Conditional Branching $\pi^*(\cdot \mid x_0)$")

        # Bottom Row: 2 compact equal-width plots
        bot_gs = gs[1, :].subgridspec(1, 2, wspace=0.20)

        # Bottom-Left: Component Marginal Mass
        ax4 = fig.add_subplot(bot_gs[0])
        sorted_p = torch.sort(marg_probs, descending=True).values.numpy()
        ax4.plot(range(1, bridge.K + 1), sorted_p, lw=1.6, label=r"Empirical $p_k$")
        ax4.axhline(
            1.0 / bridge.K,
            color="crimson",
            ls="--",
            lw=1.1,
            label=f"Uniform 1/{bridge.K}",
        )
        ax4.text(
            0.97,
            0.88,
            f"Active modes: {active_modes} / {bridge.K}",
            transform=ax4.transAxes,
            ha="right",
            va="top",
            fontsize=8.5,
            bbox=dict(
                boxstyle="round,pad=0.25", facecolor="whitesmoke", edgecolor="lightgray"
            ),
        )
        ax4.set_yscale("log")
        ax4.set_xlabel("Sorted Component Rank $k$")
        ax4.set_ylabel("Marginal Mass")
        ax4.set_title(r"4. Component Marginal Selection Mass $p_k$")
        ax4.legend(frameon=False, loc="lower left", fontsize=8.5)
        ax4.grid(alpha=0.25)

        # Bottom-Right: Posterior Branching Distribution K_eff(x_0)
        ax5 = fig.add_subplot(bot_gs[1])
        ax5.hist(k_eff_vals.numpy(), bins=30, color="steelblue", edgecolor="white")
        mean_keff = float(k_eff_vals.mean())
        med_keff = float(k_eff_vals.median())
        ax5.axvline(
            mean_keff,
            color="darkorange",
            ls="--",
            lw=1.6,
            label=f"Mean = {mean_keff:.2f}",
        )
        ax5.axvline(
            med_keff, color="crimson", ls=":", lw=1.6, label=f"Median = {med_keff:.2f}"
        )
        ax5.set_xlabel(
            r"Effective Modes $K_{\mathrm{eff}}(x_0)$  (1 = 1-to-1 OT, >1 = Multi-Mode)"
        )
        ax5.set_ylabel("Prior Samples")
        ax5.set_title(r"5. Posterior Branching Distribution $K_{\mathrm{eff}}(x_0)$")
        ax5.legend(frameon=False, fontsize=8.5)
        ax5.grid(alpha=0.25)

        fig.suptitle(
            f"{cfg.dataset.name} | ref={bridge.ref.name} | K={bridge.K} | d={bridge.d}",
            fontsize=13,
            y=0.97,
        )
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close(fig)
        return

    # Build an orthonormal 2D transport basis (e1 = mean transport axis if shifted)
    joint = torch.cat([x0, x1], dim=0)
    shift = x1.mean(dim=0) - x0.mean(dim=0)
    shift_norm = float(shift.norm().item())

    if shift_norm > 1e-3:
        e1 = shift / shift_norm
        joint_c = joint - joint.mean(dim=0, keepdim=True)
        joint_orth = joint_c - (joint_c @ e1).unsqueeze(1) * e1.unsqueeze(0)
        _, _, vh = torch.linalg.svd(joint_orth, full_matrices=False)
        e2 = vh[0]
        basis = torch.stack([e1, e2], dim=0)  # (2, d)
        axis_labels = (r"Transport Axis $e_1$", r"Top Orthogonal PC $e_2$")
    else:
        joint_c = joint - joint.mean(dim=0, keepdim=True)
        _, _, vh = torch.linalg.svd(joint_c, full_matrices=False)
        basis = vh[:2]
        e1 = basis[0]
        axis_labels = ("Joint PC 1", "Joint PC 2")

    proj = lambda pts: (pts @ basis.T).numpy()
    z0 = proj(x0)
    z1 = proj(x1)
    z_means = proj(means)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    # Panel 1: Joint Prior, Target, and Ground-Truth Coupling on Shared Axes
    ax = axes[0, 0]
    ax.scatter(
        z0[:, 0], z0[:, 1], s=3, alpha=0.35, color="steelblue", label=r"Prior $X_0$"
    )
    ax.scatter(
        z1[:, 0], z1[:, 1], s=3, alpha=0.35, color="darkorange", label=r"Target $X_1$"
    )
    n_lines = min(80, len(z0))
    for i in range(n_lines):
        ax.plot(
            [z0[i, 0], z1[i, 0]],
            [z0[i, 1], z1[i, 1]],
            color="purple",
            alpha=0.18,
            linewidth=0.7,
        )
    if bridge.K <= 250:
        ax.scatter(
            z_means[:, 0],
            z_means[:, 1],
            s=36,
            c="black",
            marker="x",
            zorder=5,
            label=r"Potential $\mu_k$",
        )
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel(axis_labels[0])
    ax.set_ylabel(axis_labels[1])
    ax.set_title(r"1. Joint Transport & Coupling $(X_0, X_1) \sim \pi^*$")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.25)

    # Panel 2: Longitudinal Bridge Trajectories <X_t, e_1> vs. t
    ax = axes[0, 1]
    n_paths = min(25, len(x0))
    t_grid = torch.linspace(0.0, 1.0, 41)
    ref = bridge.ref

    def _ref_offset(s: float, t: float) -> Union[float, torch.Tensor]:
        b = ref.B(s, t)
        return (
            b.detach().cpu().to(x0.dtype) if isinstance(b, torch.Tensor) else float(b)
        )

    x_curr = x0[:n_paths].clone()
    x_end = x1[:n_paths]
    path_list = [x_curr]
    for step in range(len(t_grid) - 2):
        s = float(t_grid[step])
        t = float(t_grid[step + 1])
        a_st, v_st, b_st = float(ref.A(s, t)), float(ref.V(s, t)), _ref_offset(s, t)
        a_t1, v_t1, b_t1 = (
            float(ref.A(t, 1.0)),
            float(ref.V(t, 1.0)),
            _ref_offset(t, 1.0),
        )
        v_s1 = max((a_t1**2) * v_st + v_t1, 1e-12)

        mu_ts = a_st * x_curr + b_st
        gain = (a_t1 * v_st) / v_s1
        cond_mean = mu_ts + gain * (x_end - (a_t1 * mu_ts + b_t1))
        cond_std = max(v_st * v_t1 / v_s1, 0.0) ** 0.5
        x_curr = cond_mean + cond_std * torch.randn_like(x_curr)
        path_list.append(x_curr)
    path_list.append(x_end)

    paths = torch.stack(path_list, dim=0)  # (T, B, d)
    proj_paths = (paths @ e1).numpy()
    t_np = t_grid.numpy()
    for b in range(n_paths):
        ax.plot(t_np, proj_paths[:, b], alpha=0.65, linewidth=1.1)
    ax.scatter(np.zeros(n_paths), proj_paths[0], s=14, color="steelblue", zorder=4)
    ax.scatter(np.ones(n_paths), proj_paths[-1], s=14, color="darkorange", zorder=4)
    ax.set_xlabel(r"Time $t \in [0, 1]$")
    ax.set_ylabel(r"$\langle X_t, e_1 \rangle$")
    ax.set_title(r"2. Longitudinal Bridge Paths $\langle X_t, e_1 \rangle$")
    ax.grid(alpha=0.25)

    # Panel 3: Conditional Distributions \pi^*(\cdot | x^*) in Transport Subspace
    ax = axes[1, 0]
    ax.scatter(z1[:, 0], z1[:, 1], s=2, alpha=0.15, color="gray")
    p0_std = float(x0.std().item())
    x_mean = x0.mean(dim=0)
    anchors = torch.stack([x_mean - p0_std * e1, x_mean, x_mean + p0_std * e1], dim=0)
    cond_all = bridge.sample_conditional_batch(
        anchors.to(bridge.device), n_samples=400
    ).cpu()  # (3, 400, d)
    z_stars = proj(anchors)
    colors = ["crimson", "royalblue", "forestgreen"]
    for idx, col in enumerate(colors):
        z_cond = proj(cond_all[idx])
        ax.scatter(
            [z_stars[idx, 0]],
            [z_stars[idx, 1]],
            s=70,
            color=col,
            marker="*",
            edgecolor="black",
            zorder=6,
        )
        ax.scatter(
            z_cond[:, 0],
            z_cond[:, 1],
            s=4,
            alpha=0.45,
            color=col,
            label=rf"$\pi^*(\cdot \mid x^*_{idx + 1})$",
        )
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel(axis_labels[0])
    ax.set_ylabel(axis_labels[1])
    ax.set_title(r"3. Conditional $\pi^*(\cdot \mid x^*)$ (Transport Plane)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.25)

    # Panel 4: Full-Space Radial Norm Concentration
    ax = axes[1, 1]
    norms_0 = x0.norm(dim=-1).numpy()
    norms_1 = x1.norm(dim=-1).numpy()
    step_norms = (x1 - x0).norm(dim=-1).numpy()
    ax.hist(
        norms_0,
        bins=40,
        density=True,
        alpha=0.50,
        color="steelblue",
        label=r"$\|X_0\|_2$",
    )
    ax.hist(
        norms_1,
        bins=40,
        density=True,
        alpha=0.50,
        color="darkorange",
        label=r"$\|X_1\|_2$",
    )
    ax.hist(
        step_norms,
        bins=40,
        density=True,
        alpha=0.40,
        color="purple",
        label=r"$\|X_1 - X_0\|_2$",
    )
    ax.set_xlabel(r"Euclidean Norm in $\mathbb{R}^d$")
    ax.set_ylabel("Density")
    ax.set_title(r"4. Full-Space Radial & Step Concentration")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.25)

    fig.suptitle(
        f"{cfg.dataset.name} | ref={bridge.ref.name} | d={d} | K={bridge.K} | cov={bridge.cov_type}",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


@hydra.main(version_base=None, config_path="configs", config_name="main")
def main(cfg: DictConfig) -> None:
    """
    Hydra entrypoint to validate and visualize an sb_benchmark configuration.

    Persists a read-only config snapshot, constructs the reference SDE and
    train/test splits, runs sanity checks, and saves diagnostic figures.
    """
    if cfg.dataset.type != "sb_benchmark":
        raise ValueError(
            f"Expected dataset=sb_benchmark, got dataset.type={cfg.dataset.type}"
        )

    ref_dir = get_ref_dir(cfg)
    log_path = ref_dir / "inspect.log"
    plot_path = ref_dir / "inspect.png"
    cfg_snapshot_path = ref_dir / "inspect_config.log"

    # Save read-only snapshot of dataset + reference SDE parameters
    sb_cfg = cfg.dataset.sb
    mode = str(sb_cfg.get("mode", "synthetic")).lower()
    dataset_type = str(sb_cfg.base_dataset.type) if mode == "empirical" else "synthetic"

    dataset_snapshot = OmegaConf.create(
        {
            "reference": ref_dir.name,
            "mode": mode,
            "type": dataset_type,
            "geometry": sb_cfg.get("geometry", None) if mode == "synthetic" else None,
            "n_components": sb_cfg.get("n_components", None),
            "cov_type": sb_cfg.get("cov_type", None),
            "var": sb_cfg.get("var", None),
            "radius": sb_cfg.get("radius", None) if mode == "synthetic" else None,
            "prior_std": sb_cfg.get("prior_std", None),
            "centroid_mode": sb_cfg.get("centroid_mode", None),
            "attenuation_correction": sb_cfg.get("attenuation_correction", None),
            "bridge_seed": sb_cfg.get("bridge_seed", None),
        }
    )
    save_config_snapshot(dataset_snapshot, cfg_snapshot_path, fmt="log")

    logger = text_logger(
        name="inspect", log_file=str(log_path), mode="w", is_results=True
    )
    logger.info(f"Benchmark Directory: {ref_dir}")
    logger.info(f"SB Config: {OmegaConf.to_container(cfg.dataset.sb, resolve=True)}")
    logger.debug("")

    ref = build_reference(cfg)
    train, test = get_dataset(cfg, ref=ref)

    pca_mean, pca_components = check_sb_benchmark(cfg, train, test, logger=logger)

    if train.bridge.d == 2:
        plot_2d_diagnostics(cfg, train, test, str(plot_path))
    else:
        plot_highd_diagnostics(
            cfg, train, test, str(plot_path), pca_mean, pca_components
        )

    logger.debug("")
    logger.info(f"Saved config snapshot -> {cfg_snapshot_path}")
    logger.info(f"Saved inspection log  -> {log_path}")
    logger.info(f"Saved diagnostic plot -> {plot_path}")


if __name__ == "__main__":
    main()
