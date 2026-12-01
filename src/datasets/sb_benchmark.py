from __future__ import annotations

from src.dynamics.references import ReferenceProcess
from src.dynamics.analytic_sb import AnalyticSchrodingerBridge, CovType

import torch
from torch.utils.data import Dataset

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.mixture import GaussianMixture

import math
from typing import Optional, Tuple, Union, Literal


GeometryType = Literal["sphere", "manifold"]


class SBBenchmarkDataset(Dataset):
    """
    PyTorch Dataset wrapper around an AnalyticSchrodingerBridge instance.

    Generates a fixed finite split of coupled endpoint pairs (x, y) ~ pi^*
    for reproducible DataLoader training and evaluation.
    """

    def __init__(
        self,
        bridge: AnalyticSchrodingerBridge,
        n_samples: int = 50_000,
        seed: int = 0,
        paired: bool = False,
    ) -> None:
        """
        Initialize the dataset by drawing n_samples coupled pairs from bridge.

        Sets self.paired to control whether __getitem__ yields unpaired target
        samples y ~ nu (training) or ground-truth pairs (x, y) ~ pi^* (testing).
        """
        super().__init__()
        self.bridge = bridge
        self.n_samples = n_samples
        self.paired = paired

        gen = torch.Generator(device=bridge.device).manual_seed(seed)
        self.x, self.y = bridge.sample_joint(n_samples, gen=gen)

        self.data = self.y
        self.mean: torch.Tensor = torch.zeros(bridge.d, dtype=torch.float32)
        self.scale: float = 1.0

    # ------------------------------------------------------------------
    # Internal Helpers & Dataset API
    # ------------------------------------------------------------------
    @property
    def stats(self) -> Tuple[np.ndarray, float]:
        """Return dataset centering and scaling statistics as (mean, scale)."""
        return self.mean, self.scale

    def inverse_transform(self, x: torch.Tensor) -> torch.Tensor:
        """Map normalized samples back to original data coordinates."""
        return x * self.scale + self.mean.to(device=x.device, dtype=x.dtype)

    def __len__(self) -> int:
        """Return the total number of samples in this dataset split."""
        return self.n_samples

    def __getitem__(
        self, idx: int
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Fetch sample idx as y ~ nu (unpaired) or (x, y) ~ pi^* (paired)."""
        if self.paired:
            return self.x[idx], self.y[idx]
        return self.y[idx]

    @staticmethod
    def _reference_marginal_params(
        ref: ReferenceProcess, prior_std: Optional[float]
    ) -> Tuple[torch.Tensor, float]:
        """Compute (marg_mean, marg_var) of X_1 under the prior and reference SDE.

        Propagates the prior distribution (either N(0, prior_std^2 I) or ref's
        stationary distribution R_0) forward through ref from t=0 to t=1.
        """
        a01 = float(ref.A(0.0, 1.0))
        v01 = float(ref.V(0.0, 1.0))
        b01_raw = ref.B(0.0, 1.0)
        b01 = (
            b01_raw.detach().to(dtype=torch.float32, device="cpu")
            if isinstance(b01_raw, torch.Tensor)
            else torch.tensor(float(b01_raw), dtype=torch.float32)
        )

        if prior_std is None:
            r0_mean = ref.r0_mean.detach().to(dtype=torch.float32, device="cpu")
            r0_var = ref.r0_std**2
        else:
            r0_mean = torch.zeros((), dtype=torch.float32)
            r0_var = float(prior_std) ** 2

        marg_mean = a01 * r0_mean + b01
        marg_var = (a01**2) * r0_var + v01

        return marg_mean, marg_var

    # ------------------------------------------------------------------
    # Regime-Specific Constructors
    # ------------------------------------------------------------------
    @classmethod
    def from_synthetic(
        cls,
        ref: ReferenceProcess,
        d: int,
        geometry: GeometryType = "sphere",
        n_components: int = 5,
        cov_type: CovType = "isotropic",
        var: float = 0.25,
        radius: float = 5.0,
        prior_std: Optional[float] = None,
        n_samples: int = 50_000,
        seed: int = 0,
        bridge_seed: int = 42,
        paired: bool = False,
        device: Union[str, torch.device] = "cpu",
    ) -> SBBenchmarkDataset:
        """Construct a synthetic SB benchmark with spherical or manifold geometry.

        Places n_components Gaussian modes on a sphere ('sphere') or along a
        spiral / isometrically embedded Fourier knot ('manifold') with radial
        weight compensation, then wraps the resulting bridge in a dataset split.
        """
        if cov_type == "full" and d > 256:
            raise ValueError(
                f"cov_type='full' is O(K*d^2) and unsupported for d={d} > 256."
            )

        gen = torch.Generator(device="cpu").manual_seed(bridge_seed)
        weights: Optional[torch.Tensor] = None
        log_weights: Optional[torch.Tensor] = None

        if geometry == "sphere":
            if n_components == 1:
                means = torch.full((1, d), radius / math.sqrt(d))
            elif d == 2:
                angles = torch.arange(n_components, dtype=torch.float32) * (
                    2.0 * math.pi / n_components
                )
                means = radius * torch.stack(
                    [torch.cos(angles), torch.sin(angles)], dim=1
                )
            else:
                raw = torch.randn((n_components, d), generator=gen)
                means = radius * (raw / raw.norm(dim=-1, keepdim=True))

        elif geometry == "manifold":
            u = torch.linspace(0.0, 2.0 * math.pi, n_components + 1)[:-1]
            if d == 2:
                # 3.5-turn star-modulated spiral with sharp, well-separated turns
                turns = 3.5
                theta = turns * u
                lobe = 1.0 + 0.18 * torch.sin(6.0 * theta)
                r = radius * (0.28 + 0.72 * (u / (2.0 * math.pi))) * lobe
                means = torch.stack([r * torch.cos(theta), r * torch.sin(theta)], dim=1)
            else:
                # Multi-frequency twisted Fourier knot in R^m isometrically embedded in R^d
                m = min(d, 8)
                freqs = torch.tensor(
                    [1.0, 2.0, 3.0, 5.0][: max(1, m // 2)], dtype=torch.float32
                )
                phases = u.unsqueeze(1) * freqs.unsqueeze(0)
                latent = torch.cat([torch.cos(phases), torch.sin(phases)], dim=1)
                if latent.shape[1] < m:
                    latent = torch.cat([latent, torch.sin(7.0 * u).unsqueeze(1)], dim=1)
                latent = latent[:, :m]
                latent = radius * (
                    latent / latent.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                )

                Q_embed, _ = torch.linalg.qr(torch.randn((d, m), generator=gen))
                means = latent @ Q_embed.T

            # # Compensate weights for the Gaussian reference marginal decay
            # marg_mean, sigma_marg_sq = cls._reference_marginal_params(ref, prior_std)
            # log_w = 0.5 * (means - marg_mean).pow(2).sum(dim=-1) / (var + sigma_marg_sq)
            # weights = torch.softmax(log_w, dim=0)
            # log_weights = torch.log_softmax(log_w.double(), dim=0).to(torch.float32)

            # Warm-start log-weights to cancel the exact conditional radial penalty
            v01 = float(ref.V(0.0, 1.0))
            b01_raw = ref.B(0.0, 1.0)
            b01 = (
                b01_raw.detach().to(dtype=torch.float64, device="cpu")
                if isinstance(b01_raw, torch.Tensor)
                else torch.tensor(float(b01_raw), dtype=torch.float64)
            )
            log_w = 0.5 * (means.double() - b01).pow(2).sum(dim=-1) / (var + v01)
            weights = None
            log_weights = torch.log_softmax(log_w, dim=0)

        else:
            raise ValueError(f"Unknown synthetic geometry: {geometry}")

        # 2. Component covariances
        if cov_type == "isotropic":
            covs = torch.full((n_components,), var)
        elif cov_type == "diagonal":
            covs = var * torch.exp(
                torch.empty((n_components, d)).uniform_(-0.7, 0.7, generator=gen)
            )
        elif cov_type == "full":
            Q, _ = torch.linalg.qr(torch.randn((n_components, d, d), generator=gen))
            eigvals = var * torch.exp(
                torch.empty((n_components, d)).uniform_(-0.7, 0.7, generator=gen)
            )
            covs = torch.einsum("kij,kj,klj->kil", Q, eigvals, Q)
        else:
            raise ValueError(f"Unknown cov_type: {cov_type}")

        use_balancing = geometry == "manifold"
        bridge_dtype = torch.float64 if use_balancing else torch.float32

        bridge = AnalyticSchrodingerBridge(
            ref=ref,
            means=means,
            covs=covs,
            weights=weights,
            cov_type=cov_type,
            prior_std=prior_std,
            device=device,
            log_weights=log_weights,
        )

        if use_balancing:
            bal_gen = torch.Generator(device=bridge.device).manual_seed(bridge_seed + 1)
            bridge.balance_weights(
                n_samples=8_000,
                n_iters=200,
                damping=0.5,
                gen=bal_gen,
            )

        return cls(bridge=bridge, n_samples=n_samples, seed=seed, paired=paired)

    @classmethod
    def from_empirical(
        cls,
        ref: ReferenceProcess,
        target_data: Union[torch.Tensor, Dataset],
        n_components: int = 100,
        cov_type: CovType = "isotropic",
        var: float = 0.02,
        prior_std: Optional[float] = None,
        n_samples: int = 50_000,
        seed: int = 0,
        bridge_seed: int = 42,
        paired: bool = False,
        device: Union[str, torch.device] = "cpu",
        dtype: torch.dtype = torch.float64,
        max_fit_samples: Optional[int] = None,
        centroid_mode: str = "kmeans",
        attenuation_correction: bool = True,
    ) -> SBBenchmarkDataset:
        """Construct an empirical-manifold SB benchmark fitted to target_data.

        Fits a K-component mixture via MiniBatchKMeans or GMM, optionally snaps
        centroids to real data medoids ('medoid'), adjusts potential weights to
        compensate for reference Gaussian attenuation, and wraps the exact bridge.
        """
        if isinstance(target_data, torch.Tensor):
            raw = target_data
        elif hasattr(target_data, "data") and torch.is_floating_point(
            torch.as_tensor(target_data.data)
        ):
            raw = torch.as_tensor(target_data.data)
        else:
            # Uses __getitem__ so torchvision transforms (e.g. MNIST normalization) are applied
            raw = torch.stack(
                [item[0] if isinstance(item, tuple) else item for item in target_data]
            )

        flat = raw.detach().cpu().float().reshape(raw.shape[0], -1)
        N, d = flat.shape

        # 1. Optional deterministic subsampling before clustering / medoid lookup
        if max_fit_samples is not None and N > max_fit_samples:
            rng = np.random.default_rng(bridge_seed)
            fit_idx = torch.from_numpy(
                rng.choice(N, size=max_fit_samples, replace=False)
            )
            flat = flat[fit_idx]
            N = max_fit_samples

        # 2. Fit mixture centers, covariances, and empirical cluster frequencies
        if cov_type == "isotropic":
            km = MiniBatchKMeans(
                n_clusters=n_components,
                random_state=bridge_seed,
                batch_size=min(4096, N),
                n_init="auto",
            ).fit(flat.numpy())

            counts = np.bincount(km.labels_, minlength=n_components).astype(np.float32)
            base_weights = torch.from_numpy((counts + 1.0) / (counts + 1.0).sum())
            means = torch.tensor(km.cluster_centers_, dtype=torch.float32)
            covs = torch.full((n_components,), var)

        elif cov_type in ("diagonal", "full"):
            if cov_type == "full" and d > 256:
                raise ValueError(
                    f"cov_type='full' is O(K*d^2) and unsupported for d={d} > 256."
                )
            gmm = GaussianMixture(
                n_components=n_components,
                covariance_type="diag" if cov_type == "diagonal" else "full",
                reg_covar=var,
                random_state=bridge_seed,
            ).fit(flat.numpy())

            base_weights = torch.tensor(gmm.weights_, dtype=torch.float32).clamp_min(
                1e-8
            )
            means = torch.tensor(gmm.means_, dtype=torch.float32)
            covs = torch.tensor(gmm.covariances_, dtype=torch.float32)

        else:
            raise ValueError(f"Unknown cov_type: {cov_type}")

        # 3. Optionally snap averaged K-means centroids to their nearest real data points
        if centroid_mode == "medoid":
            medoid_idx = torch.empty(n_components, dtype=torch.long)
            for k_start in range(0, n_components, 256):
                k_end = min(k_start + 256, n_components)
                dists = torch.cdist(means[k_start:k_end], flat)
                medoid_idx[k_start:k_end] = dists.argmin(dim=1)
            means = flat[medoid_idx]
        elif centroid_mode != "kmeans":
            raise ValueError(
                f"Unknown centroid_mode: {centroid_mode!r} (expected 'kmeans' or 'medoid')."
            )

        # 4. Potential weight adjustment:
        #   - True / "marginal":    compensate with marginal variance V_{R_1} (asymptotic nu ~ emp)
        #   - False / "conditional": compensate with transition variance V_{01} (no norm penalty)
        #   - "none":               raw empirical frequencies (no Gaussian kernel compensation)
        marg_mean, eff_noise_var = cls._reference_marginal_params(ref, prior_std)

        if attenuation_correction is True or attenuation_correction == "marginal":
            noise_var: Optional[float] = eff_noise_var
        elif attenuation_correction is False or attenuation_correction == "conditional":
            noise_var = float(ref.V(0.0, 1.0))
        elif attenuation_correction == "none":
            noise_var = None
        else:
            raise ValueError(
                f"Unknown attenuation_correction: {attenuation_correction!r}"
            )

        if noise_var is None:
            log_w = torch.log(base_weights)
        else:
            diff = means - marg_mean
            if cov_type == "isotropic":
                tot_var = covs + noise_var
                mahal = (diff**2).sum(dim=-1) / tot_var
                log_det = d * torch.log(tot_var)
            elif cov_type == "diagonal":
                tot_var = covs + noise_var
                mahal = ((diff**2) / tot_var).sum(dim=-1)
                log_det = torch.log(tot_var).sum(dim=-1)
            else:
                eye = torch.eye(d, dtype=torch.float32).unsqueeze(0)
                L = torch.linalg.cholesky(covs + noise_var * eye)
                solved = torch.cholesky_solve(diff.unsqueeze(-1), L).squeeze(-1)
                mahal = (diff * solved).sum(dim=-1)
                log_det = 2.0 * torch.diagonal(L, dim1=-2, dim2=-1).log().sum(dim=-1)

            log_w = torch.log(base_weights) + 0.5 * (mahal + log_det)

        weights = torch.softmax(log_w, dim=0)
        log_weights = torch.log_softmax(log_w.double(), dim=0).to(torch.float32)

        bridge = AnalyticSchrodingerBridge(
            ref=ref,
            means=means,
            covs=covs,
            weights=weights,
            cov_type=cov_type,
            prior_std=prior_std,
            device=device,
            log_weights=log_weights,
        )

        if d == 2:
            bal_gen = torch.Generator(device=bridge.device).manual_seed(bridge_seed + 1)
            bridge.balance_weights(
                n_samples=10_000,
                n_iters=200,
                damping=0.5,
                tol=0.01,
                gen=bal_gen,
                target_weights=base_weights,
            )

        return cls(bridge=bridge, n_samples=n_samples, seed=seed, paired=paired)
