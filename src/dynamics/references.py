from src.dynamics.utils import randn_like_with_gen

import torch
from torch.utils.data import Dataset

import math
from abc import ABC, abstractmethod
from typing import Optional, Tuple, Union


TimeLike = Union[float, torch.Tensor]
ScalarOrTensor = Union[float, torch.Tensor]


class ReferenceProcess(ABC):
    """
    Base class for zero-mean homogeneous linear SDE reference measures R on [0, 1]:
        dX_t = alpha(t) X_t dt + sigma(t) dW_t

    Covers:
      - Scaled Brownian Motion (R_sigma): dX_t = sigma dW_t
      - Variance-Preserving OU (R_gamma): dX_t = -gamma X_t dt + sqrt(2*gamma) dW_t
    """

    name: str = "base"

    @staticmethod
    def _to(val: ScalarOrTensor, x: torch.Tensor) -> ScalarOrTensor:
        """Moves a scalar or spatial tensor (*shape) / (B, *shape) onto x's device and dtype."""
        if not isinstance(val, torch.Tensor):
            return float(val)
        return val.to(device=x.device, dtype=x.dtype)

    @staticmethod
    def _time(
        val: ScalarOrTensor,
        x: torch.Tensor,
        min_val: Optional[float] = None,
    ) -> ScalarOrTensor:
        """Moves a time scalar or (B,) / (B, 1) tensor onto x's device/dtype and shapes as (B, 1, ..., 1)."""
        if not isinstance(val, torch.Tensor):
            v = float(val)
            return max(v, min_val) if min_val is not None else v

        val = val.to(device=x.device, dtype=x.dtype)
        if min_val is not None:
            val = val.clamp_min(min_val)
        if val.ndim == 0:
            return val
        return val.view(x.shape[0], *([1] * (x.ndim - 1)))

    # ------------------------------------------------------------------
    # Elementary Linear SDE Primitives
    # ------------------------------------------------------------------
    @abstractmethod
    def alpha(self, t: TimeLike = 0.0) -> ScalarOrTensor:
        """Linear drift coefficient alpha(t)."""

    @abstractmethod
    def beta(self, t: TimeLike = 0.0) -> ScalarOrTensor:
        """Deterministic drift shift beta(t) in R^d."""

    @abstractmethod
    def sigma(self, t: TimeLike = 0.0) -> ScalarOrTensor:
        """Diffusion volatility sigma(t)."""

    @abstractmethod
    def sigma_sq(self, t: TimeLike = 0.0) -> ScalarOrTensor:
        """Squared diffusion volatility sigma^2(t)."""

    @abstractmethod
    def A(self, s: TimeLike, t: TimeLike) -> ScalarOrTensor:
        """State transition multiplier A_{st} = exp(\\int_s^t alpha(u) du)."""

    @abstractmethod
    def B(self, s: TimeLike, t: TimeLike) -> ScalarOrTensor:
        """Integrated shift B_{st} = \\int_s^t A_{tau, t} beta(tau) dtau."""

    @abstractmethod
    def V(self, s: TimeLike, t: TimeLike) -> ScalarOrTensor:
        """Transition variance V_{st} = \\int_s^t A_{tau, t}^2 sigma^2(tau) dtau."""

    @property
    @abstractmethod
    def r0_mean(self) -> torch.Tensor:
        """Mean of the initial/prior isotropic Gaussian R_0 = N(r0_mean, r0_std^2 I)."""

    @property
    @abstractmethod
    def r0_std(self) -> float:
        """Standard deviation of the initial/prior isotropic Gaussian R_0 = N(r0_mean, r0_std^2 I)."""

    # ------------------------------------------------------------------
    # Derived Drift & Transition Moments
    # ------------------------------------------------------------------
    def drift(self, x: torch.Tensor, t: TimeLike = 0.0) -> torch.Tensor:
        """Forward reference drift f_t(x) = alpha(t) * x + beta(t)."""
        a_t = self._time(self.alpha(t), x)
        b_t = self._to(self.beta(t), x)

        return a_t * x + b_t

    def mu(self, x_s: torch.Tensor, s: TimeLike, t: TimeLike) -> torch.Tensor:
        """Conditional transition mean mu_{st}(x_s) = A_{st} * x_s + B_{st}."""
        a_st = self._time(self.A(s, t), x_s)
        b_st = self._to(self.B(s, t), x_s)

        return a_st * x_s + b_st

    # ------------------------------------------------------------------
    # Transition Kernel & Scores: R_{t|s}(. | x_s)
    # ------------------------------------------------------------------
    def sample_prior(
        self,
        batch_size: int,
        shape: Tuple[int, ...],
        device: torch.device,
        gen: torch.Generator,
        memory_format: torch.memory_format = torch.contiguous_format,
    ) -> torch.Tensor:
        """Samples x ~ R_0 = N(r0_mean, r0_std^2 I_d)."""
        z = torch.randn(batch_size, *shape, device=device, generator=gen).contiguous(
            memory_format=memory_format
        )
        mean = self.r0_mean.to(device=z.device, dtype=z.dtype)

        return mean + self.r0_std * z

    def sample_conditional(
        self,
        x_s: torch.Tensor,
        s: TimeLike,
        t: TimeLike,
        gen: torch.Generator,
        memory_format: torch.memory_format = torch.contiguous_format,
    ) -> torch.Tensor:
        """Samples x_t ~ R_{t|s}(. | x_s) = N(mu_{st}(x_s), V_{st} I_d)."""
        mean = self.mu(x_s, s, t)
        v_st = self._time(self.V(s, t), x_s)
        std = (
            torch.sqrt(v_st.clamp_min(1e-12))
            if isinstance(v_st, torch.Tensor)
            else math.sqrt(max(v_st, 1e-12))
        )
        z = randn_like_with_gen(x_s, gen, memory_format)

        return mean + std * z

    def conditional_score(
        self,
        x_t: torch.Tensor,
        x_s: torch.Tensor,
        s: TimeLike,
        t: TimeLike,
        eps: float = 1e-12,
    ) -> torch.Tensor:
        """Computes grad_{x_t} log R_{t|s}(x_t | x_s) = (mu_{st}(x_s) - x_t) / V_{st}."""
        mean = self.mu(x_s, s, t)
        v_st = self._time(self.V(s, t), x_t)
        v_st = v_st.clamp_min(eps) if isinstance(v_st, torch.Tensor) else max(v_st, eps)

        return (mean - x_t) / v_st

    def sample_joint_01(
        self,
        batch_size: int,
        shape: Tuple[int, ...],
        device: torch.device,
        gen: torch.Generator,
        memory_format: torch.memory_format = torch.contiguous_format,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Samples joint endpoint pairs (x_0, x_1) ~ R_{01} = R_0 * R_{1|0} (for SCONE)."""
        x0 = self.sample_prior(batch_size, shape, device, gen, memory_format)
        x1 = self.sample_conditional(
            x0, s=0.0, t=1.0, gen=gen, memory_format=memory_format
        )
        return x0, x1

    def joint_scores_01(
        self, x0: torch.Tensor, x1: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Computes (grad_{x0} log R_{01}(x0, x1), grad_{x1} log R_{01}(x0, x1)) for SCONE:
            grad_{x0} log R_{01}(x0, x1) = (A_{01} / V_{01})(x1 - mu_{01}(x0)) + grad_{x0} log R_0(x0)
            grad_{x1} log R_{01}(x0, x1) = -(1 / V_{01})(x1 - mu_{01}(x0))
        """
        a01 = self._time(self.A(0.0, 1.0), x0)
        v01 = self._time(self.V(0.0, 1.0), x0)
        v01 = v01.clamp_min(1e-12) if isinstance(v01, torch.Tensor) else max(v01, 1e-12)

        residual = x1 - self.mu(x0, 0.0, 1.0)
        r0_mean = self._to(self.r0_mean, x0)
        grad_r0 = -(x0 - r0_mean) / (self.r0_std**2)

        score_x0 = (a01 / v01) * residual + grad_r0
        score_x1 = -residual / v01

        return score_x0, score_x1

    def sample_reverse_posterior_01(
        self,
        x1: torch.Tensor,
        gen: torch.Generator,
        memory_format: torch.memory_format = torch.contiguous_format,
    ) -> torch.Tensor:
        """Samples x0 ~ R_{0|1}(. | x1) via exact Gaussian conditioning."""
        a01 = self._time(self.A(0.0, 1.0), x1)
        b01 = self._to(self.B(0.0, 1.0), x1)
        v01 = self._time(self.V(0.0, 1.0), x1)
        v01 = v01.clamp_min(1e-12) if isinstance(v01, torch.Tensor) else max(v01, 1e-12)

        m0 = self._to(self.r0_mean, x1)
        v0 = max(self.r0_std**2, 1e-12)

        prec_post = (1.0 / v0) + (a01**2) / v01
        v_post = 1.0 / prec_post
        mean_post = v_post * ((m0 / v0) + (a01 * (x1 - b01)) / v01)

        std_post = (
            torch.sqrt(v_post.clamp_min(1e-12))
            if isinstance(v_post, torch.Tensor)
            else math.sqrt(max(v_post, 1e-12))
        )
        z = randn_like_with_gen(x1, gen, memory_format)
        return mean_post + std_post * z

    # ------------------------------------------------------------------
    # Conditional Bridge: R_{t|0,1}(. | x0, x1)
    # ------------------------------------------------------------------
    def bridge_params(self, t: TimeLike) -> Tuple[ScalarOrTensor, ScalarOrTensor]:
        """
        Returns (c1, V_t) where:
            mu_t(x0, x1) = mu_{0t}(x0) + c1 * (x1 - mu_{01}(x0))
            V_t          = (V_{0t} * V_{t1}) / V_{01}
        """
        v01 = self.V(0.0, 1.0)
        v0t = self.V(0.0, t)
        vt1 = self.V(t, 1.0)
        at1 = self.A(t, 1.0)

        c1 = (at1 * v0t) / v01
        v_t = (v0t * vt1) / v01

        return c1, v_t

    def bridge_mean(
        self, x0: torch.Tensor, x1: torch.Tensor, t: TimeLike
    ) -> torch.Tensor:
        """
        Computes exact bridge mean for general affine linear SDEs:
            mu_t(x0, x1) = mu_{0t}(x0) + (A_{t1} V_{0t} / V_{01}) * (x1 - mu_{01}(x0)).
        """
        c1, _ = self.bridge_params(t)
        c1_b = self._time(c1, x0)

        return self.mu(x0, 0.0, t) + c1_b * (x1 - self.mu(x0, 0.0, 1.0))

    def sample_bridge(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        t: TimeLike,
        gen: torch.Generator,
        memory_format: torch.memory_format = torch.contiguous_format,
        return_noise: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Reparameterized bridge sample:
            x_t = mu_t(x0, x1) + sqrt(V_t) * eps,   eps ~ N(0, I_d).
        Set `return_noise=True` for DSBM/IMF and SF2M targets.
        """
        c1, v_t = self.bridge_params(t)
        c1_b = self._time(c1, x0)
        v_t_b = self._time(v_t, x0)

        mean = self.mu(x0, 0.0, t) + c1_b * (x1 - self.mu(x0, 0.0, 1.0))
        std = (
            torch.sqrt(v_t_b.clamp_min(1e-12))
            if isinstance(v_t_b, torch.Tensor)
            else math.sqrt(max(v_t_b, 1e-12))
        )

        eps = randn_like_with_gen(x0, gen, memory_format)
        x_t = mean + std * eps

        return (x_t, eps) if return_noise else x_t


class BrownianReference(ReferenceProcess):
    """
    Scaled Brownian Motion (R_sigma):
        dX_t = sigma dW_t,   X_0 ~ N(mean_0, sigma_0^2 I_d)
    """

    name = "brownian"

    def __init__(
        self,
        sigma: float = 1.0,
        mean_0: Optional[torch.Tensor] = None,
        sigma_0: Optional[float] = None,
    ):
        if sigma <= 0:
            raise ValueError(f"sigma must be positive, got {sigma}")
        if mean_0 is not None and not isinstance(mean_0, torch.Tensor):
            raise TypeError(
                f"mean_0 must be a torch.Tensor, got {type(mean_0).__name__}"
            )

        self._sigma = float(sigma)
        self._mean_0: torch.Tensor = (
            torch.zeros(())
            if mean_0 is None
            else mean_0.detach().to(dtype=torch.float32, device="cpu")
        )

        # Defaults to `sigma` for standard Brownian prior N(0, sigma^2 I);
        # can be set to a broader sigma_0 > 0 for full-dual SCONE.
        self._sigma_0 = float(sigma_0 if sigma_0 is not None else sigma)
        if self._sigma_0 <= 0:
            raise ValueError(f"sigma_0 must be positive, got {self._sigma_0}")

    def alpha(self, t: TimeLike = 0.0) -> float:
        return 0.0

    def beta(self, t: TimeLike = 0.0) -> float:
        return 0.0

    def sigma(self, t: TimeLike = 0.0) -> float:
        return self._sigma

    def sigma_sq(self, t: TimeLike = 0.0) -> float:
        return self._sigma**2

    def A(self, s: TimeLike, t: TimeLike) -> ScalarOrTensor:
        return 1.0

    def B(self, s: TimeLike, t: TimeLike) -> ScalarOrTensor:
        return 0.0

    def V(self, s: TimeLike, t: TimeLike) -> ScalarOrTensor:
        return (self._sigma**2) * (t - s)

    @property
    def r0_mean(self) -> torch.Tensor:
        return self._mean_0

    @property
    def r0_std(self) -> float:
        return self._sigma_0

    def __str__(self):
        return f"Brownian Motion (sigma={self._sigma})"


class OUReference(ReferenceProcess):
    """
    Variance-Preserving Ornstein-Uhlenbeck Process (R_gamma):
        dX_t = -gamma X_t dt + sqrt(2*gamma) dW_t
    Admits N(0, I_d) as its unique stationary marginal.
    """

    name = "ou"

    def __init__(self, gamma: float = 1.0):
        if gamma <= 0:
            raise ValueError(f"gamma must be positive, got {gamma}")
        self.gamma = float(gamma)

    def alpha(self, t: TimeLike = 0.0) -> float:
        return -self.gamma

    def beta(self, t: TimeLike = 0.0) -> float:
        return 0.0

    def sigma(self, t: TimeLike = 0.0) -> float:
        return math.sqrt(2.0 * self.gamma)

    def sigma_sq(self, t: TimeLike = 0.0) -> float:
        return 2.0 * self.gamma

    def A(self, s: TimeLike, t: TimeLike) -> ScalarOrTensor:
        dt = t - s
        if isinstance(dt, torch.Tensor):
            return torch.exp(-self.gamma * dt)
        return math.exp(-self.gamma * float(dt))

    def B(self, s: TimeLike, t: TimeLike) -> ScalarOrTensor:
        return 0.0

    def V(self, s: TimeLike, t: TimeLike) -> ScalarOrTensor:
        dt = t - s
        if isinstance(dt, torch.Tensor):
            return -torch.expm1(-2.0 * self.gamma * dt)
        return -math.expm1(-2.0 * self.gamma * float(dt))

    @property
    def r0_mean(self) -> torch.Tensor:
        return torch.zeros(())

    @property
    def r0_std(self) -> float:
        return 1.0

    def __str__(self):
        return f"VP-OU (gamma={self.gamma})"


class MatchedOUReference(ReferenceProcess):
    """
    Stationary-Matched Ornstein-Uhlenbeck Process in Data Space:
        dX_t = -gamma (X_t - mu_stat) dt + sqrt(2 * gamma) * std_stat * dW_t

    Admits N(mu_stat, diag(std_stat^2)) as its unique stationary distribution,
    matching the empirical mean and marginal variances of the training set.
    """

    name = "matched_ou"

    def __init__(
        self,
        gamma: float = 1.0,
        mean: Optional[torch.Tensor] = None,
        std: float = 1.0,
        eps: float = 1e-6,
    ):
        if gamma <= 0:
            raise ValueError(f"gamma must be positive, got {gamma}")
        if std <= 0:
            raise ValueError(f"std must be positive, got {std}")
        if mean is not None and not isinstance(mean, torch.Tensor):
            raise TypeError(f"mean must be a torch.Tensor, got {type(mean).__name__}")

        self.gamma = float(gamma)
        self.eps = float(eps)
        self._mean: torch.Tensor = (
            torch.zeros(())
            if mean is None
            else mean.detach().to(dtype=torch.float32, device="cpu")
        )
        self._std = max(float(std), self.eps)

    @property
    def is_fitted(self) -> bool:
        return self._mean.ndim > 0

    def fit(
        self,
        dataset: Union[torch.Tensor, Dataset],
        per_channel: bool = True,
        flatten_mean: bool = False,
        overwrite: bool = False,
    ) -> "MatchedOUReference":
        """Fits stationary (mean, std) from empirical data in-place and returns self."""
        if self.is_fitted and not overwrite:
            return self

        fitted = self.from_dataset(dataset, gamma=self.gamma, per_channel=per_channel)
        self._mean = fitted.r0_mean.reshape(-1) if flatten_mean else fitted.r0_mean
        self._std = fitted.r0_std

        return self

    @classmethod
    def from_dataset(
        cls,
        dataset: torch.utils.data.Dataset,
        gamma: float = 1.0,
        per_channel: bool = True,
        eps: float = 1e-6,
    ) -> "MatchedOUReference":
        """Estimates (mu_stat, std_stat) from a training dataset without touching test data."""
        if hasattr(dataset, "data") and isinstance(dataset.data, torch.Tensor):
            x = dataset.data.detach().float().cpu()
        else:
            loader = torch.utils.data.DataLoader(dataset, batch_size=512, shuffle=False)
            batches = [
                (batch[0] if isinstance(batch, (list, tuple)) else batch)
                .detach()
                .float()
                .cpu()
                for batch in loader
            ]
            x = torch.cat(batches, dim=0)

        if x.ndim == 4 and per_channel:
            reduce_dims = (0, 2, 3)
            mean = x.mean(dim=reduce_dims, keepdim=True).squeeze(0)
            var = x.var(dim=reduce_dims, unbiased=False, keepdim=True).squeeze(0)
        else:
            mean = x.mean(dim=0)
            var = x.var(dim=0, unbiased=False)

        std = max(math.sqrt(float(var.mean().item())), eps)

        return cls(gamma=gamma, mean=mean, std=std, eps=eps)

    # ------------------------------------------------------------------
    # Elementary Linear SDE Primitives
    # ------------------------------------------------------------------
    def alpha(self, t: TimeLike = 0.0) -> float:
        return -self.gamma

    def beta(self, t: TimeLike = 0.0) -> ScalarOrTensor:
        return self.gamma * self._mean

    def sigma(self, t: TimeLike = 0.0) -> ScalarOrTensor:
        return math.sqrt(2.0 * self.gamma) * self._std

    def sigma_sq(self, t: TimeLike = 0.0) -> ScalarOrTensor:
        return (2.0 * self.gamma) * (self._std**2)

    def A(self, s: TimeLike, t: TimeLike) -> ScalarOrTensor:
        dt = t - s
        if isinstance(dt, torch.Tensor):
            return torch.exp(-self.gamma * dt)
        return math.exp(-self.gamma * float(dt))

    def B(self, s: TimeLike, t: TimeLike) -> ScalarOrTensor:
        dt = t - s
        one_minus_a = (
            -torch.expm1(-self.gamma * dt)
            if isinstance(dt, torch.Tensor)
            else -math.expm1(-self.gamma * float(dt))
        )
        if isinstance(one_minus_a, torch.Tensor) and isinstance(
            self._mean, torch.Tensor
        ):
            mean = self._mean.to(device=one_minus_a.device, dtype=one_minus_a.dtype)
            return one_minus_a.view(one_minus_a.shape[0], *([1] * mean.ndim)) * mean

        return one_minus_a * self._mean

    def V(self, s: TimeLike, t: TimeLike) -> ScalarOrTensor:
        dt = t - s
        one_minus_a2 = (
            -torch.expm1(-2.0 * self.gamma * dt)
            if isinstance(dt, torch.Tensor)
            else -math.expm1(-2.0 * self.gamma * float(dt))
        )
        return (self._std**2) * one_minus_a2

    def bridge_params(self, t: TimeLike) -> Tuple[ScalarOrTensor, ScalarOrTensor]:
        """Exact bridge parameters where std^2 cancels analytically in c1."""
        v01_base = -math.expm1(-2.0 * self.gamma)
        if isinstance(t, torch.Tensor):
            v0t_base = -torch.expm1(-2.0 * self.gamma * t)
            vt1_base = -torch.expm1(-2.0 * self.gamma * (1.0 - t))
            at1 = torch.exp(-self.gamma * (1.0 - t))
        else:
            t_f = float(t)
            v0t_base = -math.expm1(-2.0 * self.gamma * t_f)
            vt1_base = -math.expm1(-2.0 * self.gamma * (1.0 - t_f))
            at1 = math.exp(-self.gamma * (1.0 - t_f))

        c1 = (at1 * v0t_base) / v01_base
        v_t = (self._std**2) * (v0t_base * vt1_base) / v01_base
        return c1, v_t

    @property
    def r0_mean(self) -> torch.Tensor:
        return self._mean

    @property
    def r0_std(self) -> float:
        return self._std

    def __str__(self):
        return f"Matched-OU (gamma={self.gamma})"
