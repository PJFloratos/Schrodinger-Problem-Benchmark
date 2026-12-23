import torch
import torch.nn as nn

from typing import Tuple


class SF2MInferenceWrapper(nn.Module):
    """Pure container pairing SF2M's bounded flow (u) and noise (s) networks."""

    def __init__(self, u_model: nn.Module, s_model: nn.Module) -> None:
        super().__init__()
        self.u = u_model
        self.s = s_model
        self.model_type = "sf2m"

    def forward(
        self, x: torch.Tensor, t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.u(x, t), self.s(x, t)


class SCONEWrapper(torch.nn.Module):
    """Packs the dual potentials (phi, psi) together so Evaluator and BaseDynamics can treat them as a single model."""

    def __init__(
        self,
        phi_model: torch.nn.Module,
        psi_model: torch.nn.Module,
    ) -> None:
        super().__init__()
        self.model_type = "scone"
        self.phi = phi_model
        self.psi = psi_model

    def forward(
        self, x: torch.Tensor, y: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.phi(x), self.psi(y)


class ENOTWrapper(nn.Module):
    """Packs the drift and potential models together."""

    def __init__(
        self, drift_model: nn.Module, potential_model: nn.Module, sigma: float
    ):
        super().__init__()
        self.drift = drift_model
        self.potential = potential_model
        self.sigma = sigma
        self.model_type = "enot"

    def forward(self, x, t):
        # Evaluator and standard solvers only need the drift
        return self.drift(x, t)


class IterWrapper(nn.Module):
    """
    Adapter packing dual forward/backward policies into a single entity.
    Compatible with IPF, IMF, and SB-FBSDE pipelines.
    """

    def __init__(
        self,
        f_model: nn.Module,
        b_model: nn.Module,
        sigma: float,
        gamma: float = 1.0,
        direction: str = "b",
        model_type: str = "fbsde",
        reference: str = "brownian",
    ):
        super().__init__()
        self.f = f_model
        self.b = b_model
        self.sigma = sigma
        self.gamma = gamma
        self.direction = direction
        self.model_type = model_type
        self.reference = reference

    def forward(self, x, t):
        # The Evaluator's generic validation loss simply calls `model(x, t)`.
        # We proxy to the active policy based on the evaluation direction.
        return self.b(x, t) if self.direction == "b" else self.f(x, t)
