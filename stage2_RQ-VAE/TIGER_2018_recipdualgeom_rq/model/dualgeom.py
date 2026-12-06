"""Issue #725: dual hyperbolic/spherical geometry with a learned gate.

Two fixed-curvature squared-geodesic experts share one readout:

    c_- = -0.1 (hyperbolic),  c_+ = +0.1 (spherical)
    g_i = sigmoid(MLP(quantized_i))
    L_i = g_i * Huber(d_{c_-}^2) + (1-g_i) * Huber(d_{c_+}^2)

The gate is training-only; Stage3 reads the RQ-VAE SID as usual.
"""
from __future__ import annotations

import torch
import torch.nn as nn

C_NEG = -0.1
C_POS = 0.1
EPS = 1e-12
ACOSH_EPS = 1e-15


def _safe_norm(value: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(value, dim=-1)


def distance_squared(z: torch.Tensor, x: torch.Tensor, c: float) -> torch.Tensor:
    """Row-wise squared geodesic distance on a constant-curvature manifold."""
    original_dtype = z.dtype
    z64 = z.to(torch.float64)
    x64 = x.to(torch.float64)
    if float(c) == 0.0:
        return ((z - x) ** 2).sum(dim=-1)
    z_norm = _safe_norm(z64)
    x_norm = _safe_norm(x64)
    dot = (z64 * x64).sum(dim=-1)
    denominator = torch.where((z_norm > EPS) & (x_norm > EPS), z_norm * x_norm,
                              torch.ones_like(z_norm))
    if float(c) > 0.0:
        radius = 1.0 / (float(c) ** 0.5)
        cos_angle = (torch.cos(z_norm / radius) * torch.cos(x_norm / radius)
                     + torch.sin(z_norm / radius) * torch.sin(x_norm / radius)
                     * dot / denominator)
        cos_angle = torch.clamp(cos_angle, -1.0 + EPS, 1.0 - EPS)
        return ((radius * torch.acos(cos_angle)) ** 2).to(original_dtype)
    radius = 1.0 / ((-float(c)) ** 0.5)
    p0 = radius * torch.cosh(z_norm / radius)
    q0 = radius * torch.cosh(x_norm / radius)
    pvec = (radius * torch.sinh(z_norm / radius)
            / torch.where(z_norm > EPS, z_norm, torch.ones_like(z_norm)))[..., None] * z64
    qvec = (radius * torch.sinh(x_norm / radius)
            / torch.where(x_norm > EPS, x_norm, torch.ones_like(x_norm)))[..., None] * x64
    inner = -p0 * q0 + (pvec * qvec).sum(dim=-1)
    argument = torch.clamp(-inner / (radius * radius), 1.0 + ACOSH_EPS, 1e12)
    return ((radius * torch.acosh(argument)) ** 2).to(original_dtype)


def squared_huber(squared: torch.Tensor, delta: float) -> torch.Tensor:
    return torch.where(squared <= delta, 0.5 * squared * squared,
                       delta * (squared - 0.5 * delta))


class GeometryGate(nn.Module):
    """Per-item gate from the quantized vector to the hyperbolic expert."""

    def __init__(self, input_dim: int = 32, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, quantized: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(quantized)).squeeze(-1)


def dual_geodesic_huber_loss(head: nn.Module, gate: nn.Module, quantized: torch.Tensor,
                             target: torch.Tensor, valid: torch.Tensor, *,
                             weight: float = 1.0, delta: float = 1.0,
                             c_neg: float = C_NEG, c_pos: float = C_POS) -> torch.Tensor:
    if float(weight) == 0.0:
        return quantized.sum() * 0.0
    prediction = head(quantized)
    valid = valid.to(dtype=torch.bool)
    if not bool(valid.any()):
        return prediction.sum() * 0.0
    gate_value = gate(quantized)
    neg = squared_huber(distance_squared(prediction[valid], target[valid], c_neg), delta)
    pos = squared_huber(distance_squared(prediction[valid], target[valid], c_pos), delta)
    mixed = gate_value[valid] * neg + (1.0 - gate_value[valid]) * pos
    return float(weight) * mixed.mean()
