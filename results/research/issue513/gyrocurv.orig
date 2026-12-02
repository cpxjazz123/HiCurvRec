"""Issue #513: signed constant-curvature product manifold with Gyro-Linear maps.

The Euclidean residual VQ is untouched.  Four signed curvatures
``c_m = 0.5 * tanh(alpha_m)`` act only through the analytic signed
geodesic-hyperplane distance used by the readout head and the decoder's first
layer.  ``a(c) = c^2 / sqrt(c^2 + eps^2)`` is exactly ``0.0`` at ``c = 0`` and
``cold_curvature=True`` falls back to ``F.linear`` bitwise.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

CMAX_DEFAULT = 0.5
TAU_DEFAULT = 0.2
EPS_DEFAULT = 1e-4
COMPRESS_SCALE = 0.8
EPS0 = 1e-5
MU_EPS = 1e-6
TINY = 1e-24
PARTS = 4
SUB_DIM = 8
DIM = PARTS * SUB_DIM
HUBER_DELTA = 1.0
CURV_LR_MULT = 5.0


def safe_norm(x: torch.Tensor, keepdim: bool = False) -> torch.Tensor:
    return torch.sqrt((x * x).sum(dim=-1, keepdim=keepdim).clamp_min(TINY))


def smooth_a(c: torch.Tensor) -> torch.Tensor:
    """``c^2 / sqrt(c^2 + eps^2)``: even, C-infinity, exactly 0.0 at c = 0."""
    return c * c / torch.sqrt(c * c + EPS_DEFAULT * EPS_DEFAULT)


def effective_radius(radius: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    a = smooth_a(c)
    return radius / torch.sqrt(1.0 + COMPRESS_SCALE * a * radius * radius)


def signed_geodesic(z_bar: torch.Tensor, w_unit: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Signed distance to the geodesic hyperplane ``w`` on the c-manifold.

    ``z_bar`` collects tangent vectors ``(B, 8)`` of unit-normalized outputs
    (they need not have unit norm themselves); ``w_unit`` is ``(out, 8)`` with
    unit rows; returns ``(B, out)``.
    """
    radius = safe_norm(z_bar, keepdim=True)          # (B, 1)
    w_norm = safe_norm(w_unit).unsqueeze(0)         # (1, out)
    dot = z_bar @ w_unit.t()                         # (B, out)
    denom = (radius * w_norm).clamp_min(TINY)
    mu = dot / denom
    mu = torch.where(radius > 1e-12, mu, torch.zeros_like(mu))
    mu = mu.clamp(-1.0 + MU_EPS, 1.0 - MU_EPS)
    r_eff = effective_radius(radius, c)              # (B, 1)
    s = torch.sqrt(torch.abs(c).clamp_min(TINY))
    negative = torch.asinh(torch.sinh(s * r_eff) * mu) / s
    positive = torch.asin(torch.sin(s * r_eff) * mu) / s
    taylor = r_eff * mu - (c / 6.0) * r_eff.pow(3) * mu * (1.0 - mu * mu)
    return torch.where(c < -EPS0, negative,
                       torch.where(c > EPS0, positive, taylor))


class GyroLinear(nn.Module):
    """``Linear`` whose output is a tau-scaled product of Gyro distances."""

    def __init__(self, in_features: int, out_features: int,
                 tau: float = TAU_DEFAULT):
        super().__init__()
        if int(in_features) % PARTS != 0:
            raise ValueError(f"GyroLinear needs an input divisible by {PARTS}")
        self.in_features = int(in_features)
        self.sub_dim = self.in_features // PARTS
        self.out_features = int(out_features)
        self.tau = float(tau)
        self.weight = nn.Parameter(torch.empty(self.out_features, self.in_features))
        self.bias = nn.Parameter(torch.empty(self.out_features))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_normal_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, z: torch.Tensor, curvatures: torch.Tensor | None = None,
                cold_curvature: bool = True) -> torch.Tensor:
        if cold_curvature:
            return F.linear(z, self.weight, self.bias)
        c = curvatures if curvatures is not None else self.weight.new_zeros(PARTS)
        output = z.new_zeros(z.shape[0], self.out_features)
        for part in range(PARTS):
            w = self.weight[:, part * self.sub_dim:(part + 1) * self.sub_dim]
            w_norm = safe_norm(w, keepdim=True)
            w_unit = w / w_norm.clamp_min(TINY)
            z_bar = z[:, part * self.sub_dim:(part + 1) * self.sub_dim] / self.tau
            distance = signed_geodesic(z_bar, w_unit, c[part])
            output = output + self.tau * w_norm.squeeze(-1) * distance
        return output + self.bias


class CurvBank(nn.Module):
    def __init__(self, cmax: float = CMAX_DEFAULT):
        super().__init__()
        self.cmax = float(cmax)
        self.alpha = nn.Parameter(torch.zeros(PARTS))

    def curvatures(self) -> torch.Tensor:
        return self.cmax * torch.tanh(self.alpha)

    def zero(self) -> torch.Tensor:
        return torch.zeros_like(self.alpha)


def geometry_stats(z: torch.Tensor, curvatures: torch.Tensor) -> dict:
    """Per-part normalized radius and effective bending angle on a sample."""
    with torch.no_grad():
        radii, angles = [], []
        for part in range(PARTS):
            block = z[:, part * SUB_DIM:(part + 1) * SUB_DIM] / TAU_DEFAULT
            radius = safe_norm(block)
            r_eff = effective_radius(radius, curvatures[part])
            angle = torch.sqrt(torch.abs(curvatures[part]).clamp_min(TINY)) * r_eff
            radii.append([float(radius.mean()), float(radius.max())])
            angles.append([float(angle.mean()), float(angle.max())])
    return {"radius_mean": [r[0] for r in radii], "radius_max": [r[1] for r in radii],
            "angle_mean": [a[0] for a in angles], "angle_max": [a[1] for a in angles]}


def gyro_graph_loss(head: nn.Module, quantized: torch.Tensor, target: torch.Tensor,
                    valid: torch.Tensor, curvatures: torch.Tensor | None, *,
                    cold_curvature: bool = True, weight: float = 1.0,
                    delta: float = HUBER_DELTA) -> torch.Tensor:
    """The frozen pointwise Huber, evaluated through the Gyro-Linear head."""
    if float(weight) == 0.0:
        return quantized.sum() * 0.0
    prediction = head(quantized, curvatures=curvatures, cold_curvature=cold_curvature)
    valid = valid.to(dtype=torch.bool)
    if not bool(valid.any()):
        return prediction.sum() * 0.0
    diff = prediction[valid] - target[valid]
    absolute = diff.abs()
    huber = torch.where(absolute <= delta, 0.5 * diff * diff, absolute - 0.5 * delta)
    return float(weight) * huber.mean()
