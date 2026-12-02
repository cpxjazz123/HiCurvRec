"""Issue #534: strictly monotone signed Gyro-Linear readout with a frozen tau.

Fixes over #513: the hyperbolic branch uses the exact all-real identity
``asinh(sinh(u) mu)/s`` with no radial compression (u = s*r), split at u=15
for float safety; the spherical branch uses a quartic compression whose
expansion has no O(c) term.  ``d(c)`` is strictly monotone on the real axis.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

CMAX_DEFAULT = 0.5
TAU_DEFAULT = 0.2
EPS0 = 1e-5
MU_EPS = 1e-6
BETA = 1.35
TINY = 1e-24
PARTS = 4
SUB_DIM = 8
DIM = PARTS * SUB_DIM
HUBER_DELTA = 1.0
CURV_LR_MULT = 5.0
SPLIT_U = 15.0


def safe_norm(x: torch.Tensor, keepdim: bool = False) -> torch.Tensor:
    return torch.sqrt((x * x).sum(dim=-1, keepdim=keepdim).clamp_min(TINY))


def _sqrt_abs(c: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.abs(c).clamp_min(TINY))


def spherical_radius(radius: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Quartic compression: expansion ``r(1 - c^2 r^4/(4 beta^4) + ...)``."""
    return radius / (1.0 + (s * radius / BETA).pow(4)).pow(0.25)


def signed_geodesic(z_bar: torch.Tensor, w_unit: torch.Tensor,
                    c: torch.Tensor) -> torch.Tensor:
    radius = safe_norm(z_bar, keepdim=True)          # (B, 1)
    w_norm = safe_norm(w_unit).unsqueeze(0)          # (1, out)
    dot = z_bar @ w_unit.t()                         # (B, out)
    mu = dot / (radius * w_norm).clamp_min(TINY)
    mu = torch.where(radius > 1e-12, mu, torch.zeros_like(mu))
    mu = mu.clamp(-1.0 + MU_EPS, 1.0 - MU_EPS)
    s = _sqrt_abs(c)
    u = s * radius
    taylor = radius * mu - (c / 6.0) * radius.pow(3) * mu * (1.0 - mu * mu)
    # Hyperbolic: exact identity, safe for every finite u.
    u_small = u.clamp(max=SPLIT_U)
    small = torch.asinh(torch.sinh(u_small) * mu) / s
    u_large = u.clamp(min=SPLIT_U)
    t = torch.exp(-2.0 * u_large)
    abs_mu = mu.abs()
    root = torch.sqrt(abs_mu * abs_mu * (1.0 - t) * (1.0 - t) + 4.0 * t)
    large = torch.sign(mu) * (u_large + torch.log((abs_mu * (1.0 - t) + root) * 0.5)) / s
    negative = torch.where(u > SPLIT_U, large, small)
    # Spherical: quartic compression, no O(c) expansion term.
    r_eff = spherical_radius(radius, s)
    positive = torch.asin(torch.sin(s * r_eff) * mu) / s
    return torch.where(c < -EPS0, negative,
                       torch.where(c > EPS0, positive, taylor))


class GyroLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, tau: float = TAU_DEFAULT):
        super().__init__()
        if int(in_features) % PARTS != 0:
            raise ValueError(f"GyroLinear needs an input divisible by {PARTS}")
        self.in_features = int(in_features)
        self.sub_dim = self.in_features // PARTS
        self.out_features = int(out_features)
        if self.sub_dim != SUB_DIM:
            raise ValueError(f"GyroLinear expects {SUB_DIM}-dim parts")
        self.register_buffer("tau", torch.full((PARTS,), float(tau)))
        self.weight = nn.Parameter(torch.empty(self.out_features, self.in_features))
        self.bias = nn.Parameter(torch.empty(self.out_features))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Exactly nn.Linear's default sequence, so the RNG stream matches.
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        bound = 1.0 / math.sqrt(self.in_features)
        nn.init.uniform_(self.bias, -bound, bound)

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
            tau_part = self.tau[part]
            z_bar = z[:, part * self.sub_dim:(part + 1) * self.sub_dim] / tau_part
            distance = signed_geodesic(z_bar, w_unit, c[part])
            output = output + tau_part * w_norm.squeeze(-1) * distance
        return output + self.bias

    @torch.no_grad()
    def calibrate_tau(self, quantized: torch.Tensor) -> torch.Tensor:
        """Lock the per-part RMS scale from the full training quantized vectors."""
        if quantized.ndim != 2 or quantized.shape[1] != self.in_features:
            raise ValueError("calibration input shape mismatch")
        parts = quantized.reshape(quantized.shape[0], PARTS, SUB_DIM).double()
        rms = parts.pow(2).sum(dim=-1).mean(dim=0).sqrt()
        if not bool(torch.isfinite(rms).all()) or bool((rms <= 0).any()):
            raise ValueError("degenerate calibration scale")
        self.tau.copy_(rms.to(self.tau.dtype))
        return self.tau.detach().clone()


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
    with torch.no_grad():
        radii, angles = [], []
        for part in range(PARTS):
            block = z[:, part * SUB_DIM:(part + 1) * SUB_DIM] / TAU_DEFAULT
            radius = safe_norm(block)
            s = _sqrt_abs(curvatures[part])
            c = curvatures[part]
            r_eff = spherical_radius(radius, s)
            angle = torch.where(c < -EPS0, s * radius,
                                torch.where(c > EPS0, s * r_eff, s * radius))
            radii.append([float(radius.mean()), float(radius.max())])
            angles.append([float(angle.mean()), float(angle.max())])
    return {"radius_mean": [r[0] for r in radii], "radius_max": [r[1] for r in radii],
            "angle_mean": [a[0] for a in angles], "angle_max": [a[1] for a in angles]}


def gyro_graph_loss(head: nn.Module, quantized: torch.Tensor, target: torch.Tensor,
                    valid: torch.Tensor, curvatures: torch.Tensor | None, *,
                    cold_curvature: bool = True, weight: float = 1.0,
                    delta: float = HUBER_DELTA) -> torch.Tensor:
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
