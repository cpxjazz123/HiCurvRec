"""Issue #537: 4x32 signed constant-curvature encoder tail with a frozen RMS scale.

Only the final encoder projection ``128 -> 32`` becomes a ``GyroLinear`` map on a
4x32 product manifold; the encoder prefix, RQLayer (incl. L3 Sinkhorn), Euclidean
decoder, rigid linear readout and full-code Huber loss stay byte-identical to
#488.  ``cold_curvature=True`` or ``c=0`` is the exact ``F.linear`` path.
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
HUBER_DELTA = 1.0
CURV_LR_MULT = 5.0
SPLIT_U = 15.0


def safe_norm(x: torch.Tensor, keepdim: bool = False) -> torch.Tensor:
    return torch.sqrt((x * x).sum(dim=-1, keepdim=keepdim).clamp_min(TINY))


def _sqrt_abs(c: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.abs(c).clamp_min(TINY))


def spherical_radius(radius: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return radius / (1.0 + (s * radius / BETA).pow(4)).pow(0.25)


def signed_geodesic(z_bar: torch.Tensor, w_unit: torch.Tensor,
                    c: torch.Tensor) -> torch.Tensor:
    radius = safe_norm(z_bar, keepdim=True)
    w_norm = safe_norm(w_unit).unsqueeze(0)
    dot = z_bar @ w_unit.t()
    mu = dot / (radius * w_norm).clamp_min(TINY)
    mu = torch.where(radius > 1e-12, mu, torch.zeros_like(mu))
    mu = mu.clamp(-1.0 + MU_EPS, 1.0 - MU_EPS)
    s = _sqrt_abs(c)
    u = s * radius
    taylor = radius * mu - (c / 6.0) * radius.pow(3) * mu * (1.0 - mu * mu)
    u_small = u.clamp(max=SPLIT_U)
    small = torch.asinh(torch.sinh(u_small) * mu) / s
    u_large = u.clamp(min=SPLIT_U)
    t = torch.exp(-2.0 * u_large)
    abs_mu = mu.abs()
    root = torch.sqrt(abs_mu * abs_mu * (1.0 - t) * (1.0 - t) + 4.0 * t)
    large = torch.sign(mu) * (u_large + torch.log((abs_mu * (1.0 - t) + root) * 0.5)) / s
    negative = torch.where(u > SPLIT_U, large, small)
    r_eff = spherical_radius(radius, s)
    positive = torch.asin(torch.sin(s * r_eff) * mu) / s
    return torch.where(c < -EPS0, negative,
                       torch.where(c > EPS0, positive, taylor))


class GyroLinear(nn.Module):
    """``out = b + sum_k tau_k ||w_k|| d_{c_k}(h_k/tau_k, w_hat_k)``."""

    def __init__(self, in_features: int, out_features: int, parts: int = PARTS,
                 tau: float = TAU_DEFAULT):
        super().__init__()
        if int(in_features) % int(parts) != 0:
            raise ValueError("GyroLinear needs an input divisible by parts")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.parts = int(parts)
        self.sub_dim = self.in_features // self.parts
        self.weight = nn.Parameter(torch.empty(self.out_features, self.in_features))
        self.bias = nn.Parameter(torch.empty(self.out_features))
        self.register_buffer("tau", torch.full((self.parts,), float(tau)))
        self.register_buffer("saved_curvatures", torch.zeros(self.parts))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Exactly nn.Linear.reset_parameters so the construction RNG stream matches.
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        bound = 1.0 / math.sqrt(self.in_features) if self.in_features > 0 else 0.0
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, h: torch.Tensor, curvatures: torch.Tensor | None = None, *,
                cold_curvature: bool = False) -> torch.Tensor:
        if cold_curvature:
            return F.linear(h, self.weight, self.bias)
        source = self.saved_curvatures if curvatures is None else curvatures
        c = source.to(device=h.device, dtype=h.dtype)
        if c.numel() != self.parts:
            raise ValueError("curvature vector does not match the manifold parts")
        output = torch.zeros(h.shape[0], self.out_features,
                             device=h.device, dtype=h.dtype)
        for part in range(self.parts):
            block = self.weight[:, part * self.sub_dim:(part + 1) * self.sub_dim]
            w_norm = safe_norm(block)
            w_unit = block / w_norm.clamp_min(TINY).unsqueeze(-1)
            tau_part = self.tau[part].to(device=h.device, dtype=h.dtype)
            z_bar = h[:, part * self.sub_dim:(part + 1) * self.sub_dim] / tau_part
            distance = signed_geodesic(z_bar, w_unit, c[part])
            output = output + tau_part * w_norm.unsqueeze(0) * distance
        return output + self.bias

    @torch.no_grad()
    def calibrate_tau(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != self.in_features:
            raise ValueError("calibration input shape mismatch")
        parts = features.reshape(features.shape[0], self.parts, self.sub_dim).double()
        rms = parts.pow(2).sum(dim=-1).mean(dim=0).sqrt()
        if not bool(torch.isfinite(rms).all()) or bool((rms <= 0).any()):
            raise ValueError("degenerate calibration scale")
        self.tau.copy_(rms.to(self.tau.dtype))
        return self.tau.detach().clone()


class GyroEncoder(nn.Module):
    """The frozen Euclidean MLP prefix and a GyroLinear final projection."""

    def __init__(self, hidden_sizes: list[int], dropout: float = 0.0,
                 parts: int = PARTS):
        super().__init__()
        modules: list[nn.Module] = []
        for input_size, output_size in zip(hidden_sizes[:-2], hidden_sizes[1:-1]):
            modules.extend((nn.Dropout(p=dropout), nn.Linear(input_size, output_size),
                            nn.ReLU()))
        modules.append(GyroLinear(hidden_sizes[-2], hidden_sizes[-1], parts=parts))
        # The ``mlp`` name keeps the frozen export gate's encoder reader working.
        self.mlp = nn.Sequential(*modules)
        self.hidden_dim = int(hidden_sizes[-2])

    @property
    def tail(self) -> "GyroLinear":
        return self.mlp[-1]

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        hidden = x
        for layer in self.mlp[:-1]:
            hidden = layer(hidden)
        return hidden

    def forward(self, x: torch.Tensor, curvatures: torch.Tensor | None = None, *,
                cold_curvature: bool = False) -> torch.Tensor:
        return self.tail(self.forward_features(x), curvatures,
                         cold_curvature=cold_curvature)


class CurvBank(nn.Module):
    def __init__(self, cmax: float = CMAX_DEFAULT):
        super().__init__()
        self.cmax = float(cmax)
        self.alpha = nn.Parameter(torch.zeros(PARTS))

    def curvatures(self) -> torch.Tensor:
        return self.cmax * torch.tanh(self.alpha)

    def zero(self) -> torch.Tensor:
        return torch.zeros_like(self.alpha)


def geometry_stats(h: torch.Tensor, curvatures: torch.Tensor,
                   tau: torch.Tensor) -> dict:
    with torch.no_grad():
        radii, angles = [], []
        sub = h.shape[1] // PARTS
        for part in range(PARTS):
            block = h[:, part * sub:(part + 1) * sub] / tau[part]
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
