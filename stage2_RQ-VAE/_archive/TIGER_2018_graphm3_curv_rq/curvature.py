"""Issue #505: unit-origin kappa-Stereographic manifold with smooth c -> 0.

The model covers negative (hyperbolic), zero (Euclidean) and positive
(spherical) constant curvature through one closed form with the origin metric
g_x^c = (1 + c ||x||^2)^{-2} I and sectional curvature K = 4c.

Every function is exact at c = 0 (identity / plain addition / Euclidean
distance) and uses a Taylor expansion around zero so the gradient with respect
to c stays defined and non-zero across the branch point.
"""
from __future__ import annotations

import torch
import torch.nn as nn

CMAX_DEFAULT = 0.25
DELTA_DEFAULT = 1e-4
ZERO_EPS = 1e-6


def _sqrt_abs(c: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.abs(c).clamp_min(1e-30))


def tan_c(r: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """``tan_c(r)`` with the c -> 0 Taylor branch."""
    small = c.abs() < ZERO_EPS
    s = _sqrt_abs(c)
    neg = torch.tanh(s * r) / s
    pos = torch.tan(s * r) / s
    branch = torch.where(c < 0, neg, pos)
    taylor = r + c * r.pow(3) / 3.0
    return torch.where(small, taylor, branch)


def arctan_c(r: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """``arctan_c(r)`` with the c -> 0 Taylor branch."""
    small = c.abs() < ZERO_EPS
    s = _sqrt_abs(c)
    neg = torch.atanh((s * r).clamp(-0.999999, 0.999999)) / s
    pos = torch.atan(s * r) / s
    branch = torch.where(c < 0, neg, pos)
    taylor = r - c * r.pow(3) / 3.0
    return torch.where(small, taylor, branch)


def exp0(v: torch.Tensor, c: torch.Tensor, *, delta: float = DELTA_DEFAULT) -> torch.Tensor:
    c = c.to(dtype=v.dtype, device=v.device)
    norm = v.norm(dim=-1, keepdim=True)
    if bool((c > 0).any()):
        limit = (torch.pi / 2.0 - delta) / _sqrt_abs(c)
        norm = torch.where(c > 0, norm.clamp(max=limit), norm)
    scale = tan_c(norm, c) / norm.clamp_min(1e-12)
    scale = torch.where(norm < 1e-12, torch.ones_like(scale), scale)
    return scale * v


def log0(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    c = c.to(dtype=x.dtype, device=x.device)
    norm = x.norm(dim=-1, keepdim=True)
    scale = arctan_c(norm, c) / norm.clamp_min(1e-12)
    scale = torch.where(norm < 1e-12, torch.ones_like(scale), scale)
    return scale * x


def add_c(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Moebius addition; plain ``x + y`` at c = 0."""
    c = c.to(dtype=x.dtype, device=x.device)
    xy = (x * y).sum(dim=-1, keepdim=True)
    x2 = x.pow(2).sum(dim=-1, keepdim=True)
    y2 = y.pow(2).sum(dim=-1, keepdim=True)
    den = 1.0 - 2.0 * c * xy + c * c * x2 * y2
    den = torch.where(den.abs() < 1e-12, torch.full_like(den, 1e-12), den)
    num = (1.0 - 2.0 * c * xy - c * y2) * x + (1.0 + c * x2) * y
    return num / den


def dist_c(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    return arctan_c(add_c(-x, y, c).norm(dim=-1), c)


def project(x: torch.Tensor, c: torch.Tensor, *, delta: float = DELTA_DEFAULT) -> torch.Tensor:
    """Keep hyperbolic points inside the ball; clamp the sphere branch."""
    c = c.to(dtype=x.dtype, device=x.device)
    norm = x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    hyper = (1.0 - delta) / _sqrt_abs(c)
    sphere = (torch.pi / 2.0 - delta) / _sqrt_abs(c)
    limit = torch.where(c < 0, hyper, sphere)
    scale = torch.where(norm > limit, limit / norm, torch.ones_like(norm))
    return x * scale


def pair_scale_ratio(x: torch.Tensor, c: torch.Tensor, *, eps: float = 1e-8) -> torch.Tensor:
    """Differentiable batch geometry ratio ``rho(c; X)`` (cyclic pairing)."""
    if x.shape[0] < 2:
        return torch.ones((), dtype=x.dtype, device=x.device) + 0.0 * c
    x1 = x
    x2 = torch.roll(x, shifts=-1, dims=0)
    c = c.to(dtype=x.dtype, device=x.device)
    geo = dist_c(exp0(x1, c), exp0(x2, c), c).mean()
    flat = (x1 - x2).norm(dim=-1).mean()
    return (geo + eps) / (flat + eps)


def geodesic_sq(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Pairwise squared geodesic distance between row sets ``x`` and ``y``."""
    z = add_c(-x.unsqueeze(1), y.unsqueeze(0), c)
    d = arctan_c(z.norm(dim=-1), c)
    return d * d


class CurvatureBank(nn.Module):
    """Learnable curvatures: one per quantization level and one for the readout."""

    def __init__(self, levels: int = 3, cmax: float = CMAX_DEFAULT):
        super().__init__()
        self.levels = int(levels)
        self.cmax = float(cmax)
        self.alpha = nn.Parameter(torch.zeros(self.levels))
        self.alpha_graph = nn.Parameter(torch.zeros(()))

    def c(self) -> torch.Tensor:
        return self.cmax * torch.tanh(self.alpha)

    def c_graph(self) -> torch.Tensor:
        return self.cmax * torch.tanh(self.alpha_graph)
