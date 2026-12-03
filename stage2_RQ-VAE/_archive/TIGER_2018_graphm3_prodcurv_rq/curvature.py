"""Issue #507: kappa-Stereographic manifold with Jacobi local scale calibration.

Fixes over issue #505:
* every norm goes through ``safe_norm`` so coincident points have finite
  gradients (defect 4);
* the global pair scale ratio is replaced by a per-sample isotropic Jacobi
  factor ``s_iso`` that matches the local VQ contraction 1:1 (defect 3).
"""
from __future__ import annotations

import torch
import torch.nn as nn

CMAX_DEFAULT = 0.25
DELTA_DEFAULT = 1e-4
ZERO_EPS = 1e-6
TINY = 1e-24


def safe_norm(x: torch.Tensor, *, keepdim: bool = False) -> torch.Tensor:
    return torch.sqrt((x * x).sum(dim=-1, keepdim=keepdim).clamp_min(TINY))


def _sqrt_abs(c: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.abs(c).clamp_min(1e-30))


def tan_c(r: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    small = c.abs() < ZERO_EPS
    s = _sqrt_abs(c)
    neg = torch.tanh(s * r) / s
    pos = torch.tan((s * r).clamp(max=torch.pi / 2 - DELTA_DEFAULT)) / s
    branch = torch.where(c < 0, neg, pos)
    taylor = r + c * r.pow(3) / 3.0
    return torch.where(small, taylor, branch)


def arctan_c(r: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    small = c.abs() < ZERO_EPS
    s = _sqrt_abs(c)
    neg = torch.atanh((s * r).clamp(-0.999999, 0.999999)) / s
    pos = torch.atan(s * r) / s
    branch = torch.where(c < 0, neg, pos)
    taylor = r - c * r.pow(3) / 3.0
    return torch.where(small, taylor, branch)


def exp0(v: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    c = c.to(dtype=v.dtype, device=v.device)
    norm = safe_norm(v, keepdim=True)
    if bool((c > 0).any()):
        limit = (torch.pi / 2.0 - DELTA_DEFAULT) / _sqrt_abs(c)
        scale = torch.where(c > 0, (limit / norm).clamp_max(1.0), torch.ones_like(norm))
        v = v * scale
        norm = safe_norm(v, keepdim=True)
    scale = tan_c(norm, c) / norm.clamp_min(1e-12)
    return scale * v


def log0(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    c = c.to(dtype=x.dtype, device=x.device)
    norm = safe_norm(x, keepdim=True)
    scale = arctan_c(norm, c) / norm.clamp_min(1e-12)
    return scale * x


def add_c(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    c = c.to(dtype=x.dtype, device=x.device)
    xy = (x * y).sum(dim=-1, keepdim=True)
    x2 = (x * x).sum(dim=-1, keepdim=True)
    y2 = (y * y).sum(dim=-1, keepdim=True)
    den = 1.0 - 2.0 * c * xy + c * c * x2 * y2
    den = torch.where(den.abs() < 1e-12, torch.full_like(den, 1e-12), den)
    num = (1.0 - 2.0 * c * xy - c * y2) * x + (1.0 + c * x2) * y
    return num / den


def dist_c(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    return arctan_c(safe_norm(add_c(-x, y, c)), c)


def geodesic_sq(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Pairwise squared geodesic distance between row sets ``x`` and ``y``."""
    z = add_c(-x.unsqueeze(1), y.unsqueeze(0), c)
    d = arctan_c(safe_norm(z), c)
    return d * d


def project(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    c = c.to(dtype=x.dtype, device=x.device)
    norm = safe_norm(x, keepdim=True)
    hyper = (1.0 - DELTA_DEFAULT) / _sqrt_abs(c)
    sphere = (torch.pi / 2.0 - DELTA_DEFAULT) / _sqrt_abs(c)
    limit = torch.where(c < 0, hyper, sphere)
    scale = torch.where(norm > limit, limit / norm, torch.ones_like(norm))
    return x * scale


def jacobi_perp(radius: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Exact tangential Jacobi field ratio ``J_perp(R; c)``."""
    c = c.to(dtype=radius.dtype, device=radius.device)
    s = _sqrt_abs(c)
    arg = 2.0 * s * radius
    small = c.abs() < ZERO_EPS
    neg = torch.sinh(arg) / arg.clamp_min(1e-12)
    pos_arg = arg.clamp(max=torch.pi - 2.0 * DELTA_DEFAULT)
    pos = torch.sin(pos_arg) / pos_arg.clamp_min(1e-12)
    branch = torch.where(c < 0, neg, pos)
    taylor = 1.0 - (2.0 / 3.0) * c * radius.pow(2) + (2.0 / 15.0) * c * c * radius.pow(4)
    return torch.where(small, taylor, branch)


def s_iso_sq(radius: torch.Tensor, c: torch.Tensor, dim: int) -> torch.Tensor:
    """Isotropic mean-square Jacobi calibration ``s_iso^2(R; c)``."""
    j = jacobi_perp(radius, c)
    return (1.0 + (int(dim) - 1) * j * j) / float(dim)


class CurvatureBank(nn.Module):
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
