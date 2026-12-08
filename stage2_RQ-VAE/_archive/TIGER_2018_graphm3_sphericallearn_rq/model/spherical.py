"""Positive-curvature spherical maps for SphericalCurvQuantRQ (issue #678).

The curvature is a learnable scalar in the model; these helpers therefore keep
``c`` as a torch tensor when it carries a gradient and only fall back to Python
floats for static tests.
"""
from __future__ import annotations

import math

import torch

EPS = 1e-7


def _is_tensor(c) -> bool:
    return torch.is_tensor(c)


def _active(c) -> bool:
    return float(c.detach()) > 0.0 if _is_tensor(c) else float(c) > 0.0


def radius(curvature):
    """R = 1/sqrt(c); differentiable when curvature is a tensor."""
    c = curvature
    if _is_tensor(c):
        return torch.rsqrt(c)
    if c <= 0.0:
        return math.inf
    return 1.0 / math.sqrt(c)


def exp_map(z: torch.Tensor, c) -> torch.Tensor:
    """Origin exponential map on S_R; c=0 is the identity limit."""
    if not _active(c):
        return z
    r = torch.linalg.vector_norm(z, dim=-1, keepdim=True)
    R = radius(c)
    x = r / R
    scale = torch.where(r > EPS, R * torch.sin(x) / r, torch.ones_like(r))
    return z * scale


def log_map(q: torch.Tensor, c) -> torch.Tensor:
    """Origin logarithmic map from S_R; c=0 is the identity limit."""
    if not _active(c):
        return q
    n = torch.linalg.vector_norm(q, dim=-1, keepdim=True)
    R = radius(c)
    ratio = torch.clamp(n / R, max=1.0 - EPS)
    scale = torch.where(n > EPS, R * torch.asin(ratio) / n, torch.ones_like(n))
    return q * scale


def geodesic_distance(u: torch.Tensor, e: torch.Tensor, c) -> torch.Tensor:
    """Pairwise R*arccos(<u,e>/R^2), clamped at the poles."""
    if not _active(c):
        return torch.cdist(u, e, p=2)
    R = radius(c)
    inner = torch.clamp(u @ e.t() / (R * R), min=-1.0 + EPS, max=1.0 - EPS)
    return R * torch.acos(inner)


def project_sphere(x: torch.Tensor, c) -> torch.Tensor:
    """Project rows to radius R; c=0 returns the input unchanged."""
    if not _active(c):
        return x
    R = radius(c)
    n = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return x * (R / n.clamp_min(EPS))


def calibrate_c(kappa_pos: float, c_min: float = 0.01, c_max: float = 0.05) -> float:
    """Legacy graph-curvature calibration, retained only for old diagnostics.

    The official issue #678 path never calls this function: graph curvature is
    diagnostic only and must not enter the manifold curvature ``c``.
    """
    if c_min <= 0 or c_max <= 0 or c_min > c_max:
        raise ValueError("requires 0 < c_min <= c_max")
    return float(min(max(float(kappa_pos), c_min), c_max))
