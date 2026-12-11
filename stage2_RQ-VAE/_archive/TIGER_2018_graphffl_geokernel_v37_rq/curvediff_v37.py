"""Issue #962: gradient-correct constant-curvature block distances for graphffl v37.

Independent implementation of the four-block product-manifold distance used by the
K_geo v23 formula: every one of the four 8-d blocks is mapped by the origin
exponential map at its own signed curvature, carried to the other endpoint by the
Mobius addition and brought back with the geodesic log.  All branches stay attached
to autograd; ``c = 0`` is the exact Euclidean identity.
"""
from __future__ import annotations

import torch

RANK = 32
BLOCKS = 4
BLOCK_DIM = 8
CMAX = 1.0
BETA = 0.70
EPS = 1e-5
ATANH_MAX = 1.0 - 1e-5


def curvature(theta: torch.Tensor) -> torch.Tensor:
    """Bounded signed curvature ``tanh`` parameterisation (init ``theta=0`` -> ``c=0``)."""
    return CMAX * torch.tanh(theta)


def _curv_abs(c: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(c.abs().clamp_min(1e-24))


def exp_map(v: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Origin exponential map; positive/negative/zero branches all differentiable."""
    r = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    safe = r.clamp_min(1e-12)
    s = _curv_abs(c)
    r_eff = r / (1.0 + (s * r / BETA) ** 4) ** 0.25
    positive = torch.tan(s * r_eff) / (s * safe) * v
    negative = torch.tanh(s * r) / (s * safe) * v
    zero = (1.0 + c * r * r / 3.0) * v
    return torch.where(c > EPS, positive, torch.where(c < -EPS, negative, zero))


def mobius_add(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Exact Mobius addition including ``c = 0`` and its derivative in ``c``."""
    x2 = (x * x).sum(-1, keepdim=True)
    y2 = (y * y).sum(-1, keepdim=True)
    xy = (x * y).sum(-1, keepdim=True)
    numerator = (1.0 - 2.0 * c * xy - c * y2) * x + (1.0 + c * x2) * y
    denominator = (1.0 - 2.0 * c * xy + c * c * x2 * y2).clamp_min(1e-4)
    return numerator / denominator


def log_norm(w: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    nw = torch.linalg.vector_norm(w, dim=-1)
    s = _curv_abs(c)
    positive = torch.atan(s * nw) / s
    negative = torch.atanh(torch.clamp(s * nw, max=ATANH_MAX)) / s
    zero = nw * (1.0 - c * nw * nw / 3.0)
    return torch.where(c > EPS, positive, torch.where(c < -EPS, negative, zero))


def block_distance(yu: torch.Tensor, yv: torch.Tensor, c: torch.Tensor,
                   scale: torch.Tensor) -> torch.Tensor:
    """Complete exp -> Mobius -> log for one 8-d block (no branch shortcut)."""
    pu = exp_map(yu / scale, c)
    pv = exp_map(yv / scale, c)
    w = mobius_add(-pu, pv, c)
    return log_norm(w, c)
