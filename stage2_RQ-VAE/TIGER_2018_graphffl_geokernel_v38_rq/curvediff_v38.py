"""Issue #967: constant-curvature block geometry for graphffl v38.

Same frozen four-block product-manifold geometry as the unified K_geo family:
origin exponential map per signed curvature, Mobius translation, geodesic log.
The implementation is written for this tree; ``c = 0`` is the Euclidean identity
and every branch keeps its autograd path.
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


def curvature_from_theta(theta: torch.Tensor) -> torch.Tensor:
    """Bounded signed curvature, zero-initialised (``theta=0`` -> ``c=0``)."""
    return CMAX * torch.tanh(theta)


def _s(c: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(c.abs().clamp_min(1e-24))


def origin_exp(v: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Origin exponential map with positive/negative/zero branches."""
    radius = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    safe = radius.clamp_min(1e-12)
    s = _s(c)
    effective = radius / (1.0 + (s * radius / BETA) ** 4) ** 0.25
    positive = torch.tan(s * effective) / (s * safe) * v
    negative = torch.tanh(s * radius) / (s * safe) * v
    euclid = (1.0 + c * radius * radius / 3.0) * v
    return torch.where(c > EPS, positive, torch.where(c < -EPS, negative, euclid))


def mobius(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Mobius addition, exact at ``c = 0`` and differentiable in ``c``."""
    x2 = (x * x).sum(-1, keepdim=True)
    y2 = (y * y).sum(-1, keepdim=True)
    xy = (x * y).sum(-1, keepdim=True)
    numerator = (1.0 - 2.0 * c * xy - c * y2) * x + (1.0 + c * x2) * y
    denominator = (1.0 - 2.0 * c * xy + c * c * x2 * y2).clamp_min(1e-4)
    return numerator / denominator


def log_length(w: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    nw = torch.linalg.vector_norm(w, dim=-1)
    s = _s(c)
    positive = torch.atan(s * nw) / s
    negative = torch.atanh(torch.clamp(s * nw, max=ATANH_MAX)) / s
    euclid = nw * (1.0 - c * nw * nw / 3.0)
    return torch.where(c > EPS, positive, torch.where(c < -EPS, negative, euclid))


def block_distance(yu: torch.Tensor, yv: torch.Tensor, c: torch.Tensor,
                   scale: torch.Tensor) -> torch.Tensor:
    """exp -> Mobius -> log for one 8-d block; no branch shortcut."""
    left = origin_exp(yu / scale, c)
    right = origin_exp(yv / scale, c)
    return log_length(mobius(-left, right, c), c)
