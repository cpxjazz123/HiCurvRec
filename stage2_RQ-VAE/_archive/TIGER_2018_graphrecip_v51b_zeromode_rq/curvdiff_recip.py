"""Issue #953: mixed-curvature block distance for the reciprocal graph kernel.

Independent implementation of the standard origin exponential / Mobius / log
construction used by the v23 reciprocal shape: four 8-d blocks, two hyperbolic
(negative c) and two spherical (positive c), with the frozen reparameterisation
constants (CMAX=1.0, BETA=0.70, EPS=1e-5, ATANH_MAX=1-1e-5).
"""
from __future__ import annotations

import torch

RANK = 32
BLOCKS = 4
BLOCK_DIM = 8
CMAX = 1.0
BETA = 0.70
EPS = 1e-5
HUBER_DELTA = 0.2
ATANH_MAX = 1.0 - 1e-5
SEED = 42


def _abs_curvature(c: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(c.abs().clamp_min(1e-24))


def exp_map(v: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    r = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    safe = r.clamp_min(1e-12)
    s = _abs_curvature(c)
    r_eff = r / (1.0 + (s * r / BETA) ** 4) ** 0.25
    pos = torch.tan(s * r_eff) / (s * safe) * v
    neg = torch.tanh(s * r) / (s * safe) * v
    zero = (1.0 + c * r * r / 3.0) * v
    return torch.where(c > EPS, pos, torch.where(c < -EPS, neg, zero))


def mobius_add(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    x2 = (x * x).sum(-1, keepdim=True)
    y2 = (y * y).sum(-1, keepdim=True)
    xy = (x * y).sum(-1, keepdim=True)
    numerator = (1.0 - 2.0 * c * xy - c * y2) * x + (1.0 + c * x2) * y
    denominator = (1.0 - 2.0 * c * xy + c * c * x2 * y2).clamp_min(1e-4)
    return numerator / denominator


def log_norm(w: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    nw = torch.linalg.vector_norm(w, dim=-1)
    s = _abs_curvature(c)
    pos = torch.atan(s * nw) / s
    neg = torch.atanh(torch.clamp(s * nw, max=ATANH_MAX)) / s
    zero = nw * (1.0 - c * nw * nw / 3.0)
    return torch.where(c > EPS, pos, torch.where(c < -EPS, neg, zero))


def block_distance(yu: torch.Tensor, yv: torch.Tensor, c: torch.Tensor,
                   scale: torch.Tensor) -> torch.Tensor:
    pu = exp_map(yu / scale, c)
    pv = exp_map(yv / scale, c)
    w = mobius_add(-pu, pv, c)
    return log_norm(w, c)


def manifold_distance(yu: torch.Tensor, yv: torch.Tensor, cvec: torch.Tensor,
                      scales: torch.Tensor) -> torch.Tensor:
    parts = []
    for k in range(BLOCKS):
        sl = slice(k * BLOCK_DIM, (k + 1) * BLOCK_DIM)
        parts.append(block_distance(yu[:, sl], yv[:, sl], cvec[k], scales[k]) ** 2)
    return torch.sqrt(torch.stack(parts, dim=0).sum(dim=0) + 1e-12)
