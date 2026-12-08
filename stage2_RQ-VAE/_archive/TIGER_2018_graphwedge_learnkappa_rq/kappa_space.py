"""Issue #638: learnable constant-curvature tangent-space residual loss."""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F

KAPPA_MAX = 0.5
EPS = 1e-6


def kappa_from_theta(theta: torch.Tensor, kappa_max: float = KAPPA_MAX) -> torch.Tensor:
    return float(kappa_max) * torch.tanh(theta)


def _safe_norm(x: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(x, dim=-1, keepdim=True)


def exp_zero(v: torch.Tensor, kappa: torch.Tensor) -> torch.Tensor:
    n = _safe_norm(v)
    k = kappa.to(dtype=v.dtype)
    n2 = n * n
    if bool(torch.abs(k) < EPS):
        return v * (1.0 + k * n2 / 3.0)
    if float(k) < 0.0:
        c = -k
        r = torch.sqrt(c) * n
        r = torch.clamp(r, max=1.0 - 1e-4)
        factor = torch.tanh(r) / torch.clamp(r, min=1e-12)
        return v * factor
    s = torch.sqrt(k) * n
    s = torch.clamp(s, max=math.pi / 2.0 - 1e-3)
    factor = torch.tan(s) / torch.clamp(s, min=1e-12)
    return v * factor


def log_zero(x: torch.Tensor, kappa: torch.Tensor) -> torch.Tensor:
    n = _safe_norm(x)
    k = kappa.to(dtype=x.dtype)
    n2 = n * n
    if bool(torch.abs(k) < EPS):
        return x * (1.0 - k * n2 / 3.0)
    if float(k) < 0.0:
        c = -k
        r = torch.sqrt(c) * n
        r = torch.clamp(r, max=1.0 - 1e-4)
        factor = torch.atanh(r) / torch.clamp(r, min=1e-12)
        return x * factor
    s = torch.sqrt(k) * n
    s = torch.clamp(s, max=math.pi / 2.0 - 1e-3)
    factor = torch.atan(s) / torch.clamp(s, min=1e-12)
    return x * factor


def mobius_add(x: torch.Tensor, y: torch.Tensor, kappa: torch.Tensor) -> torch.Tensor:
    k = kappa.to(dtype=x.dtype)
    if bool(torch.abs(k) < EPS):
        return x + y
    if float(k) < 0.0:
        c = -k
        xy = (x * y).sum(dim=-1, keepdim=True)
        x2 = (x * x).sum(dim=-1, keepdim=True)
        y2 = (y * y).sum(dim=-1, keepdim=True)
        den = 1.0 + 2.0 * c * xy + c * c * x2 * y2
        return ((1.0 + 2.0 * c * xy + c * y2) * x + (1.0 - c * x2) * y) / torch.clamp(den, min=1e-12)
    # Positive curvature: use the sign-symmetric stereographic formula.
    xy = (x * y).sum(dim=-1, keepdim=True)
    x2 = (x * x).sum(dim=-1, keepdim=True)
    y2 = (y * y).sum(dim=-1, keepdim=True)
    den = 1.0 - 2.0 * k * xy + k * k * x2 * y2
    return ((1.0 - 2.0 * k * xy + k * y2) * x + (1.0 - k * x2) * y) / torch.clamp(den, min=1e-12)


def residual(hat: torch.Tensor, target: torch.Tensor, kappa: torch.Tensor) -> torch.Tensor:
    p_hat = exp_zero(hat, kappa)
    p = exp_zero(target, kappa)
    return log_zero(mobius_add(-p, p_hat, kappa), kappa)


def kappa_huber_loss(prediction: torch.Tensor, target: torch.Tensor, valid: torch.Tensor,
                     kappa: torch.Tensor, *, delta: float = 1.0) -> torch.Tensor:
    valid = valid.to(dtype=torch.bool)
    if not bool(valid.any()):
        return prediction.sum() * 0.0
    r = residual(prediction[valid], target[valid], kappa)
    abs_r = r.abs()
    return torch.where(abs_r <= delta, 0.5 * r * r, abs_r - 0.5 * delta).mean()
