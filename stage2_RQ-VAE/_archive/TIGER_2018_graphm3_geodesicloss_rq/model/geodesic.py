"""Constant-curvature geodesic distances for GeodesicLossCurvRQ (issue #681).

``c > 0`` is the sphere S_R with R=1/sqrt(c), ``c < 0`` is hyperbolic with
R=1/sqrt(-c), and ``c = 0`` is Euclidean.  The training loss compares the
readout ``z_hat`` and target ``x`` in the tangent space at the origin; the
functions here map them through ``exp_0`` and return the geodesic distance.
"""
from __future__ import annotations

import math

import torch

EPS = 1e-7


def _scalar(c) -> float:
    return float(c.detach()) if torch.is_tensor(c) else float(c)


def radius(c):
    """R=1/sqrt(|c|); infinite at c=0."""
    if torch.is_tensor(c):
        return torch.rsqrt(c.abs())
    ac = abs(float(c))
    return math.inf if ac == 0.0 else 1.0 / math.sqrt(ac)


def _safe_unit(v: torch.Tensor, dim: int = -1) -> tuple[torch.Tensor, torch.Tensor]:
    norm = torch.linalg.vector_norm(v, dim=dim, keepdim=True)
    return v / norm.clamp_min(EPS), norm


def exp_map(z: torch.Tensor, c) -> torch.Tensor:
    """Origin exponential map; returns (N, d+1) for c != 0, (N, d) for c=0."""
    if _scalar(c) == 0.0:
        return z
    q = torch.sqrt(c.abs()) if torch.is_tensor(c) else math.sqrt(abs(float(c)))
    unit, norm = _safe_unit(z)
    scaled = norm * q
    if _scalar(c) > 0.0:
        first = torch.cos(scaled)
        spatial = torch.sin(scaled) * unit
    else:
        first = torch.cosh(scaled)
        spatial = torch.sinh(scaled) * unit
    R = 1.0 / q
    return torch.cat([R * first, R * spatial], dim=-1)


def log_map(x: torch.Tensor, c) -> torch.Tensor:
    """Inverse of exp_map; accepts the augmented representation for c != 0."""
    if _scalar(c) == 0.0:
        return x
    q = torch.sqrt(c.abs()) if torch.is_tensor(c) else math.sqrt(abs(float(c)))
    R = 1.0 / q
    first = x[..., :1] / R
    spatial = x[..., 1:]
    if _scalar(c) > 0.0:
        angle = torch.acos(torch.clamp(first, -1.0 + EPS, 1.0 - EPS))
    else:
        angle = torch.acosh(torch.clamp(first, min=1.0 + EPS))
    unit, _ = _safe_unit(spatial)
    return (angle / q) * unit


def geodesic_distance(u: torch.Tensor, v: torch.Tensor, c) -> torch.Tensor:
    """Elementwise geodesic distance between exp_0(u) and exp_0(v)."""
    if abs(_scalar(c)) < 1e-7:
        # The exact arccos/acosh formula loses all significant bits near c=0;
        # the Euclidean limit is the numerically safe branch at this scale.
        return torch.linalg.vector_norm(u - v, dim=-1)
    q = torch.sqrt(c.abs()) if torch.is_tensor(c) else math.sqrt(abs(float(c)))
    uu, ru = _safe_unit(u)
    vv, rv = _safe_unit(v)
    dot = (uu * vv).sum(dim=-1, keepdim=True)
    qu = q * ru
    qv = q * rv
    if _scalar(c) > 0.0:
        cos_angle = torch.cos(qu) * torch.cos(qv) + dot * torch.sin(qu) * torch.sin(qv)
        angle = torch.acos(torch.clamp(cos_angle, -1.0 + EPS, 1.0 - EPS))
    else:
        cosh_angle = torch.cosh(qu) * torch.cosh(qv) - dot * torch.sinh(qu) * torch.sinh(qv)
        angle = torch.acosh(torch.clamp(cosh_angle, min=1.0 + EPS))
    return angle.squeeze(-1) / q


def geodesic_huber(prediction: torch.Tensor, target: torch.Tensor, c, delta: float = 1.0) -> torch.Tensor:
    """Huber of the geodesic distance; c=0 equals the frozen Euclidean loss."""
    if _scalar(c) == 0.0:
        # Keep a nonzero first-order gradient in c at the Euclidean point while
        # making the forward value exactly the baseline distance.
        eps = 1e-3
        with torch.no_grad():
            cp = torch.as_tensor(eps, dtype=prediction.dtype, device=prediction.device)
            cm = -cp
            dp = geodesic_distance(prediction.detach(), target.detach(), cp)
            dm = geodesic_distance(prediction.detach(), target.detach(), cm)
            slope = (dp - dm) / (2.0 * eps)
        distance = torch.linalg.vector_norm(prediction - target, dim=-1) + c * slope
    else:
        distance = geodesic_distance(prediction, target, c)
    absolute = distance.abs()
    huber = torch.where(absolute <= delta, 0.5 * distance * distance, absolute - 0.5 * delta)
    return huber


def coordinate_loss(head, quantized, target, valid, *, weight: float, delta: float, c):
    """Weighted Huber over valid rows.

    At c=0 the forward value is the frozen componentwise Huber exactly.  A
    first-order c term keeps theta's gradient nonzero at the Euclidean point.
    """
    if float(weight) == 0.0:
        return quantized.sum() * 0.0
    prediction = head(quantized)
    valid = valid.to(dtype=torch.bool)
    if not bool(valid.any()):
        return prediction.sum() * 0.0
    pv, tv = prediction[valid], target[valid]
    if _scalar(c) == 0.0:
        diff = pv - tv
        absolute = diff.abs()
        huber = torch.where(absolute <= delta, 0.5 * diff * diff, absolute - 0.5 * delta)
        eps = 1e-3
        with torch.no_grad():
            cp = torch.as_tensor(eps, dtype=pv.dtype, device=pv.device)
            dp = geodesic_distance(pv.detach(), tv.detach(), cp)
            dm = geodesic_distance(pv.detach(), tv.detach(), -cp)
            slope = ((dp - dm) / (2.0 * eps)).mean()
        return float(weight) * (huber.mean() + c * slope)
    huber = geodesic_huber(pv, tv, c, delta=delta)
    return float(weight) * huber.mean()
