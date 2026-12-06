"""Issue #710: signed-curvature geodesic Huber loss for reciprocal motifs.

``c = c_max * tanh(theta)`` with ``c_max=0.5`` and ``theta`` initialised at 0.
The head output and target are mapped from the tangent space at the origin to
the constant-curvature manifold and compared with the geodesic distance.  The
``c=0`` branch is the frozen Euclidean component Huber loss, bit for bit, with a
first-order straight-through derivative in ``c`` so the curvature can leave the
Euclidean anchor.
"""
from __future__ import annotations

import torch

C_MAX = 0.5
EPS = 1e-12
ACOSH_EPS = 1e-15
_FD_STEP = 1e-2


def curvature_from_theta(theta: torch.Tensor, c_max: float = C_MAX) -> torch.Tensor:
    return c_max * torch.tanh(theta)


def _safe_norm(value: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(value, dim=-1)


def geodesic_distance(z: torch.Tensor, x: torch.Tensor, c) -> torch.Tensor:
    """Row-wise geodesic distance between exp_c(z) and exp_c(x)."""
    original_dtype = z.dtype
    z = z.to(torch.float64)
    x = x.to(torch.float64)
    value = float(c.detach() if torch.is_tensor(c) else c)
    if value == 0.0:
        return torch.linalg.vector_norm(z - x, dim=-1).to(original_dtype)
    z_norm = _safe_norm(z)
    x_norm = _safe_norm(x)
    dot = (z * x).sum(dim=-1)
    denominator = torch.where((z_norm > EPS) & (x_norm > EPS), z_norm * x_norm,
                              torch.ones_like(z_norm))
    if value > 0.0:
        radius = 1.0 / torch.sqrt(torch.as_tensor(value, dtype=z.dtype, device=z.device))
        cos_angle = (torch.cos(z_norm / radius) * torch.cos(x_norm / radius)
                     + torch.sin(z_norm / radius) * torch.sin(x_norm / radius) * dot / denominator)
        cos_angle = torch.clamp(cos_angle, -1.0 + EPS, 1.0 - EPS)
        return (radius * torch.acos(cos_angle)).to(original_dtype)
    radius = 1.0 / torch.sqrt(torch.as_tensor(-value, dtype=z.dtype, device=z.device))
    p0 = radius * torch.cosh(z_norm / radius)
    q0 = radius * torch.cosh(x_norm / radius)
    pvec = (radius * torch.sinh(z_norm / radius) / torch.where(z_norm > EPS, z_norm,
                                                               torch.ones_like(z_norm)))[..., None] * z
    qvec = (radius * torch.sinh(x_norm / radius) / torch.where(x_norm > EPS, x_norm,
                                                               torch.ones_like(x_norm)))[..., None] * x
    inner = -p0 * q0 + (pvec * qvec).sum(dim=-1)
    argument = torch.clamp(-inner / (radius * radius), 1.0 + ACOSH_EPS, 1e12)
    return (radius * torch.acosh(argument)).to(original_dtype)


def exp_map(z: torch.Tensor, c) -> torch.Tensor:
    """Map a tangent vector at the origin to a point (time coordinate first)."""
    value = float(c.detach() if torch.is_tensor(c) else c)
    if value == 0.0:
        return z
    radius = 1.0 / torch.sqrt(torch.as_tensor(abs(value), dtype=z.dtype, device=z.device))
    norm = _safe_norm(z)
    safe = torch.where(norm > EPS, norm, torch.ones_like(norm))
    if value > 0:
        time = radius * torch.cos(norm / radius)
        space = (radius * torch.sin(norm / radius) / safe)[..., None] * z
    else:
        time = radius * torch.cosh(norm / radius)
        space = (radius * torch.sinh(norm / radius) / safe)[..., None] * z
    return torch.cat([time[..., None], space], dim=-1)


def log_map(point: torch.Tensor, c) -> torch.Tensor:
    """Inverse of exp_map for points produced by exp_map."""
    value = float(c.detach() if torch.is_tensor(c) else c)
    if value == 0.0:
        return point
    radius = 1.0 / torch.sqrt(torch.as_tensor(abs(value), dtype=point.dtype, device=point.device))
    time = point[..., 0]
    space = point[..., 1:]
    space_norm = _safe_norm(space)
    safe = torch.where(space_norm > EPS, space_norm, torch.ones_like(space_norm))
    if value > 0:
        angle = torch.acos(torch.clamp(time / radius, -1.0 + EPS, 1.0 - EPS))
        return (radius * angle / safe)[..., None] * space
    angle = torch.acosh(torch.clamp(time / radius, 1.0 + ACOSH_EPS, 1e12))
    return (radius * angle / safe)[..., None] * space


def _huber_value(prediction: torch.Tensor, target: torch.Tensor, c, delta: float) -> torch.Tensor:
    distance = geodesic_distance(prediction, target, c)
    return torch.where(distance <= delta, 0.5 * distance * distance,
                       distance - 0.5 * delta).mean()


def geodesic_huber_loss(head: torch.nn.Module, quantized: torch.Tensor, target: torch.Tensor,
                        valid: torch.Tensor, c, *, weight: float = 1.0,
                        delta: float = 1.0) -> torch.Tensor:
    if float(weight) == 0.0:
        return quantized.sum() * 0.0
    prediction = head(quantized)
    valid = valid.to(dtype=torch.bool)
    if not bool(valid.any()):
        return prediction.sum() * 0.0
    if float(c.detach() if torch.is_tensor(c) else c) == 0.0:
        diff = prediction[valid] - target[valid]
        absolute = diff.abs()
        huber = torch.where(absolute <= delta, 0.5 * diff * diff, absolute - 0.5 * delta)
        baseline = float(weight) * huber.mean()
        with torch.no_grad():
            plus = _huber_value(prediction.detach()[valid], target[valid],
                                torch.as_tensor(_FD_STEP, dtype=prediction.dtype,
                                                device=prediction.device), delta)
            minus = _huber_value(prediction.detach()[valid], target[valid],
                                 torch.as_tensor(-_FD_STEP, dtype=prediction.dtype,
                                                 device=prediction.device), delta)
            coefficient = (plus - minus) / (2.0 * _FD_STEP)
        return baseline + (c - c.detach()) * coefficient
    value = _huber_value(prediction[valid], target[valid], c, delta)
    return float(weight) * value
