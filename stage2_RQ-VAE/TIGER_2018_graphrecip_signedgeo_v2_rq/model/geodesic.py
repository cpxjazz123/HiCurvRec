"""Issue #715: squared-geodesic Huber for reciprocal motifs (v2).

``c = c_max * tanh(theta)`` with ``c_max=0.5``.  The official run initialises
``c=-0.1`` (hyperbolic branch) via ``theta0 = atanh(c_init/c_max)``.  The head
output and the frozen target are mapped from the tangent space at the origin to
the constant-curvature manifold; the loss is a Huber on the **squared**
geodesic distance ``s = d_c^2``.  Unlike #710 the distance is computed with
``c`` as a tensor, so ``ds/dc`` is nonzero and the curvature is learnable.

The explicit ``c=0`` branch is a control: it returns the frozen reciprocal
``graph_coordinate_loss`` bit for bit and does not move ``c``.  The official run
never takes it.
"""
from __future__ import annotations

import math

import torch

C_MAX = 0.5
C_INIT = -0.1
EPS = 1e-12
ACOSH_EPS = 1e-15
_FD_STEP = 1e-4


def theta_from_curvature(c_init: float = C_INIT, c_max: float = C_MAX) -> float:
    """Return ``atanh(c_init / c_max)``; the official v2 initialisation."""
    if not (-1.0 < c_init / c_max < 1.0):
        raise ValueError("c_init must lie strictly inside (-c_max, c_max)")
    return math.atanh(c_init / c_max)


def curvature_from_theta(theta: torch.Tensor, c_max: float = C_MAX) -> torch.Tensor:
    return c_max * torch.tanh(theta)


def _safe_norm(value: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(value, dim=-1)


def _distance_squared_eval(z: torch.Tensor, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Squared geodesic distance; ``c`` must be a float64 tensor.

    ``c=0`` here is the plain Euclidean squared norm.  This helper is also
    used for the two finite-difference probes at exactly zero.
    """
    value = float(c.detach())
    if value == 0.0:
        return ((z - x) ** 2).sum(dim=-1)
    z_norm = _safe_norm(z)
    x_norm = _safe_norm(x)
    dot = (z * x).sum(dim=-1)
    denominator = torch.where((z_norm > EPS) & (x_norm > EPS), z_norm * x_norm,
                              torch.ones_like(z_norm))
    if value > 0.0:
        radius = torch.rsqrt(c)
        z_scaled = z_norm / radius
        x_scaled = x_norm / radius
        cos_angle = (torch.cos(z_scaled) * torch.cos(x_scaled)
                     + torch.sin(z_scaled) * torch.sin(x_scaled) * dot / denominator)
        cos_angle = torch.clamp(cos_angle, -1.0 + EPS, 1.0 - EPS)
        angle = torch.acos(cos_angle)
        return (radius * angle) ** 2
    radius = torch.rsqrt(-c)
    z_scaled = z_norm / radius
    x_scaled = x_norm / radius
    p0 = radius * torch.cosh(z_scaled)
    q0 = radius * torch.cosh(x_scaled)
    pvec = (radius * torch.sinh(z_scaled) / torch.where(z_norm > EPS, z_norm,
                                                        torch.ones_like(z_norm)))[..., None] * z
    qvec = (radius * torch.sinh(x_scaled) / torch.where(x_norm > EPS, x_norm,
                                                        torch.ones_like(x_norm)))[..., None] * x
    inner = -p0 * q0 + (pvec * qvec).sum(dim=-1)
    argument = torch.clamp(-inner / (radius * radius), 1.0 + ACOSH_EPS, 1e12)
    return (radius * torch.acosh(argument)) ** 2


def geodesic_distance_squared(z: torch.Tensor, x: torch.Tensor, c) -> torch.Tensor:
    """Row-wise squared geodesic distance between ``exp_c(z)`` and ``exp_c(x)``.

    The value at ``c=0`` is exactly ``||z-x||^2``.  Its linear-in-``c`` term is
    attached straight-through from a centred finite difference, so
    ``d(d_c^2)/dc`` at zero is nonzero while the value remains bitwise
    Euclidean.  For ``c != 0`` the formula is evaluated with ``c`` as a tensor,
    hence the full gradient reaches ``c``.
    """
    original_dtype = z.dtype
    z64 = z.to(torch.float64)
    x64 = x.to(torch.float64)
    c64 = c.to(torch.float64)
    value = float(c.detach())
    if value == 0.0:
        squared = ((z - x) ** 2).sum(dim=-1)
        plus = _distance_squared_eval(
            z64, x64, torch.as_tensor(_FD_STEP, dtype=torch.float64, device=z.device))
        minus = _distance_squared_eval(
            z64, x64, torch.as_tensor(-_FD_STEP, dtype=torch.float64, device=z.device))
        coefficient = (plus - minus) / (2.0 * _FD_STEP)
        tangent = ((c64 - c64.detach()) * coefficient).to(original_dtype)
        return squared + tangent
    return _distance_squared_eval(z64, x64, c64).to(original_dtype)


def exp_map(z: torch.Tensor, c) -> torch.Tensor:
    """Map a tangent vector at the origin to a point (time coordinate first)."""
    original_dtype = z.dtype
    z = z.to(torch.float64)
    c64 = c.to(torch.float64)
    value = float(c.detach())
    if value == 0.0:
        return z.to(original_dtype)
    radius = torch.rsqrt(torch.abs(c64))
    norm = _safe_norm(z)
    safe = torch.where(norm > EPS, norm, torch.ones_like(norm))
    if value > 0:
        time = radius * torch.cos(norm / radius)
        space = (radius * torch.sin(norm / radius) / safe)[..., None] * z
    else:
        time = radius * torch.cosh(norm / radius)
        space = (radius * torch.sinh(norm / radius) / safe)[..., None] * z
    return torch.cat([time[..., None], space], dim=-1).to(original_dtype)


def log_map(point: torch.Tensor, c) -> torch.Tensor:
    """Inverse of :func:`exp_map` for points produced by it."""
    original_dtype = point.dtype
    point = point.to(torch.float64)
    c64 = c.to(torch.float64)
    value = float(c.detach())
    if value == 0.0:
        return point.to(original_dtype)
    radius = torch.rsqrt(torch.abs(c64))
    time = point[..., 0]
    space = point[..., 1:]
    space_norm = _safe_norm(space)
    safe = torch.where(space_norm > EPS, space_norm, torch.ones_like(space_norm))
    if value > 0:
        angle = torch.acos(torch.clamp(time / radius, -1.0 + EPS, 1.0 - EPS))
        result = (radius * angle / safe)[..., None] * space
    else:
        angle = torch.acosh(torch.clamp(time / radius, 1.0 + ACOSH_EPS, 1e12))
        result = (radius * angle / safe)[..., None] * space
    return result.to(original_dtype)


def _squared_huber(squared: torch.Tensor, delta: float) -> torch.Tensor:
    return torch.where(squared <= delta, 0.5 * squared * squared,
                       delta * (squared - 0.5 * delta))


def geodesic_squared_huber_loss(head: torch.nn.Module, quantized: torch.Tensor,
                                target: torch.Tensor, valid: torch.Tensor, c, *,
                                weight: float = 1.0, delta: float = 1.0) -> torch.Tensor:
    """Mean Huber loss on the squared geodesic distance, times ``weight``.

    ``c=0`` is the frozen reciprocal component Huber control, bit for bit.  For
    ``c != 0`` the loss is ``Huber(d_c^2)`` and carries the gradient to ``c``.
    """
    if float(weight) == 0.0:
        return quantized.sum() * 0.0
    prediction = head(quantized)
    valid = valid.to(dtype=torch.bool)
    if not bool(valid.any()):
        return prediction.sum() * 0.0
    if float(c.detach() if torch.is_tensor(c) else c) == 0.0:
        from graphcoord import graph_coordinate_loss
        return graph_coordinate_loss(head, quantized, target, valid,
                                     weight=weight, delta=delta)
    squared = geodesic_distance_squared(prediction[valid], target[valid], c)
    return float(weight) * _squared_huber(squared, delta).mean()
