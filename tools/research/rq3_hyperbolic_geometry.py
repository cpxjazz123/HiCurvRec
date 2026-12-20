"""Numerically stable curvature -1 Lorentz hyperboloid helpers for RQ3."""
from __future__ import annotations

import torch


def expmap0(tangent: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Origin exponential map into the curvature -1 Lorentz hyperboloid."""
    value = tangent
    norm = value.norm(dim=-1, keepdim=True)
    safe = norm.clamp_min(float(eps))
    scale = torch.where(norm > float(eps), torch.sinh(safe) / safe, torch.ones_like(norm))
    return torch.cat([torch.cosh(norm), value * scale], dim=-1)


def logmap0(point: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Origin logarithmic map from the hyperboloid to its tangent space."""
    if point.ndim < 2 or point.shape[-1] < 2:
        raise ValueError("hyperboloid points must have spatial coordinates")
    value = point
    space = value[..., 1:]
    norm = space.norm(dim=-1, keepdim=True)
    safe = norm.clamp_min(float(eps))
    scale = torch.where(norm > float(eps), torch.asinh(norm) / safe, torch.ones_like(norm))
    return space * scale


def lorentz_distance_tangent_matrix(
    left_tangent: torch.Tensor,
    right_tangent: torch.Tensor,
    *,
    curvature: float = 1.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Pairwise Lorentz distance between exp_0(left_tangent) and exp_0(right_tangent).

    Uses the stable sinh/asinh form so large radii do not require explicitly
    forming cosh(radius) products. The input dtype is preserved (float32 for
    training throughput, float64 for verification).
    """
    if left_tangent.ndim != 2 or right_tangent.ndim != 2:
        raise ValueError("tangent matrices must be 2-D")
    if left_tangent.shape[1] != right_tangent.shape[1]:
        raise ValueError("tangent dimensions must match")
    if float(curvature) <= 0.0:
        raise ValueError("curvature must be positive")
    left = left_tangent
    right = right_tangent
    left_norm = left.norm(dim=-1, keepdim=True)
    right_norm = right.norm(dim=-1, keepdim=True)
    denominator = (left_norm * right_norm.T).clamp_min(float(eps))
    cosine = torch.clamp(left @ right.T / denominator, -1.0, 1.0)
    one_minus_cosine = (1.0 - cosine).clamp_min(0.0)
    radial = torch.sinh(0.5 * (left_norm - right_norm.T))
    angular = 0.5 * torch.sinh(left_norm) * torch.sinh(right_norm.T) * one_minus_cosine
    sinh_half_distance = torch.sqrt(
        radial.square() + angular + float(eps) * float(eps)
    )
    distance = 2.0 * torch.asinh(sinh_half_distance)
    if float(curvature) != 1.0:
        distance = distance / (float(curvature) ** 0.5)
    return distance


def hyperbolic_ranking_logits(
    anchor_tangent: torch.Tensor,
    candidate_tangent: torch.Tensor,
    *,
    curvature: float = 1.0,
    self_logit: float | None = None,
    anchor_item_ids: torch.Tensor | None = None,
    candidate_item_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Negative Lorentz distance logits for next-item ranking."""
    logits = -lorentz_distance_tangent_matrix(
        anchor_tangent, candidate_tangent, curvature=curvature
    )
    if self_logit is not None:
        if anchor_item_ids is None or candidate_item_ids is None:
            raise ValueError("self_logit requires anchor and candidate item ids")
        mask = candidate_item_ids.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
        logits = logits.masked_fill(mask, float(self_logit))
    return logits
