"""c=1 Lorentz hyperbolic tangent-chart distance for RQ-VAE codebook assignment.

For tangent vectors x (latent row) and c (codebook row), map through the
curvature-1 hyperboloid origin exponential and return the stable geodesic
distance using the half-angle formula:

    d_H(x, c) = 2 asinh(sqrt(
        sinh^2((||x|| - ||c||)/2)
        + 0.5 * sinh(||x||) * sinh(||c||) * (1 - cos_theta)
        + eps^2
    )).

The metric has no trainable parameters and fixed curvature c=1 / eps=1e-6.
"""

from __future__ import annotations

import torch

NAME = "hyperbolic_lorentz"
DESCRIPTION = (
    "c=1 Lorentz hyperboloid geodesic distance between exp_0(latent) and "
    "exp_0(codebook), evaluated by the stable tangent-chart half-angle formula"
)
CURVATURE = 1.0
EPS = 1e-6


def distances(latent: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    """Return `(B, K)` c=1 Lorentz geodesic distances for tangent vectors."""
    if latent.ndim != 2 or codebook.ndim != 2:
        raise ValueError("latent and codebook must be 2-D matrices")
    if latent.shape[1] != codebook.shape[1]:
        raise ValueError("latent and codebook dimensions must match")
    dtype = latent.dtype
    left = latent.to(dtype=torch.float64)
    right = codebook.to(dtype=torch.float64)
    left_norm = left.norm(dim=-1, keepdim=True)
    right_norm = right.norm(dim=-1, keepdim=True)
    denominator = (left_norm @ right_norm.t()).clamp_min(EPS)
    cosine = torch.clamp((left @ right.t()) / denominator, -1.0, 1.0)
    radial = torch.sinh(0.5 * (left_norm - right_norm.t()))
    angular = (
        0.5
        * torch.sinh(left_norm)
        * torch.sinh(right_norm.t())
        * (1.0 - cosine).clamp_min(0.0)
    )
    sinh_half_distance = torch.sqrt(radial.square() + angular + EPS * EPS)
    result = 2.0 * torch.asinh(sinh_half_distance)
    return result.to(dtype=dtype)
