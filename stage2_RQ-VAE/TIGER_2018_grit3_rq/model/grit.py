"""GRIT-VQ: generalized radius surrogate + integrated codebook transform.

Paper: You & Zhan, "Generalized Radius and Integrated Codebook Transforms for
Differentiable Vector Quantization" (CPAL 2026), https://arxiv.org/html/2602.01140.

Surrogate (Eq. 2):  z_q = z + r(z_hat, z) * sg[(z_hat - z) / r(z_hat, z)]
with the power-scaled radius family (Appendix A.3) r = ||z_hat - z||_2 ** alpha,
alpha = 0.5.  The forward is exactly the hard code (z_q == z_hat), and the
radius's own gradient enters the encoder backward:

    d z_q / d z = 1 + (d r / d z) * (z_hat - z) / r

The integrated transform (Section 4.3, linear default) shares one d x d map A
across every code of the level: C' = A C, so a gradient induced by any active
code propagates to the shared parameters and couples the whole codebook.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def power_radius(z_hat: torch.Tensor, z: torch.Tensor, alpha: float = 0.5) -> torch.Tensor:
    rho = (z_hat - z).flatten(1).norm(dim=1, keepdim=True).clamp_min(1e-8)
    return rho ** float(alpha)


def grit_surrogate(z: torch.Tensor, z_hat: torch.Tensor, alpha: float = 0.5) -> torch.Tensor:
    r = power_radius(z_hat, z, alpha)
    return z + r * ((z_hat - z) / r).detach()
