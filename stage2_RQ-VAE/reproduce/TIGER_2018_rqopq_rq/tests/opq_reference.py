"""Independent reference for RQ-OPQ's forward and VQ gradient path.

The reference is deliberately written without importing the candidate's
``model.opq``: it implements the issue's equations directly, with the same
fixed rotation, coarse codebook and two 16-d PQ codebooks.  It is used by the
tests to compare the candidate forward, codes, loss parts and gradients.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def distances(x: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    return x.pow(2).sum(1, keepdim=True) - 2 * x @ codebook.t() + codebook.pow(2).sum(1, keepdim=True).t()


def _pair(latent: torch.Tensor, quantized: torch.Tensor):
    # framework convention: (commitment, codebook) = (MSE(x, sg[q]), MSE(q, sg[x]))
    return F.mse_loss(latent, quantized.detach()), F.mse_loss(quantized, latent.detach())


def reference_forward(z, R, cb0, cb1, cb2, beta=0.25, center=None):
    """Return (q_total, tokens, parts) for the fixed parameters."""
    if center is None:
        center = torch.zeros(z.shape[-1], dtype=z.dtype)
    c0 = distances(z, cb0).argmin(-1)
    q0 = cb0[c0]
    q0_ste = z + (q0 - z).detach()
    residual = z - q0_ste
    rotated = residual @ R.t() - center
    u1, u2 = rotated[:, :16], rotated[:, 16:]
    c1 = distances(u1, cb1).argmin(-1)
    c2 = distances(u2, cb2).argmin(-1)
    q1, q2 = cb1[c1], cb2[c2]
    hard = (torch.cat([q1, q2], dim=-1) + center) @ R
    opq_ste = residual + (hard - residual).detach()
    total = q0_ste + opq_ste
    tokens = torch.stack([c0, c1, c2], dim=-1)
    parts = [_pair(z, q0), _pair(u1, q1), _pair(u2, q2)]
    return total, tokens, parts, q0, q0_ste, residual, rotated, hard, opq_ste
