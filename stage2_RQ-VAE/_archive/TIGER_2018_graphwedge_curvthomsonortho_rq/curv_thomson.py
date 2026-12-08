"""Issue #609: scale-invariant spherical Thomson anti-crowding potential."""
from __future__ import annotations
import numpy as np
import torch

def thomson_codebook_loss(weight, eps=1e-30):
    w = weight
    k, d = w.shape
    r2 = w.detach().square().sum(1).mean()
    diff = w[:, None, :] - w[None, :, :]
    sq = diff.square().sum(-1)
    mask = ~torch.eye(k, dtype=torch.bool, device=w.device)
    expo = torch.exp(-2.0 * sq / (r2 + eps))
    mean = expo[mask].sum() / (k * (k - 1))
    return (r2 / d) * torch.log(mean.clamp_min(1e-30))

def unif_gate(curvatures):
    c = np.abs(np.asarray(curvatures, dtype=np.float64))
    pos = np.maximum(np.asarray(curvatures, dtype=np.float64), 0.0)
    beta = float(pos.mean() * pos.sum() / (c.sum() + 1e-12))
    return beta
