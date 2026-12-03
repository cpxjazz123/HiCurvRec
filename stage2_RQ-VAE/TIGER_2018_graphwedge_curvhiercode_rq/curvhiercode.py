"""Curvature-adaptive hierarchical spectrum/codebook alignment (issue #595)."""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F

BANDS = (8, 16, 32)

def prefix_weights(curvatures) -> dict:
    c = torch.as_tensor(curvatures, dtype=torch.float64)
    kappa = min(1.0, float(c.abs().max()))
    denom = float(c.abs().sum()) + 1e-12
    r_plus = float(torch.clamp(c, min=0).sum()) / denom
    w1 = 0.45 - 0.25 * r_plus
    w2 = 0.30 + 0.15 * r_plus
    w3 = 0.25 + 0.10 * r_plus
    return {"kappa": kappa, "r_plus": r_plus, "w1": w1, "w2": w2, "w3": w3}

def _band_huber(pred, target, valid, dims, delta):
    mask = valid[:, None].to(pred.dtype) * (torch.arange(dims, device=pred.device)[None, :] < dims).to(pred.dtype)
    diff = pred[:, :dims] - target[:, :dims]
    absd = diff.abs()
    loss = torch.where(absd <= delta, 0.5 * diff * diff, delta * (absd - 0.5 * delta))
    denom = mask.sum().clamp_min(1.0)
    return (loss * mask).sum() / denom

def separate_band_losses(head, e1, e2, e3, target, valid, delta=1.0):
    """Return the three diagonal band losses before curvature weighting."""
    if target.shape[1] < 32:
        raise ValueError("target must have at least 32 spectral columns")
    w, b = head.weight.detach(), head.bias.detach()
    l1 = _band_huber(F.linear(e1, w, b)[:, :8], target, valid, 8, delta)
    l2 = _band_huber(F.linear(e1.detach() + e2, w, b)[:, :16], target, valid, 16, delta)
    l3 = _band_huber(F.linear((e1 + e2).detach() + e3, w, b)[:, :32], target, valid, 32, delta)
    return l1, l2, l3

def hierarchical_codebook_loss(head, e1, e2, e3, target, valid, weights, delta=1.0) -> torch.Tensor:
    """Strictly diagonal codebook bands with a frozen shared head coordinate system."""
    l1, l2, l3 = separate_band_losses(head, e1, e2, e3, target, valid, delta)
    return weights["kappa"] * (weights["w1"] * l1 + weights["w2"] * l2 + weights["w3"] * l3)

def band_losses(head, e1, e2, e3, target, valid, delta=1.0) -> dict:
    w, b = head.weight.detach(), head.bias.detach()
    return {
        "l1_8": float(_band_huber(F.linear(e1, w, b)[:, :8], target, valid, 8, delta).detach()),
        "l2_16": float(_band_huber(F.linear(e1.detach() + e2, w, b)[:, :16], target, valid, 16, delta).detach()),
        "l3_32": float(_band_huber(F.linear((e1 + e2).detach() + e3, w, b)[:, :32], target, valid, 32, delta).detach()),
    }
