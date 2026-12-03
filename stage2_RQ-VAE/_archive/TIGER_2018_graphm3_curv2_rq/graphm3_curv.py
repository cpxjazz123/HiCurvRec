"""Issue #507: triangle motif diffusion target with an unbiased geodesic readout.

Reuses the frozen #488 triangles and keeps the full curvature gradient in the
readout; the residual is divided by the per-sample isotropic Jacobi scale
``s_iso`` of the target radius (identical to 1 at c_g = 0).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from curvature import add_c, exp0, log0, s_iso_sq, safe_norm
import graphm3 as GM3

TARGET_REL = GM3.TARGET_REL
TARGET_SHA256 = GM3.TARGET_SHA256
build_arrays = GM3.build_arrays
motif_matrix = GM3.motif_matrix


def graph_curv_loss(head: nn.Module, quantized: torch.Tensor, target: torch.Tensor,
                    valid: torch.Tensor, bank, *, weight: float = 1.0,
                    delta: float = 1.0) -> torch.Tensor:
    if float(weight) == 0.0:
        return quantized.sum() * 0.0
    prediction = head(quantized)
    valid = valid.to(dtype=torch.bool)
    if not bool(valid.any()):
        return prediction.sum() * 0.0
    cg = bank.c_graph()
    p = exp0(prediction[valid], cg)
    t = exp0(target[valid], cg)
    u = log0(add_c(-t, p, cg), cg)
    radius = safe_norm(target[valid].detach())
    scale = torch.sqrt(s_iso_sq(radius, cg, target.shape[-1])).unsqueeze(-1)
    u = u / scale
    absolute = u.abs()
    huber = torch.where(absolute <= delta, 0.5 * u * u, absolute - 0.5 * delta)
    return float(weight) * huber.mean()
