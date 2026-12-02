"""Issue #505: triangle motif diffusion target with geodesic readout loss.

The frozen `graphm3` target (issue #488) is reused unchanged; only the readout
loss becomes curvature aware.  At c_g = 0 it is the Euclidean Huber loss of
`graphcoord.graph_coordinate_loss` component by component.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from curvature import add_c, exp0, log0, pair_scale_ratio
import graphm3 as GM3

build_arrays = GM3.build_arrays
motif_matrix = GM3.motif_matrix
triangle_adjacency = GM3.triangle_adjacency
TARGET_REL = GM3.TARGET_REL
TARGET_SHA256 = GM3.TARGET_SHA256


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
    rho = pair_scale_ratio(target[valid], cg)
    u = u / rho
    absolute = u.abs()
    huber = torch.where(absolute <= delta, 0.5 * u * u, absolute - 0.5 * delta)
    return float(weight) * huber.mean()
