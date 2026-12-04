"""Issue #602: orthogonal isometry readout and constant-curvature assignment."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize
from torch.nn.utils.parametrizations import orthogonal
import curvdiff as CD

class IsoReadout(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        if in_features != out_features:
            raise ValueError("isometric readout requires a square map")
        self.linear = orthogonal(nn.Linear(in_features, out_features, bias=True))
        self.raw_g = nn.Parameter(torch.tensor(0.541324854612918))  # softplus = 1
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x):
        return F.softplus(self.raw_g) * self.linear(x) + self.bias

    def orthogonality_error(self) -> float:
        w = self.linear.weight.detach()
        return float((w.T @ w - torch.eye(w.shape[0], device=w.device)).abs().max())

def _block_cost(x, e, c, scale):
    # x [B,8], e [K,8], one block; score = squared geodesic distance
    d = CD.block_distance(x[:, None, :], e[None, :, :], c, scale)
    return d.square()

def product_geodesic_cost_matrix(x, e, curvatures, scale):
    x = x.reshape(x.shape[0], 4, 8)
    e = e.reshape(e.shape[0], 4, 8)
    scale = scale.reshape(4).clamp_min(1e-6)
    total = None
    for k in range(4):
        part = _block_cost(x[:, k, :] / scale[k], e[:, k, :] / scale[k],
                           curvatures[k], torch.ones((), dtype=x.dtype, device=x.device))
        total = part if total is None else total + part
    return total
