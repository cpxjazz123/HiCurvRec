"""Poincare ball operations used by HypRQ-VAE (author commit 1774564f).

The author code depends on geoopt; this module keeps the same closed forms and
curvature conventions (c=1) so the quantizer can run in the project environment.
All operations clamp the ball boundary; a point is kept strictly inside the
open ball.
"""
from __future__ import annotations

import torch

MIN_NORM = 1e-15
BOUNDARY_EPS = 1e-5


class PoincareBall:
    def __init__(self, c: float = 1.0):
        self.c = float(c)
        self.sqrt_c = self.c ** 0.5

    def projx(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.norm(dim=-1, keepdim=True)
        max_norm = (1.0 - BOUNDARY_EPS) / self.sqrt_c
        return x * (max_norm / norm.clamp_min(max_norm))

    def expmap0(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.norm(dim=-1, keepdim=True).clamp_min(MIN_NORM)
        factor = torch.tanh(self.sqrt_c * norm) / (self.sqrt_c * norm)
        return self.projx(factor * x)

    def logmap0(self, y: torch.Tensor) -> torch.Tensor:
        y = self.projx(y)
        norm = y.norm(dim=-1, keepdim=True).clamp_min(MIN_NORM)
        arg = (self.sqrt_c * norm).clamp(max=1.0 - 1e-12)
        factor = torch.atanh(arg) / (self.sqrt_c * norm)
        return factor * y

    def mobius_add(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x2 = (x * x).sum(-1, keepdim=True)
        y2 = (y * y).sum(-1, keepdim=True)
        xy = (x * y).sum(-1, keepdim=True)
        numerator = ((1 + 2 * self.c * xy + self.c * y2) * x
                     + (1 - self.c * x2) * y)
        denominator = (1 + 2 * self.c * xy
                       + self.c * self.c * x2 * y2).clamp_min(1e-15)
        return self.projx(numerator / denominator)

    def mobius_minus(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.mobius_add(x, -y)

    def dist(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x2 = (x * x).sum(-1, keepdim=True)
        y2 = (y * y).sum(-1, keepdim=True)
        diff2 = ((x - y) ** 2).sum(-1, keepdim=True)
        denom = ((1 - self.c * x2) * (1 - self.c * y2)).clamp_min(1e-15)
        arg = 1 + 2 * self.c * diff2 / denom
        return (torch.acosh(arg.clamp_min(1 + 1e-12)) / self.sqrt_c).squeeze(-1)
