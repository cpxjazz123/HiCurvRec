"""Issue #511: signed product constant-curvature geometry for the tangent recurrence.

Four independent signed curvatures ``c_m = c_max * tanh(alpha_m)`` sit on four
8-dim subspaces.  The map ``tangent_compress`` is a smooth, bounded radial
contraction with ``c = 0`` exactly the identity and
``sqrt(|c|) * ||compressed|| < 0.913`` for every input, so ``exp0``/``log0``
never reach the hyperbolic boundary or the spherical pole.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from curvature import add_c, exp0, log0, safe_norm  # noqa: F401  (re-exported for tests)

CMAX_DEFAULT = 0.25
EPS_DEFAULT = 1e-4
COMPRESS_SCALE = 1.2
PARTS = 4
SUB_DIM = 8
DIM = PARTS * SUB_DIM


def smooth_curvature_weight(c: torch.Tensor) -> torch.Tensor:
    """``a(c) = sqrt(c^2 + eps^2) - eps``: even, C-infinity, zero at c = 0."""
    return torch.sqrt(c * c + EPS_DEFAULT * EPS_DEFAULT) - EPS_DEFAULT


def tangent_compress(v: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    weight = smooth_curvature_weight(c)
    norm_sq = (v * v).sum(dim=-1, keepdim=True)
    return v / torch.sqrt(1.0 + COMPRESS_SCALE * weight * norm_sq)


def split_parts(x: torch.Tensor) -> list[torch.Tensor]:
    return list(torch.chunk(x, PARTS, dim=-1))


def join_parts(parts: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat(parts, dim=-1)


class CurvBank(nn.Module):
    """Four signed curvature parameters, one per 8-dim subspace."""

    def __init__(self, cmax: float = CMAX_DEFAULT):
        super().__init__()
        self.cmax = float(cmax)
        self.alpha = nn.Parameter(torch.zeros(PARTS))

    def curvatures(self) -> torch.Tensor:
        return self.cmax * torch.tanh(self.alpha)

    def zero(self) -> torch.Tensor:
        return torch.zeros_like(self.alpha)
