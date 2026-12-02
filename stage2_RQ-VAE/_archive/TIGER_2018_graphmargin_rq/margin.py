"""Curvature-conditioned L1 code margin (Issue: curvature gain line)."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

MARGIN_BASE = 0.05
MARGIN_BETA = 1.0


def target_margin(curvature: torch.Tensor) -> torch.Tensor:
    """Low curvature gets a larger target margin; zero is the baseline median."""
    return MARGIN_BASE * torch.exp(-MARGIN_BETA * torch.tanh(curvature))


def margin_loss(encoded: torch.Tensor, codebook: torch.Tensor,
                curvature: torch.Tensor, *, weight: float) -> torch.Tensor:
    if float(weight) == 0.0:
        return encoded.sum() * 0.0
    distances = (encoded.pow(2).sum(1, keepdim=True)
                 - 2.0 * encoded @ codebook.t()
                 + codebook.pow(2).sum(1, keepdim=True).t())
    top2 = distances.topk(2, dim=1, largest=False).values
    observed = top2[:, 1] - top2[:, 0]
    target = target_margin(curvature).to(observed.dtype)
    return float(weight) * F.softplus(target - observed).mean()
