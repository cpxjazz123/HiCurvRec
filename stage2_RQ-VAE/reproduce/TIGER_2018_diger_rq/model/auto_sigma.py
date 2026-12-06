"""DIGER's learned-uncertainty Gumbel selector.

This is the mechanism from ``reprodce_data/code/DIGER/vq.py`` (commit
``263487334a2cec5f5570048b0499a3722d089841``), ``AutoSigmaGumbel`` at
lines 87--179.  The formulas are kept verbatim:

    s          = clamp(2 ** sigma, 1e-5, 100)
    gumbels    = -log(Exponential(1))              # Gumbel(0, 1)
    y_soft     = softmax((logits + gumbels * s) / tau)
    ret        = y_hard - y_soft.detach() + y_soft # hard=True
    eval       = one_hot(argmax(logits))

The uncertainty loss is the author's two-segment schedule, not the SDUD formula
printed in the paper: the issue pins the archived code, and the paper/code gap is
recorded in the alignment evidence.  ``threshold_loss=2.0`` selects
``(k, c) = (0.458145, 1.361442)`` at or above it and
``(0.018127, 0.036916)`` below it.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import torch
import torch.nn as nn


class AutoSigmaGumbel(nn.Module):
    """The author's learnable-sigma Gumbel-Softmax selector."""

    def __init__(self, config: Mapping[str, Any] | None = None, temperature: float = 1.0):
        super().__init__()
        cfg = dict(config or {})
        if "initial_std" in cfg:
            initial_std = float(cfg["initial_std"])
            initial_sigma = -20.0 if initial_std <= 1e-5 else math.log2(initial_std)
        else:
            initial_sigma = float(cfg.get("initial_sigma", 1.0))
        self.sigma = nn.Parameter(torch.tensor(initial_sigma))
        self.temperature = float(temperature)

    def forward(self, logits: torch.Tensor, tau: float = 1.0, hard: bool = False,
                dim: int = -1):
        sigma_value = self.sigma
        s = torch.pow(2.0, sigma_value)
        s = s.clamp(min=1e-5, max=100.0)

        if self.training:
            gumbels = -torch.empty_like(logits).exponential_().log()
            if s.item() < 1e-4:
                noise = torch.zeros_like(logits)
            else:
                noise = gumbels * s
            gumbel_logits = (logits + noise) / tau
            y_soft = gumbel_logits.softmax(dim)
            if hard:
                index = y_soft.max(dim, keepdim=True)[1]
                y_hard = torch.zeros_like(logits).scatter_(dim, index, 1.0)
                ret = y_hard - y_soft.detach() + y_soft
            else:
                ret = y_soft
        else:
            if hard:
                index = logits.max(dim, keepdim=True)[1]
                ret = torch.zeros_like(logits).scatter_(dim, index, 1.0)
            else:
                ret = (logits / tau).softmax(dim)

        return ret, sigma_value

    @staticmethod
    def compute_uncertainty_loss(task_loss, sigma, reg_weight: float = 1.0,
                                 annealing_threshold=None,
                                 annealing_slow_k=None, annealing_slow_c=None,
                                 annealing_fast_k=None, annealing_fast_c=None):
        threshold_loss = annealing_threshold if annealing_threshold is not None else 2.0
        if task_loss >= threshold_loss:
            k = annealing_slow_k if annealing_slow_k is not None else 0.458145
            c = (annealing_slow_c if annealing_slow_c is not None else 1.361442) * reg_weight
        else:
            k = annealing_fast_k if annealing_fast_k is not None else 0.018127
            c = (annealing_fast_c if annealing_fast_c is not None else 0.036916) * reg_weight
        exp_term = task_loss * torch.exp(-k * sigma)
        reg_term = c * sigma
        return exp_term + reg_term
