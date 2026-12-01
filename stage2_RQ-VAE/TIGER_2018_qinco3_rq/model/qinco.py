"""QINCo v1 (arXiv 2401.14732): per-candidate conditional codebooks.

Level 1 is the base VQ codebook.  For levels 2..L the cumulative reconstruction
r of the previous levels and every base codeword c_j are fed into a per-candidate
nonlinear conditional network v_j = MLP([r; c_j]); the integer selection is the
author's no-grad argmin over ||r - v_j||, and the differentiable reconstruction
uses the selected v_{j*} so the last-level loss back-propagates into the lower
levels' selected candidates.  A shared Linear shift / post-selection auxiliary
loss is NOT this mechanism.
"""

from __future__ import annotations

import torch
import torch.nn as nn

import torch.nn.functional as F


class QincoLayer(nn.Module):
    def __init__(self, size: int, dim: int, hidden: int = 64):
        super().__init__()
        self.size = int(size)
        self.dim = int(dim)
        self.base = nn.Embedding(self.size, self.dim)
        nn.init.normal_(self.base.weight, std=0.02)
        self.net = nn.Sequential(
            nn.Linear(2 * self.dim, hidden), nn.ReLU(), nn.Linear(hidden, self.dim))

    def candidate_vectors(self, residual: torch.Tensor) -> torch.Tensor:
        batch = residual.shape[0]
        cand = self.base.weight.unsqueeze(0).expand(batch, -1, -1)
        pairs = torch.cat([residual.unsqueeze(1).expand(batch, self.size, -1), cand], dim=-1)
        return self.net(pairs)

    def forward(self, residual: torch.Tensor, infer_use_sk: bool = False):
        v = self.candidate_vectors(residual)
        with torch.no_grad():
            idx = ((residual.unsqueeze(1) - v.detach()) ** 2).sum(-1).argmin(-1)
        q = v[torch.arange(residual.shape[0], device=residual.device), idx]
        return q, idx
