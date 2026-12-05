"""QINCo v1 (arXiv 2401.14732): per-candidate conditional codebooks.

Two-segment forward over the whole RQ stack (issue #431):
  Segment 1 (no_grad): integer indices are produced layer by layer; the level-0
  index minimises ||residual - base_codebook_j||; for levels > 0 the conditional
  network receives the *previous cumulative reconstruction* and every candidate
  base codeword, and the index minimises ||residual - v_j||.
  Segment 2 (differentiable): the same indices are reused; starting from the
  first level the cumulative reconstruction is accumulated differentiably, and
  each later conditional network consumes the previous levels' differentiable
  cumulative reconstruction.  The per-level commitment/codebook terms and the
  decoder path keep the paper's gradient boundaries; the SID export reuses the
  segment-1 indices.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Paper f: x + MLP(x), MLP = Linear(d,h,bias=False) -> ReLU -> Linear(h,d,bias=False).

    The author keeps the bias only in the concatenation projection
    (issue #669); the residual MLP itself is bias-free.
    """

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden, bias=False), nn.ReLU(),
            nn.Linear(hidden, dim, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(x)


class QincoLayer(nn.Module):
    def __init__(self, size: int, dim: int, hidden: int = 64, blocks: int = 4):
        super().__init__()
        self.size = int(size)
        self.dim = int(dim)
        self.blocks_num = int(blocks)
        self.base = nn.Embedding(self.size, self.dim)
        # Paper Sec. 3: an affine 2D -> D projection of (base codeword,
        # partial reconstruction), then L residual blocks.
        self.proj = nn.Linear(2 * self.dim, self.dim)
        self.blocks = nn.ModuleList(
            [ResidualBlock(self.dim, hidden) for _ in range(self.blocks_num)])

    def candidate_vectors(self, previous_reconstruction: torch.Tensor) -> torch.Tensor:
        """The implicit neural codebook (paper Sec. 3): v_j = f(x_prev, c_j).

        The author's step first forms ``c + MLPconcat([c, x_prev])`` and only
        then applies the residual blocks (issue #668); the project's input
        order is (x_prev, c), mapped to the author's (c, x_prev) by the
        weights already learned for this layout.
        """
        batch = previous_reconstruction.shape[0]
        cand = self.base.weight.unsqueeze(0).expand(batch, -1, -1)
        pairs = torch.cat(
            [previous_reconstruction.unsqueeze(1).expand(batch, self.size, -1), cand], dim=-1)
        h = cand + self.proj(pairs.reshape(-1, 2 * self.dim)).view(batch, self.size, self.dim)
        for block in self.blocks:
            h = block(h)
        vectors = h
        self.last_variance = float(vectors.var(dim=1).mean().detach()) if vectors.shape[0] else 0.0
        return vectors
