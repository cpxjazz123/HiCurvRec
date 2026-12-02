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


class QincoLayer(nn.Module):
    def __init__(self, size: int, dim: int, hidden: int = 64):
        super().__init__()
        self.size = int(size)
        self.dim = int(dim)
        self.base = nn.Embedding(self.size, self.dim)
        # The real codewords come from RQLayer.init_codebook (residual KMeans);
        # the placeholder is zero so an uninitialised base never looks like data.
        self.net = nn.Sequential(
            nn.Linear(2 * self.dim, hidden), nn.ReLU(), nn.Linear(hidden, self.dim))

    def candidate_vectors(self, previous_reconstruction: torch.Tensor) -> torch.Tensor:
        """The implicit neural codebook (paper Sec. 3): v_j = c_j + f(x_prev, c_j).

        The base codebook c_j and the conditional residual network f are both
        trained; the residual is added back to the base codeword (issue 468).
        """
        batch = previous_reconstruction.shape[0]
        cand = self.base.weight.unsqueeze(0).expand(batch, -1, -1)
        pairs = torch.cat(
            [previous_reconstruction.unsqueeze(1).expand(batch, self.size, -1), cand], dim=-1)
        vectors = cand + self.net(pairs)
        self.last_variance = float(vectors.var(dim=1).mean().detach()) if vectors.shape[0] else 0.0
        return vectors
