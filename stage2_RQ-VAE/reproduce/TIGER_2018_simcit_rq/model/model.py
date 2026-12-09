"""Name-compatible wrapper around the SimCIT tokenizer (Issue #965)."""

from __future__ import annotations

from typing import Any

import torch

from simcit import SimCIT


class RQVAE(SimCIT):
    """The framework's export/checkpoint surface for the SimCIT mechanism."""

    def __init__(self, config: Any, *, in_dim: int, distance=None) -> None:
        super().__init__(config, in_dim=in_dim)

    def forward(self, embeddings: torch.Tensor, alpha: float,
                gumbel: bool = True):
        return super().forward(embeddings, alpha, gumbel=gumbel)
