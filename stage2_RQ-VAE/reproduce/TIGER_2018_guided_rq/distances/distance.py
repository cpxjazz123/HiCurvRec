"""The squared Euclidean distance between an encoded vector and every codeword."""

from __future__ import annotations

import torch

NAME = "euclidean"
DESCRIPTION = "squared Euclidean distance ||x - c||^2 via direct coordinate differences"


def distances(latent: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    """`(B, D)` against `(K, D)` -> `(B, K)`, squared Euclidean.

    The old expansion ``|x|^2 - 2 x.c + |c|^2`` cancels in float32 when the
    large shared norm/dot terms round to the same value, creating false ties
    (Issue #703).  The direct per-coordinate difference follows the paper's
    formula and keeps the hard argmin's exact ordering.
    """
    return (latent[:, None, :] - codebook[None, :, :]).pow(2).sum(dim=-1)
