"""The squared Euclidean distance between an encoded vector and every codeword."""

from __future__ import annotations

import torch

NAME = "euclidean"
DESCRIPTION = "squared Euclidean distance |x|^2 - 2 x.c + |c|^2, the expansion RecBole uses"


def distances(latent: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    """`(B, D)` against `(K, D)` -> `(B, K)`, squared Euclidean.

    Issue 518 (CoST paper Sec. 3.1): the direct coordinate difference is squared and
    summed in at least FP32, instead of the expanded ``|x|^2 - 2 x.c + |c|^2`` form
    whose large-term subtraction and matmul rounding can reorder the nearest
    neighbours of close vectors. The same function serves the last-level selection
    in training, validation and the SID export.
    """
    diff = latent.unsqueeze(1) - codebook.unsqueeze(0)
    return diff.pow(2).sum(-1, dtype=torch.float32)
