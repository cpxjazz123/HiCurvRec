"""The reconstruction term: the decoder must return the embedding it was given."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ._pairs import validate_pair

NAME = "reconstruction"
# What a test may assume about this formula (see tools/research/stage2/tests/test_losses_math.py).
SPEC = {"form": "mse_pair", "symmetric": True, "shift_invariant": True,
        "scale_power": 2, "zero_at_equality": True, "detached": "none"}
DESCRIPTION = "mean squared error between the reconstruction and the item embedding"


def reconstruction_loss(reconstructed: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """||x_hat - x||^2 -- the term that keeps the SID decodable.

    Issue 515 (CoST paper Eq. 2): the per-item squared Euclidean norm sums over the
    embedding coordinates before the mean over items; the earlier full-element mean
    divided every item by the embedding dimension and left the contrast term an
    order of magnitude larger.
    """
    validate_pair(reconstructed, target, term=NAME)
    return (reconstructed - target).pow(2).sum(-1).mean()
