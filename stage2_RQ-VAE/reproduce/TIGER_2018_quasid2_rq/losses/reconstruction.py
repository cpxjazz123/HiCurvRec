"""The reconstruction term: the decoder must return the embedding it was given."""

from __future__ import annotations

import torch

from ._pairs import validate_pair

NAME = "reconstruction"
# What a test may assume about this formula (see tools/research/stage2/tests/test_losses_math.py).
SPEC = {"form": "per_item_squared_l2", "symmetric": True, "shift_invariant": True,
        "scale_power": 2, "zero_at_equality": True, "detached": "none"}
DESCRIPTION = "per-item squared L2, summed over coordinates and averaged over the batch"


def reconstruction_loss(reconstructed: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-item coordinate squared L2, averaged over the batch (QuaSID Eq. 5a).

    The paper and the locked RQ-VAE-Recommender reference sum squared
    differences over the input coordinates before averaging over items.  The
    old ``F.mse_loss`` also averaged over coordinates, shrinking this term and
    its direct encoder/decoder gradient by the embedding width.
    """
    validate_pair(reconstructed, target, term=NAME)
    squared = (reconstructed - target).pow(2)
    if squared.dim() > 1:
        squared = squared.flatten(1).sum(dim=-1)
    return squared.mean()
