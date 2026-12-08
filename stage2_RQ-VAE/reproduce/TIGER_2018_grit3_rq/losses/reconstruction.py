"""The reconstruction term: the decoder must return the embedding it was given."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ._pairs import validate_pair

NAME = "reconstruction"
# What a test may assume about this formula (see tools/research/stage2/tests/test_losses_math.py).
SPEC = {"form": "per_item_squared_l2", "symmetric": True, "shift_invariant": True,
        "scale_power": 2, "zero_at_equality": True, "detached": "none"}
DESCRIPTION = "per-item squared L2 between the reconstruction and the item embedding"


def reconstruction_loss(reconstructed: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-item coordinate squared L2 -- the term that keeps the SID decodable.

    This is the RecBole RQ-VAE Eq. (5a) reduction used by the other reproduced
    trees. Plain ``F.mse_loss`` divides by the 768 coordinates, making the
    reconstruction term ~768x smaller than the latent-space quantisation term
    and letting quantisation drive the codebook to a constant (issue #936).
    """
    validate_pair(reconstructed, target, term=NAME)
    return (reconstructed - target).flatten(1).pow(2).sum(1).mean()
