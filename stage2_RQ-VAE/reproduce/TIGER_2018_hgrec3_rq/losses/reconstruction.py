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
    """||x_hat - x||^2 per item -- the base_rq reconstruction the issue keeps.

    The element-mean MSE divided every item by the embedding dimension (768) and
    left the reconstruction at ~2e-4 against the quantisation terms, so the codes
    had almost no reconstruction pressure and collapsed (issue 535's diagnosis);
    the base_rq tree (issue 515) sums over the coordinates before the item mean.
    """
    validate_pair(reconstructed, target, term=NAME)
    return (reconstructed - target).pow(2).sum(-1).mean()
