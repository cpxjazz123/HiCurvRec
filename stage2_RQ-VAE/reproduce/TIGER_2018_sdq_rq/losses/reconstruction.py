"""The reconstruction term: the decoder must return the embedding it was given."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ._pairs import validate_pair

NAME = "reconstruction"
# What a test may assume about this formula (see tools/research/stage2/tests/test_losses_math.py).
SPEC = {"form": "squared_l2_per_item", "symmetric": True, "shift_invariant": True,
        "scale_power": 2, "zero_at_equality": True, "detached": "none"}
DESCRIPTION = "per-item squared L2 (sum over dimensions), averaged over items"


def reconstruction_loss(reconstructed: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-item squared L2: ``((x_hat - x) ** 2).sum(-1).mean()``.

    This matches ``nn.MSELoss(reduction="sum") / len(items)`` in the author's
    ``train_sdq_vae.py``; it is D times the elementwise MSE.
    """
    validate_pair(reconstructed, target, term=NAME)
    return (reconstructed - target).pow(2).sum(dim=-1).mean()
