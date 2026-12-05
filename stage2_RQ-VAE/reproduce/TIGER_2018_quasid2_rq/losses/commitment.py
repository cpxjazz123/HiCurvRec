"""The commitment term: the encoder must move towards the code it chose.

    C(x, q) = ||x - sg[q]||_2^2 = sum_d (x_d - sg[q]_d)^2

Issue #687: QuaSID Eq. (5b) sums the squared error over the latent coordinates per
item, so this function returns one value per item. `q` is stopped, so the only thing
this term can move is `x` -- the encoder output.
"""

from __future__ import annotations

import torch
from ._pairs import validate_pair

NAME = "commitment"
#: What a test may assume about this formula (see tools/research/stage2/tests/test_losses_math.py).
SPEC = {"form": "squared_l2_per_item", "symmetric": True, "shift_invariant": True,
        "scale_power": 2, "zero_at_equality": True, "detached": "second"}
DESCRIPTION = "MSE(latent, sg[quantized]): the gradient reaches the ENCODER only"


def commitment_loss(latent: torch.Tensor, quantized: torch.Tensor) -> torch.Tensor:
    """||x - sg[q]||_2^2 per item -- only the encoder moves."""
    validate_pair(latent, quantized, term=NAME)
    return (latent - quantized.detach()).flatten(1).pow(2).sum(-1)
