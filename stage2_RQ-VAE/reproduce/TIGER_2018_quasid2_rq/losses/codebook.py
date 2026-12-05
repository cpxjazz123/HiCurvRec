"""The codebook term: the chosen code must move towards the encoder's output.

    Q(x, q) = ||q - sg[x]||_2^2 = sum_d (q_d - sg[x]_d)^2

Issue #687: QuaSID Eq. (5b) sums the squared error over the latent coordinates per
item, so this function returns one value per item and `quantization_total` sums the
levels and averages the batch. `x` is stopped, so the only thing this term can move
is `q` -- the codebook entry.
"""

from __future__ import annotations

import torch
from ._pairs import validate_pair

NAME = "codebook"
#: What a test may assume about this formula (see tools/research/stage2/tests/test_losses_math.py).
SPEC = {"form": "squared_l2_per_item", "symmetric": True, "shift_invariant": True,
        "scale_power": 2, "zero_at_equality": True, "detached": "first"}
DESCRIPTION = "MSE(quantized, sg[latent]): the gradient reaches the CODEBOOK only"


def codebook_loss(latent: torch.Tensor, quantized: torch.Tensor) -> torch.Tensor:
    """||q - sg[x]||_2^2 per item -- only the codebook moves."""
    validate_pair(quantized, latent.detach(), term=NAME)
    return (quantized - latent.detach()).flatten(1).pow(2).sum(-1)
