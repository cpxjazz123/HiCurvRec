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
    """Eq. (8): d_B(exp(s), exp(s_hat))^2, the squared Poincare distance.

    Both the semantic target and the decoder output are mapped to the ball with
    the same expmap0 (curvature 1) before the distance, so the reconstruction
    term lives in the same geometry as the quantisation terms (issue #658).
    """
    validate_pair(reconstructed, target, term=NAME)
    from hyper_rq import _ball, _squared_poincare
    return _squared_poincare(_ball(target), _ball(reconstructed)).mean()
