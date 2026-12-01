"""Issue #419: QuaSID dual-tower, CVPM masking and HaMR margins."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

TREE = Path("stage2_RQ-VAE/TIGER_2018_quasid2_rq")
sys.path.insert(0, str(TREE))
import quasid  # noqa: E402


def test_dual_tower_gradients_both_sides():
    torch.manual_seed(0)
    z = torch.randn(8, 16, requires_grad=True)
    loss = quasid.dual_tower_loss(z, torch.arange(0, 8, 2), torch.arange(1, 8, 2))
    loss.backward()
    assert z.grad is not None
    assert z.grad[0::2].abs().sum() > 0 and z.grad[1::2].abs().sum() > 0


def test_cvpm_diagonal_has_zero_gradient():
    mask = quasid.cvpm_mask(5, torch.device("cpu"))
    assert mask.diagonal().sum() == 0 and mask.sum() == 20


def test_full_and_partial_collisions_hit_their_margins():
    # Two items with identical SIDs (full collision) and *close* embeddings: the hinge
    # must push them apart.
    base = torch.ones(1, 8)
    z = torch.cat([base, base + 0.01 * torch.ones(1, 8),
                   torch.randn(1, 8), torch.randn(1, 8)]).requires_grad_(True)
    sids = torch.tensor([[1, 2, 3], [1, 2, 3], [4, 5, 6], [7, 8, 9]])
    loss = quasid.hamr_loss(z, sids)
    loss.backward()
    assert loss.item() > 0 and z.grad.abs().sum() > 0


def test_near_zero_cosine_distance_is_penalised_above_margin():
    z = torch.ones(2, 8, requires_grad=True)   # identical directions -> cosine distance 0
    sids = torch.tensor([[1, 1, 1], [1, 1, 1]])
    loss = quasid.hamr_loss(z, sids)
    assert loss.item() > 0  # margin forces separation between the identical embeddings
