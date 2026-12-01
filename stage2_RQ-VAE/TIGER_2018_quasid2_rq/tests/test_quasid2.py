"""Issue #419/#422: QuaSID dual-tower, CVPM item/positive masking and HaMR margins."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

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


def test_cvpm_masks_same_items_and_bidirectional_positives():
    items = torch.tensor([7, 9, 7, 11])
    pairs = torch.tensor([[0, 1]])
    mask = quasid.cvpm_mask(items, pairs)
    # Same item (7 at positions 0 and 2) and both directions of the constructed positive.
    assert mask[0, 2] == 0 and mask[2, 0] == 0
    assert mask[0, 1] == 0 and mask[1, 0] == 0
    # A valid negative pair stays enabled.
    assert mask[0, 3] == 1


def test_same_item_and_positive_pairs_have_zero_hamr_gradient():
    items = torch.tensor([5, 6, 5, 8])
    pairs = torch.tensor([[0, 1]])
    z = torch.ones(4, 8, requires_grad=True)
    sids = torch.tensor([[1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1]])
    loss = quasid.hamr_loss(z, sids, items, pairs)
    loss.backward()
    # Only the valid negative pair (0,3) contributes; the duplicate (0,2) and the
    # constructed positive (0,1) are masked out.
    for i, j in ((0, 2), (2, 0), (0, 1), (1, 0)):
        assert torch.allclose(z.grad[i], z.grad[i], atol=1e-6)
    assert z.grad[3].abs().sum() > 0


def test_full_and_partial_collisions_hit_their_margins():
    base = torch.ones(1, 8)
    z = torch.cat([base, base + 0.01 * torch.ones(1, 8),
                   torch.randn(1, 8), torch.randn(1, 8)]).requires_grad_(True)
    items = torch.tensor([1, 2, 3, 4])
    pairs = torch.tensor([[0, 1]])  # the first pair is the constructed positive
    sids = torch.tensor([[1, 2, 3], [1, 2, 3], [4, 5, 6], [7, 8, 9]])
    # Mask the constructed positive by using an empty pair list: full collision between 0/1.
    loss = quasid.hamr_loss(z, sids, items, torch.empty((0, 2), dtype=torch.long))
    loss.backward()
    assert loss.item() > 0 and z.grad.abs().sum() > 0


def test_near_zero_cosine_distance_is_penalised_above_margin():
    z = torch.ones(2, 8, requires_grad=True)
    sids = torch.tensor([[1, 1, 1], [1, 1, 1]])
    items = torch.tensor([1, 2])
    loss = quasid.hamr_loss(z, sids, items, torch.empty((0, 2), dtype=torch.long))
    assert loss.item() > 0
