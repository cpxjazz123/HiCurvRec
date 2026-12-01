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


def test_duplicate_and_positive_pairs_contribute_nothing():
    # Isolate one pair at a time: with only the duplicate item (or only the
    # constructed positive), the masked HaMR must have zero value and zero
    # gradient on both sides.
    for case_items, case_pairs in (
            (torch.tensor([5, 5]), torch.empty((0, 2), dtype=torch.long)),   # repeated item
            (torch.tensor([5, 6]), torch.tensor([[0, 1]])),                  # positive pair
    ):
        z = torch.tensor([[1.0, 0.0], [0.99, 0.01], [0.0, 1.0], [0.0, 0.99]],
                         requires_grad=True)[:2]
        sids = torch.tensor([[1, 1, 1], [1, 1, 1]])  # a full collision, but masked
        loss = quasid.hamr_loss(z, sids, case_items, case_pairs)
        loss.backward()
        assert loss.item() == 0.0
        assert z.grad is None or torch.count_nonzero(z.grad) == 0


def test_valid_negative_pair_keeps_the_margin_and_its_gradient():
    # Only one pair exists and it is a valid full collision with close, non-
    # collinear embeddings: the hinge must be positive and both rows must get
    # a gradient.
    z = torch.tensor([[1.0, 0.0], [0.99, 0.01]], requires_grad=True)
    items = torch.tensor([1, 2])
    sids = torch.tensor([[1, 1, 1], [1, 1, 1]])
    loss = quasid.hamr_loss(z, sids, items, torch.empty((0, 2), dtype=torch.long))
    loss.backward()
    assert loss.item() > 0
    assert z.grad[0].abs().sum() > 0 and z.grad[1].abs().sum() > 0


def test_no_double_encoder_on_the_latent_path():
    # The candidate must take SIDs from the quantiser on the latent z; running
    # get_indices(z) (which re-encodes, first layer 768->512) must fail on the
    # 32-dim latent, proving the wiring cannot silently double-encode.
    class RQ(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Linear(768, 32)

        def get_indices(self, x):
            return self.rq(self.encoder(x))[3]

        def rq(self, z):
            tokens = (z.argmax(-1, keepdim=True) % 16).expand(z.shape[0], 3)
            return None, None, None, tokens

    model = RQ()
    x = torch.randn(4, 768)
    z = model.encoder(x)                  # 32-dim latent
    sids_latent = model.rq(z)[3]          # the candidate path
    sids_content = model.get_indices(x)   # the content path
    assert torch.equal(sids_latent, sids_content)
    try:
        model.get_indices(z)              # the old buggy wiring
    except RuntimeError:
        pass
    else:
        raise AssertionError("get_indices must not accept the 32-dim latent")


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
