"""Issue #419/#422/#426: QuaSID dual-tower, CVPM item/positive masking and HaMR margins."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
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
    assert mask[0, 2] == 0 and mask[2, 0] == 0      # repeated item
    assert mask[0, 1] == 0 and mask[1, 0] == 0      # constructed positive, both directions
    assert mask[0, 3] == 1                           # a valid negative stays enabled


def test_duplicate_and_positive_pairs_contribute_nothing():
    # A leaf tensor with an independent gradient buffer: a repeated item and a
    # constructed positive must both give loss 0 and an all-zero gradient, and
    # the gradient tensor must actually exist (no vacuous "grad is None" pass).
    for case_items, case_pairs in (
            (torch.tensor([5, 5]), torch.empty((0, 2), dtype=torch.long)),   # repeated item
            (torch.tensor([5, 6]), torch.tensor([[0, 1]])),                  # positive pair
    ):
        z = torch.tensor([[1.0, 0.0], [0.99, 0.01]], requires_grad=True)
        sids = torch.tensor([[1, 1, 1], [1, 1, 1]])  # a full collision, but masked away
        loss = quasid.hamr_loss(z, sids, case_items, case_pairs)
        loss.backward()
        assert loss.item() == 0.0
        assert z.grad is not None
        assert torch.count_nonzero(z.grad) == 0


def test_valid_negative_pair_keeps_the_margin_and_its_gradient():
    z = torch.tensor([[1.0, 0.0], [0.99, 0.01]], requires_grad=True)
    items = torch.tensor([1, 2])
    sids = torch.tensor([[1, 1, 1], [1, 1, 1]])
    loss = quasid.hamr_loss(z, sids, items, torch.empty((0, 2), dtype=torch.long))
    loss.backward()
    assert loss.item() > 0
    assert z.grad is not None
    assert z.grad[0].abs().sum() > 0 and z.grad[1].abs().sum() > 0


def test_full_and_partial_collisions_hit_their_margins():
    base = torch.ones(1, 8)
    z = torch.cat([base, base + 0.01 * torch.ones(1, 8),
                   torch.randn(1, 8), torch.randn(1, 8)]).requires_grad_(True)
    sids = torch.tensor([[1, 2, 3], [1, 2, 3], [4, 5, 6], [7, 8, 9]])
    items = torch.tensor([1, 2, 3, 4])
    loss = quasid.hamr_loss(z, sids, items, torch.empty((0, 2), dtype=torch.long))
    loss.backward()
    assert loss.item() > 0 and z.grad.abs().sum() > 0


def test_real_rqvae_latent_sids_match_content_and_reject_the_double_encode():
    # The real candidate RQVAE with in_dim=768 (not 32): the trainer's wiring
    # takes SIDs from rq(encoder(content)); the content path get_indices(content)
    # must agree bitwise, and get_indices(z) on the latent must be rejected.
    from model.model import RQVAE
    config = SimpleNamespace(hidden_sizes=[512, 256], codebook_dim=32, codebook_num=3,
                             codebook_size=16, vq_type="vq", beta=0.25,
                             sk_epsilon=0.003, sk_iters=10, dropout=0.0)
    torch.manual_seed(0)
    model = RQVAE(config, in_dim=768)
    x = torch.randn(4, 768)
    z = model.encoder(x)
    assert z.shape[-1] == 32
    sids_latent = model.rq(z.detach())[3]
    sids_content = model.get_indices(x)
    if isinstance(sids_content, list):
        sids_content = torch.as_tensor(sids_content)
    assert torch.equal(torch.as_tensor(sids_latent), torch.as_tensor(sids_content))
    try:
        model.get_indices(z)
    except RuntimeError:
        pass
    else:
        raise AssertionError("get_indices must not accept the 32-dim latent")


def test_dual_tower_masks_same_trigger_false_negatives():
    """Issue #657: paper L_cl zeros same-trigger columns n != m in the denominator."""
    torch.manual_seed(0)
    z = torch.randn(4, 8)
    trigger = torch.tensor([0, 2, 1, 3])
    target = torch.tensor([1, 3, 0, 2])
    trigger_ids = torch.tensor([10, 10, 20, 30])
    got = quasid.dual_tower_loss(z, trigger, target, trigger_ids)
    e = F.normalize(z, dim=-1)
    sim = e[trigger] @ e[target].t() / quasid.TEMPERATURE
    same = trigger_ids[:, None].eq(trigger_ids[None, :]) & ~torch.eye(
        4, dtype=torch.bool)
    ref = F.cross_entropy(sim.masked_fill(same, float("-inf")),
                          torch.arange(4))
    assert torch.allclose(got, ref, atol=1e-6)
    unmasked = F.cross_entropy(sim, torch.arange(4))
    assert not torch.allclose(got, unmasked, atol=1e-4)
