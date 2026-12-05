"""Issue #689: the paper's offline HaMR margins are m_full=0.8, m_partial=0.5.

Reference: QuaSID arXiv:2603.00632v1 Appendix A.2 ("we set the Hamming radius
to R=1 for offline experiments ... with margins m_full=0.8 and m_partial=0.5")
and equations (11)-(12).  The candidate used 0.5/0.3, so a fully colliding
pair at cosine distance 0.6 and a partially colliding pair at 0.4 had a zero
hinge and no encoder gradient.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import quasid  # noqa: E402

M_FULL = 0.8
M_PARTIAL = 0.5


def _pair_at(distance: float, angle: float = 0.0) -> torch.Tensor:
    """Two unit vectors whose cosine distance is exactly ``distance``."""
    cos = 1.0 - float(distance)
    sin = math.sqrt(max(0.0, 1.0 - cos * cos))
    c, s = math.cos(angle), math.sin(angle)
    first = torch.tensor([c, s])
    second = torch.tensor([cos * c - sin * s, cos * s + sin * c])
    return torch.stack([first, second])


def _reference_mask(item_ids: torch.Tensor, positive_pairs: torch.Tensor) -> torch.Tensor:
    """CVPM built without calling the candidate's mask helper."""
    n = item_ids.numel()
    mask = torch.ones(n, n)
    for i in range(n):
        for j in range(n):
            if i == j or int(item_ids[i]) == int(item_ids[j]):
                mask[i, j] = 0.0
    for row, col in positive_pairs.tolist():
        mask[row, col] = 0.0
        mask[col, row] = 0.0
    return mask


def _reference_loss(z: torch.Tensor, sids: torch.Tensor, item_ids: torch.Tensor,
                    positive_pairs: torch.Tensor) -> torch.Tensor:
    """Equations (11)-(12) with the paper margins, reduced as the candidate does."""
    e = F.normalize(z, dim=-1)
    dist = 1.0 - e @ e.t()
    hamming = (sids.unsqueeze(0) != sids.unsqueeze(1)).sum(-1).float()
    mask = _reference_mask(item_ids, positive_pairs)
    full = ((hamming == 0) & (mask > 0)).float()
    partial = ((hamming > 0) & (hamming <= quasid.HAMMING_RADIUS) & (mask > 0)).float()
    loss_full = (full * F.relu(M_FULL - dist)).sum() / (full.sum() + quasid.HAMR_EPSILON)
    loss_partial = (partial * F.relu(M_PARTIAL - dist)).sum() / (partial.sum() + quasid.HAMR_EPSILON)
    return quasid.LAMBDA_FULL * loss_full + quasid.LAMBDA_PARTIAL * loss_partial


def _hamr(z: torch.Tensor, sids: torch.Tensor, item_ids: torch.Tensor,
          positive_pairs: torch.Tensor | None = None) -> torch.Tensor:
    if positive_pairs is None:
        positive_pairs = torch.empty((0, 2), dtype=torch.long)
    return quasid.hamr_loss(z, sids, item_ids, positive_pairs)


def _deterministic_rq():
    """A real RQVAE whose three codebooks give traceable SIDs.

    Levels 1-2 use the zero codeword twice, so every item takes code 0 there
    and the residual is untouched.  Level 3 stores zero and [0.6, 0.8]: a
    latent pointing at [0, 1] takes code 0; one pointing at [0.6, 0.8] takes
    code 1.  That yields Hamming-0 pairs inside each direction and Hamming-1
    pairs across them.
    """
    from model.model import RQVAE
    config = SimpleNamespace(hidden_sizes=[8], codebook_dim=2, codebook_num=3,
                             codebook_size=2, vq_type="vq", beta=0.25,
                             sk_epsilon=0.003, sk_iters=10, dropout=0.0)
    torch.manual_seed(0)
    model = RQVAE(config, in_dim=8)
    with torch.no_grad():
        model.rq.vq_layers[0].embed.weight.zero_()
        model.rq.vq_layers[1].embed.weight.zero_()
        model.rq.vq_layers[2].embed.weight[0].zero_()
        model.rq.vq_layers[2].embed.weight[1].copy_(torch.tensor([0.6, 0.8]))
    return model


def test_the_paper_offline_margins_are_the_candidate_constants():
    assert math.isclose(quasid.MARGIN_FULL, M_FULL, abs_tol=1e-12)
    assert math.isclose(quasid.MARGIN_PARTIAL, M_PARTIAL, abs_tol=1e-12)
    assert quasid.HAMMING_RADIUS == 1


def test_full_collision_at_0_6_is_between_the_old_and_paper_margins():
    z = _pair_at(0.6, angle=0.3).requires_grad_(True)
    sids = torch.tensor([[0, 0, 0], [0, 0, 0]])
    loss = _hamr(z, sids, torch.tensor([1, 2]))
    # Old m_full=0.5: relu(0.5-0.6)=0.  Paper m_full=0.8: 0.2 per ordered pair.
    assert math.isclose(loss.item(), quasid.LAMBDA_FULL * 0.2, abs_tol=1e-6)


def test_partial_collision_at_0_4_is_between_the_old_and_paper_margins():
    z = _pair_at(0.4, angle=0.3).requires_grad_(True)
    sids = torch.tensor([[0, 0, 0], [0, 0, 1]])
    loss = _hamr(z, sids, torch.tensor([1, 2]))
    # Old m_partial=0.3: relu(0.3-0.4)=0.  Paper m_partial=0.5: 0.1 per pair.
    assert math.isclose(loss.item(), quasid.LAMBDA_PARTIAL * 0.1, abs_tol=1e-6)


def test_hinge_is_zero_at_and_beyond_each_paper_margin():
    full = [(0.8, 0.0), (0.799, 0.001), (0.9, 0.0)]
    for distance, hinge in full:
        z = _pair_at(distance)
        sids = torch.tensor([[0, 0, 0], [0, 0, 0]])
        loss = _hamr(z, sids, torch.tensor([1, 2]))
        expected = quasid.LAMBDA_FULL * hinge
        assert abs(loss.item() - expected) <= 2e-6, (distance, loss.item(), expected)

    partial = [(0.5, 0.0), (0.499, 0.001), (0.6, 0.0)]
    for distance, hinge in partial:
        z = _pair_at(distance)
        sids = torch.tensor([[0, 0, 0], [0, 0, 1]])
        loss = _hamr(z, sids, torch.tensor([1, 2]))
        expected = quasid.LAMBDA_PARTIAL * hinge
        assert abs(loss.item() - expected) <= 2e-6, (distance, loss.item(), expected)


def test_eligible_non_collinear_pairs_get_the_paper_hinge_gradient():
    for distance, sids in ((0.6, [[0, 0, 0], [0, 0, 0]]),
                           (0.4, [[0, 0, 0], [0, 0, 1]])):
        z = _pair_at(distance, angle=0.7).requires_grad_(True)
        sids_t = torch.tensor(sids)
        items = torch.tensor([1, 2])
        loss = _hamr(z, sids_t, items)
        loss.backward()

        z_ref = _pair_at(distance, angle=0.7).requires_grad_(True)
        loss_ref = _reference_loss(z_ref, sids_t, items,
                                   torch.empty((0, 2), dtype=torch.long))
        loss_ref.backward()

        assert abs(loss.item() - loss_ref.item()) <= 1e-6
        assert z.grad is not None and torch.isfinite(z.grad).all()
        assert torch.allclose(z.grad, z_ref.grad, atol=1e-6)
        # Both sides of the non-collinear pair carry a nonzero encoder gradient.
        assert z.grad[0].abs().sum() > 0 and z.grad[1].abs().sum() > 0


def test_cvpm_and_out_of_radius_pairs_remain_zero():
    # A constructed positive is excluded even though its SIDs fully collide.
    z = _pair_at(0.1).requires_grad_(True)
    sids = torch.tensor([[0, 0, 0], [0, 0, 0]])
    loss = _hamr(z, sids, torch.tensor([1, 2]), torch.tensor([[0, 1]]))
    loss.backward()
    assert loss.item() == 0.0
    assert z.grad is not None and torch.count_nonzero(z.grad) == 0

    # A repeated item id is excluded as well.
    z = _pair_at(0.1).requires_grad_(True)
    loss = _hamr(z, sids, torch.tensor([5, 5]))
    loss.backward()
    assert loss.item() == 0.0
    assert z.grad is not None and torch.count_nonzero(z.grad) == 0

    # Hamming distance 2 is outside R=1: no full and no partial contribution.
    z = _pair_at(0.1).requires_grad_(True)
    sids_out = torch.tensor([[0, 0, 0], [0, 1, 1]])
    loss = _hamr(z, sids_out, torch.tensor([1, 2]))
    loss.backward()
    assert loss.item() == 0.0
    assert z.grad is not None and torch.count_nonzero(z.grad) == 0


def test_combined_reduction_weights_and_gradient_use_only_the_two_margins():
    z = torch.cat([_pair_at(0.6, 0.0), _pair_at(0.7, 0.9),
                   _pair_at(0.4, 1.7)]).requires_grad_(True)
    sids = torch.tensor([[0, 0, 0], [0, 0, 0],
                         [1, 1, 1], [1, 1, 1],
                         [2, 2, 2], [2, 2, 3]])
    items = torch.arange(6)
    loss = _hamr(z, sids, items)
    loss.backward()

    z_ref = torch.cat([_pair_at(0.6, 0.0), _pair_at(0.7, 0.9),
                       _pair_at(0.4, 1.7)]).requires_grad_(True)
    loss_ref = _reference_loss(z_ref, sids, items,
                               torch.empty((0, 2), dtype=torch.long))
    loss_ref.backward()

    # Two full pairs (dist 0.6, 0.7) and one partial pair (0.4), ordered pairs
    # counted the same way on both sides; weights stay at their current values.
    expected_full = quasid.LAMBDA_FULL * ((0.2 + 0.2 + 0.1 + 0.1) / 4.0)
    expected_partial = quasid.LAMBDA_PARTIAL * ((0.1 + 0.1) / 2.0)
    assert abs(loss.item() - (expected_full + expected_partial)) <= 1e-6
    assert abs(loss.item() - loss_ref.item()) <= 1e-6
    assert torch.allclose(z.grad, z_ref.grad, atol=1e-6)
    for row in range(6):
        assert z.grad[row].abs().sum() > 0


def test_real_rq_hard_codes_and_paper_margins_on_the_trainer_path():
    model = _deterministic_rq()
    z = torch.tensor([[0.0, 0.01], [0.0, 0.02],
                      [0.6, 0.8], [0.6, 0.8]], requires_grad=True)
    model.train()
    sids_train = model.rq(z.detach())[3]
    model.eval()
    sids_eval = model.rq(z.detach())[3]
    assert torch.equal(sids_train, sids_eval)
    assert sids_train.tolist() == [[0, 0, 0], [0, 0, 0], [0, 0, 1], [0, 0, 1]]

    items = torch.arange(4)
    loss = _hamr(z, sids_train, items)
    loss.backward()
    assert math.isclose(loss.item(),
                        quasid.LAMBDA_FULL * 0.8 + quasid.LAMBDA_PARTIAL * 0.3,
                        abs_tol=1e-6)

    z_ref = z.detach().clone().requires_grad_(True)
    loss_ref = _reference_loss(z_ref, sids_train, items,
                               torch.empty((0, 2), dtype=torch.long))
    loss_ref.backward()
    assert abs(loss.item() - loss_ref.item()) <= 1e-6
    assert torch.allclose(z.grad, z_ref.grad, atol=1e-6)

    # Issue #688: train, HaMR and export still see the same hard codes.
    x = torch.randn(8, 8)
    manual = model.rq(model.encoder(x).detach())[3]
    exported = model.get_indices(x)
    assert torch.equal(manual, exported)
