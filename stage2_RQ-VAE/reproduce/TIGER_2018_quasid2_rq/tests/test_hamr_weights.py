"""Issue #690: HaMR weights use the paper's public reference 0.2/0.1.

Reference: QuaSID arXiv:2603.00632v1 section 5.6 and Appendix A.2.  The
public Amazon-Beauty reference fixes lambda_full=0.2 and lambda_partial=0.1;
the candidate used 1.0/0.5, a uniform five-times larger HaMR contribution
with identical margins, masks, hard codes and reduction.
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
W_FULL = 0.2
W_PARTIAL = 0.1


def _pair_at(distance: float, angle: float = 0.0) -> torch.Tensor:
    cos = 1.0 - float(distance)
    sin = math.sqrt(max(0.0, 1.0 - cos * cos))
    c, s = math.cos(angle), math.sin(angle)
    first = torch.tensor([c, s])
    second = torch.tensor([cos * c - sin * s, cos * s + sin * c])
    return torch.stack([first, second])


def _reference_mask(item_ids: torch.Tensor, positive_pairs: torch.Tensor) -> torch.Tensor:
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
                    positive_pairs: torch.Tensor | None = None,
                    w_full: float = W_FULL,
                    w_partial: float = W_PARTIAL) -> torch.Tensor:
    if positive_pairs is None:
        positive_pairs = torch.empty((0, 2), dtype=torch.long)
    e = F.normalize(z, dim=-1)
    dist = 1.0 - e @ e.t()
    hamming = (sids.unsqueeze(0) != sids.unsqueeze(1)).sum(-1).float()
    mask = _reference_mask(item_ids, positive_pairs)
    full = ((hamming == 0) & (mask > 0)).float()
    partial = ((hamming > 0) & (hamming <= quasid.HAMMING_RADIUS) & (mask > 0)).float()
    loss_full = (full * F.relu(M_FULL - dist)).sum() / (full.sum() + quasid.HAMR_EPSILON)
    loss_partial = (partial * F.relu(M_PARTIAL - dist)).sum() / (partial.sum() + quasid.HAMR_EPSILON)
    return w_full * loss_full + w_partial * loss_partial


def _hamr(z: torch.Tensor, sids: torch.Tensor, item_ids: torch.Tensor,
          positive_pairs: torch.Tensor | None = None) -> torch.Tensor:
    if positive_pairs is None:
        positive_pairs = torch.empty((0, 2), dtype=torch.long)
    return quasid.hamr_loss(z, sids, item_ids, positive_pairs)


def _deterministic_rq():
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


def test_public_reference_weights_are_the_candidate_constants():
    assert math.isclose(quasid.LAMBDA_FULL, W_FULL, abs_tol=1e-12)
    assert math.isclose(quasid.LAMBDA_PARTIAL, W_PARTIAL, abs_tol=1e-12)
    # The issue changes only the weights; the #689 margins stay fixed.
    assert math.isclose(quasid.MARGIN_FULL, M_FULL, abs_tol=1e-12)
    assert math.isclose(quasid.MARGIN_PARTIAL, M_PARTIAL, abs_tol=1e-12)
    assert quasid.HAMMING_RADIUS == 1


def test_full_weight_is_one_fifth_of_the_old_value_and_matches_the_reference():
    sids = torch.tensor([[0, 0, 0], [0, 0, 0]])
    items = torch.tensor([1, 2])
    z = _pair_at(0.6, 0.7).requires_grad_(True)
    loss = _hamr(z, sids, items)
    loss.backward()

    z_ref = _pair_at(0.6, 0.7).requires_grad_(True)
    ref = _reference_loss(z_ref, sids, items)
    ref.backward()
    z_old = _pair_at(0.6, 0.7).requires_grad_(True)
    old = _reference_loss(z_old, sids, items, w_full=1.0, w_partial=0.5)
    old.backward()

    assert math.isclose(loss.item(), 0.2 * 0.2, abs_tol=1e-6)          # 0.04
    assert math.isclose(old.item(), 1.0 * 0.2, abs_tol=1e-6)           # 0.20
    assert math.isclose(old.item() / loss.item(), 5.0, abs_tol=1e-4)
    assert abs(loss.item() - ref.item()) <= 1e-6
    assert torch.allclose(z.grad, z_ref.grad, atol=1e-6)
    assert torch.allclose(z_old.grad / 5.0, z.grad, atol=1e-6)
    assert z.grad[0].abs().sum() > 0 and z.grad[1].abs().sum() > 0


def test_partial_weight_is_one_fifth_of_the_old_value_and_matches_the_reference():
    sids = torch.tensor([[0, 0, 0], [0, 0, 1]])
    items = torch.tensor([1, 2])
    z = _pair_at(0.4, 0.7).requires_grad_(True)
    loss = _hamr(z, sids, items)
    loss.backward()

    z_ref = _pair_at(0.4, 0.7).requires_grad_(True)
    ref = _reference_loss(z_ref, sids, items)
    ref.backward()
    z_old = _pair_at(0.4, 0.7).requires_grad_(True)
    old = _reference_loss(z_old, sids, items, w_full=1.0, w_partial=0.5)
    old.backward()

    assert math.isclose(loss.item(), 0.1 * 0.1, abs_tol=1e-6)          # 0.01
    assert math.isclose(old.item(), 0.5 * 0.1, abs_tol=1e-6)           # 0.05
    assert math.isclose(old.item() / loss.item(), 5.0, abs_tol=1e-4)
    assert abs(loss.item() - ref.item()) <= 1e-6
    assert torch.allclose(z.grad, z_ref.grad, atol=1e-6)
    assert torch.allclose(z_old.grad / 5.0, z.grad, atol=1e-6)
    assert z.grad[0].abs().sum() > 0 and z.grad[1].abs().sum() > 0


def test_combined_contribution_is_one_fifth_with_the_same_reduction():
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
    ref = _reference_loss(z_ref, sids, items)
    ref.backward()
    z_old = torch.cat([_pair_at(0.6, 0.0), _pair_at(0.7, 0.9),
                       _pair_at(0.4, 1.7)]).requires_grad_(True)
    old = _reference_loss(z_old, sids, items, w_full=1.0, w_partial=0.5)
    old.backward()

    expected_full = W_FULL * ((0.2 + 0.2 + 0.1 + 0.1) / 4.0)           # 0.03
    expected_partial = W_PARTIAL * ((0.1 + 0.1) / 2.0)                 # 0.01
    assert abs(loss.item() - (expected_full + expected_partial)) <= 1e-6
    assert math.isclose(old.item() / loss.item(), 5.0, abs_tol=1e-4)
    assert abs(loss.item() - ref.item()) <= 1e-6
    assert torch.allclose(z.grad, z_ref.grad, atol=1e-6)
    assert torch.allclose(z_old.grad / 5.0, z.grad, atol=1e-6)
    for row in range(6):
        assert z.grad[row].abs().sum() > 0


def test_real_rq_trainer_path_weights_and_cross_entry_codes():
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
    pairs = torch.empty((0, 2), dtype=torch.long)
    loss = _hamr(z, sids_train, items, pairs)
    loss.backward()

    z_ref = z.detach().clone().requires_grad_(True)
    ref = _reference_loss(z_ref, sids_train, items, pairs)
    ref.backward()
    z_old = z.detach().clone().requires_grad_(True)
    old = _reference_loss(z_old, sids_train, items, pairs,
                          w_full=1.0, w_partial=0.5)
    old.backward()

    # Full mean 0.8 and partial mean 0.3 at the fixed 0.8/0.5 margins.
    assert math.isclose(loss.item(), 0.2 * 0.8 + 0.1 * 0.3, abs_tol=1e-6)  # 0.19
    assert math.isclose(old.item(), 1.0 * 0.8 + 0.5 * 0.3, abs_tol=1e-6)  # 0.95
    assert math.isclose(old.item() / loss.item(), 5.0, abs_tol=1e-4)
    assert abs(loss.item() - ref.item()) <= 1e-6
    assert torch.allclose(z.grad, z_ref.grad, atol=1e-6)
    assert torch.allclose(z_old.grad / 5.0, z.grad, atol=1e-6)

    assert torch.equal(quasid.cvpm_mask(items, pairs),
                       _reference_mask(items, pairs))
    x = torch.randn(8, 8)
    assert torch.equal(model.rq(model.encoder(x).detach())[3],
                       model.get_indices(x))


def test_margins_masks_and_out_of_radius_pairs_stay_fixed():
    # Margins still zero at 0.8 / 0.5 and one step inside is still 0.001.
    full_20 = _hamr(_pair_at(0.8), torch.tensor([[0, 0, 0], [0, 0, 0]]),
                    torch.tensor([1, 2]))
    full_19 = _hamr(_pair_at(0.799), torch.tensor([[0, 0, 0], [0, 0, 0]]),
                    torch.tensor([1, 2]))
    partial_10 = _hamr(_pair_at(0.5), torch.tensor([[0, 0, 0], [0, 0, 1]]),
                       torch.tensor([1, 2]))
    partial_09 = _hamr(_pair_at(0.499), torch.tensor([[0, 0, 0], [0, 0, 1]]),
                       torch.tensor([1, 2]))
    assert abs(full_20.item()) <= 1e-6
    assert abs(full_19.item() - W_FULL * 0.001) <= 1e-6
    assert abs(partial_10.item()) <= 1e-6
    assert abs(partial_09.item() - W_PARTIAL * 0.001) <= 1e-6

    # CVPM and out-of-radius pairs remain exactly zero in value and gradient.
    cases = []
    z = _pair_at(0.1).requires_grad_(True)
    case = _hamr(z, torch.tensor([[0, 0, 0], [0, 0, 0]]), torch.tensor([1, 2]),
                 torch.tensor([[0, 1]]))
    case.backward()
    cases.append((case, z))
    z = _pair_at(0.1).requires_grad_(True)
    case = _hamr(z, torch.tensor([[0, 0, 0], [0, 0, 0]]), torch.tensor([5, 5]))
    case.backward()
    cases.append((case, z))
    z = _pair_at(0.1).requires_grad_(True)
    case = _hamr(z, torch.tensor([[0, 0, 0], [0, 1, 1]]), torch.tensor([1, 2]))
    case.backward()
    cases.append((case, z))
    for loss, grad_z in cases:
        assert loss.item() == 0.0
        assert grad_z.grad is not None
        assert torch.count_nonzero(grad_z.grad) == 0
