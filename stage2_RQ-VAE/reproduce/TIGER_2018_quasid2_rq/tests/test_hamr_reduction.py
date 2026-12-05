"""Issue #691: HaMR normalises each collision group by |group| + epsilon.

Reference: QuaSID arXiv:2603.00632v1 section 4.2.2 equation (13):
lambda_full/(|Omega_full|+eps) * sum full hinges
+ lambda_partial/(|Omega_partial|+eps) * sum partial hinges, with eps > 0.
The paper does not publish the value; the candidate fixes 1e-6 and keeps the
denominator in the distance dtype.  The old implementation divided by
max(count, 1), i.e. exactly count for non-empty groups and 1 for empty ones.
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

EPS = 1e-6
M_FULL = 0.8
M_PARTIAL = 0.5
W_FULL = 0.2
W_PARTIAL = 0.1


def _pair_at(distance: float, angle: float = 0.0, dtype=torch.float64) -> torch.Tensor:
    cos = 1.0 - float(distance)
    sin = math.sqrt(max(0.0, 1.0 - cos * cos))
    c, s = math.cos(angle), math.sin(angle)
    first = torch.tensor([c, s], dtype=dtype)
    second = torch.tensor([cos * c - sin * s, cos * s + sin * c], dtype=dtype)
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
                    eps: float = EPS) -> torch.Tensor:
    if positive_pairs is None:
        positive_pairs = torch.empty((0, 2), dtype=torch.long)
    e = F.normalize(z, dim=-1)
    dist = 1.0 - e @ e.t()
    hamming = (sids.unsqueeze(0) != sids.unsqueeze(1)).sum(-1).float()
    mask = _reference_mask(item_ids, positive_pairs)
    full = (hamming == 0) & (mask > 0)
    partial = (hamming > 0) & (hamming <= quasid.HAMMING_RADIUS) & (mask > 0)
    count_full = full.sum().to(dist.dtype) + eps
    count_partial = partial.sum().to(dist.dtype) + eps
    loss_full = (F.relu(M_FULL - dist) * full).sum() / count_full
    loss_partial = (F.relu(M_PARTIAL - dist) * partial).sum() / count_partial
    return W_FULL * loss_full + W_PARTIAL * loss_partial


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


def test_epsilon_is_the_documented_positive_constant():
    assert quasid.HAMR_EPSILON == EPS
    assert EPS > 0


def test_full_group_denominator_is_count_plus_epsilon():
    z = _pair_at(0.6, 0.7)
    sids = torch.tensor([[0, 0, 0], [0, 0, 0]])
    items = torch.tensor([1, 2])
    loss = _hamr(z, sids, items)
    expected = W_FULL * (2 * (M_FULL - 0.6)) / (2 + EPS)
    old = W_FULL * (2 * (M_FULL - 0.6)) / 2
    assert abs(float(loss) - expected) <= 1e-12
    assert old - expected > 1e-8
    assert float(loss) < old - 1e-9


def test_partial_group_denominator_is_count_plus_epsilon():
    z = _pair_at(0.4, 0.7)
    sids = torch.tensor([[0, 0, 0], [0, 0, 1]])
    items = torch.tensor([1, 2])
    loss = _hamr(z, sids, items)
    expected = W_PARTIAL * (2 * (M_PARTIAL - 0.4)) / (2 + EPS)
    old = W_PARTIAL * (2 * (M_PARTIAL - 0.4)) / 2
    assert abs(float(loss) - expected) <= 1e-12
    assert old - expected > 1e-9
    assert float(loss) < old - 1e-10


def test_zero_hinge_pairs_stay_in_the_group_count():
    # Pair (0,1) has an active full hinge; pair (2,3) is a qualified full
    # collision whose distance 0.9 is beyond the 0.8 margin (hinge zero).
    z = torch.cat([_pair_at(0.0, 0.0), _pair_at(0.9, 1.3)])
    sids = torch.tensor([[0, 0, 0], [0, 0, 0], [1, 1, 1], [1, 1, 1]])
    items = torch.arange(4)
    loss = _hamr(z, sids, items)
    expected = W_FULL * (2 * 0.8) / (4 + EPS)
    old = W_FULL * (2 * 0.8) / 4
    assert abs(float(loss) - expected) <= 1e-12
    assert float(loss) < old - 1e-9


def test_groups_with_different_counts_use_their_own_denominators():
    # Items 0,1 full-collide; items 2,3 full-collide; items 4,5 partially
    # collide; all cross pairs have Hamming 3 and are outside R=1.
    z = torch.cat([_pair_at(0.6, 0.0), _pair_at(0.7, 0.9),
                   _pair_at(0.4, 1.7)])
    sids = torch.tensor([[0, 0, 0], [0, 0, 0],
                         [1, 1, 1], [1, 1, 1],
                         [2, 2, 2], [2, 2, 3]])
    items = torch.arange(6)
    loss = _hamr(z, sids, items)
    expected_full = W_FULL * (2 * 0.2 + 2 * 0.1) / (4 + EPS)
    expected_partial = W_PARTIAL * (2 * 0.1) / (2 + EPS)
    assert abs(float(loss) - (expected_full + expected_partial)) <= 1e-12
    # The two groups have different counts; a shared or max(count,1)
    # denominator cannot reproduce both terms.
    old_full = W_FULL * (2 * 0.2 + 2 * 0.1) / 4
    old_partial = W_PARTIAL * (2 * 0.1) / 2
    assert float(loss) < old_full + old_partial - 1e-9


def test_empty_groups_contribute_exact_zero_and_zero_gradient():
    # Both groups empty: Hamming 2 is outside R=1.
    z = _pair_at(0.1, 0.4).requires_grad_(True)
    sids = torch.tensor([[0, 0, 0], [0, 1, 1]])
    loss = _hamr(z, sids, torch.tensor([1, 2]))
    loss.backward()
    assert loss.item() == 0.0
    assert z.grad is not None
    assert torch.count_nonzero(z.grad) == 0

    # Full group empty, partial group present: only the partial term remains.
    z = _pair_at(0.4, 0.7)
    sids = torch.tensor([[0, 0, 0], [0, 0, 1]])
    items = torch.tensor([1, 2])
    loss = _hamr(z, sids, items)
    expected = W_PARTIAL * (2 * (M_PARTIAL - 0.4)) / (2 + EPS)
    assert abs(float(loss) - expected) <= 1e-12

    # Partial group empty, full group present: only the full term remains.
    z = _pair_at(0.6, 0.7)
    sids = torch.tensor([[0, 0, 0], [0, 0, 0]])
    loss = _hamr(z, sids, items)
    expected = W_FULL * (2 * (M_FULL - 0.6)) / (2 + EPS)
    assert abs(float(loss) - expected) <= 1e-12


def test_cvpm_excluded_pairs_are_zero_even_at_zero_distance():
    z = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float64,
                     requires_grad=True)
    sids = torch.tensor([[0, 0, 0], [0, 0, 0]])
    loss = _hamr(z, sids, torch.tensor([1, 2]), torch.tensor([[0, 1]]))
    loss.backward()
    assert loss.item() == 0.0
    assert torch.count_nonzero(z.grad) == 0

    z = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float64,
                     requires_grad=True)
    loss = _hamr(z, sids, torch.tensor([5, 5]))
    loss.backward()
    assert loss.item() == 0.0
    assert torch.count_nonzero(z.grad) == 0


def test_real_rq_trainer_path_matches_the_epsilon_reference():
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
    assert abs(float(loss) - float(ref)) <= 1e-6
    assert torch.allclose(z.grad, z_ref.grad, atol=1e-6)

    # Full mean 0.8 over 4 ordered pairs, partial mean 0.3 over 8.
    expected = W_FULL * (0.8 * 4) / (4 + EPS) + W_PARTIAL * (0.3 * 8) / (8 + EPS)
    assert abs(float(loss) - expected) <= 1e-6
    assert torch.equal(quasid.cvpm_mask(items, pairs),
                       _reference_mask(items, pairs))
    x = torch.randn(8, 8)
    assert torch.equal(model.rq(model.encoder(x).detach())[3],
                       model.get_indices(x))
