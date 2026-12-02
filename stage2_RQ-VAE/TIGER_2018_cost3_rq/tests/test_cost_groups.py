"""Issue #492: the CoST contrast runs over mutually exclusive groups of <=256 items."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from losses.cost import COST_GROUP_SIZE, cost_reconstruction_loss  # noqa: E402


def test_groups_are_disjoint_and_weighted():
    torch.manual_seed(0)
    x = torch.randn(300, 8)
    x_hat = torch.randn(300, 8)
    loss = cost_reconstruction_loss(x, x_hat, temperature=0.1)
    a = F.normalize(x, dim=-1)
    b = F.normalize(x_hat, dim=-1)
    parts = []
    weights = []
    for start in range(0, 300, COST_GROUP_SIZE):
        c = a[start:start + COST_GROUP_SIZE]
        r = b[start:start + COST_GROUP_SIZE]
        logits = (c @ r.t()) / 0.1
        labels = torch.arange(c.shape[0])
        parts.append(F.cross_entropy(logits, labels, reduction="sum"))
        weights.append(float(c.shape[0]))
    weight = torch.tensor(weights)
    expected = (torch.stack(parts) * weight).sum() / weight.sum()
    assert torch.allclose(loss, expected, atol=1e-6)


def test_a_positive_only_pairs_with_its_own_group():
    torch.manual_seed(1)
    x = torch.randn(4, 8)
    x_hat = torch.randn(4, 8)
    # With a 2-item group the second row's positive is its own index, so swapping
    # the two decoder outputs inside the group must change the loss.
    loss_a = cost_reconstruction_loss(x, x_hat, temperature=0.1, group_size=2)
    swapped = x_hat.clone()
    swapped[0], swapped[1] = x_hat[1].clone(), x_hat[0].clone()
    loss_b = cost_reconstruction_loss(x, swapped, temperature=0.1, group_size=2)
    assert not torch.isclose(loss_a, loss_b)
