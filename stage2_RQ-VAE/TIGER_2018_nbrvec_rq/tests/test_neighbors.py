"""Issue #350 mechanism tests: weighted BCE hand values, isolation, degenerate and gradient checks."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import neighbors as nb  # noqa: E402


def test_hand_value_mixed_case():
    target = torch.tensor([[1.0, 0.0, 0.0]])
    logits = torch.tensor([[10.0, -10.0, 0.0]])
    # edge part ~0; non-edge mean = (bce(-10,0)=~0 + bce(0,0)=ln2)/2; weights 0.5/0.5
    expected = 0.5 * 0.0 + 0.5 * ((math.log(2.0)) / 2.0)
    got = float(nb.weighted_bce(logits, target))
    assert abs(got - expected) < 1e-4, (got, expected)


def test_all_zero_logits_equal_ln2():
    target = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    logits = torch.zeros_like(target)
    # item 1: 0.5*ln2 (edge) + 0.5*ln2 (non-edge) = ln2; item 2 (isolated): 0.5*0 + 0.5*ln2
    assert abs(float(nb.weighted_bce(logits, target)) - 0.75 * math.log(2.0)) < 1e-6


def test_isolated_item_does_not_divide_by_zero():
    target = torch.zeros(1, 5)
    logits = torch.zeros_like(target)
    # an isolated item has no edge part: only the 0.5-weighted non-edge mean contributes
    assert abs(float(nb.weighted_bce(logits, target)) - 0.5 * math.log(2.0)) < 1e-6


def test_shape_mismatch_is_rejected():
    try:
        nb.weighted_bce(torch.zeros(2, 3), torch.zeros(2, 4))
        raise AssertionError("shape mismatch must raise")
    except ValueError:
        pass


def test_gradient_is_nonzero_on_edges_and_non_edges():
    target = torch.tensor([[1.0, 0.0, 0.0, 1.0]])
    logits = torch.zeros(1, 4, requires_grad=True)
    loss = nb.weighted_bce(logits, target)
    loss.backward()
    g = logits.grad.detach()
    assert float(g.abs().sum()) > 0
    assert float(g[0, 0]) < 0 and float(g[0, 1]) > 0  # sigmoid(0)-target sign


def test_matrix_is_binary_symmetric_and_isolated_safe():
    m = nb.load_matrix()
    assert m.shape == (9922, 9922)
    assert m.dtype == np.float32
    assert np.isfinite(m).all()
    assert float(np.diag(m).max()) == 0.0
    # symmetric and binary
    sub = m[:200, :200]
    assert np.array_equal(sub, sub.T)
    assert set(np.unique(sub).tolist()) <= {0.0, 1.0}
