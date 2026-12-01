"""Mutation tests: every injected defect must be caught by a named assertion.

Each test builds a deliberately wrong variant of one production rule and asserts that
the same check which guards the production path rejects it.  A crash or import error is
not used as detection; the failure must be the explicit assertion.
"""
from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import hop2diff as H  # noqa: E402
import reference as R  # noqa: E402

SEQUENCES = [[0, 1, 2], [0, 1], [2, 1]]


def _mut_targets(remove_anchor=True, renormalise=True, tie_desc=False, second=0.5):
    edges = H.transition_edges(SEQUENCES, 4)
    links = [dict() for _ in range(4)]
    for left, right, weight in edges.tolist():
        links[left][right] = weight
        links[right][left] = weight
    degree = [sum(row.values()) for row in links]
    out = {}
    for anchor in range(4):
        if degree[anchor] <= 0:
            continue
        p_row = {item: weight / degree[anchor] for item, weight in links[anchor].items()}
        score = dict(p_row)
        for middle, p_weight in p_row.items():
            for item, raw in links[middle].items():
                score[item] = score.get(item, 0.0) + second * p_weight * raw / degree[middle]
        if remove_anchor:
            score.pop(anchor, None)
        ranked = [(item, weight) for item, weight in score.items() if weight > 0]
        ranked.sort(key=lambda pair: (-pair[1], -pair[0]) if tie_desc else (-pair[1], pair[0]))
        ranked = ranked[: H.TOP_K]
        total = sum(weight for _, weight in ranked)
        if renormalise:
            ranked = [(item, weight / total) for item, weight in ranked]
        out[anchor] = ranked
    return out


def test_mutation_softmax_sign_is_caught():
    codebook = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    latent = torch.tensor([[0.9]], dtype=torch.float64)
    mutated = H.coarse_soft_assignment(codebook, latent, temperature=-0.2)
    with pytest.raises(AssertionError):
        assert float(mutated[0, 1]) == pytest.approx(0.9820137900379085, abs=1e-9)


def test_mutation_keeping_anchor_is_caught():
    mutated = _mut_targets(remove_anchor=False)
    assert 0 in [item for item, _ in mutated[0]]
    with pytest.raises(AssertionError):
        assert [item for item, _ in mutated[0]] == [1, 2]


def test_mutation_missing_renormalisation_is_caught():
    mutated = _mut_targets(renormalise=False)
    total = sum(weight for _, weight in mutated[0])
    with pytest.raises(AssertionError):
        assert total == pytest.approx(1.0, abs=1e-6)


def test_mutation_descending_tie_break_is_caught():
    mutated = _mut_targets(tie_desc=True)
    items = [item for item, _ in mutated[1]]
    with pytest.raises(AssertionError):
        assert items == [0, 2]


def test_mutation_reversed_kl_is_caught():
    target = [0.7, 0.2, 0.1]
    model = [0.5, 0.3, 0.2]
    mutated = R.kl_divergence(model, target)
    with pytest.raises(AssertionError):
        assert mutated == pytest.approx(R.kl_divergence(target, model), abs=1e-9)


def test_mutation_missing_denominator_guard_is_caught():
    q_anchor = torch.tensor([[1.0, 0.0]])
    q_support = torch.tensor([[[0.0, 1.0]]])
    dots = (q_support * q_anchor.unsqueeze(1)).sum(dim=-1)
    mutated = (dots / dots.sum(dim=1, keepdim=True)).log()
    assert not torch.isfinite(mutated).all()
    loss, _ = H.diffusion_kl(q_anchor, q_support, torch.tensor([[1.0]]), torch.tensor([[True]]))
    assert torch.isfinite(loss)


def test_mutation_second_order_coefficient_is_caught():
    mutated = _mut_targets(second=0.25)
    probs = [weight for _, weight in mutated[0]]
    with pytest.raises(AssertionError):
        assert probs == pytest.approx([0.8, 0.2], abs=1e-9)


def test_production_table_withstands_all_mutations():
    built = H.build_targets(SEQUENCES, 4)
    rows = {int(a): row for row, a in enumerate(built["anchor_ids"].tolist())}
    assert built["support_ids"][rows[0]].tolist()[:2] == [1, 2]
    assert np.allclose(built["target_probs"].sum(axis=1), 1.0, atol=1e-6)
    assert [int(x) for x in built["support_ids"][rows[1]][:2]] == [0, 2]
    assert np.allclose(built["target_probs"][rows[0], :2], [0.8, 0.2], atol=1e-7)
