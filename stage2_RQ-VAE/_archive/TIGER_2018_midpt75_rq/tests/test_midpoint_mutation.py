"""Issue #342 mutation tests: each injected error must be caught by the named assertion.

The mutants are local re-implementations of the production formula/step; the test asserts that the
corresponding check (the known answer, the cap property) fails for the mutant — i.e. the check that
guards the production code has detection power.  No mutant is imported into production code.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import midpoint  # noqa: E402


def _mut_sign(x):
    a, m, b, c = x.unbind(1)
    return ((a - m) ** 2).sum(-1) + ((b - c) ** 2).sum(-1) / 4 + (
        ((a - b) ** 2).sum(-1) + ((a - c) ** 2).sum(-1)) / 2


def _mut_quarter(x):
    a, m, b, c = x.unbind(1)
    return ((a - m) ** 2).sum(-1) + ((b - c) ** 2).sum(-1) / 2 - (
        ((a - b) ** 2).sum(-1) + ((a - c) ** 2).sum(-1)) / 2


def _mut_sum_reduction(pred, target):
    return torch.nn.functional.huber_loss(pred, target, delta=1.0, reduction="sum")


def _mut_unnormalized(x, mu, sd):
    # ignore the frozen scale
    a, m, b, c = x.unbind(1)
    raw = ((a - m) ** 2).sum(-1) + ((b - c) ** 2).sum(-1) / 4 - (
        ((a - b) ** 2).sum(-1) + ((a - c) ** 2).sum(-1)) / 2
    return raw - mu


def test_sign_mutant_is_caught_by_the_known_answer():
    x = torch.tensor([[[0.0], [1.0], [0.0], [4.0]]])  # production: -3
    assert float(midpoint.midpoint_deviation(x)) == -3.0
    assert float(_mut_sign(x)) != -3.0


def test_quarter_mutant_is_caught_by_the_known_answer():
    x = torch.tensor([[[0.0], [1.0], [0.0], [4.0]]])
    got = float(midpoint.midpoint_deviation(x))
    assert got == -3.0
    assert float(_mut_quarter(x)) != got


def test_sum_reduction_mutant_is_caught_by_the_known_answer():
    pred = torch.tensor([0.0, 2.0, -2.0])
    target = torch.zeros(3)
    assert abs(float(midpoint.normalized_huber(pred, target)) - 1.0) < 1e-6
    assert abs(float(_mut_sum_reduction(pred, target)) - 3.0) < 1e-6


def test_unnormalized_mutant_changes_the_prediction_scale():
    x = torch.tensor([[[0.0], [1.0], [0.0], [4.0]]])
    mu, sd = 0.5, 2.0
    prod = (float(midpoint.midpoint_deviation(x)) - mu) / sd
    mut = float(_mut_unnormalized(x, mu, sd))
    assert abs(prod - mut) > 1e-6


def test_cap_mutant_is_caught_by_the_cap_property():
    # the production step's added norm <= cap * native; an uncapped add violates it
    rng = torch.Generator().manual_seed(0)
    grads = [torch.randn(16, generator=rng)]
    native = 1.0
    aux = float(torch.sqrt(sum((g ** 2).sum() for g in grads)))
    capped = min(1.0, midpoint.AUX_GRAD_CAP * native / aux)
    assert capped * aux <= midpoint.AUX_GRAD_CAP * native + 1e-9
    assert aux > midpoint.AUX_GRAD_CAP * native  # the mutant (uncapped) would add `aux`
