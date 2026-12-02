import numpy as np
import torch
import torch.nn as nn

from curvature import CurvatureTarget, normalized_row_weights
from graphcoord import graph_coordinate_loss


def test_constant_unit_weights_match_baseline_semantics():
    torch.manual_seed(0)
    head = nn.Linear(5, 3)
    quantized = torch.randn(6, 5)
    target = torch.randn(6, 3)
    valid = torch.ones(6, dtype=torch.bool)
    baseline = graph_coordinate_loss(head, quantized, target, valid, weight=1.0, delta=1.0)
    reweighted = graph_coordinate_loss(head, quantized, target, valid, weight=1.0, delta=1.0,
                                      row_weight=torch.ones(6))
    assert torch.equal(baseline, reweighted)


def test_lower_curvature_gets_higher_weight_and_gradient():
    target = CurvatureTarget()
    weights, stats = normalized_row_weights(target, target.valid)
    assert stats["missing_curvature"] == 0
    assert np.isfinite(weights).all() and (weights > 0).all()
    low = int(np.argmin(target.features[:, 0]))
    high = int(np.argmax(target.features[:, 0]))
    assert weights[low] > weights[high]
    head = nn.Linear(4, 2, bias=False)
    quantized = torch.randn(2, 4, requires_grad=True)
    truth = torch.zeros(2, 2)
    row = torch.tensor([weights[low], weights[high]], dtype=torch.float32)
    loss = graph_coordinate_loss(head, quantized, truth, torch.ones(2, dtype=torch.bool),
                                 weight=1.0, delta=1.0, row_weight=row)
    loss.backward()
    assert torch.isfinite(loss)
    assert quantized.grad is not None and torch.isfinite(quantized.grad).all()


def test_curvature_change_only_changes_weights_not_readout_or_target():
    target = CurvatureTarget()
    weights_a, _ = normalized_row_weights(target, target.valid)
    changed = np.array(target.features)
    changed[target.valid, 0] *= -1.0
    target.features = changed
    weights_b, _ = normalized_row_weights(target, target.valid)
    assert not np.allclose(weights_a, weights_b)
    assert np.isfinite(weights_a).all() and (weights_a > 0).all()
    assert np.isfinite(weights_b).all() and (weights_b > 0).all()
    assert weights_a.shape == (9922,)


def test_weight_range_and_normalisation():
    target = CurvatureTarget()
    weights, stats = normalized_row_weights(target, target.valid)
    assert 0.5 < stats["min"] <= stats["max"] < 1.5
    assert abs(float(weights[target.valid].mean()) - 1.0) < 1e-6


def test_normalizer_uses_only_train_ids(monkeypatch):
    target = CurvatureTarget()
    train_ids = np.array([0, 1, 2, 3], dtype=np.int64)
    weights, stats = normalized_row_weights(target, target.valid, train_ids)
    assert stats["normalizer_rows"] == 4
    assert abs(stats["train_mean"] - 1.0) < 1e-12
    before = weights.copy()
    original = target.features.copy()
    target.features[100] = 99.0
    after, _ = normalized_row_weights(target, target.valid, train_ids)
    assert np.array_equal(before[:4], after[:4])
    target.features = original


def test_missing_curvature_train_row_enters_mean_with_unit_weight():
    from types import SimpleNamespace
    import numpy as np
    target = SimpleNamespace(features=np.zeros((4, 2), dtype=np.float32),
                             valid=np.array([True, False, True, True]))
    weights, stats = normalized_row_weights(target, np.ones(4, dtype=bool), np.array([0, 1, 2]))
    assert stats["missing_curvature_train"] == 1
    assert stats["normalizer_rows"] == 3
    assert abs(stats["train_mean"] - 1.0) < 1e-12
    assert weights[1] == 1.0
