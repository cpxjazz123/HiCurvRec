import numpy as np
import torch

from curvature import CurvatureTarget


def test_curvature_target_is_hash_bound_and_finite():
    target = CurvatureTarget()
    assert target.features.shape == (9922, 2)
    assert np.isfinite(target.features).all()
    assert target.meta["edge_count"] == 115364
    assert target.meta["truncated"] is True
    assert -2.0 <= target.meta["curvature_min"] <= target.meta["curvature_max"] <= 1.0
    assert target.valid.sum() == 9913
    assert np.all(target.features[~target.valid] == 0)


def test_curvature_target_tensors_and_coverage():
    target = CurvatureTarget()
    features, valid = target.tensors(torch.device("cpu"))
    assert features.dtype == torch.float32 and valid.dtype == torch.bool
    assert torch.equal(features, features.clone())
    assert abs(float(valid.float().mean()) - target.coverage) < 1e-6


def test_each_non_isolated_item_has_a_standardised_signature():
    target = CurvatureTarget()
    values = target.features[target.valid]
    assert np.isfinite(values).all()
    assert values.std() > 0.1
    assert np.unique(target.bucket[target.valid]).size >= 2


def test_curvature_head_gets_finite_nonzero_gradient_and_responds_to_target():
    import torch.nn as nn
    from graphcoord import graph_coordinate_loss
    target = CurvatureTarget()
    features = torch.from_numpy(target.features[:6])
    valid = torch.from_numpy(target.valid[:6])
    head = nn.Linear(256, 2)
    quantized = torch.randn(6, 256, requires_grad=True)
    loss = graph_coordinate_loss(head, quantized, features, valid, weight=0.005, delta=1.0)
    loss.backward()
    assert torch.isfinite(loss)
    assert quantized.grad is not None and torch.isfinite(quantized.grad).all()
    assert float(quantized.grad.norm()) > 0.0
    moved = features.clone(); moved[0] += 1.0
    shifted = graph_coordinate_loss(head, quantized, moved, valid, weight=0.005, delta=1.0)
    assert not torch.equal(loss, shifted)
