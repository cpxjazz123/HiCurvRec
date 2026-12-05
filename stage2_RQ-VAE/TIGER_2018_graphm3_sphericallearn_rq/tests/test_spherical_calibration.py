"""Issue #678: learnable manifold-curvature activation tests."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model import layers


def _cfg(c=0.25, c_max=0.5):
    from types import SimpleNamespace
    return SimpleNamespace(
        hidden_sizes=(8, 16), codebook_num=2, codebook_size=(8, 8),
        codebook_dim=4, dropout=0.0, beta=0.25, vq_type="vq",
        ema_decay=0.99, fix_code_embs=False, sk_epsilon=-1.0,
        sk_iters=-1, spherical_c=c, spherical_c_max=c_max,
    )


def test_learnable_c_is_positive_and_layers_are_spherical():
    rq = layers.RQLayer(_cfg(0.25, 0.5))
    c = rq.curvature_c()
    assert float(c.detach()) > 0.0
    assert abs(float(c.detach()) - 0.25) < 1e-6
    assert rq.curvature_theta is not None
    assert rq.curvature_theta.requires_grad
    assert all(type(layer) is layers.SphericalVQLayer for layer in rq.vq_layers)


def test_curvature_theta_receives_a_nonzero_gradient():
    torch.manual_seed(0)
    rq = layers.RQLayer(_cfg(0.25, 0.5))
    x = torch.randn(16, 4)
    _, quant_loss, _, _ = rq(x)
    quant_loss.backward()
    grad = rq.curvature_theta.grad
    assert grad is not None
    assert torch.isfinite(grad).all()
    assert float(grad.detach().abs()) > 0.0


def test_c_moves_after_an_optimizer_step():
    torch.manual_seed(1)
    rq = layers.RQLayer(_cfg(0.25, 0.5))
    optimizer = torch.optim.SGD(rq.parameters(), lr=0.1)
    before = float(rq.curvature_c().detach())
    x = torch.randn(16, 4)
    _, quant_loss, _, _ = rq(x)
    quant_loss.backward()
    optimizer.step()
    after = float(rq.curvature_c().detach())
    assert after != before
    assert 0.0 < after < 0.5


def test_explicit_zero_curvature_still_selects_frozen_layer():
    rq = layers.RQLayer(_cfg(0.0))
    assert rq.curvature_theta is None
    assert all(type(layer) is layers.VQLayer for layer in rq.vq_layers)


def test_spherical_and_euclidean_assignment_differ_on_a_constructed_sample():
    torch.manual_seed(0)
    spherical_layer = layers.SphericalVQLayer(4, 2, 0.25, -1.0, -1, 0.25)
    euclidean_layer = layers.VQLayer(4, 2, 0.25, -1.0, -1)
    with torch.no_grad():
        weights = torch.tensor([[1.0, 0.0], [0.2, 0.0], [0.0, 1.0], [0.0, 0.2]])
        spherical_layer.embed.weight.copy_(weights)
        euclidean_layer.embed.weight.copy_(weights)
    x = torch.tensor([[0.25, 0.0], [0.0, 0.25]])
    assert not torch.equal(spherical_layer._distances(x).argmin(dim=1),
                           euclidean_layer._distances(x).argmin(dim=1))
