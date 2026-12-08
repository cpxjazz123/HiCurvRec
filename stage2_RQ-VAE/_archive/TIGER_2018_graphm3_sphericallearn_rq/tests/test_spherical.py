"""Issue #675: spherical maps and quantizer tests."""
from __future__ import annotations
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model import layers, spherical


def _cfg(c: float):
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=2, codebook_size=(8, 8),
                           codebook_dim=4, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=-1.0,
                           sk_iters=-1, spherical_c=c)


def test_c_zero_uses_the_frozen_euclidean_layer():
    rq = layers.RQLayer(_cfg(0.0))
    assert all(type(layer) is layers.VQLayer for layer in rq.vq_layers)


def test_exp_log_are_strict_inverses():
    c = 0.05
    R = spherical.radius(c)
    z = torch.randn(64, 8, dtype=torch.float64)
    z = z / z.norm(dim=1, keepdim=True) * torch.rand(64, 1, dtype=torch.float64) * (0.8 * R)
    u = spherical.exp_map(z, c)
    back = spherical.log_map(u, c)
    assert torch.max(torch.abs(back - z)).item() < 1e-10
    assert torch.all(u.norm(dim=1) <= R + 1e-12)


def test_geodesic_distance_is_symmetric_and_metric():
    c = 0.1
    R = spherical.radius(c)
    u = spherical.project_sphere(torch.randn(6, 8, dtype=torch.float64), c)
    v = spherical.project_sphere(torch.randn(6, 8, dtype=torch.float64), c)
    d = spherical.geodesic_distance(u, v, c)
    assert torch.all(d >= 0.0)
    assert torch.allclose(d, spherical.geodesic_distance(v, u, c).t(), atol=1e-12)
    assert float(d.max()) <= np.pi * R + 1e-9


def test_antipodal_and_small_vectors_are_finite():
    c = 0.1
    R = spherical.radius(c)
    u = torch.zeros(2, 4, dtype=torch.float64)
    u[0, 0] = R
    u[1, 0] = -R
    e = u.clone()
    d = spherical.geodesic_distance(u, e, c)
    assert torch.isfinite(d).all()
    assert float(d[0, 1]) > 0.0


def test_spherical_codebook_keeps_radius():
    torch.manual_seed(0)
    c = 0.05
    layer = layers.SphericalVQLayer(8, 4, 0.25, -1.0, -1, c)
    x = torch.randn(64, 4)
    layer.init_codebook(x, torch.device("cpu"))
    e = spherical.project_sphere(layer.get_code_embs(), c)
    R = spherical.radius(c)
    assert torch.allclose(e.norm(dim=1), torch.full((8,), R), atol=1e-5)
    q = layer.embed_code(torch.arange(8))
    assert torch.isfinite(q).all()


def test_ste_gradient_reaches_encoder_and_codebook():
    torch.manual_seed(1)
    c = 0.05
    layer = layers.SphericalVQLayer(8, 4, 0.25, -1.0, -1, c)
    x = torch.randn(32, 4, requires_grad=True)
    q, loss, _, _ = layer(x)
    loss.backward()
    assert x.grad is not None and float(x.grad.abs().sum()) > 0.0
    assert layer.get_code_embs().grad is not None
    assert float(layer.get_code_embs().grad.abs().sum()) > 0.0


def test_same_norm_different_direction_changes_assignment():
    c = 0.1
    layer = layers.SphericalVQLayer(4, 2, 0.25, -1.0, -1, c)
    with torch.no_grad():
        layer.embed.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]))
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    cost = layer._distances(x)
    assert cost.argmin(dim=1).tolist() == [0, 1]
