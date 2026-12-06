"""Issue #745: HypRQ-VAE Poincare math, quantizer and residual recursion."""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model.hyperbolic import PoincareBall  # noqa: E402
from model.hyper_rq import HypResidualVectorQuantizer, HypVectorQuantizer  # noqa: E402
from model.model import RQVAE  # noqa: E402


def _cfg(vq="hyprq"):
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=2, codebook_size=(8, 8),
                           codebook_dim=4, dropout=0.0, beta=0.25, vq_type=vq,
                           ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=0.0, sk_iters=0)


def _small_points(n=12, d=4, seed=3):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, d, generator=g) * 0.15


def test_poincare_exp_log_round_trip_is_finite():
    ball = PoincareBall()
    x = _small_points(32)
    y = ball.expmap0(x)
    assert torch.isfinite(y).all()
    assert torch.all(y.norm(dim=-1) < 1.0)
    back = ball.logmap0(y)
    assert torch.allclose(x, back, atol=1e-6, rtol=1e-6)


def test_mobius_add_matches_the_geoopt_convention_and_distance_is_symmetric():
    ball = PoincareBall()
    x = _small_points(16, seed=4)
    y = _small_points(16, seed=5)
    z = ball.mobius_add(x, y)
    x2 = (x * x).sum(-1, keepdim=True)
    y2 = (y * y).sum(-1, keepdim=True)
    xy = (x * y).sum(-1, keepdim=True)
    expected = (((1 + 2 * xy + y2) * x + (1 - x2) * y)
                / (1 + 2 * xy + x2 * y2))
    assert torch.allclose(z, expected, atol=1e-7)
    assert torch.isfinite(z).all()
    assert torch.all(ball.dist(x, y) >= 0)
    assert torch.allclose(ball.dist(x, y), ball.dist(y, x), atol=1e-7)


def test_hyperbolic_distance_does_not_collapse_to_euclidean():
    ball = PoincareBall()
    x = torch.tensor([[0.8, 0.0, 0.0, 0.0]])
    y = torch.tensor([[-0.8, 0.0, 0.0, 0.0]])
    h = ball.dist(x, y)
    e = (x - y).norm()
    assert float(h) > 2.0 * float(e)


def test_hyp_vq_matches_author_formulas_forward_and_grad():
    torch.manual_seed(11)
    ball = PoincareBall()
    vq = HypVectorQuantizer(8, 4, ball, beta=0.25, sk_epsilon=0.0, sk_iters=0)
    x = ball.expmap0(_small_points(5, seed=9)).requires_grad_(True)
    x_q, (commit, code), unused, idx = vq(x, use_sk=False)
    # independent formulas: nearest codebook point under the Poincare metric
    e = vq.embedding.weight.detach()
    d = ball.dist(x.detach()[:, None, :], e[None, :, :])
    expected_idx = d.argmin(-1)
    assert torch.equal(idx, expected_idx)
    expected_code = e[expected_idx]
    assert torch.allclose(x_q, expected_code, atol=1e-7)
    assert torch.allclose(commit, ((x_q.detach() - x) ** 2).mean())
    assert torch.allclose(code, ((x_q - x.detach()) ** 2).mean())
    loss = commit + 0.25 * code
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert vq.embedding.weight.grad is not None


def test_residual_quantizer_obeys_mobius_recursion():
    torch.manual_seed(12)
    ball = PoincareBall()
    rq = HypResidualVectorQuantizer((8, 8), 4, ball, beta=0.25)
    x = ball.expmap0(_small_points(6, seed=10))
    q, parts, unused, tokens = rq(x, infer_use_sk=True)
    residual = x
    agg = torch.zeros_like(x)
    for level, layer in enumerate(rq.vq_layers):
        code = layer.embedding(tokens[:, level])
        residual = ball.mobius_minus(residual, code)
        agg = ball.mobius_add(agg, code)
    assert torch.allclose(q, agg, atol=1e-7)
    assert len(parts) == 2
    assert unused >= 0


def test_sk_assignment_is_available_and_deterministic():
    torch.manual_seed(13)
    ball = PoincareBall()
    vq = HypVectorQuantizer(8, 4, ball, beta=0.25, sk_epsilon=0.003, sk_iters=20)
    vq.train()
    x = ball.expmap0(_small_points(8, seed=14))
    _, _, _, i1 = vq(x, use_sk=True)
    _, _, _, i2 = vq(x, use_sk=True)
    assert torch.equal(i1, i2)


def test_hyp_kmeans_centres_are_inside_the_ball():
    from model.hyper_rq import hyp_kmeans
    ball = PoincareBall()
    x = ball.expmap0(_small_points(24, seed=15))
    c = hyp_kmeans(x, ball, 4, iters=10)
    assert c.shape == (4, 4)
    assert torch.isfinite(c).all()
    assert torch.all(c.norm(dim=-1) < 1.0)


def test_real_model_reload_keeps_the_sid():
    torch.manual_seed(21)
    model = RQVAE(_cfg(), in_dim=4)
    train = _small_points(24, seed=22) * 0.1
    model.init_codebook(train)
    x = _small_points(10, seed=23)
    before = model.get_indices(x, infer_use_sk=False)
    clone = RQVAE(_cfg(), in_dim=4)
    clone.load_state_dict(model.state_dict())
    after = clone.get_indices(x, infer_use_sk=False)
    assert torch.equal(before, after)
    out, parts, unused, tokens = model(x)
    assert out.shape == x.shape and tokens.shape[0] == x.shape[0]
    loss = (out - x).pow(2).mean() + sum(a + 0.25 * b for a, b in parts) / len(parts)
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
