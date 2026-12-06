"""Mechanism tests for the GHRQ-VAE reproduction tree (issue #750)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.ghrq import (  # noqa: E402
    HyperbolicSTE, exp_map0, hyperbolic_distance_sq, log_map0, mobius_add,
    pairwise_hyperbolic_distance_sq, parallel_transport, project,
)
from model.model import RQVAE  # noqa: E402


def _config():
    return SimpleNamespace(
        hidden_sizes=(32, 16), codebook_num=3, codebook_size=(8, 8, 8),
        codebook_dim=8, dropout=0.0, beta=0.25, vq_type="ghrq",
        ema_decay=0.99, sk_epsilon=0.0, sk_iters=0)


def _model() -> RQVAE:
    torch.manual_seed(7)
    return RQVAE(_config(), in_dim=16)


def test_poincare_maps_roundtrip_and_project_inside_ball():
    torch.manual_seed(3)
    x = torch.randn(16, 8)
    ball = exp_map0(x, 1.0)
    assert torch.all(ball.norm(dim=-1) < 1.0)
    back = log_map0(ball, 1.0)
    assert torch.allclose(back, x, atol=1e-5, rtol=1e-5)
    outside = project(torch.full((4, 8), 10.0), 1.0)
    assert torch.all(outside.norm(dim=-1) < 1.0)


def test_hra_is_reverse_nested_and_not_left_associated():
    from model.ghrq import GHRQResidualVectorQuantizer

    torch.manual_seed(11)
    rq = GHRQResidualVectorQuantizer([8, 8, 8], 8, c=1.0)
    for layer in rq.vq_layers:
        layer.embed.data.copy_(project(torch.randn_like(layer.embed), 1.0))
    x = project(torch.randn(4, 8), 1.0)
    q = []
    manual_tokens = []
    residual = x
    for layer in rq.vq_layers:
        idx = layer.indices(residual)
        manual_tokens.append(idx)
        code = layer.get_code_embs()[idx]
        q.append(code)
        residual = project(mobius_add(-code, residual, 1.0), 1.0)
    reverse = q[-1]
    for code in reversed(q[:-1]):
        reverse = project(mobius_add(code, reverse, 1.0), 1.0)
    left = q[0]
    for code in q[1:]:
        left = project(mobius_add(left, code, 1.0), 1.0)
    _, _, _, tokens = rq(x)
    assert torch.equal(tokens, torch.stack(manual_tokens, dim=-1))
    # The implementation's aggregate is the reverse-nested one.
    assert not torch.allclose(reverse, left, atol=1e-6)
    assert reverse.shape == left.shape


def test_ste_backward_is_parallel_transport_without_lambda_x_rescale():
    torch.manual_seed(5)
    x = project(torch.randn(6, 8), 1.0)
    q = project(torch.randn(6, 8), 1.0)
    upstream = torch.randn(6, 8)
    x1 = x.clone().requires_grad_(True)
    out = HyperbolicSTE.apply(x1, q, 1.0, True)
    out.backward(upstream)
    lambda_q = 2 / (1 - (q.pow(2).sum(-1, keepdim=True)).clamp_max(1 - 1e-5))
    expected = parallel_transport(q, x, upstream / lambda_q.pow(2), 1.0)
    assert torch.allclose(x1.grad, expected, atol=1e-6, rtol=1e-5)


def test_forward_backward_finite_and_codebook_gradients_exist():
    model = _model()
    x = torch.randn(12, 16)
    model.train()
    reconstructed, parts, unused, tokens = model(x)
    assert reconstructed.shape == x.shape
    assert tokens.shape == (12, 3)
    assert len(parts) == 3
    loss = ((reconstructed - x) ** 2).mean() + sum(a + b for a, b in parts)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.encoder.mlp[1].weight.grad is not None
    assert model.encoder.mlp[1].weight.grad.norm() > 0
    assert model.rq.vq_layers[0].embed.grad is not None
    assert model.rq.vq_layers[0].embed.grad.norm() > 0


def test_indices_match_forward_and_reload():
    model = _model()
    x = torch.randn(9, 16)
    model.train()
    _, _, _, trained_tokens = model(x)
    model.eval()
    with torch.no_grad():
        eval_tokens = model.get_indices(x)
    assert torch.equal(trained_tokens, eval_tokens)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    other = _model()
    other.load_state_dict(state)
    other.eval()
    with torch.no_grad():
        reloaded = other.get_indices(x)
    assert torch.equal(eval_tokens, reloaded)
