"""TDD tests for v75 c=1 Lorentz hyperbolic RQ-VAE quantization distance."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import distances as D  # noqa: E402
from distances import build_distance  # noqa: E402
from losses import build_loss  # noqa: E402
from model import RQVAE  # noqa: E402
from model.layers import RQLayer  # noqa: E402


def _manual_lorentz_tangent_distance(left: torch.Tensor, right: torch.Tensor,
                                     eps: float = 1e-6) -> torch.Tensor:
    left64 = left.to(dtype=torch.float64)
    right64 = right.to(dtype=torch.float64)
    left_norm = left64.norm(dim=-1, keepdim=True)
    right_norm = right64.norm(dim=-1, keepdim=True)
    cosine = torch.clamp(
        (left64 @ right64.T) / (left_norm @ right_norm.T).clamp_min(eps), -1.0, 1.0
    )
    radial = torch.sinh(0.5 * (left_norm - right_norm.T))
    angular = (
        0.5
        * torch.sinh(left_norm)
        * torch.sinh(right_norm.T)
        * (1.0 - cosine).clamp_min(0.0)
    )
    return 2.0 * torch.asinh(torch.sqrt(radial.square() + angular + eps * eps))


def test_hyperbolic_lorentz_distance_registry_formula_and_boundaries():
    assert "hyperbolic_lorentz" in D.DISTANCES
    import distances.hyperbolic_distance as H

    assert H.NAME == "hyperbolic_lorentz"
    assert H.CURVATURE == 1.0
    assert H.EPS == 1e-6
    metric = build_distance(name="hyperbolic_lorentz")
    assert callable(metric)
    assert build_distance(name="euclidean") is D.DISTANCES["euclidean"]["function"]

    torch.manual_seed(750)
    left = torch.randn(5, 8)
    right = torch.randn(7, 8)
    distance = metric(left, right)
    expected = _manual_lorentz_tangent_distance(left, right)
    assert distance.shape == (5, 7)
    assert bool(torch.isfinite(distance).all())
    assert bool((distance >= 0).all())
    assert torch.allclose(distance.double(), expected, atol=1e-5, rtol=0.0)
    reverse = metric(right, left)
    assert torch.allclose(distance.T.double(), reverse.double(), atol=1e-5, rtol=0.0)
    assert torch.equal(distance, metric(left, right))

    zeros_left = torch.zeros(2, 8)
    zeros_right = torch.zeros(3, 8)
    zero_distance = metric(zeros_left, zeros_right)
    assert bool(torch.isfinite(zero_distance).all())
    assert torch.allclose(
        zero_distance,
        torch.full_like(zero_distance, 2.0 * math.asinh(1e-6)),
        atol=1e-6,
        rtol=0.0,
    )
    mixed_zero = metric(zeros_left, right)
    assert bool(torch.isfinite(mixed_zero).all())
    assert bool((mixed_zero >= 0).all())

    grad_left = left.clone().requires_grad_(True)
    grad_right = right.clone().requires_grad_(True)
    loss = metric(grad_left, grad_right).square().mean()
    loss.backward()
    assert grad_left.grad is not None and bool(torch.isfinite(grad_left.grad).all())
    assert grad_right.grad is not None and bool(torch.isfinite(grad_right.grad).all())
    assert float(grad_left.grad.abs().sum()) > 0.0


def test_hyperbolic_metric_changes_cost_order_vs_euclidean():
    x = torch.tensor([[1.0, 0.0]])
    codebook = torch.tensor([[0.2, 0.0], [1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)]])
    euclidean = build_distance(name="euclidean")(x, codebook)
    hyperbolic = build_distance(name="hyperbolic_lorentz")(x, codebook)
    assert int(euclidean.argmin(dim=-1)) == 1
    assert int(hyperbolic.argmin(dim=-1)) == 0
    assert float(euclidean[0, 1]) < float(euclidean[0, 0])
    assert float(hyperbolic[0, 0]) < float(hyperbolic[0, 1])


def test_quantizer_uses_injected_hyperbolic_metric_and_preserves_assignment_rule():
    input_dim = 8
    cfg = SimpleNamespace(
        hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
        codebook_dim=input_dim, dropout=0.0, beta=0.25, vq_type="vq",
        ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50,
    )
    metric = build_distance(name="hyperbolic_lorentz")
    rq = RQLayer(cfg, distance=metric)
    assert len(rq.vq_layers) == 3
    assert all(layer.distance is metric for layer in rq.vq_layers)
    assert [layer.use_sk for layer in rq.vq_layers] == [False, False, True]
    assert rq.vq_layers[-1].sk_epsilon == 0.003
    assert rq.vq_layers[-1].sk_iters == 50

    calls = []
    original_sinkhorn = rq.vq_layers[-1].sinkhorn

    def wrapped_sinkhorn(values, epsilon=0.003, iterations=5):
        calls.append((epsilon, iterations))
        return original_sinkhorn(values, epsilon, iterations)

    rq.vq_layers[-1].sinkhorn = wrapped_sinkhorn
    rq.train()
    torch.manual_seed(751)
    x = torch.randn(16, input_dim, requires_grad=True)
    quantized, parts, unused, tokens = rq(x)
    assert calls == [(0.003, 50)]
    assert tokens.shape == (16, 3)
    assert bool((tokens >= 0).all()) and bool((tokens < 8).all())
    assert quantized.shape == x.shape and bool(torch.isfinite(quantized).all())
    assert unused >= 0
    loss = sum(term.sum() for layer_parts in parts for term in layer_parts)
    loss = loss + quantized.square().mean()
    loss.backward()
    assert x.grad is not None and bool(torch.isfinite(x.grad).all())
    assert any(
        parameter.grad is not None
        and bool(torch.isfinite(parameter.grad).all())
        and float(parameter.grad.abs().sum()) > 0.0
        for parameter in rq.parameters()
    )

    model_cfg = SimpleNamespace(
        hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
        codebook_dim=input_dim, dropout=0.0, beta=0.25, vq_type="vq",
        ema_decay=0.99, fix_code_embs=False, sk_epsilon=-1.0, sk_iters=-1,
    )
    model = RQVAE(model_cfg, in_dim=input_dim, distance=metric)
    batch = torch.randn(16, input_dim, requires_grad=True)
    reconstructed, quant_parts, _, _, quantized_model = model(batch, return_quantized=True)
    rq_loss, _ = build_loss(model_cfg)(reconstructed, batch, quant_parts)
    total = rq_loss + 0.01 * quantized_model.square().mean()
    total.backward()
    assert bool(torch.isfinite(total))
    assert batch.grad is not None and bool(torch.isfinite(batch.grad).all())
    encoder_grads = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    assert encoder_grads and all(bool(torch.isfinite(g).all()) for g in encoder_grads)
    assert any(float(g.abs().sum()) > 0.0 for g in encoder_grads)
