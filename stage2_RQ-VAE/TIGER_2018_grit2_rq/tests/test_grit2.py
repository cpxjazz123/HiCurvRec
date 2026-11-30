"""Issue #354 group 8 fix (#364): bounded radius, hard forward, per-item radius signal."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_grit2_rq")
sys.path.insert(0, str(TREE))
import model.layers as L  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(16, 16, 16),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_radius_is_bounded_and_forward_hard():
    model = RQVAE(_cfg(), in_dim=32).eval()
    assert isinstance(model.rq, L.GritRQLayer)
    layer = model.rq.vq_layers[0]
    with torch.no_grad():
        layer.radius_logit.fill_(30.0)
    assert float(layer.radius().detach()) < 1.0 and float(layer.radius().detach()) > 0.99
    with torch.no_grad():
        layer.radius_logit.fill_(-30.0)
    assert float(layer.radius().detach()) > 0.0 and float(layer.radius().detach()) < 0.01
    x = torch.randn(4, 32)
    q, _, _, idx = layer(x)
    with torch.no_grad():
        assert torch.allclose(q, layer.transformed()[idx])


def test_backward_scales_with_bounded_radius():
    model = RQVAE(_cfg(), in_dim=32).eval()
    layer = model.rq.vq_layers[0]
    with torch.no_grad():
        layer.radius_logit.fill_(0.0)      # radius 0.5
    x = torch.randn(5, 32, requires_grad=True)
    q, _, _, _ = layer(x)
    q.sum().backward()
    g = x.grad
    assert torch.allclose(g, torch.full_like(g, 0.5), atol=1e-5)
    assert layer.radius_logit.grad is not None


def test_reconstruction_does_not_reach_the_codebook():
    model = RQVAE(_cfg(), in_dim=32).eval()
    layer = model.rq.vq_layers[0]
    x = torch.randn(4, 32)
    q, _, _, _ = layer(x)
    q.pow(2).mean().backward()
    assert layer.embed.weight.grad is None or float(layer.embed.weight.grad.abs().sum()) == 0.0


def test_shared_transform_is_bounded():
    model = RQVAE(_cfg(), in_dim=32).eval()
    layer = model.rq.vq_layers[0]
    with torch.no_grad():
        layer.shared.weight.mul_(1000.0)
    w = layer.transformed()
    base = layer.get_code_embs()
    ratio = (w.norm(dim=-1) / (base.norm(dim=-1) + 1e-8)).mean()
    assert float(ratio) < 2.0
