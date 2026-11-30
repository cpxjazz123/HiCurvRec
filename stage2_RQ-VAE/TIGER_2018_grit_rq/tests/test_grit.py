"""Issue #354 group 8 tests (GRIT-VQ): hard forward, radius backward, shared transform gradient."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_grit_rq")
sys.path.insert(0, str(TREE))
import model.layers as L  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(16, 16, 16),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_hard_forward_and_radius_backward():
    model = RQVAE(_cfg(), in_dim=32).eval()
    assert isinstance(model.rq, L.GritRQLayer)
    layer = model.rq.vq_layers[0]
    x = torch.randn(4, 32, requires_grad=True)
    q, _, _, idx = layer(x)
    w = layer.transformed()
    assert torch.allclose(q, w[idx])
    q.sum().backward()
    g1 = x.grad.clone()
    x2 = x.detach().clone().requires_grad_(True)
    layer.radius.data.fill_(2.0)
    q2, _, _, _ = layer(x2)
    q2.sum().backward()
    assert not torch.allclose(g1, x2.grad)
    assert layer.radius.grad is not None


def test_shared_transform_gradient():
    model = RQVAE(_cfg(), in_dim=32)
    layer = model.rq.vq_layers[0]
    q, _, _, _ = layer(torch.randn(3, 32))
    q.sum().backward()
    assert model.rq.shared_transform.weight.grad is not None
