"""Issue #354 group 9 tests (Rotation Trick): hard forward, rotated backward, zero-norm fallback."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_rot_rq")
sys.path.insert(0, str(TREE))
import model.layers as L  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(16, 16, 16),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_hard_forward_and_rotated_backward():
    model = RQVAE(_cfg(), in_dim=32).eval()
    assert isinstance(model.rq, L.RotationRQLayer)
    layer = model.rq.vq_layers[0]
    x = torch.randn(4, 32, requires_grad=True)
    q, _, _, idx = layer(x)
    with torch.no_grad():
        assert torch.allclose(q, layer.get_code_embs()[idx])
    q.sum().backward()
    g_rot = x.grad.clone()
    # plain STE would deliver exactly the incoming gradient (all ones); the rotation proxy scales
    # by ||x||/||x_q|| and rotates inside the (x_q, x) plane, so the signal must differ.
    assert not torch.allclose(g_rot, torch.ones_like(g_rot), atol=1e-4)


def test_zero_norm_fallback():
    func = L._RotationSTE.apply
    x = torch.zeros(2, 4,
                    requires_grad=True)
    xq = torch.zeros(2, 4, requires_grad=True)
    out = func(x, xq)
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
