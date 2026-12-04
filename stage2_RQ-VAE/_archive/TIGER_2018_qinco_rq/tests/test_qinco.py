"""Issue #354 group 10 tests (QINCo): prefix-dependent candidates and reconstruction."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_qinco_rq")
sys.path.insert(0, str(TREE))
import model.layers as qn  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(16, 16, 16),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_prefix_changes_candidates_and_reconstruction():
    model = RQVAE(_cfg(), in_dim=32).eval()
    assert isinstance(model.rq, qn.QincoRQLayer)
    layer = model.rq.vq_layers[1]
    with torch.no_grad():
        layer.partial_proj.weight.normal_(0, 0.1)
    p1 = torch.zeros(2, 32)
    p2 = torch.ones(2, 32) * 0.5
    assert not torch.allclose(layer.candidates(p1)[0, 3], layer.candidates(p2)[0, 3])
    z = torch.randn(4, 32)
    quant, _, _, codes = model.rq(z)
    partial = None
    total = torch.zeros_like(z)
    for l, lay in enumerate(model.rq.vq_layers):
        cand = lay.candidates(partial)
        if cand.dim() == 3:
            picked = cand[torch.arange(4), codes[:, l].long()]
        else:
            picked = cand[codes[:, l].long()]
        total = total + picked
        partial = total
    assert torch.allclose(quant, total, atol=1e-5)


def test_projection_gradient_reachable():
    model = RQVAE(_cfg(), in_dim=32)
    layer = model.rq.vq_layers[1]
    layer.partial_proj.weight.requires_grad_(True)
    cand = layer.candidates(torch.randn(3, 32))
    cand.sum().backward()
    assert layer.partial_proj.weight.grad is not None
