"""Issue #354 group 7 tests (R3-VAE): reference-guided selection, top-K residual, reference gradient."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_r3_rq")
sys.path.insert(0, str(TREE))
import model.layers as L  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(16, 16, 16),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_reference_guides_selection_and_residual():
    model = RQVAE(_cfg(), in_dim=32)
    assert isinstance(model.rq, L.R3RQLayer)
    layer = model.rq.vq_layers[0]
    emb = layer.get_code_embs()
    with torch.no_grad():
        layer.ref.copy_(emb[3])
    x = emb[3].clone().view(1, -1)
    q, loss, _, idx = layer(x)
    assert int(idx.view(-1)[0]) == 3
    assert q.norm() <= x.norm() + 1e-3


def test_reference_gradient():
    model = RQVAE(_cfg(), in_dim=32)
    layer = model.rq.vq_layers[0]
    q, loss, _, _ = layer(torch.randn(3, 32))
    loss.backward()
    assert layer.ref.grad is not None
