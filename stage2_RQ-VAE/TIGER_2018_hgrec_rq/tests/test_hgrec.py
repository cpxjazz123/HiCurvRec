"""Issue #354 group 4 tests (HG-Rec): ball containment, near-zero stability, residual stack, export."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_hgrec_rq")
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TREE))
import train_rqvae as t  # noqa: E402  (performs the layer patch)
import hyper_rq as hr  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(64, 32), codebook_num=3, codebook_size=(64, 64, 64),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_ball_and_zero_stability():
    x = torch.tensor([[0.0, 0.0], [0.5, -0.2], [10.0, 10.0]])
    b = hr._ball(x)
    assert (b.norm(dim=-1) < 1.0).all()
    z = torch.zeros(4, 32, requires_grad=True)
    layer = hr.HyperbolicVQLayer(64, 32)
    q, loss, unused, idx = layer(z)
    assert torch.isfinite(q).all() and torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(z.grad).all()


def test_rq_stack_and_export_consistency():
    model = RQVAE(_cfg(), in_dim=768)
    assert isinstance(model.rq.vq_layers[0], hr.HyperbolicVQLayer)
    z = torch.randn(16, 32)
    quant, qloss, unused, codes = model.rq(z)
    assert codes.shape == (16, 3)
    recon = sum(hr._log0(hr._ball(layer.get_code_embs()))[codes[:, l].long()] for l, layer in enumerate(model.rq.vq_layers))
    assert torch.allclose(quant, recon, atol=1e-5)
