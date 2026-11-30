"""Hard scale constraint: the encoder output radius is fixed at 1."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_grit2_rq")
sys.path.insert(0, str(TREE))
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(16, 16, 16),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_encoder_radius_is_fixed():
    model = RQVAE(_cfg(), in_dim=32)
    z = model.encoder(torch.randn(8, 32) * 1000.0)
    r = float(model.encoder.radius().detach())
    assert 0.1 <= r <= 1.0
    assert torch.allclose(z.norm(dim=-1), torch.full((8,), r), atol=1e-5)
    z.pow(2).mean().backward()
    assert model.encoder.radius_logit.grad is not None
