"""Issue #361: the continuous phase must bypass the residual quantiser (no codebook gradient)."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_drqv_rq")
sys.path.insert(0, str(TREE))
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(16, 16, 16),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_continuous_forward_bypasses_quantiser():
    model = RQVAE(_cfg(), in_dim=32)
    x = torch.randn(8, 32)
    recon = model.decoder(model.encoder(x))
    loss = torch.nn.functional.mse_loss(recon, x)
    loss.backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in model.encoder.parameters())
    rq_grads = [p.grad for p in model.rq.parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0]
    assert not rq_grads, "the quantiser must receive no gradient in the continuous phase"
