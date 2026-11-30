"""Issue #364 aux: bounded radius, commitment auxiliary, gradients, zero weight."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_gritaux_rq")
sys.path.insert(0, str(TREE))
import gritaux as ga  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(16, 16, 16),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_radius_and_gradients():
    model = RQVAE(_cfg(), in_dim=32)
    emb = torch.randn(2000, 32)
    aux = ga.GritAux(None, "t", emb, torch.device("cpu"), 1, 0)
    r = float(aux.radius().detach())
    assert 0.0 < r <= 1.0
    model.encoder(emb[:64]).pow(2).mean().backward()
    stats = aux.step(model, weight=0.2)
    assert stats["grit_loss"] >= 0.0 and 0.0 < stats["radius"] <= 1.0
    assert aux.radius_logit.grad is not None
    model2 = RQVAE(_cfg(), in_dim=32)
    aux2 = ga.GritAux(None, "t", emb, torch.device("cpu"), 1, 0)
    assert aux2.step(model2, weight=0.0)["grit_loss"] == 0.0
    assert all(p.grad is None for p in model2.encoder.parameters())
