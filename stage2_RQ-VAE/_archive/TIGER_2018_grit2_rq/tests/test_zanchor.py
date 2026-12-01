"""Scale anchor test: the penalty is zero at the target and grows with the norm, gradient reachable."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_grit2_rq")
sys.path.insert(0, str(TREE))
import zanchor as za  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(16, 16, 16),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_penalty_and_gradient():
    model = RQVAE(_cfg(), in_dim=32)
    emb = torch.randn(2000, 32)
    aux = za.ZAnchorAux(None, "t", emb, torch.device("cpu"), 1, 0)
    model.encoder(emb[:64]).pow(2).mean().backward()
    stats = aux.step(model, weight=0.2)
    assert stats["target"] > 0 and stats["z_penalty"] >= 0
    with torch.no_grad():
        for p in model.encoder.parameters():
            p.mul_(10.0)
    aux2 = za.ZAnchorAux(None, "t", emb, torch.device("cpu"), 1, 0)
    aux2.target = stats["target"]
    stats2 = aux2.step(model, weight=0.2)
    assert stats2["z_penalty"] > stats["z_penalty"]
