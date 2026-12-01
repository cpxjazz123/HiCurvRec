"""Issue #366 aux: prefix-modulated candidates, contrast gradient, zero weight."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_qincoaux_rq")
sys.path.insert(0, str(TREE))
import qincoaux as qa  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(16, 16, 16),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_modulation_gradients_and_zero_weight():
    model = RQVAE(_cfg(), in_dim=32)
    emb = torch.randn(2000, 32)
    aux = qa.QincoAux(None, "t", emb, torch.device("cpu"), 1, 0)
    model.encoder(emb[:64]).pow(2).mean().backward()
    stats = aux.step(model, weight=0.2)
    assert stats["qinco_loss"] >= 0
    proj_grads = [p.grad for p in aux.proj.parameters() if p.grad is not None]
    assert proj_grads and torch.cat([g.abs().flatten() for g in proj_grads]).sum() > 0
    model2 = RQVAE(_cfg(), in_dim=32)
    aux2 = qa.QincoAux(None, "t", emb, torch.device("cpu"), 1, 0)
    assert aux2.step(model2, weight=0.0)["qinco_loss"] == 0.0
    assert all(p.grad is None for p in model2.encoder.parameters())
