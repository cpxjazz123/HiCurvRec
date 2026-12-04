"""Issue #354 group 3 tests (QuaSID): Hamming, conflict masks, CVPM towered gradient, zero weight."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_quasid_rq")
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TREE))
import quasid as qs  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(64, 32), codebook_num=3, codebook_size=(64, 64, 64),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_hamming_and_masks():
    a = torch.tensor([1, 2, 3])
    b = torch.tensor([1, 2, 5])
    assert int(qs.QuaSiDAux.hamming(a, b)) == 1
    codes = torch.tensor([[1, 2, 3], [1, 2, 3], [1, 2, 9], [7, 7, 7]])
    full, part = qs.QuaSiDAux.conflict_masks(codes)
    assert bool(full[0, 1]) and bool(full[1, 0]) and not bool(full[0, 0])
    assert bool(part[0, 2]) or bool(part[2, 0])
    assert not bool(full[0, 2])
    pos = torch.zeros(4, 4, dtype=torch.bool); pos[0, 1] = True; pos[0, 2] = True
    full2, part2 = qs.QuaSiDAux.conflict_masks(codes, pos.to(torch.bool) | pos.t().to(torch.bool))
    assert not bool(full2[0, 1]) and not bool(part2[0, 2])


def test_gradient_and_zero_weight():
    model = RQVAE(_cfg(), in_dim=768)
    emb = torch.randn(9922, 768)
    aux = qs.QuaSiDAux(REPO, "TIGER_2018_quasid_rq", emb, torch.device("cpu"), 1, 0)
    model.encoder(emb[:64]).pow(2).mean().backward()
    stats = aux.step(model, weight=0.2)
    assert np.isfinite(stats["quasid_loss"]) and stats["margin"] > 0
    grads = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    assert grads and torch.cat([g.abs().flatten() for g in grads]).sum() > 0
    tower = [p.grad for p in aux.tower.parameters() if p.grad is not None]
    assert tower and torch.cat([g.abs().flatten() for g in tower]).sum() > 0
    model2 = RQVAE(_cfg(), in_dim=768)
    aux2 = qs.QuaSiDAux(REPO, "TIGER_2018_quasid_rq", emb, torch.device("cpu"), 1, 0)
    assert aux2.step(model2, weight=0.0)["quasid_loss"] == 0.0
    assert all(p.grad is None for p in model2.encoder.parameters())
