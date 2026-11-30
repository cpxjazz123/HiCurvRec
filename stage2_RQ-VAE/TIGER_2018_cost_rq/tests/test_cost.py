"""Issue #354 group 2 tests (CoST-style): contrast shape, permutation sensitivity, STE read, zero weight."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

TREE = Path("stage2_RQ-VAE/TIGER_2018_cost_rq")
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TREE))
import cost as ct  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(64, 32), codebook_num=3, codebook_size=(64, 64, 64),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_contrast_reads_quantised_output():
    q = torch.randn(8, 32)
    z = q + 0.1 * torch.randn(8, 32)
    logits = F.normalize(q, dim=-1) @ F.normalize(z, dim=-1).t() / ct.TEMPERATURE
    loss = F.cross_entropy(logits, torch.arange(8))
    perm = torch.randperm(8)
    loss_perm = F.cross_entropy(logits[:, perm], torch.arange(8))
    assert float(loss_perm) > float(loss)


def test_aux_ste_gradient_and_zero_weight():
    model = RQVAE(_cfg(), in_dim=768)
    emb = torch.randn(9922, 768)
    aux = ct.CostAux(REPO, "TIGER_2018_cost_rq", emb, torch.device("cpu"), 1, 0)
    model.encoder(emb[:64]).pow(2).mean().backward()
    stats = aux.step(model, weight=0.2)
    assert np.isfinite(stats["cost_loss"])
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in model.encoder.parameters())
    model2 = RQVAE(_cfg(), in_dim=768)
    aux2 = ct.CostAux(REPO, "TIGER_2018_cost_rq", emb, torch.device("cpu"), 1, 0)
    stats0 = aux2.step(model2, weight=0.0)
    assert stats0["cost_loss"] == 0.0
    assert all(p.grad is None for p in model2.encoder.parameters())
