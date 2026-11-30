"""Issue #354 group 4 tests (OptG-style): codebook decoupling penalty, gradients, zero weight."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_optg_rq")
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TREE))
import optg as og  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(64, 32), codebook_num=3, codebook_size=(64, 64, 64),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_orthogonal_codebooks_zero_and_aligned_large():
    model = RQVAE(_cfg(), in_dim=768)
    aux = og.OptGAux(REPO, "TIGER_2018_optg_rq", torch.zeros(8, 768), torch.device("cpu"), 1, 0)
    with torch.no_grad():
        for l in range(3):
            model.rq.vq_layers[l].embed.weight.zero_()
            model.rq.vq_layers[l].embed.weight[:, l * 8:(l + 1) * 8] = 1.0
    p_orth = float(aux.penalty(model.rq))
    with torch.no_grad():
        for l in range(3):
            model.rq.vq_layers[l].embed.weight.zero_()
            model.rq.vq_layers[l].embed.weight[:, 0:8] = 1.0
    p_align = float(aux.penalty(model.rq))
    assert abs(p_orth) < 1e-5 and p_align > 0.5


def test_gradient_and_zero_weight():
    model = RQVAE(_cfg(), in_dim=768)
    emb = torch.randn(64, 768)
    aux = og.OptGAux(REPO, "TIGER_2018_optg_rq", emb, torch.device("cpu"), 1, 0)
    stats = aux.step(model, weight=0.3)
    grads = [p.grad for p in model.rq.parameters() if p.grad is not None]
    assert np.isfinite(stats["optg_loss"]) and grads
    assert torch.cat([g.abs().flatten() for g in grads]).sum() > 0
    before = [p.clone() for p in model.rq.parameters()]
    model2 = RQVAE(_cfg(), in_dim=768)
    aux2 = og.OptGAux(REPO, "TIGER_2018_optg_rq", emb, torch.device("cpu"), 1, 0)
    assert aux2.step(model2, weight=0.0)["optg_loss"] == 0.0
    assert all(p.grad is None for p in model2.rq.parameters())
    assert all(torch.equal(a, b) for a, b in zip(before, model.rq.parameters()))
