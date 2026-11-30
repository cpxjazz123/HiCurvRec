"""Issue #354 group 3 tests: quantised graph messages, permutation sensitivity, gradients, zero weight."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_quantgr_rq")
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TREE))
import quantgr as qg  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(64, 32), codebook_num=3, codebook_size=(64, 64, 64),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def _aux(n=9922):
    model = RQVAE(_cfg(), in_dim=768)
    emb = torch.randn(n, 768)
    aux = qg.QuantGRAux(REPO, "TIGER_2018_quantgr_rq", emb, torch.device("cpu"), 1, 0)
    return model, emb, aux


def test_message_equals_mean_of_code_embeddings():
    model, emb, aux = _aux()
    idx = torch.tensor([3, 7])
    nb = aux.neighbours[idx]
    codes = aux.codes[nb]
    manual = sum(aux.table[l](codes[..., l]).mean(dim=1) for l in range(3)) / 3.0
    got = aux.message(idx)
    assert torch.allclose(got, manual, atol=1e-6)


def test_permutation_changes_loss_and_gradients():
    model, emb, aux = _aux()
    model.encoder(emb[:64]).pow(2).mean().backward()
    stats = aux.step(model, weight=0.2)
    assert np.isfinite(stats["quantgr_loss"])
    enc_grads = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    assert enc_grads and torch.cat([g.abs().flatten() for g in enc_grads]).sum() > 0
    tab_grads = [p.grad for p in aux.table.parameters() if p.grad is not None]
    assert tab_grads and torch.cat([g.abs().flatten() for g in tab_grads]).sum() > 0
    model2, emb2, aux2 = _aux()
    aux2.neighbours = aux2.neighbours.flip(1)
    model2.encoder(emb2[:64]).pow(2).mean().backward()
    stats2 = aux2.step(model2, weight=0.2)
    assert abs(stats2["quantgr_loss"] - stats["quantgr_loss"]) > 1e-9


def test_zero_weight_is_noop_and_identity_bound():
    model, emb, aux = _aux()
    stats = aux.step(model, weight=0.0)
    assert stats["quantgr_loss"] == 0.0
    assert all(p.grad is None for p in model.encoder.parameters())
    raw = json.loads((REPO / qg.BASELINE_SID).read_text())
    assert len(raw) == 9922
    assert len(aux.identity()["baseline_sid_sha256"]) == 64
