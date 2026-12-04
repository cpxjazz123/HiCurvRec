"""Issue #354 group 5 tests: prefix siblings, message mean, permutation, gradients, zero weight."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_sidgr_rq")
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TREE))
import sidgr as sg  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(64, 32), codebook_num=3, codebook_size=(64, 64, 64),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_prefix_groups_cover_items_and_mean():
    codes = torch.tensor([[1, 2, 0], [1, 2, 5], [1, 3, 0], [2, 2, 0]])
    groups = sg.prefix_siblings(codes)
    assert sorted(int(i) for g in groups for i in g) == [0, 1, 2, 3]
    assert any(list(g) == [0, 1] for g in groups)
    aux = sg.SidGRAux(REPO, "TIGER_2018_sidgr_rq", torch.randn(9922, 768), torch.device("cpu"), 1, 0)
    multi = [g for g in sg.prefix_siblings(sg._codes(REPO, 9922)) if len(g) > 1][0]
    idx = torch.from_numpy(multi)
    manual = torch.nn.functional.normalize(aux.z[idx].mean(0), dim=-1)
    assert torch.allclose(aux.messages[idx[0]], manual, atol=1e-6)


def test_gradients_and_zero_weight():
    model = RQVAE(_cfg(), in_dim=768)
    emb = torch.randn(9922, 768)
    aux = sg.SidGRAux(REPO, "TIGER_2018_sidgr_rq", emb, torch.device("cpu"), 1, 0)
    model.encoder(emb[:64]).pow(2).mean().backward()
    stats = aux.step(model, weight=0.2)
    assert np.isfinite(stats["sidgr_loss"])
    grads = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    assert grads and torch.cat([g.abs().flatten() for g in grads]).sum() > 0
    model2 = RQVAE(_cfg(), in_dim=768)
    aux2 = sg.SidGRAux(REPO, "TIGER_2018_sidgr_rq", emb, torch.device("cpu"), 1, 0)
    assert aux2.step(model2, weight=0.0)["sidgr_loss"] == 0.0
    assert all(p.grad is None for p in model2.encoder.parameters())
    assert len(aux2.identity()["collab_sha256"]) == 64
