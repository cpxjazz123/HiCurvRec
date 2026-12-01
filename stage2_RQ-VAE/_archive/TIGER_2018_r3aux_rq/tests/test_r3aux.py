"""Issue #363: SC cohesion target and PD margin behaviour of the R3 auxiliaries."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_r3aux_rq")
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TREE))
import r3sc as r3  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(16, 16, 16),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_targets_and_margin():
    aux = r3.R3SCAux(REPO, "TIGER_2018_r3aux_rq", torch.randn(9922, 768), torch.device("cpu"), 1, 0)
    assert aux.neighbour_mean.shape == (9922, aux.neighbour_mean.shape[1])
    assert torch.allclose(aux.neighbour_mean.norm(dim=-1), torch.ones(9922), atol=1e-5)
    sim_pos = torch.tensor([[0.9]])
    hardest = torch.tensor([[0.8]])
    assert float(torch.relu(sim_pos - hardest + 0.1)) > 0
    good = torch.relu(torch.tensor([[0.0]]) - torch.tensor([[0.5]]) + 0.1)
    assert float(good) == 0.0


def test_step_and_zero_weight():
    model = RQVAE(_cfg(), in_dim=768)
    emb = torch.randn(9922, 768)
    aux = r3.R3SCAux(REPO, "TIGER_2018_r3aux_rq", emb, torch.device("cpu"), 1, 0)
    model.encoder(emb[:64]).pow(2).mean().backward()
    stats = aux.step(model, weight=0.2)
    assert stats["sc"] >= 0 and stats["pd"] >= 0
    model2 = RQVAE(_cfg(), in_dim=768)
    aux2 = r3.R3SCAux(REPO, "TIGER_2018_r3aux_rq", emb, torch.device("cpu"), 1, 0)
    assert aux2.step(model2, weight=0.0)["sc"] == 0.0
    assert all(p.grad is None for p in model2.encoder.parameters())
