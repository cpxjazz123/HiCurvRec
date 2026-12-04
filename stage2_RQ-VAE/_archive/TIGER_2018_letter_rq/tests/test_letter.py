"""Issue #354 group 1 tests: collaborative contrast, usage diversity and gradient routing."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())
REPO = ROOT
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(REPO))
import letter as lt  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(64, 32), codebook_num=3, codebook_size=(64, 64, 64),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_perfect_alignment_is_near_zero():
    z = F.normalize(torch.randn(64, 64), dim=-1)
    logits = z @ z.t() / lt.TEMPERATURE
    loss = F.cross_entropy(logits, torch.arange(64))
    assert float(loss) < 1e-3


def test_diversity_prefers_uniform_usage():
    def neg_entropy(counts):
        p = counts / counts.sum()
        return float(-(p * torch.log(p + 1e-12)).sum())
    uniform = torch.ones(64)
    concentrated = torch.zeros(64); concentrated[0] = 1.0
    assert neg_entropy(uniform) > neg_entropy(concentrated)


def test_aux_uses_collab_table_and_routes_gradients():
    model = RQVAE(_cfg(), in_dim=768)
    emb = torch.randn(9922, 768)
    aux = lt.LetterAux(REPO, "TIGER_2018_letter_rq", emb, torch.device("cpu"), 1, 0)
    assert aux.collab.shape == (9922, 64)
    native = model.encoder(emb[:64])
    native.pow(2).mean().backward()
    stats = aux.step(model, weight=0.2)
    assert np.isfinite(stats["collab_loss"]) and np.isfinite(stats["div_loss"])
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in model.encoder.parameters())
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in aux.proj.parameters())


def test_zero_weight_is_a_no_op():
    model = RQVAE(_cfg(), in_dim=768)
    aux = lt.LetterAux(REPO, "TIGER_2018_letter_rq", torch.randn(9922, 768), torch.device("cpu"), 1, 0)
    stats = aux.step(model, weight=0.0)
    assert stats["collab_loss"] == 0.0 and stats["div_loss"] == 0.0
    assert all(p.grad is None for p in model.encoder.parameters())


def test_collab_table_matches_graph_identity():
    import hashlib, json
    summary = json.loads((REPO / "results/research/issue354/COLLAB_354.json").read_text())
    sha = hashlib.sha256((REPO / "assets/behavior_graph_2018/undirected.npz").read_bytes()).hexdigest()
    data = np.load(REPO / "results/research/issue354/collab_354.npz")
    assert str(data["graph_sha256"]) == sha
