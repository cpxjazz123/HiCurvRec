"""Issue #354 group 1 fixes: per-level residual diversity (#355) and quantised alignment (#357)."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_letter4_rq")
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TREE))
import letter2 as l2  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(16, 16, 16),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_diversity_uses_each_level_residual():
    model = RQVAE(_cfg(), in_dim=32).eval()
    z = torch.randn(8, 32)
    residuals = l2.LetterAux.level_residuals(model, z)
    seen = []
    for layer, r in zip(model.rq.vq_layers, residuals):
        seen.append(float((r - z).norm()))
    # level 1 sees the raw latent, later levels see nonzero residuals that differ from z
    assert seen[0] == 0.0
    assert seen[1] > 0.0 and seen[2] > 0.0


def test_alignment_reads_quantised_output():
    model = RQVAE(_cfg(), in_dim=32)
    emb = torch.randn(2000, 32)
    aux = l2.LetterAux(REPO, "TIGER_2018_letter4_rq", emb, torch.device("cpu"), 1, 0)
    calls = {"q": None}
    original = model.rq.forward

    def spy(x, *a, **k):
        q, ql, u, idx = original(x, *a, **k)
        calls["q"] = q.detach().clone()
        return q, ql, u, idx

    model.rq.forward = spy
    aux.step(model, weight=0.2)
    assert calls["q"] is not None


def test_zero_weight_and_gradients():
    model = RQVAE(_cfg(), in_dim=32)
    emb = torch.randn(2000, 32)
    aux = l2.LetterAux(REPO, "TIGER_2018_letter4_rq", emb, torch.device("cpu"), 1, 0)
    stats = aux.step(model, weight=0.0)
    assert stats["collab"] == 0.0 and stats["div"] == 0.0
    assert all(p.grad is None for p in model.encoder.parameters())
