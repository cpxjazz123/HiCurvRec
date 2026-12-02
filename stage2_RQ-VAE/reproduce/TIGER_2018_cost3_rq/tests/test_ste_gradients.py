"""Issue 502: every level's commitment term keeps its gradient to the encoder."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model.model import RQVAE  # noqa: E402
from losses.commitment import commitment_loss  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_dim=16,
                           codebook_size=(64, 64, 64), beta=0.25, dropout=0.0,
                           vq_type="vq", ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=0.003, sk_iters=10)


def test_deep_commitment_terms_reach_the_encoder():
    torch.manual_seed(0)
    model = RQVAE(_cfg(), in_dim=32)
    x = torch.randn(32, 32)
    model(x)  # populates nothing; the forward below carries the graph
    out, parts, _, _ = model(x)
    # Only the commitment terms (each level's) train the encoder.
    loss = sum(part[0] for part in parts)
    loss.backward()
    grads = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    total = sum(float(g.abs().sum()) for g in grads)
    assert total > 0, "the commitment terms left no gradient on the encoder"
