"""Issue #354 group 6 tests: residual ratio, guard against zero residual, gradients, zero weight."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_drq_rq")
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TREE))
import drq as dq  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(64, 32), codebook_num=3, codebook_size=(64, 64, 64),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_ratio_and_zero_guard():
    model = RQVAE(_cfg(), in_dim=768)
    aux = dq.DRQAux(REPO, "TIGER_2018_drq_rq", torch.zeros(8, 768), torch.device("cpu"), 1, 0)
    r = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    class Fake:
        class rq:
            vq_layers: list = []
    fake = Fake()
    class L0:
        def __call__(self, x, c): return x, 0.0, 0.0, None
    class L1:
        def __call__(self, x, c): return 0.5 * x, 0.0, 0.0, None
    class L2:
        def __call__(self, x, c): return 0.5 * x, 0.0, 0.0, None
    fake.rq.vq_layers = [L0(), L1(), L2()]
    ratio, r2 = dq.DRQAux.residual_ratio(fake, r)
    # r1 = 0 (L0 returns x) -> guard keeps the ratio finite
    assert np.isfinite(float(ratio)) and float(ratio) == 0.0


def test_gradient_and_zero_weight():
    model = RQVAE(_cfg(), in_dim=768)
    emb = torch.randn(9922, 768)
    aux = dq.DRQAux(REPO, "TIGER_2018_drq_rq", emb, torch.device("cpu"), 1, 0)
    model.encoder(emb[:64]).pow(2).mean().backward()
    stats = aux.step(model, weight=0.2)
    assert np.isfinite(stats["drq_loss"])
    grads = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    assert grads and torch.cat([g.abs().flatten() for g in grads]).sum() > 0
    model2 = RQVAE(_cfg(), in_dim=768)
    aux2 = dq.DRQAux(REPO, "TIGER_2018_drq_rq", emb, torch.device("cpu"), 1, 0)
    assert aux2.step(model2, weight=0.0)["drq_loss"] == 0.0
    assert all(p.grad is None for p in model2.encoder.parameters())
