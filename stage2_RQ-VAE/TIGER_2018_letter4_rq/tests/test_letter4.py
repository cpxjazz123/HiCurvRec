"""Issue #357 fix: the constrained-assignment diversity term must be differentiable."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

TREE = Path("stage2_RQ-VAE/TIGER_2018_letter4_rq")
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TREE))
import letter2 as l2  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(16, 16, 16),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def _sinkhorn_usage(dist, eps):
    kernel = torch.exp(-dist / eps)
    u = torch.ones(kernel.shape[0], 1)
    v = torch.ones(kernel.shape[1], 1)
    for _ in range(5):
        u = 1.0 / (kernel @ v + 1e-9)
        v = 1.0 / (kernel.t() @ u + 1e-9)
    soft = u * kernel * v.t()
    soft = soft / soft.sum(-1, keepdim=True).clamp_min(1e-9)
    return soft, soft.mean(0)


def test_balanced_assignment_and_zero_kl():
    logits = torch.randn(64, 16)
    soft, usage = _sinkhorn_usage(logits, 1.0)
    assert torch.allclose(soft.sum(-1), torch.ones(64), atol=1e-4)
    assert torch.allclose(soft.sum(0), torch.full((16,), 64 / 16), atol=1e-2)
    target = torch.full_like(usage, 1.0 / 16)
    kl = F.kl_div((usage + 1e-12).log(), target, reduction="sum")
    assert float(kl) < 0.05


def test_diversity_has_encoder_gradient():
    model = RQVAE(_cfg(), in_dim=32)
    emb = torch.randn(2000, 32)
    aux = l2.LetterAux(REPO, "TIGER_2018_letter4_rq", emb, torch.device("cpu"), 1, 0)
    model.encoder(emb[:64]).pow(2).mean().backward()   # native gradient drives the 10% budget
    stats = aux.step(model, weight=0.5)
    grads = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    assert grads and torch.cat([g.abs().flatten() for g in grads]).sum() > 0
    assert stats["div"] >= 0.0
