"""Issue #365 aux: rotated commitment backward, norm preservation, zero weight."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_rotaux_rq")
sys.path.insert(0, str(TREE))
import rotaux as ra  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(16, 16, 16),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_forward_equals_mse_and_backward_rotates():
    z = torch.tensor([[1.0, 0.0, 0.0]])
    q = torch.tensor([[0.2, 0.9, 0.4]])
    loss = ra._RotCommit.apply(z.clone().requires_grad_(True), q)
    ref = (z - q).pow(2).mean()
    assert torch.allclose(loss, ref)
    z2 = torch.tensor([[1.0, 0.0, 0.0]], requires_grad=True)
    ra._RotCommit.apply(z2, q).backward()
    base = 2 * (z - q) / z.numel()
    assert torch.allclose(z2.grad.norm(), base.norm(), atol=1e-5)


def test_collinear_identity_and_zero_weight():
    z = torch.tensor([[1.0, 0.0]], requires_grad=True)
    q = torch.tensor([[2.0, 0.0]])
    ra._RotCommit.apply(z, q).backward()
    assert torch.allclose(z.grad, 2 * (z.detach() - q) / z.numel())
    model = RQVAE(_cfg(), in_dim=32)
    emb = torch.randn(2000, 32)
    aux = ra.RotAux(None, "t", emb, torch.device("cpu"), 1, 0)
    assert aux.step(model, weight=0.0)["rot_loss"] == 0.0
    assert all(p.grad is None for p in model.encoder.parameters())
