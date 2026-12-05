"""Issue #708: DRQ Eq. (2) is per-item squared L2, not MSE over coordinates.

Eq. (2) averages ||x - D(E(x))||_2^2 over items; F.mse_loss additionally
averages over the d coordinates, shrinking the loss and its direct
encoder/decoder gradients by d.  This test exercises the helper used by the
real continuous Stage2 loop, equal-sized chunk accumulation, and the quantizer
separation.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import drqk  # noqa: E402
import train_rqvae  # noqa: E402
from model import RQVAE  # noqa: E402


def _reference(reconstructed, target):
    squared = (reconstructed - target).pow(2)
    if squared.dim() > 1:
        squared = squared.flatten(1).sum(dim=-1)
    return squared.mean()


def _cfg():
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=3, codebook_size=(4, 4, 4),
                           codebook_dim=4, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003,
                           sk_iters=50)


def test_equation2_values_and_old_mse_scale():
    reconstructed = torch.tensor([[1.0, 2.0, 2.0], [0.0, 0.0, 0.0]],
                                 dtype=torch.float64)
    target = torch.zeros_like(reconstructed)
    got = train_rqvae.continuous_reconstruction_loss(reconstructed, target)
    ref = _reference(reconstructed, target)
    old = F.mse_loss(reconstructed, target)
    assert abs(float(got) - 4.5) <= 1e-12
    assert abs(float(ref) - 4.5) <= 1e-12
    assert abs(float(old) - 1.5) <= 1e-12
    assert abs(float(got) - float(old) * 3) <= 1e-12


def test_equation2_direct_gradient():
    torch.manual_seed(1)
    target = torch.randn(5, 7, dtype=torch.float64)
    reconstructed = torch.randn(5, 7, dtype=torch.float64, requires_grad=True)
    loss = train_rqvae.continuous_reconstruction_loss(reconstructed, target)
    loss.backward()
    got = reconstructed.grad.clone()
    ref_input = reconstructed.detach().clone().requires_grad_(True)
    ref = _reference(ref_input, target)
    ref.backward()
    mse_input = reconstructed.detach().clone().requires_grad_(True)
    F.mse_loss(mse_input, target).backward()
    assert abs(float(loss) - float(ref)) <= 1e-12
    assert torch.allclose(got, ref_input.grad, atol=1e-12)
    assert torch.allclose(mse_input.grad * 7, ref_input.grad, atol=1e-12)
    assert not torch.allclose(got, mse_input.grad, atol=1e-6)


def test_real_continuous_path_and_parameter_gradients():
    torch.manual_seed(2)
    model = RQVAE(_cfg(), in_dim=8).eval()
    batch = torch.randn(16, 8)
    reconstructed = drqk.continuous_reconstruction(model, batch)
    loss = train_rqvae.continuous_reconstruction_loss(reconstructed, batch)
    reference = _reference(reconstructed, batch)
    assert abs(float(loss) - float(reference)) <= 1e-6
    loss.backward()
    rq_grads = [p.grad for layer in model.rq.vq_layers for p in layer.parameters()]
    assert all(g is None or float(g.abs().sum()) == 0.0 for g in rq_grads)
    enc = sum(float(p.grad.abs().sum()) for p in model.encoder.parameters()
              if p.grad is not None)
    dec = sum(float(p.grad.abs().sum()) for p in model.decoder.parameters()
              if p.grad is not None)
    assert enc > 0 and dec > 0


def test_equal_chunks_match_a_single_batch():
    torch.manual_seed(3)
    base = RQVAE(_cfg(), in_dim=8).eval()
    batch = torch.randn(4, 8)

    single = copy.deepcopy(base)
    full = train_rqvae.continuous_reconstruction_loss(
        drqk.continuous_reconstruction(single, batch), batch)
    full.backward()
    expected = {name: p.grad.clone() for name, p in single.named_parameters()
                if p.grad is not None}

    chunked = copy.deepcopy(base)
    n_chunks = 2
    for chunk in batch.split(2):
        loss = train_rqvae.continuous_reconstruction_loss(
            drqk.continuous_reconstruction(chunked, chunk), chunk)
        (loss / n_chunks).backward()
    got = {name: p.grad.clone() for name, p in chunked.named_parameters()
           if p.grad is not None}
    assert set(got) == set(expected)
    assert max(float((got[name] - expected[name]).abs().max())
               for name in got) <= 1e-6
