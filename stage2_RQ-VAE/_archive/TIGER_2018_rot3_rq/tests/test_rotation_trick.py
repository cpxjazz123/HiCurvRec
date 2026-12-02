"""Issue #392: the Rotation Trick on the main quantisation path.

The reference is the authors' ``get_very_efficient_rotation`` (rotation + rescaling with
the ||q||/||x|| factor); the codebook keeps an independent MSE path on the original
selected embedding.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

TREE = Path("stage2_RQ-VAE/TIGER_2018_rot3_rq")
sys.path.insert(0, str(TREE))
from model.layers import RotationVQLayer  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(16, 16, 16),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def _reference_rotation(x, xq):
    """Port of the authors' vq_vae.py:get_very_efficient_rotation + the rescaling."""
    x = x.view(-1, x.shape[-1]).double()
    xq = xq.view(-1, xq.shape[-1]).double()
    u = x / (x.norm(dim=1, keepdim=True) + 1e-6)
    q_norm = xq.norm(dim=1, keepdim=True)
    q_hat = xq / (q_norm + 1e-6)
    e = x
    w = ((u + q_hat) / (u + q_hat).norm(dim=1, keepdim=True)).detach()
    pre = e - 2 * (e * w).sum(-1, keepdim=True) * w + 2 * (e * u.detach()).sum(-1, keepdim=True) * q_hat
    # The authors rescale by the *original* codeword norm (||q||/||x||, not the unit norm).
    return pre * (q_norm / (x.norm(dim=1, keepdim=True) + 1e-6)).detach()


def test_rotation_value_and_vjp_match_the_reference():
    torch.manual_seed(2)
    layer = RotationVQLayer(16, 32, 0.25, -1.0, -1)
    x = torch.randn(5, 32)
    with torch.no_grad():
        cost = layer._distances(x)
        idx = layer._indices(cost, False)
        xq = layer.get_code_embs()[idx]
    x_grad = x.clone().requires_grad_(True)
    out, _, _, _ = layer(x_grad, False)
    ref = _reference_rotation(x_grad, xq)
    assert torch.allclose(out.double(), ref, atol=1e-5)
    # VJP against the reference's autograd.
    g = torch.randn_like(out)
    (out * g).sum().backward()
    xr = x.clone().double().requires_grad_(True)
    ref2 = _reference_rotation(xr, xq)
    (ref2 * g.double()).sum().backward()
    assert torch.allclose(x_grad.grad.double(), xr.grad, atol=1e-4)


def test_codebook_mse_updates_the_selected_embedding():
    torch.manual_seed(3)
    layer = RotationVQLayer(16, 32, 0.25, -1.0, -1)
    x = torch.randn(6, 32)
    out, quant_loss, _, idx = layer(x, False)
    quant_loss.backward()
    grad = layer.embed.weight.grad
    assert grad is not None
    selected = idx.unique()
    assert grad[selected].abs().sum() > 0


def test_degenerate_inputs_are_finite():
    torch.manual_seed(4)
    layer = RotationVQLayer(16, 32, 0.25, -1.0, -1)
    for x in (torch.zeros(2, 32), torch.ones(2, 32)):
        out, loss, _, _ = layer(x, False)
        assert torch.isfinite(out).all() and torch.isfinite(loss)


def test_reload_keeps_the_indices():
    torch.manual_seed(5)
    model = RQVAE(_cfg(), in_dim=32)
    x = torch.randn(8, 32)
    _, _, _, idx = model.rq(x)
    clone = RQVAE(_cfg(), in_dim=32)
    clone.load_state_dict(model.state_dict())
    _, _, _, idx2 = clone.rq(x)
    assert torch.equal(idx, idx2)
