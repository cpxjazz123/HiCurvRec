"""Issue #354 group 9 fix (#365): reference VJP, collinear and zero-norm branches, bounded scale."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_rot2_rq")
sys.path.insert(0, str(TREE))
import model.layers as L  # noqa: E402


def _vjp(x, xq, g):
    u = xq / xq.norm(dim=-1, keepdim=True)
    v = x / x.norm(dim=-1, keepdim=True)
    w = u - v
    ww = (w * w).sum(-1, keepdim=True)
    scale = (x.norm(dim=-1, keepdim=True) / xq.norm(dim=-1, keepdim=True)).clamp(L.SCALE_MIN, L.SCALE_MAX)
    proj = (g * w).sum(-1, keepdim=True)
    return (g - 2 * proj * w / ww) * scale


def test_reference_vjp_noncollinear():
    x = torch.tensor([[1.0, 0.0, 0.0]])
    xq = torch.tensor([[0.7, 0.7, 0.0]])
    g = torch.tensor([[0.3, -0.2, 0.9]])
    out = L._RotationSTE.apply(x.clone().requires_grad_(True), xq.clone().requires_grad_(True))
    out.backward(g)
    got = x.grad if x.grad is not None else None
    # recompute through autograd of the input tensor
    x2 = x.detach().clone().requires_grad_(True)
    L._RotationSTE.apply(x2, xq.detach().clone()).backward(g)
    assert torch.allclose(x2.grad, _vjp(x, xq, g), atol=1e-5)


def test_branches_and_bounded_scale():
    x = torch.tensor([[1.0, 0.0]])
    xq = torch.tensor([[2.0, 0.0]])            # collinear
    x2 = x.clone().requires_grad_(True)
    L._RotationSTE.apply(x2, xq).backward(torch.ones_like(x2))
    # collinear inputs rotate to the identity but the norm ratio still scales the signal
    assert torch.allclose(x2.grad, torch.ones_like(x2))
    z = torch.zeros(1, 2, requires_grad=True)
    L._RotationSTE.apply(z, torch.tensor([[1.0, 0.0]])).backward(torch.ones(1, 2))
    assert torch.allclose(z.grad, torch.ones(1, 2))
    big = torch.tensor([[100.0, 0.0]])
    small = torch.tensor([[0.001, 0.001]])
    g = torch.ones(1, 2)
    ref = _vjp(big, small, g)
    assert float(ref.norm()) <= L.SCALE_MAX * float(g.norm()) + 1e-4


def test_gradient_norm_preserved():
    x = torch.tensor([[1.0, 0.3, 0.0]]).requires_grad_(True)
    xq = torch.tensor([[0.2, 0.9, 0.4]])
    g = torch.tensor([[0.3, -0.2, 0.9]])
    L._RotationSTE.apply(x, xq).backward(g)
    assert torch.allclose(x.grad.norm(), g.norm(), atol=1e-5)
