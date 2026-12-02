"""Issue #429: the rotation trick hard forward, rotated VJP and codebook boundary."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_rot2_rq")
sys.path.insert(0, str(TREE))
from model.layers import RotVQLayer, commitment_loss, codebook_loss  # noqa: E402
from model.rot import RotationSTE, rotation_matrix  # noqa: E402


def test_hard_forward_is_the_nearest_code():
    torch.manual_seed(0)
    layer = RotVQLayer(16, 8)
    x = torch.randn(5, 8)
    with torch.no_grad():
        idx = torch.cdist(x, layer.get_code_embs()).argmin(-1)
        expected = layer.get_code_embs()[idx]
        out, _, _, tokens = layer(x)
    assert torch.equal(out, expected)
    assert torch.equal(tokens, idx)


def test_backward_matches_the_analytic_rotated_vjp():
    torch.manual_seed(0)
    e = torch.randn(3, 8, requires_grad=True)
    q = torch.randn(3, 8, requires_grad=True)
    grad = torch.randn(3, 8)
    RotationSTE.apply(e, q).backward(grad, retain_graph=True)
    R = rotation_matrix(e.detach(), q.detach())
    scale = (q.detach().norm(dim=-1, keepdim=True) / e.detach().norm(dim=-1, keepdim=True))
    expected = scale * torch.bmm(grad.unsqueeze(1), R).squeeze(1)
    assert torch.allclose(e.grad, expected, atol=1e-5)
    # the codebook receives no decoder gradient: it updates through the VQ loss only.
    assert q.grad is None


def test_degenerate_pairs_stay_finite():
    for e, q in ((torch.zeros(2, 8), torch.randn(2, 8)),
                 (torch.randn(2, 8), torch.zeros(2, 8)),
                 (torch.ones(2, 8), torch.ones(2, 8) * 2.0)):
        e = e.clone().requires_grad_(True)
        q = q.clone()
        RotationSTE.apply(e, q).sum().backward()
        assert e.grad is not None and torch.isfinite(e.grad).all()


def test_codebook_still_updates_through_the_vq_loss():
    layer = RotVQLayer(16, 8)
    x = torch.randn(6, 8)
    out, parts, _, _ = layer(x)
    commit, code = parts
    (out.sum() + 0.25 * (commit + code)).backward()
    assert layer.embed.weight.grad is not None and layer.embed.weight.grad.abs().sum() > 0


def test_checkpoint_reload_reproduces_the_sid():
    torch.manual_seed(0)
    layer = RotVQLayer(16, 8)
    x = torch.randn(4, 8)
    with torch.no_grad():
        tokens = layer(x)[3]
    path = Path("results/research/issue429_rot_checkpoint.pt")
    torch.save(layer.state_dict(), path)
    other = RotVQLayer(16, 8)
    other.load_state_dict(torch.load(path))
    with torch.no_grad():
        assert torch.equal(other(x)[3], tokens)
    path.unlink()
