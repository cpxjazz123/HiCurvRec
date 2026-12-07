"""Issue #429: the rotation trick hard forward, rotated VJP and codebook boundary."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

TREE = Path(__file__).resolve().parents[1]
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
    # the author's VQ-VAE branch: additive 1e-6 denominators, stop-grad half-angle
    eps = 1e-6
    ed, qd = e.detach(), q.detach()
    ne, nq = ed.norm(dim=-1, keepdim=True), qd.norm(dim=-1, keepdim=True)
    u = ed / (ne + eps)
    qn = qd / (nq + eps)
    ns = (u + qn).norm(dim=-1, keepdim=True)
    s = torch.where(ns > 0, (u + qn) / ns.clamp_min(torch.finfo(u.dtype).tiny),
                    torch.zeros_like(u))
    scale = nq / (ne + eps)
    g = grad - 2 * (grad * s).sum(-1, keepdim=True) * s
    g = g + 2 * (grad * qn).sum(-1, keepdim=True) * u
    expected = scale * g
    assert torch.allclose(e.grad, expected, atol=1e-5)
    # the codebook receives no decoder gradient: it updates through the VQ loss only.
    assert q.grad is None


def test_author_backward_on_small_and_antipodal_inputs():
    """Issue #623: the small-norm and near-antipodal branches follow the author."""
    torch.manual_seed(4)
    eps = 1e-6
    for dir_e, mag in ((torch.randn(8), 1.0), (torch.randn(8), 1e-7),
                       (-torch.randn(8), 1.0)):
        e = (dir_e / dir_e.norm() * mag).view(1, 8).requires_grad_(True)
        q = (torch.randn(8) * (1.0 if mag > 1e-3 else 1e-9)).view(1, 8)
        grad = torch.randn(1, 8)
        RotationSTE.apply(e, q).backward(grad)
        ed, qd = e.detach(), q.detach()
        ne, nq = ed.norm(dim=-1, keepdim=True), qd.norm(dim=-1, keepdim=True)
        u = ed / (ne + eps)
        qn = qd / (nq + eps)
        ns = (u + qn).norm(dim=-1, keepdim=True)
        s = torch.where(ns > 0,
                        (u + qn) / ns.clamp_min(torch.finfo(u.dtype).tiny),
                        torch.zeros_like(u))
        scale = nq / (ne + eps)
        g = grad - 2 * (grad * s).sum(-1, keepdim=True) * s
        g = g + 2 * (grad * qn).sum(-1, keepdim=True) * u
        assert torch.isfinite(e.grad).all()
        assert torch.allclose(e.grad, scale * g, atol=1e-6)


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
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(layer.state_dict(), path)
    other = RotVQLayer(16, 8)
    other.load_state_dict(torch.load(path))
    with torch.no_grad():
        assert torch.equal(other(x)[3], tokens)
    path.unlink()


def test_exact_antipodal_keeps_the_plane_rotation():
    """Issue #630: an exact antipodal pair rotates its plane by 180 degrees."""
    e = torch.tensor([[1.0, 0.0, 0.0, 0.0]], requires_grad=True)
    q = torch.tensor([[-1.0, 0.0, 0.0, 0.0]])
    grad = torch.tensor([[0.3, 0.7, 0.0, 0.0]])  # u-component and v-component
    RotationSTE.apply(e, q).backward(grad)
    # the plane is span(x, y): both components flip, the orthogonal complement
    # keeps its sign, and the ||q||/||e|| scale is 1.
    expected = torch.tensor([[-0.3, -0.7, 0.0, 0.0]])
    assert torch.allclose(e.grad, expected, atol=1e-6)


def test_exact_antipodal_keeps_complement_and_applies_the_scale():
    """Issue #655: the 180-degree fallback flips the plane, keeps the rest."""
    e = torch.tensor([[1.0, 0.0, 0.0, 0.0]], requires_grad=True)
    q = torch.tensor([[-1.0, 0.0, 0.0, 0.0]])
    grad = torch.tensor([[0.3, 0.7, 0.2, 0.0]])
    RotationSTE.apply(e, q).backward(grad)
    scale = 1.0 / (1.0 + 1e-6)
    expected = scale * torch.tensor([[-0.3, -0.7, 0.2, 0.0]])
    assert torch.allclose(e.grad, expected, atol=1e-6)


def test_exact_antipodal_small_norm_uses_a_unit_axis():
    """Issue #655: the soft-normalised u is not a unit projection axis.

    e=(2e-6, 0, 0), q=-e, g=(1,0,0).  The half-angle sum is zero, so the
    fallback runs.  The geometric 180-degree flip gives -1 along the first
    axis before the overall scale ||q||/(||e||+1e-6) = 2/3, i.e. -2/3 after.
    The old fallback used u=(2/3,0,0), giving 1-2*(2/3)^2 = 1/9 before scale.
    """
    e = torch.tensor([[2e-6, 0.0, 0.0]], requires_grad=True)
    q = -e.detach().clone()
    grad = torch.tensor([[1.0, 0.0, 0.0]])
    RotationSTE.apply(e, q).backward(grad)
    assert torch.allclose(e.grad, torch.tensor([[-2.0 / 3.0, 0.0, 0.0]]),
                          atol=1e-12)
