"""Issue #427: GRIT-VQ hard forward, radius surrogate wall and integrated transform."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model.layers import GritVQLayer, commitment_loss, codebook_loss  # noqa: E402
from model.grit import grit_surrogate  # noqa: E402


def _layer(dim=8, size=16):
    torch.manual_seed(0)
    return GritVQLayer(size, dim)


def test_hard_forward_is_the_transformed_argmin_code():
    layer = _layer()
    x = torch.randn(5, 8)
    with torch.no_grad():
        codes = layer.get_code_embs()
        idx = torch.cdist(x, codes).argmin(-1)
        expected = codes[idx]
        out, _, _, tokens = layer(x)
    assert torch.allclose(out, expected, atol=1e-6)
    assert torch.equal(tokens, idx)


def test_radius_changes_the_encoder_gradient():
    z = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    z_hat = torch.tensor([[0.0, 2.0], [0.5, 0.5]])
    grit_surrogate(z, z_hat, alpha=0.5).sum().backward()
    grit_grad = z.grad.clone()

    z2 = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    ste = z2 + (z_hat - z2).detach()
    ste.sum().backward()
    # The power radius contributes a correction on top of the STE identity, so the
    # encoder gradient must differ from the pure straight-through one.
    assert not torch.allclose(grit_grad, z2.grad)


def test_shared_transform_participates_in_the_optimisation():
    layer = _layer()
    x = torch.randn(6, 8)
    out, parts, _, _ = layer(x)
    commit, code = parts
    (out.sum() + 0.25 * (commit + code)).backward()
    assert layer.transform.weight.grad is not None
    assert layer.transform.weight.grad.abs().sum() > 0
    assert layer.embed.weight.grad is not None and layer.embed.weight.grad.abs().sum() > 0


def test_checkpoint_reload_reproduces_the_sid():
    layer = _layer().eval()
    x = torch.randn(4, 8)
    with torch.no_grad():
        tokens = layer(x)[3]
    path = Path("results/research/issue427_grit_checkpoint.pt")
    torch.save(layer.state_dict(), path)
    other = _layer().eval()
    other.load_state_dict(torch.load(path))
    with torch.no_grad():
        assert torch.equal(other(x)[3], tokens)


def test_integrated_transform_is_row_normalised_low_rank_mew():
    """Issue #661: E' = row_normalise(M E W), M = A B^T of rank r << K."""
    layer = _layer()
    with torch.no_grad():
        layer.embed.weight.copy_(torch.randn_like(layer.embed.weight))
        layer.mix_a.copy_(torch.randn_like(layer.mix_a))
        layer.mix_b.copy_(torch.randn_like(layer.mix_b))
        layer.transform.weight.copy_(torch.eye(8) * 0.5)
    mix = layer.mix_a @ layer.mix_b.t()
    raw = mix @ layer.embed.weight @ layer.effective_w().t()
    ref = raw / raw.norm(dim=-1, keepdim=True)
    assert torch.allclose(layer.get_code_embs(), ref, atol=1e-6)
    assert layer.mix_a.shape == (layer.n_embed, layer.rank)
    assert layer.rank < layer.n_embed


def test_spectral_clip_bounds_effective_w():
    """Issue #661: W is clipped by its spectral norm."""
    layer = _layer()
    with torch.no_grad():
        layer.transform.weight.mul_(20.0)
    sigma = torch.linalg.matrix_norm(layer.effective_w(), ord=2)
    assert float(sigma) <= layer.spectral_bound + 1e-5
