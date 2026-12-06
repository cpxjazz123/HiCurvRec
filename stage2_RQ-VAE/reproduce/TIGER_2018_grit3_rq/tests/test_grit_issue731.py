"""Issue #731: GRIT radius surrogate, transform, residual and chunk-share regression."""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import train_rqvae  # noqa: E402
from losses import build_loss  # noqa: E402
from model.grit import grit_surrogate, power_radius  # noqa: E402
from model.layers import GritVQLayer  # noqa: E402
from model.model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=2,
                           codebook_size=(8, 8), codebook_dim=4,
                           dropout=0.0, beta=0.25, vq_type="grit",
                           ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=-1.0, sk_iters=-1)


def _chunked(base, batch, sizes, *, old=False, beta=0.25):
    model = copy.deepcopy(base)
    criterion = build_loss(SimpleNamespace(beta=beta))
    total_items = batch.shape[0]
    accumulated = 0.0
    start = 0
    for size in sizes:
        chunk = batch[start:start + size]
        start += size
        reconstructed, parts, _, _ = model(chunk)
        loss, _ = criterion(reconstructed, chunk, parts)
        share = (loss / len(sizes) if old
                 else train_rqvae.chunk_loss_share(loss, chunk.shape[0], total_items))
        share.backward()
        accumulated += float(share.detach())
    grads = {name: p.grad.clone() for name, p in model.named_parameters()
             if p.grad is not None}
    return accumulated, grads


def _single(base, batch, beta=0.25):
    model = copy.deepcopy(base)
    criterion = build_loss(SimpleNamespace(beta=beta))
    reconstructed, parts, _, _ = model(batch)
    loss, _ = criterion(reconstructed, batch, parts)
    loss.backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters()
             if p.grad is not None}
    return float(loss.detach()), grads


def _maxdiff(left, right):
    assert set(left) == set(right)
    return max(float((left[n] - right[n]).abs().max()) for n in left)


def test_radius_forward_and_analytic_gradient():
    torch.manual_seed(0)
    z = torch.randn(3, 5, requires_grad=True)
    z_hat = torch.randn(3, 5)
    q = grit_surrogate(z, z_hat, alpha=0.5)
    assert torch.allclose(q, z_hat, atol=1e-6)
    upstream = torch.randn(3, 5)
    q.mul(upstream).sum().backward()
    d = (z_hat - z).detach()
    rho2 = d.pow(2).sum(1, keepdim=True).clamp_min(1e-12)
    expected = upstream - 0.5 * d * (d * upstream).sum(1, keepdim=True) / rho2
    assert torch.allclose(z.grad, expected, atol=1e-6)
    # The radius is a power, not a detached scalar.
    assert torch.allclose(power_radius(z_hat, z.detach()),
                          (z_hat - z.detach()).norm(dim=1, keepdim=True) ** 0.5)


def test_low_rank_transform_spectral_clip_and_gradient_coupling():
    torch.manual_seed(1)
    layer = GritVQLayer(16, 8)
    with torch.no_grad():
        layer.transform.weight.mul_(20.0)
        layer.embed.weight.normal_()
        layer.mix_a.normal_()
        layer.mix_b.normal_()
    codes = layer.get_code_embs()
    sigma = torch.linalg.matrix_norm(layer.effective_w(), ord=2)
    assert float(sigma) <= 1.0 + 1e-5
    raw = (layer.mix_a @ layer.mix_b.t()) @ layer.embed.weight @ layer.effective_w().t()
    expected = raw / raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    assert torch.allclose(codes, expected, atol=1e-6)
    assert layer.rank == 8 and layer.rank < layer.n_embed
    weights = torch.randn_like(codes)
    (codes * weights).sum().backward()
    for parameter in (layer.transform.weight, layer.embed.weight,
                      layer.mix_a, layer.mix_b):
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0


def test_real_multilayer_grit_reload_and_loss():
    torch.manual_seed(2)
    base = RQVAE(_cfg(), in_dim=4).eval()
    x = torch.randn(48, 4) * 0.1
    base.init_codebook(x)
    assert all(isinstance(layer, GritVQLayer) for layer in base.rq.vq_layers)
    reconstructed, parts, _, tokens = base(x)
    criterion = build_loss(SimpleNamespace(beta=0.25))
    total, components = criterion(reconstructed, x, parts)
    assert abs(float(total.detach()) - float(components["reconstruction"].detach())
               - float(components["quantization"].detach())) <= 1e-7
    clone = RQVAE(_cfg(), in_dim=4)
    clone.load_state_dict(base.state_dict())
    clone.eval()
    with torch.no_grad():
        assert torch.equal(tokens, clone.get_indices(x))
    assert len(parts) == 2


def test_chunk_share_matches_one_batch_and_old_rule_is_biased():
    torch.manual_seed(3)
    base = RQVAE(_cfg(), in_dim=4).eval()
    batch = torch.tensor([[0.05, -0.10, 0.00, 0.02],
                          [1.00, -2.00, 0.50, 0.30],
                          [4.00, 3.00, -5.00, 2.00]]) * 0.1
    expected_loss, expected = _single(base, batch)
    for sizes in ((2, 1), (1, 2), (3,)):
        got_loss, got = _chunked(base, batch, sizes)
        assert abs(got_loss - expected_loss) <= 1e-6
        assert _maxdiff(got, expected) <= 1e-6
    old_loss, old = _chunked(base, batch, (2, 1), old=True)
    assert abs(old_loss - expected_loss) > 1e-4
    assert _maxdiff(old, expected) > 1e-6
