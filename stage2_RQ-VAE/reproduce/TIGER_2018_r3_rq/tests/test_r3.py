"""Issue #660: R3-VAE reference projection, dot-product rating and SC/PD."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from r3 import (LAMBDA_METRIC, metric_losses, preference_discrimination,
                rating_weights, reconstruction_loss, reference_projection,
                semantic_cohesion)  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3,
                           codebook_size=(16, 16, 16), codebook_dim=32,
                           dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=0.003, sk_iters=50)


def test_reference_projection_matches_the_paper():
    z = torch.randn(4, 8)
    r = torch.randn(8)
    alpha, e0, base = reference_projection(z, r)
    expected_alpha = (z * r).sum(-1, keepdim=True) / r.pow(2).sum()
    assert torch.allclose(alpha, expected_alpha, atol=1e-6)
    assert torch.allclose(base, expected_alpha * r.unsqueeze(0), atol=1e-6)
    assert torch.allclose(e0, z - base, atol=1e-6)


def test_rating_weights_are_the_normalised_dot_softmax():
    torch.manual_seed(0)
    residual = torch.randn(3, 8)
    codes = torch.randn(16, 8)
    scores, weights = rating_weights(residual, codes)
    ref = F.normalize(residual, dim=-1) @ F.normalize(codes, dim=-1).t()
    assert torch.allclose(scores, ref, atol=1e-6)
    assert torch.allclose(weights, torch.softmax(ref, dim=-1), atol=1e-6)
    assert torch.allclose(weights.sum(-1), torch.ones(3), atol=1e-6)
    picked = weights @ codes
    assert picked.shape == (3, 8)


def test_sc_pd_metric_matches_the_equations():
    q = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
    p = torch.tensor([[1.0, 0.0], [0.8, 0.2], [0.0, 1.0], [0.2, 0.8]])
    cluster = torch.tensor([0, 0, 1, 1])
    sc = semantic_cohesion(q, cluster)
    ref_sc = ((F.normalize(q[:2], dim=-1) @ F.normalize(q[:2], dim=-1).t())[0, 1]
              + (F.normalize(q[2:], dim=-1) @ F.normalize(q[2:], dim=-1).t())[0, 1]) / 2
    assert torch.allclose(sc, ref_sc, atol=1e-6)
    p0 = F.normalize(p[:2].mean(0), dim=-1)
    p1 = F.normalize(p[2:].mean(0), dim=-1)
    pd = torch.log(torch.exp(-2.0 * (1.0 - p0 @ p1)))
    assert torch.allclose(preference_discrimination(p, cluster), pd, atol=1e-6)
    assert torch.allclose(metric_losses(q, p, cluster), -sc + pd, atol=1e-6)


def test_real_forward_gradients_and_reload():
    torch.manual_seed(0)
    model = RQVAE(_cfg(), in_dim=32)
    batch = torch.randn(12, 32)
    recon, metric, _, tokens = model(batch)
    assert tokens.shape == (12, 3)
    assert torch.isfinite(metric)
    loss = reconstruction_loss(recon, batch) + metric
    loss.backward()
    assert model.rq.ref.grad is not None and model.rq.ref.grad.abs().sum() > 0
    assert all(layer.embed.weight.grad is not None
               and layer.embed.weight.grad.abs().sum() > 0
               for layer in model.rq.vq_layers)
    clone = RQVAE(_cfg(), in_dim=32)
    clone.load_state_dict(model.state_dict())
    model.eval()
    clone.eval()
    with torch.no_grad():
        assert torch.equal(model.get_indices(batch), clone.get_indices(batch))
    assert LAMBDA_METRIC == 0.01


def test_init_codebook_clusters_the_reference_residuals():
    torch.manual_seed(0)
    model = RQVAE(_cfg(), in_dim=32)
    x = torch.randn(128, 32)
    model.init_codebook(x)
    for layer in model.rq.vq_layers:
        assert torch.count_nonzero(layer.get_code_embs()) > 0
        assert torch.unique(layer.get_code_embs(), dim=0).shape[0] > 1
