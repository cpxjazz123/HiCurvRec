"""Issue #693: the reconstruction term is per-item coordinate squared L2.

Reference: QuaSID arXiv:2603.00632v1 section 4.1 equation (5a):
1/|B| sum_i l_rec(x_hat_i, x_i), with l_rec the L2 loss; the locked framework
reference (RQ-VAE-Recommender) sums squared differences over coordinates and
averages over items.  The candidate used F.mse_loss, which also averages over
the D coordinates, so its value and direct encoder/decoder gradient were 1/D
of the reference for a fixed per-item error.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from losses import build_loss, reconstruction_loss, quantization_total  # noqa: E402
from model.model import RQVAE  # noqa: E402


def _reference(reconstructed: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    squared = (reconstructed - target) ** 2
    if squared.dim() > 1:
        squared = squared.flatten(1).sum(dim=-1)
    return squared.mean()


def _model():
    config = SimpleNamespace(hidden_sizes=[8], codebook_dim=2, codebook_num=3,
                             codebook_size=2, vq_type="vq", beta=0.25,
                             sk_epsilon=0.003, sk_iters=10, dropout=0.0)
    torch.manual_seed(0)
    model = RQVAE(config, in_dim=8)
    with torch.no_grad():
        model.rq.vq_layers[0].embed.weight.zero_()
        model.rq.vq_layers[1].embed.weight.zero_()
        model.rq.vq_layers[2].embed.weight[0].zero_()
        model.rq.vq_layers[2].embed.weight[1].copy_(torch.tensor([0.6, 0.8]))
    return model


def test_per_item_squared_l2_in_two_and_higher_dimensions():
    torch.manual_seed(0)
    for shape in ((5, 2), (4, 7)):
        reconstructed = torch.randn(*shape, dtype=torch.float64)
        target = torch.randn(*shape, dtype=torch.float64)
        got = reconstruction_loss(reconstructed, target)
        ref = _reference(reconstructed, target)
        mse = F.mse_loss(reconstructed, target)
        dim = shape[-1]
        assert abs(float(got) - float(ref)) <= 1e-12
        assert abs(float(mse) * dim - float(ref)) <= 1e-12
        assert float(got) > float(mse) + 1e-6


def test_gradient_matches_per_item_squared_l2_not_mse():
    torch.manual_seed(1)
    target = torch.randn(5, 7, dtype=torch.float64)
    reconstructed = torch.randn(5, 7, dtype=torch.float64, requires_grad=True)
    loss = reconstruction_loss(reconstructed, target)
    loss.backward()

    squared = (reconstructed.detach() - target) ** 2
    assert torch.allclose(loss, squared.sum(-1).mean(), atol=1e-12)

    mse_input = reconstructed.detach().clone().requires_grad_(True)
    mse = F.mse_loss(mse_input, target)
    mse.backward()
    dim = target.shape[-1]
    assert torch.allclose(reconstructed.grad / dim, mse_input.grad, atol=1e-12)
    assert not torch.allclose(reconstructed.grad, mse_input.grad, atol=1e-6)


def test_real_rqvae_forward_and_training_criterion_use_the_reference():
    model = _model()
    target = torch.tensor(
        [[1.0, 0.5, 0.0, -1.0, 0.25, 0.75, -0.5, 0.0],
         [0.0, 1.0, -0.5, 0.25, 0.5, -1.0, 0.75, 0.0],
         [-1.0, 0.0, 0.5, 1.0, -0.25, 0.5, 0.0, 0.75],
         [0.25, -0.5, 1.0, 0.0, -1.0, 0.25, 0.5, 0.0]])
    reconstructed, parts, _, sids = model(target)
    criterion = build_loss(SimpleNamespace(beta=0.25))
    total, components = criterion(reconstructed, target, parts)
    reference = _reference(reconstructed, target)
    mse = F.mse_loss(reconstructed, target)

    assert abs(float(components["reconstruction"]) - float(reference)) <= 1e-6
    assert abs(float(mse) * target.shape[1] - float(reference)) <= 1e-6
    assert float(components["reconstruction"]) > float(mse) + 1e-6
    # The quantization value is still the per-item equation (5b) sum.
    assert torch.equal(components["quantization"],
                       quantization_total(parts, 0.25))
    assert torch.isfinite(total)

    model.zero_grad(set_to_none=True)
    components["reconstruction"].backward(retain_graph=True)
    got = {name: param.grad.clone() for name, param in model.named_parameters()
           if param.grad is not None}
    model.zero_grad(set_to_none=True)
    reference.backward()
    expected = {name: param.grad.clone() for name, param in model.named_parameters()
                if param.grad is not None}
    assert set(got) == set(expected)
    assert max(float((got[name] - expected[name]).abs().max())
               for name in got) <= 1e-6

    # Hard codes and the residual path are untouched by the loss reduction.
    z = model.encoder(target)
    model.train()
    train_codes = model.rq(z.detach())[3]
    model.eval()
    eval_codes = model.rq(z.detach())[3]
    assert torch.equal(train_codes, eval_codes)
    assert torch.equal(train_codes, sids)
    assert torch.equal(model.get_indices(target), sids)
