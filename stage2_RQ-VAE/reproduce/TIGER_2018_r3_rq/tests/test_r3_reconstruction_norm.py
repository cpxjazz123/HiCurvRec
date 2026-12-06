"""Issue #722: R3 reconstruction follows Eq. (11)'s per-item L2 square.

The paper's display equation is a squared L2 norm over the item vector, not a
mean over coordinates.  F.mse_loss therefore underweights reconstruction by D
against the separately weighted SC/PD term when D > 1.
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
import train_rqvae  # noqa: E402
from model import RQVAE  # noqa: E402
from r3 import LAMBDA_METRIC, metric_losses, reconstruction_loss  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=3,
                           codebook_size=(4, 4, 4), codebook_dim=4,
                           dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
                           fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def _reconstructed(model, batch):
    quantized, _, _, _ = model.rq(model.encoder(batch))
    return model.decoder(quantized)


def _column_reference(predicted, target):
    return (predicted - target).square().sum(dim=-1).mean()


def _grads(model):
    return {name: parameter.grad.clone()
            for name, parameter in model.named_parameters()
            if parameter.grad is not None}


def _max_diff(left, right):
    assert set(left) == set(right)
    return max(float((left[name] - right[name]).abs().max()) for name in left)


def test_eq11_two_item_counterexample():
    predicted = torch.tensor([[1.0, 2.0], [0.0, 3.0]])
    target = torch.zeros_like(predicted)
    assert abs(float(reconstruction_loss(predicted, target)) - 7.0) <= 1e-7
    assert abs(float(F.mse_loss(predicted, target)) - 3.5) <= 1e-7


def test_d1_matches_mse():
    predicted = torch.tensor([[1.0], [2.0], [4.0]])
    target = torch.zeros_like(predicted)
    assert torch.allclose(reconstruction_loss(predicted, target),
                          F.mse_loss(predicted, target), atol=1e-7)


def test_reconstruction_gradient_is_coordinate_sum():
    predicted = torch.tensor([[1.0, 2.0], [0.0, 3.0]], requires_grad=True)
    target = torch.zeros_like(predicted)
    reconstruction_loss(predicted, target).backward()
    expected = 2.0 * (predicted.detach() - target) / predicted.shape[0]
    assert torch.allclose(predicted.grad, expected, atol=1e-7)


def test_model_compute_loss_uses_column_sum():
    torch.manual_seed(0)
    model = RQVAE(_cfg(), in_dim=4).eval()
    batch = torch.randn(5, 4)
    with torch.no_grad():
        reconstructed, metric, _, _ = model(batch)
        quantized, _, _, tokens = model.rq(model.encoder(batch))
    total, recon = model.compute_loss(batch, reconstructed, metric)
    expected = _column_reference(reconstructed, batch)
    metric_ref = LAMBDA_METRIC * metric_losses(quantized, batch, tokens)
    assert abs(float(recon) - float(expected)) <= 1e-7
    assert abs(float(metric) - float(metric_ref)) <= 1e-7
    assert abs(float(total) - float(recon + metric)) <= 1e-7


def test_training_uses_same_reconstruction_definition():
    assert train_rqvae.reconstruction_loss is reconstruction_loss


def test_training_loop_imports_the_shared_loss():
    source = Path(train_rqvae.__file__).read_text(encoding="utf-8")
    assert "reconstructed, metric_loss, _, _ = model(batch)" in source
    assert "reconstruction_loss(reconstructed, batch)" in source
    assert "F.mse_loss(reconstructed, batch)" not in source


def test_model_gradients_match_independent_column_reference():
    torch.manual_seed(1)
    base = RQVAE(_cfg(), in_dim=4).eval()
    batch = torch.randn(6, 4)

    candidate = copy.deepcopy(base)
    reconstructed, metric, _, _ = candidate(batch)
    total, recon = candidate.compute_loss(batch, reconstructed, metric)
    total.backward()
    got = _grads(candidate)

    reference = copy.deepcopy(base)
    reconstructed_ref, metric_ref, _, _ = reference(batch)
    ref = _column_reference(reconstructed_ref, batch) + metric_ref
    ref.backward()
    expected = _grads(reference)

    assert _max_diff(got, expected) <= 1e-6
    assert abs(float(recon.detach()) - float(
        _column_reference(reconstructed, batch).detach())) <= 1e-7
