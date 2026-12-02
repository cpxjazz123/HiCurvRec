"""Issue #524 mutations A-D and the Huber-delta contract."""
from __future__ import annotations

from pathlib import Path
import math
import sys
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import curvchart as CC  # noqa: E402
import train_rqvae as T  # noqa: E402
from model.model import RQVAE  # noqa: E402


def _config():
    return SimpleNamespace(
        hidden_sizes=(16,), codebook_dim=32, codebook_num=3,
        codebook_size=(8, 8, 8), dropout=0.0, beta=0.25, vq_type="vq",
        ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50,
    )


def _model(seed=524):
    torch.manual_seed(seed)
    model = RQVAE(_config(), in_dim=32)
    chart = model.chart
    chart.calibrate_latent(torch.randn(64, 32))
    chart.calibrate_target(torch.randn(64, 32), torch.ones(64, dtype=torch.bool))
    chart.alpha.data.fill_(math.atanh(0.3 / CC.CMAX))
    chart.enabled = True
    return model


def test_mutation_a_bypassing_the_chart_in_forward_is_detected():
    model = _model(seed=21)
    model.chart.alpha.data.fill_(math.atanh(0.49 / CC.CMAX))
    embeddings = torch.randn(32, 32) * 5.0
    original, _, _, _, charted, restored, _, _, _ = model(
        embeddings, return_quantized=True, return_chart=True)
    model.chart.forward_latent = lambda value, c=None: value
    mutated, _, _, _, charted2, restored2, _, _, _ = model(
        embeddings, return_quantized=True, return_chart=True)
    # The mutation is detected on the chart-space latent that feeds the readout.
    assert not torch.allclose(charted, charted2)


def test_mutation_b_dropping_the_energy_normalisation_is_detected():
    model = _model()
    chart = model.chart
    embeddings = torch.randn(8, 32)
    normalized = chart.forward_latent(embeddings)
    c = chart.curvatures()
    unnormalized = CC.apply_radial(embeddings, c, chart.radius_h)
    assert not torch.allclose(normalized, unnormalized)
    gamma = chart.gamma_latent(c)
    for part in range(4):
        transformed = chart.radius_h[part] * CC.psi(
            c[part], chart.grid_h[part] / chart.radius_h[part])
        energy = float((transformed * transformed).mean() / chart.base_h[part])
        assert abs(energy / float(gamma[part] ** 2) - 1.0) < 1e-5
        assert abs(energy - 1.0) > 1e-6


def test_mutation_c_skipping_the_chart_in_get_indices_is_detected():
    model = _model(seed=21)
    embeddings = torch.randn(32, 32) * 5.0
    model.eval()
    charted = model.get_indices(embeddings)
    model.chart.enabled = False
    cold = model.get_indices(embeddings)
    assert not torch.equal(charted, cold)
    model.chart.enabled = True
    with torch.no_grad():
        manual = model.rq(model.chart.forward_latent(model.encoder(embeddings)))[3]
    assert torch.equal(charted, manual)


def test_mutation_d_freezing_alpha_removes_its_gradient():
    model = _model()
    chart = model.chart
    embeddings = torch.randn(8, 32)
    reconstructed, quant, _, _, _, _, _, _, _ = model(
        embeddings, return_quantized=True, return_chart=True)
    loss, _ = model.compute_loss(embeddings, reconstructed, quant)
    loss.backward()
    assert chart.alpha.grad is not None and chart.alpha.grad.abs().sum() > 0
    chart.zero_grad(set_to_none=True)
    chart.alpha.requires_grad_(False)
    reconstructed, quant, _, _, _, _, _, _, _ = model(
        embeddings, return_quantized=True, return_chart=True)
    loss, _ = model.compute_loss(embeddings, reconstructed, quant)
    loss.backward()
    assert chart.alpha.grad is None


def test_chart_graph_loss_uses_exact_huber_delta():
    torch.manual_seed(7)
    head = torch.nn.Linear(32, 32)
    charted = torch.randn(6, 32)
    target = torch.randn(6, 32)
    valid = torch.tensor([True, True, False, True, False, True])
    for delta in (0.1, 0.5, 1.0):
        got = T.chart_graph_loss(head, charted, target, valid, weight=2.0, delta=delta)
        diff = head(charted[valid]) - target[valid]
        manual = torch.where(diff.abs() <= delta, 0.5 * diff * diff,
                             delta * (diff.abs() - 0.5 * delta)).mean() * 2.0
        assert torch.allclose(got, manual, rtol=1e-6, atol=1e-7)
