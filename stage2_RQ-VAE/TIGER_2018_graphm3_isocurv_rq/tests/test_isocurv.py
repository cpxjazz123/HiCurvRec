"""Issue #527: prefix-curved/leaf-Euclidean decoupling and periodic recalibration."""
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


def _config(dropout=0.0):
    return SimpleNamespace(
        hidden_sizes=(16,), codebook_dim=32, codebook_num=3,
        codebook_size=(8, 8, 8), dropout=dropout, beta=0.25, vq_type="vq",
        ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def _warm_model(seed=527):
    torch.manual_seed(seed)
    model = RQVAE(_config(), in_dim=32)
    model.chart.calibrate_latent(0.07 * torch.randn(4096, 32))
    model.chart.calibrate_target(0.3 * torch.randn(256, 32),
                                 torch.ones(256, dtype=torch.bool))
    model.chart.alpha.data.fill_(math.atanh(0.3 / CC.CMAX))
    model.chart.enabled = True
    model.eval()
    return model


def test_leaf_euclidean_l3_receives_the_pullback_residual():
    model = _warm_model()
    embeddings = torch.randn(12, 32)
    seen = []
    vq3 = model.rq.vq_layers[2]
    original = vq3.forward

    def spy(value, infer_use_sk=False):
        seen.append(value.detach().clone())
        return original(value, infer_use_sk)

    vq3.forward = spy
    with torch.no_grad():
        h_hat, _, _, _, prefix = model._isocurv_quantize(model.encoder(embeddings))
        encoded = model.encoder(embeddings)
        restored12 = model.chart.inverse_latent(prefix)
    vq3.forward = original
    expected = encoded - restored12
    assert seen and torch.allclose(seen[0], expected, atol=1e-6)
    assert h_hat.shape == encoded.shape


def test_prefix_quantizers_receive_chart_space_inputs():
    model = _warm_model()
    embeddings = torch.randn(8, 32)
    recorded = []
    vq1, vq2 = model.rq.vq_layers[0], model.rq.vq_layers[1]
    o1, o2 = vq1.forward, vq2.forward

    def spy1(value, infer_use_sk=False):
        recorded.append(value.detach().clone())
        return o1(value, infer_use_sk)

    def spy2(value, infer_use_sk=False):
        recorded.append(value.detach().clone())
        return o2(value, infer_use_sk)

    vq1.forward, vq2.forward = spy1, spy2
    with torch.no_grad():
        model._isocurv_quantize(model.encoder(embeddings))
        encoded = model.encoder(embeddings)
        charted = model.chart.forward_latent(encoded)
    vq1.forward, vq2.forward = o1, o2
    assert torch.allclose(recorded[0], charted, atol=1e-6)
    q1 = o1(charted)[0]
    assert torch.allclose(recorded[1], charted - q1, atol=1e-6)


def test_zero_curvature_matches_the_euclidean_rq_path_bitwise():
    torch.manual_seed(9)
    model = RQVAE(_config(), in_dim=32)
    model.chart.enabled = False
    model.eval()
    embeddings = torch.randn(10, 32)
    with torch.no_grad():
        encoded = model.encoder(embeddings)
        base_quantized, base_quant, _, base_tokens = model.rq(encoded)
        base_recon = model.decoder(base_quantized)
        recon, quant, _, tokens, charted, h_hat, _, _, _ = model(
            embeddings, return_quantized=True, return_chart=True)
    assert torch.equal(tokens, base_tokens)
    assert torch.equal(recon, base_recon)
    assert float(quant) == float(base_quant)
    assert torch.equal(h_hat, base_quantized)
    model.chart.calibrate_latent(model.encoder(embeddings))
    model.chart.calibrate_target(model.encoder(embeddings),
                                 torch.ones(len(embeddings), dtype=torch.bool))
    model.chart.enabled = True
    model.chart.alpha.data.zero_()
    with torch.no_grad():
        _, _, _, tokens_zero, charted_zero, h_hat_zero, _, _, _ = model(
            embeddings, return_quantized=True, return_chart=True)
    assert torch.equal(tokens_zero, base_tokens)
    assert torch.equal(h_hat_zero, base_quantized)


def test_recalibration_restores_drifted_latent_energy():
    torch.manual_seed(527)
    model = RQVAE(_config(), in_dim=32)
    model.chart.calibrate_latent(0.07 * torch.randn(4096, 32))
    model.chart.enabled = True
    model.eval()
    model.chart.alpha.data.fill_(math.atanh(0.4 / CC.CMAX))
    drifted = 1.6 * 0.07 * torch.randn(4096, 32)
    with torch.no_grad():
        drifted_reference = model.encoder(drifted)
        before = float((model.chart.forward_latent(drifted_reference) ** 2).mean()
                       / (drifted_reference ** 2).mean())
    assert abs(before - 1.0) > 0.02
    model.train()
    T.recalibrate_chart_latent(model, drifted)
    assert model.training is True
    with torch.no_grad():
        after = float((model.chart.forward_latent(drifted_reference) ** 2).mean()
                      / (drifted_reference ** 2).mean())
    assert abs(after - 1.0) <= 0.02


def test_extreme_radius_gradients_are_finite():
    rho = torch.tensor([1e6], dtype=torch.float64, requires_grad=True)
    c = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    value = CC.psi(c, rho).sum()
    value.backward()
    assert torch.isfinite(rho.grad).all() and torch.isfinite(c.grad).all()
    rho2 = torch.tensor([1e6], dtype=torch.float64, requires_grad=True)
    c2 = torch.tensor(-0.3, dtype=torch.float64, requires_grad=True)
    CC.psi(c2, rho2).sum().backward()
    assert torch.isfinite(rho2.grad).all() and torch.isfinite(c2.grad).all()


def test_recalibration_is_periodic_and_stops_at_the_endpoint():
    source = (TREE / "train_rqvae.py").read_text()
    assert "CAL_INTERVAL            = 25" in source
    assert "(epoch - RAMP_START_EPOCH) % CAL_INTERVAL == 0" in source
    assert "epoch < EPOCHS" in source
