"""Issue #524: CurvChart identity, branch, energy, gradients and mutations."""
from __future__ import annotations

from pathlib import Path
import math
import sys
from types import SimpleNamespace

import pytest
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import curvchart as CC  # noqa: E402
import curvchart_reference as REF  # noqa: E402
import train_rqvae as T  # noqa: E402
from model.model import RQVAE  # noqa: E402


def _config(dim=32):
    return SimpleNamespace(
        hidden_sizes=(16,), codebook_dim=dim, codebook_num=3,
        codebook_size=(8, 8, 8), dropout=0.0, beta=0.25, vq_type="vq",
        ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50,
    )


def _chart(seed=0, n=128):
    torch.manual_seed(seed)
    chart = CC.CurvChart()
    values = torch.randn(n, 32)
    chart.calibrate_latent(values)
    chart.calibrate_target(values, torch.ones(n, dtype=torch.bool))
    chart.enabled = True
    return chart, values


def _set_c(chart, value):
    chart.alpha.data.fill_(math.atanh(value / CC.CMAX))


def test_psi_matches_the_independent_scalar_reference():
    for c in (-0.49, -0.1, -1e-8, 0.0, 1e-6, 1e-4, 0.1, 0.49):
        for rho in (0.0, 0.01, 0.5, 1.0, 2.0, 3.0, 3.5, 10.0):
            got = float(CC.psi(torch.tensor(c), torch.tensor(rho)))
            want = REF.psi(c, rho)
            assert abs(got - want) <= 1e-5 * max(1.0, abs(want))


def test_zero_curvature_is_bitwise_identity():
    chart, values = _chart()
    _set_c(chart, 0.0)
    assert torch.equal(chart.forward_latent(values), values)
    assert torch.equal(chart.inverse_latent(values), values)
    chart.enabled = False
    assert torch.equal(chart.forward_latent(values), values)


def test_analytic_inverse_and_energy_over_the_full_branch_grid():
    chart, values = _chart()
    outliers = values.clone()
    outliers[:, 0:8] *= 4.0
    for c in (-0.5, -0.2, -1e-8, 0.0, 1e-6, 0.2, 0.5):
        _set_c(chart, c if abs(c) < CC.CMAX else 0.499)
        data = outliers if abs(c) < 0.5 else outliers
        back = chart.inverse_latent(chart.forward_latent(data))
        assert torch.isfinite(back).all()
        assert (back - data).abs().max() < 1e-5
        gamma = chart.gamma_latent()
        for part in range(4):
            transformed = chart.radius_h[part] * CC.psi(
                chart.curvatures()[part], chart.grid_h[part] / chart.radius_h[part])
            energy = (transformed * transformed).mean() / chart.base_h[part]
            assert abs(float(energy / (gamma[part] ** 2)) - 1.0) < 1e-5


def test_c1_continuity_across_zero_curvature():
    rho = torch.tensor([0.3, 1.0, 2.0, 3.0], dtype=torch.float64)
    slope = rho * (rho * rho - 1.0) / 6.0
    for sign in (1.0, -1.0):
        c = torch.tensor(sign * 1e-7, dtype=torch.float64)
        c.requires_grad_(True)
        value = CC.psi(c, rho).sum()
        grad = torch.autograd.grad(value, c)[0]
        # Both branches share dpsi/dc|0 = rho(rho^2-1)/6 (no U-shaped trap).
        assert torch.allclose(grad, slope.sum(), rtol=1e-4, atol=1e-6)


def test_sign_probe_recovers_twenty_curvature_signs():
    chart, values = _chart(seed=3)
    probes = []
    generator = torch.Generator().manual_seed(524)
    for _ in range(20):
        magnitude = 0.05 + 0.35 * float(torch.rand(1, generator=generator))
        sign = 1.0 if float(torch.rand(1, generator=generator)) > 0.5 else -1.0
        probes.append(sign * magnitude)
    recovered = 0
    for target in probes:
        _set_c(chart, 0.0)
        c_star = torch.full((4,), target)
        u_star = CC.scale_parts(CC.apply_radial(values, c_star, chart.radius_h),
                                1.0 / CC.energy_ratio(c_star, chart.radius_h,
                                                      chart.grid_h, chart.base_h))
        optimizer = torch.optim.Adam([chart.alpha], lr=0.05)
        for _ in range(200):
            optimizer.zero_grad()
            loss = ((chart.forward_latent(values) - u_star) ** 2).mean()
            loss.backward()
            optimizer.step()
        signs = torch.sign(chart.curvatures().detach())
        recovered += int(bool((signs == math.copysign(1.0, target)).all()))
    assert recovered == 20


def test_recon_and_graph_losses_both_reach_alpha():
    torch.manual_seed(11)
    model = RQVAE(_config(), in_dim=32)
    chart = model.chart
    chart.calibrate_latent(torch.randn(64, 32))
    chart.calibrate_target(torch.randn(64, 32), torch.ones(64, dtype=torch.bool))
    chart.enabled = True
    embeddings = torch.randn(16, 32)
    head = torch.nn.Linear(32, 32)
    reconstructed, quant, _, _, charted, _, _, c, gamma = model(
        embeddings, return_quantized=True, return_chart=True)
    loss, _ = model.compute_loss(embeddings, reconstructed, quant)
    loss.backward(retain_graph=True)
    assert chart.alpha.grad is not None and chart.alpha.grad.abs().sum() > 0
    chart.alpha.grad = None
    target = chart.forward_target(torch.randn(16, 32))
    aux = T.chart_graph_loss(head, charted, target, torch.ones(16, dtype=torch.bool),
                             weight=0.02, delta=1.0)
    aux.backward()
    assert chart.alpha.grad is not None and torch.isfinite(chart.alpha.grad).all()
    assert chart.alpha.grad.abs().sum() > 0


def test_get_indices_uses_the_chart_and_is_batch_invariant():
    torch.manual_seed(13)
    model = RQVAE(_config(), in_dim=32)
    chart = model.chart
    chart.calibrate_latent(torch.randn(64, 32))
    chart.calibrate_target(torch.randn(64, 32), torch.ones(64, dtype=torch.bool))
    embeddings = torch.randn(7, 32)
    model.eval()
    cold = model.get_indices(embeddings)
    _set_c(chart, 0.0)
    chart.enabled = True
    zeros = model.get_indices(embeddings)
    assert torch.equal(cold, zeros)
    _set_c(chart, 0.3)
    charted = model.get_indices(embeddings)
    with torch.no_grad():
        manual = raw_tokens = model.rq(
            chart.forward_latent(model.encoder(embeddings)))[3]
    assert torch.equal(charted, manual)
    single = torch.cat([model.get_indices(embeddings[i:i + 1]) for i in range(len(embeddings))])
    assert torch.equal(single, charted)


def test_mutation_removing_the_energy_normalisation_is_detected():
    chart, values = _chart(seed=17)
    _set_c(chart, -0.3)
    u = chart.forward_latent(values)
    gamma = chart.gamma_latent()
    for part in range(4):
        transformed = chart.radius_h[part] * CC.psi(
            chart.curvatures()[part], chart.grid_h[part] / chart.radius_h[part])
        energy = (transformed * transformed).mean() / chart.base_h[part]
        assert abs(float(energy / (gamma[part] ** 2)) - 1.0) < 1e-5
        assert abs(float(energy) - 1.0) > 1e-6


def test_trainer_contract_for_the_chart():
    assert T.CHART_LR_FACTOR == 5.0
    assert T.RAMP_START_EPOCH == 500
    source = (TREE / "train_rqvae.py").read_text()
    assert "find_unused_parameters=True" in source
    assert "chart.alpha" in source and '"weight_decay": 0.0' in source
    assert "calibrate_latent" in source and "calibrate_target" in source
    assert "_rank0_rq_inference" in source
