"""Issue #525 regressions: non-unit-scale energy, inverse and eval calibration."""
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

C_GRID = (-0.5, -0.3, -0.1, 0.0, 0.1, 0.3, 0.5)


def _chart_latent(scale: float = 0.12, n: int = 256):
    torch.manual_seed(525)
    chart = CC.CurvChart()
    values = scale * torch.randn(n, 32)
    chart.calibrate_latent(values)
    chart.calibrate_target(3.0 * torch.randn(n, 32), torch.ones(n, dtype=torch.bool))
    chart.enabled = True
    return chart, values


def _set(chart, c):
    chart.alpha.data.fill_(math.atanh(max(min(c / CC.CMAX, 0.999999), -0.999999)))


def test_forward_energy_is_preserved_at_non_unit_scale():
    chart, latent = _chart_latent()
    target = 3.0 * torch.randn(256, 32)
    for c in C_GRID:
        _set(chart, c)
        u = chart.forward_latent(latent)
        ratio_h = float((u ** 2).mean() / (latent ** 2).mean())
        assert abs(ratio_h - 1.0) <= 0.02, (c, ratio_h)
        uy = chart.forward_target(target)
        ratio_y = float((uy ** 2).mean() / (target ** 2).mean())
        assert abs(ratio_y - 1.0) <= 0.02, (c, ratio_y)


def test_non_unit_scale_inverse_identity_with_outliers():
    chart, latent = _chart_latent()
    for base in (0.12, 3.0):
        data = base * torch.randn(128, 32)
        data[:, 0:8] *= 10.0
        for c in C_GRID:
            _set(chart, c)
            back = chart.inverse_latent(chart.forward_latent(data))
            assert torch.isfinite(back).all()
            assert (back - data).abs().max() < 1e-5, (base, c)


def test_bug1_mutation_missing_radius_breaks_energy():
    chart, latent = _chart_latent()
    _set(chart, 0.5)
    c = chart.curvatures()
    mutated = torch.empty_like(latent)
    for part in range(4):
        block = latent[:, part * 8:(part + 1) * 8]
        norm = torch.linalg.vector_norm(block, dim=-1, keepdim=True)
        scale = CC.psi(c[part], norm) / norm.clamp_min(CC.EPS)   # missing /r_star
        mutated[:, part * 8:(part + 1) * 8] = block * scale
    mutated = mutated / chart.gamma_latent(c).repeat_interleave(8).unsqueeze(0)
    ratio = float((mutated ** 2).mean() / (latent ** 2).mean())
    assert abs(ratio - 1.0) > 0.02


def test_calibration_uses_eval_mode_and_restores_training():
    torch.manual_seed(29)
    config = SimpleNamespace(
        hidden_sizes=(16,), codebook_dim=32, codebook_num=3,
        codebook_size=(8, 8, 8), dropout=0.5, beta=0.25, vq_type="vq",
        ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
    model = RQVAE(config, in_dim=32)
    encoder_embeddings = torch.randn(64, 32)
    target = torch.randn(64, 32)
    valid = torch.ones(64, dtype=torch.bool)
    model.train()
    first_h, first_y = T.calibrate_chart(model, encoder_embeddings, target, valid)
    first = {**first_h, **first_y}
    assert model.training is True
    second_h, second_y = T.calibrate_chart(model, encoder_embeddings, target, valid)
    second = {**second_h, **second_y}
    assert model.training is True
    for key in ("radius_h", "base_h", "radius_y", "base_y"):
        left = torch.as_tensor(first[key])
        right = torch.as_tensor(second[key])
        assert torch.equal(left, right), key
