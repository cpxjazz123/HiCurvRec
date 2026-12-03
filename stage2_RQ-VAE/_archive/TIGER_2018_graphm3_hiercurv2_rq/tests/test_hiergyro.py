"""Issue #522: hierarchical Gyro-Linear cold path, decoupling and sign probe."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import ricci as RC  # noqa: E402
from model.model import RQVAE  # noqa: E402


def _config():
    return SimpleNamespace(
        hidden_sizes=(16,), codebook_dim=16, codebook_num=3,
        codebook_size=(8, 8, 8), dropout=0.0, beta=0.25, vq_type="vq",
        ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50,
    )


def test_cold_path_is_bitwise_linear():
    torch.manual_seed(7)
    layer = RC.HierGyroLinear(16, 24)
    z = torch.randn(5, 16)
    q3 = torch.randn(5, 16)
    expected = F.linear(z + q3, layer.weight, layer.bias)
    output = layer(z, q3, None, None, cold_curvature=True)
    assert torch.equal(output, expected)


def test_zero_curvature_matches_linear_analytically():
    torch.manual_seed(11)
    layer = RC.HierGyroLinear(16, 24)
    z = torch.randn(4, 16)
    q3 = torch.randn(4, 16)
    reference = layer(z, q3, None, None, cold_curvature=True)
    warm = layer(z, q3, torch.zeros(4, 4), torch.zeros(4), cold_curvature=False)
    assert torch.allclose(warm, reference, atol=1e-6, rtol=1e-6)


def test_prefix_and_l3_curvatures_are_decoupled():
    torch.manual_seed(13)
    layer = RC.HierGyroLinear(16, 24)
    z12 = torch.randn(6, 16)
    q3 = torch.randn(6, 16)
    c12 = torch.randn(6, 4)
    c3 = torch.zeros(4)
    first = layer._gyro(z12, c12, RC.TAU12)
    second = layer._gyro(q3, c3, RC.TAU3)
    out_a = layer(z12, q3, c12, c3, cold_curvature=False)
    assert torch.equal(out_a, first + second + layer.bias)
    c3_b = torch.full((4,), 0.3)
    out_b = layer(z12, q3, c12, c3_b, cold_curvature=False)
    assert torch.equal(layer._gyro(z12, c12, RC.TAU12), first)
    assert not torch.equal(layer._gyro(q3, c3_b, RC.TAU3), second)
    assert not torch.allclose(out_a, out_b)
    c12_b = torch.full((6, 4), 0.2)
    out_c = layer(z12, q3, c12_b, c3, cold_curvature=False)
    assert not torch.allclose(out_a, out_c)


def test_rqvae_cold_forward_is_bitwise_linear():
    torch.manual_seed(3)
    model = RQVAE(_config(), in_dim=16)
    embeddings = torch.randn(9, 16)
    with torch.no_grad():
        tokens = model.get_indices(embeddings)
        encoded = model.encoder(embeddings)
        quantized, _, _, _, parts = model.rq(encoded, return_parts=True)
        z12 = parts[0] + parts[1]
        q3 = parts[2]
        cold = model(embeddings)[0]
        expected = model.decoder.rest(F.relu(F.linear(
            z12 + q3, model.decoder.first.weight, model.decoder.first.bias)))
    assert torch.equal(z12 + q3, quantized)
    assert torch.equal(cold, expected)
    assert tokens.shape == (9, 3)


def test_field_sign_probe_recovers_both_curvature_signs():
    torch.manual_seed(17)
    probes = []
    for target_sign in (-1.0, 1.0):
        for _ in range(10):
            probes.append(target_sign)
    recovered = 0
    for target_sign in probes:
        field = RC.HierCurvField()
        z = torch.randn(1, RC.DIM)
        kappa = torch.tensor([0.2 * target_sign])
        valid = torch.ones(1, dtype=torch.bool)
        optimizer = torch.optim.Adam(field.parameters(), lr=0.05)
        for _ in range(80):
            optimizer.zero_grad()
            loss = RC.ricci_loss(field, z, kappa, valid, weight=1.0)
            loss.backward()
            optimizer.step()
        value = float(field.prefix_curvatures(z).mean())
        recovered += int(np.sign(value) == np.sign(target_sign))
    assert recovered == 20
