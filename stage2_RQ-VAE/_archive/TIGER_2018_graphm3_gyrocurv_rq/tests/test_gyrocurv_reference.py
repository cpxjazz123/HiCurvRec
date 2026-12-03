"""Differential test: production signed geodesic vs independent numpy reference."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import gyrocurv as GY  # noqa: E402
import gyro_reference as REF  # noqa: E402


def test_signed_geodesic_matches_the_reference():
    rng = np.random.default_rng(513)
    for curvature in (-0.4, -1e-5, 0.0, 1e-5, 0.4):
        z = rng.normal(size=(3, 8))
        w = rng.normal(size=(5, 8))
        w = w / np.linalg.norm(w, axis=-1, keepdims=True)
        actual = GY.signed_geodesic(torch.as_tensor(z, dtype=torch.float64),
                                    torch.as_tensor(w, dtype=torch.float64),
                                    torch.tensor(curvature, dtype=torch.float64))
        for row in range(3):
            expected = [REF.signed_geodesic(z[row], w[k], curvature) for k in range(5)]
            assert np.allclose(actual[row].detach().numpy(), expected, atol=1e-10)


def test_gyro_linear_matches_the_reference():
    rng = np.random.default_rng(514)
    z = rng.normal(size=(4, 32))
    weight = rng.normal(size=(10, 32))
    bias = rng.normal(size=10)
    c = rng.uniform(-0.45, 0.45, size=4)
    layer = GY.GyroLinear(32, 10).double()
    with torch.no_grad():
        layer.weight.copy_(torch.as_tensor(weight))
        layer.bias.copy_(torch.as_tensor(bias))
    actual = layer(torch.as_tensor(z), torch.as_tensor(c), cold_curvature=False)
    for row in range(4):
        expected = REF.gyro_linear(z[row], weight, bias, c)
        assert np.allclose(actual[row].detach().numpy(), expected, atol=1e-10)
