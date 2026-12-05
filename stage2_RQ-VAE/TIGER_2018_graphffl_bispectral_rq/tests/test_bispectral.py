"""Issue #685: bidirectional spectral product and curvature tests."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model import bispectral


def test_alpha_zero_is_bitwise_t0():
    t0 = torch.randn(8, 32)
    out = torch.randn(8, 16)
    inn = torch.randn(8, 16)
    mixed = bispectral.mixed_target(t0, out, inn, torch.zeros(()), torch.zeros(()), torch.zeros(()))
    assert torch.equal(mixed, t0)


def test_alpha_gradient_at_zero_and_below():
    theta = torch.zeros((), requires_grad=True)
    alpha = bispectral.alpha_clamp_straight(theta)
    assert float(alpha) == 0.0
    alpha.backward()
    assert abs(float(theta.grad)) > 0.0
    theta2 = torch.tensor(-1.0, requires_grad=True)
    alpha2 = bispectral.alpha_clamp_straight(theta2)
    alpha2.backward()
    assert torch.isclose(theta2.grad, torch.tensor(1.0))


def test_both_curvatures_receive_gradient_when_gate_open():
    torch.manual_seed(0)
    t0 = torch.randn(4, 32)
    out = torch.randn(4, 16)
    inn = torch.randn(4, 16)
    for which in ("out", "in"):
        theta = torch.zeros((), requires_grad=True)
        c = bispectral.curvature_from_theta(theta)
        if which == "out":
            mixed = bispectral.mixed_target(t0, out, inn, c, torch.zeros(()), torch.ones(()))
        else:
            mixed = bispectral.mixed_target(t0, out, inn, torch.zeros(()), c, torch.ones(()))
        mixed.sum().backward()
        assert theta.grad is not None and abs(float(theta.grad)) > 0.0


def test_exp_zero_is_identity_and_continuous():
    torch.manual_seed(1)
    z = torch.randn(8, 16)
    assert torch.equal(bispectral.exp_map(z, torch.zeros(())), z)
    near = bispectral.exp_map(z, torch.tensor(1e-6))
    assert torch.isfinite(near).all()
    assert torch.allclose(near, z, atol=1e-4, rtol=1e-4)


def test_bispectral_embedding_is_deterministic_and_bounded():
    path = TREE.parent.parent / "assets" / "behavior_graph_2018" / "forward.npz"
    if not path.is_file():
        return
    out1, in1 = bispectral.bispectral_embedding(path, 16)
    out2, in2 = bispectral.bispectral_embedding(path, 16)
    assert out1.shape[1] == in1.shape[1] == 16
    assert np.isfinite(out1).all() and np.isfinite(in1).all()
    assert np.array_equal(out1, out2) and np.array_equal(in1, in2)
    assert np.max(np.linalg.norm(out1, axis=1)) < 10.0
    assert np.max(np.linalg.norm(in1, axis=1)) < 10.0


def test_exp_zero_rows_have_finite_curvature_gradient():
    z = torch.zeros(2, 16)
    theta = torch.tensor(0.0, requires_grad=True)
    c = bispectral.curvature_from_theta(theta)
    y = bispectral.exp_map(z, c + torch.tensor(1e-6))
    y.sum().backward()
    assert torch.isfinite(theta.grad).all()


def test_alpha_one_c_zero_is_bidirectional_product():
    t0 = torch.arange(8 * 32, dtype=torch.float32).reshape(8, 32)
    out = torch.arange(8 * 16, dtype=torch.float32).reshape(8, 16)
    inn = torch.flip(out, dims=(1,))
    mixed = bispectral.mixed_target(t0, out, inn, torch.zeros(()), torch.zeros(()), torch.ones(()))
    assert torch.equal(mixed, torch.cat([out, inn], dim=-1))
