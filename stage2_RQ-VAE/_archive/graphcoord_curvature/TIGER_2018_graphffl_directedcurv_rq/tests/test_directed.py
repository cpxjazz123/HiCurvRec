"""Issue #683: directed embedding, gate zero, and signed curvature tests."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model import directed
import graphffl as GFFL


def test_alpha_zero_is_bitwise_t0():
    torch.manual_seed(0)
    t0 = torch.randn(8, 5)
    r = torch.randn(8, 5)
    c = torch.tensor(0.2)
    alpha = torch.zeros(())
    mixed = directed.mixed_target(t0, r, c, alpha)
    assert torch.equal(mixed, t0)


def test_alpha_has_straight_through_gradient_at_zero():
    theta = torch.zeros((), requires_grad=True)
    alpha = directed.alpha_clamp_straight(theta)
    assert float(alpha) == 0.0
    alpha.backward()
    assert theta.grad is not None and abs(float(theta.grad)) > 0.0


def test_c_has_gradient_when_gate_is_open():
    theta = torch.zeros((), requires_grad=True)
    c = directed.curvature_from_theta(theta)
    r = torch.randn(8, 5)
    t0 = torch.randn(8, 5)
    mixed = directed.mixed_target(t0, r, c, torch.ones(()))
    mixed.sum().backward()
    assert theta.grad is not None and abs(float(theta.grad)) > 0.0


def test_exp_c_zero_is_identity_and_continuous():
    torch.manual_seed(1)
    z = torch.randn(8, 5)
    assert torch.equal(directed.exp_map(z, torch.zeros(())), z)
    near = directed.exp_map(z, torch.tensor(1e-6))
    assert torch.isfinite(near).all()
    assert torch.allclose(near, z, atol=1e-4, rtol=1e-4)


def test_directed_embedding_is_deterministic_and_bounded():
    path = TREE.parent.parent / "assets" / "behavior_graph_2018" / "forward.npz"
    if not path.is_file():
        return
    a = directed.directed_embedding(path, 32)
    b = directed.directed_embedding(path, 32)
    assert a.shape[1] == 32 and np.isfinite(a).all()
    assert np.array_equal(a, b)
    assert np.max(np.linalg.norm(a, axis=1)) < 10.0


def test_alpha_straight_through_below_zero():
    theta = torch.tensor(-1.0, requires_grad=True)
    alpha = directed.alpha_clamp_straight(theta)
    assert float(alpha) == 0.0
    alpha.backward()
    assert torch.isclose(theta.grad, torch.tensor(1.0))


def test_alpha_one_with_c_zero_is_the_directed_embedding():
    t0 = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    r = torch.flip(t0, dims=(1,))
    mixed = directed.mixed_target(t0, r, torch.zeros(()), torch.ones(()))
    assert torch.equal(mixed, directed.exp_map(r, torch.zeros(())))
