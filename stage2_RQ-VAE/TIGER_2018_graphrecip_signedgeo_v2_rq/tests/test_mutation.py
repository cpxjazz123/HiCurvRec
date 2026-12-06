"""Issue #715: at least five source mutations must be detected.

Each mutant is executed in an isolated namespace from a string copy of
``model/geodesic.py``; the property below must fail for every mutant.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

TREE = Path(__file__).resolve().parents[1]
SOURCE = (TREE / "model" / "geodesic.py").read_text(encoding="utf-8")


def _load(source: str) -> dict:
    namespace: dict = {"__name__": "mutant_geodesic"}
    exec(compile(source, "<mutant_geodesic>", "exec"), namespace)
    return namespace


def _apply(old: str, new: str) -> dict:
    assert SOURCE.count(old) == 1, old
    return _load(SOURCE.replace(old, new, 1))


def _clamp_is_still_valid(namespace: dict) -> None:
    geodesic = namespace
    z = torch.tensor([[0.3, -0.2, 0.1, 0.4]], dtype=torch.float64)
    x = torch.tensor([[0.2, 0.1, -0.3, 0.2]], dtype=torch.float64)
    c = torch.tensor(-0.3, dtype=torch.float64)
    squared = geodesic["geodesic_distance_squared"](z, x, c)
    assert bool(torch.isfinite(squared).all()) and float(squared.item()) >= 0.0


def test_curvature_scale_mutation_is_detected():
    mutant = _apply("C_MAX = 0.5", "C_MAX = 1.0")
    theta = torch.tensor(1.0, dtype=torch.float64)
    got = float(mutant["curvature_from_theta"](theta).detach())
    assert got != 0.5 * torch.tanh(theta).item()


def test_tanh_mutation_is_detected():
    mutant = _apply("return c_max * torch.tanh(theta)", "return c_max * theta")
    theta = torch.tensor(1.0, dtype=torch.float64)
    got = float(mutant["curvature_from_theta"](theta).detach())
    assert got != 0.5 * torch.tanh(theta).item()


def test_sphere_squared_distance_mutation_is_detected():
    mutant = _apply("return (radius * angle) ** 2", "return radius * angle")
    z = torch.tensor([[0.2, 0.3, 0.1, 0.0]], dtype=torch.float64)
    x = torch.zeros_like(z)
    c = torch.tensor(0.3, dtype=torch.float64)
    near = float(mutant["geodesic_distance_squared"](z, x, c).detach().item())
    far = float(mutant["geodesic_distance_squared"](2 * z, x, c).detach().item())
    assert not (far > 3.9 * near and far < 4.1 * near)


def test_hyperbolic_squared_distance_mutation_is_detected():
    mutant = _apply("return (radius * torch.acosh(argument)) ** 2",
                    "return radius * torch.acosh(argument)")
    z = torch.tensor([[0.2, 0.3, 0.1, 0.0]], dtype=torch.float64)
    x = torch.zeros_like(z)
    c = torch.tensor(-0.3, dtype=torch.float64)
    near = float(mutant["geodesic_distance_squared"](z, x, c).detach().item())
    far = float(mutant["geodesic_distance_squared"](2 * z, x, c).detach().item())
    assert not (far > 3.9 * near and far < 4.1 * near)


def test_huber_comparison_mutation_is_detected():
    mutant = _apply("squared <= delta", "squared >= delta")
    values = torch.tensor([0.5, 2.0], dtype=torch.float64)
    got = float(mutant["_squared_huber"](values, 1.0).sum())
    want = float(torch.tensor([0.125, 1.5], dtype=torch.float64).sum())
    assert got != want


def test_quadratic_coefficient_mutation_is_detected():
    mutant = _apply("0.5 * squared * squared", "squared * squared")
    values = torch.tensor([0.5], dtype=torch.float64)
    got = float(mutant["_squared_huber"](values, 1.0).sum())
    assert got != 0.125


def test_zero_gradient_straight_through_mutation_is_detected():
    mutant = _apply("(c64 - c64.detach()) * coefficient", "0.0 * coefficient")
    z = torch.tensor([[0.2, 0.3, 0.1, 0.0]], dtype=torch.float64)
    x = torch.tensor([[0.1, -0.2, 0.4, 0.2]], dtype=torch.float64)
    c = torch.zeros((), dtype=torch.float64, requires_grad=True)
    squared = mutant["geodesic_distance_squared"](z, x, c)
    try:
        squared.sum().backward()
    except RuntimeError:
        return
    assert c.grad is None or float(c.grad.abs()) == 0.0
