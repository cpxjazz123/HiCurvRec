"""Issue #725: dual hyperbolic/spherical gate tests."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model import dualgeom  # noqa: E402
from graphcoord import build_readout  # noqa: E402


def _tensor(seed=725, rows=7, dim=32):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(rows, dim, generator=generator)


class _ConstantGate(torch.nn.Module):
    def __init__(self, value: float):
        super().__init__()
        self.value = value

    def forward(self, quantized: torch.Tensor) -> torch.Tensor:
        return torch.full((quantized.shape[0],), self.value, dtype=quantized.dtype,
                          device=quantized.device)


def test_distance_squared_zero_is_euclidean_and_signed_are_finite():
    z = _tensor(726)
    x = _tensor(727)
    zero = dualgeom.distance_squared(z, x, 0.0)
    assert torch.equal(zero, ((z - x) ** 2).sum(dim=-1))
    for c in (dualgeom.C_NEG, dualgeom.C_POS):
        got = dualgeom.distance_squared(z, x, c)
        assert bool(torch.isfinite(got).all()) and bool((got >= 0).all())
        assert torch.allclose(got, dualgeom.distance_squared(x, z, c), atol=1e-6)


def test_gate_is_in_unit_interval_and_differentiable():
    gate = dualgeom.GeometryGate(8, 16)
    values = gate(_tensor(728, 9, 8))
    assert values.shape == (9,)
    assert bool(((values > 0) & (values < 1)).all())
    values.sum().backward()
    assert any(parameter.grad is not None and float(parameter.grad.abs().sum()) > 0
               for parameter in gate.parameters())


def test_gate_endpoints_equal_single_expert_losses():
    head = build_readout(8, 32)
    quantized = _tensor(729, 7, 8)
    target = _tensor(730)
    valid = torch.tensor([True, True, False, True, True, False, True])
    for value, c in ((0.0, dualgeom.C_POS), (1.0, dualgeom.C_NEG)):
        gate = _ConstantGate(value)
        got = dualgeom.dual_geodesic_huber_loss(
            head, gate, quantized, target, valid, weight=0.02, delta=1.0)
        prediction = head(quantized)
        squared = dualgeom.distance_squared(prediction[valid], target[valid], c)
        want = 0.02 * dualgeom.squared_huber(squared, 1.0).mean()
        assert torch.allclose(got, want, atol=1e-7)


def test_both_experts_receive_gradient_and_gate_moves():
    head = build_readout(8, 32)
    gate = dualgeom.GeometryGate(8, 16)
    quantized = _tensor(731, 7, 8)
    target = _tensor(732)
    valid = torch.ones(7, dtype=torch.bool)
    loss = dualgeom.dual_geodesic_huber_loss(
        head, gate, quantized, target, valid, weight=0.02, delta=1.0)
    loss.backward()
    assert any(parameter.grad is not None and float(parameter.grad.abs().sum()) > 0
               for parameter in head.parameters())
    assert any(parameter.grad is not None and float(parameter.grad.abs().sum()) > 0
               for parameter in gate.parameters())


def test_five_source_mutations_are_detected():
    source = (TREE / "model" / "dualgeom.py").read_text()
    mutations = [
        ("return torch.sigmoid(self.net(quantized)).squeeze(-1)",
         "return self.net(quantized).squeeze(-1)"),
        ("C_NEG = -0.1", "C_NEG = 0.1"),
        ("0.5 * squared * squared", "squared * squared"),
        ("squared <= delta", "squared >= delta"),
        ("gate_value[valid] * neg + (1.0 - gate_value[valid]) * pos",
         "gate_value[valid] * pos + (1.0 - gate_value[valid]) * neg"),
    ]
    detected = 0
    for old, new in mutations:
        assert old in source
        namespace = {"__name__": "mutant_dualgeom"}
        exec(compile(source.replace(old, new, 1), "<mutant>", "exec"), namespace)
        try:
            if "sigmoid" in old:
                gate = namespace["GeometryGate"](4, 8)
                with torch.no_grad():
                    gate.net[2].bias.fill_(10.0)
                values = gate(torch.zeros(3, 4))
                assert bool(((values > 0) & (values < 1)).all())
            elif "C_NEG" in old:
                assert namespace["C_NEG"] == -0.1
            elif "0.5 * squared" in old:
                values = namespace["squared_huber"](torch.tensor([0.5]), 1.0)
                assert torch.allclose(values, torch.tensor([0.125]))
            elif "<= delta" in old:
                values = namespace["squared_huber"](torch.tensor([0.5, 2.0]), 1.0)
                assert torch.allclose(values, torch.tensor([0.125, 1.5]))
            else:
                head = torch.nn.Linear(4, 4)
                torch.manual_seed(733)
                quantized = torch.randn(5, 4)
                target = torch.randn(5, 4)
                valid = torch.ones(5, dtype=torch.bool)
                gate = lambda q: torch.ones(q.shape[0])
                got = namespace["dual_geodesic_huber_loss"](
                    head, gate, quantized, target, valid, weight=0.02, delta=1.0)
                prediction = head(quantized)
                neg = namespace["squared_huber"](namespace["distance_squared"](
                    prediction, target, namespace["C_NEG"]), 1.0).mean() * 0.02
                assert torch.allclose(got, neg)
        except AssertionError:
            detected += 1
        else:
            raise AssertionError("mutation was not detected: " + old)
    assert detected == len(mutations)
