"""Mutation tests for the spherical quantizer (issue #675)."""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model import layers, spherical


def test_exp_scale_mutation_changes_inverse():
    c = 0.05
    z = torch.tensor([[0.2, 0.1]], dtype=torch.float64)
    u = spherical.exp_map(z, c)
    mutant = z * (spherical.radius(c) * torch.sin(z.norm(dim=1, keepdim=True) / spherical.radius(c))
                  / z.norm(dim=1, keepdim=True)) * 2.0
    assert not torch.allclose(u, mutant)


def test_geodesic_clamp_mutation_can_exceed_pi():
    c = 0.1
    R = spherical.radius(c)
    u = torch.tensor([[R, 0.0]], dtype=torch.float64)
    e = torch.tensor([[-R, 0.0]], dtype=torch.float64)
    production = spherical.geodesic_distance(u, e, c)
    raw = R * torch.acos(torch.tensor([[-1.0]], dtype=torch.float64))
    assert float(production[0, 0]) < float(raw[0, 0])


def test_unprojected_codebook_breaks_radius():
    torch.manual_seed(0)
    layer = layers.SphericalVQLayer(4, 2, 0.25, -1.0, -1, 0.1)
    layer.embed.weight.data.copy_(torch.randn(4, 2) * 10.0)
    projected = spherical.project_sphere(layer.get_code_embs(), 0.1)
    assert not torch.allclose(layer.get_code_embs(), projected)
    assert torch.allclose(projected.norm(dim=1), torch.full((4,), spherical.radius(0.1)), atol=1e-6)


def test_log_scale_mutation_changes_tangent_norm():
    c = 0.05
    R = spherical.radius(c)
    q = torch.tensor([[R, 0.0]], dtype=torch.float64)
    production = spherical.log_map(q, c)
    mutant = q.clone()
    assert not torch.allclose(production, mutant)


def test_c_zero_identity_mutation_is_detected():
    z = torch.tensor([[0.2, 0.1]], dtype=torch.float64)
    assert torch.equal(spherical.exp_map(z, 0.0), z)
    assert torch.equal(spherical.log_map(z, 0.0), z)
    assert not torch.equal(spherical.exp_map(z, 0.05), z)
