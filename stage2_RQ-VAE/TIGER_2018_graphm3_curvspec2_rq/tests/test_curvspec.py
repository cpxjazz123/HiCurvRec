"""Issue #532: robust phi, curvature calibration, spectral-band decoupling."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())
sys.path.insert(0, str(TREE))

import curvspec as CS  # noqa: E402
from graphcoord import graph_coordinate_loss  # noqa: E402
import geoalign as GA  # noqa: E402
from model import RQVAE  # noqa: E402


def _config(dim=32):
    return SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=dim, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def _band_points(pattern: np.ndarray) -> np.ndarray:
    """Repeat an (n, 2) pattern over the four 8-dim bands."""
    n = pattern.shape[0]
    coords = np.zeros((n, 32), dtype=np.float64)
    for k in range(4):
        coords[:, k * 8:k * 8 + 2] = pattern
    return coords


def _circle(n=32, hub=32, radius=1.0):
    """Closed angular cluster (a ring) sharing a compact hub core."""
    theta = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    ring = np.stack([radius * np.cos(theta), radius * np.sin(theta)], axis=1)
    points = np.vstack([ring, np.zeros((hub, 2))])
    edges = [(i, (i + 1) % n) for i in range(n)]
    return _band_points(points), np.asarray([e[0] for e in edges]), np.asarray([e[1] for e in edges])


def _tree(branches=8, depth=6):
    points = [(0.0, 0.0)]
    edges = []
    for branch in range(branches):
        angle = 2 * math.pi * branch / branches
        for level in range(1, depth + 1):
            radius = level / depth
            points.append((radius * math.cos(angle), radius * math.sin(angle)))
            parent = 0 if level == 1 else 1 + branch * depth + (level - 2)
            child = 1 + branch * depth + (level - 1)
            edges.append((parent, child))
    coords = _band_points(np.asarray(points))
    return coords, np.asarray([e[0] for e in edges]), np.asarray([e[1] for e in edges])


def _grid(side=8, spacing=1.0):
    points = [(i * spacing, j * spacing) for i in range(side) for j in range(side)]
    edges = []
    for i in range(side):
        for j in range(side):
            node = i * side + j
            if i + 1 < side:
                edges.append((node, (i + 1) * side + j))
            if j + 1 < side:
                edges.append((node, i * side + (j + 1)))
    coords = _band_points(np.asarray(points))
    return coords, np.asarray([e[0] for e in edges]), np.asarray([e[1] for e in edges])


def _fit_curvature(coords, edge_u, edge_v, steps=300, lr=0.1):
    valid = np.ones(coords.shape[0], dtype=bool)
    head = CS.CurvSpecHead(coords, valid, edges=(edge_u, edge_v), pairs=256)
    optimizer = torch.optim.Adam([head.alpha], lr=lr)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = head.edge_curvature_loss()
        loss.backward()
        optimizer.step()
    return head.curvatures().detach(), float(loss.detach())


def test_phi_origin_slope_tiny_and_extreme_values_are_finite():
    sigma = torch.ones(4)
    x = torch.zeros(6, 32)
    x[0, 0] = 1e-6
    x[1, 0] = 1e-9
    x[2, 0] = 1e6
    x[3, 1] = -1e6
    x.requires_grad_(True)
    y = CS.phi(x, sigma)
    assert bool(torch.isfinite(y).all())
    y.sum().backward()
    assert bool(torch.isfinite(x.grad).all())
    # first-order slope at the origin is 1 for sigma = 1
    eps = 1e-7
    e = torch.zeros(1, 32); e[0, 0] = eps
    slope = float(CS.phi(e, sigma)[0, 0] / eps)
    assert abs(slope - 1.0) < 1e-3
    # direction preserved and radius bounded well below the extreme
    norm = float(y[2].norm())
    assert norm < 20.0


def test_phi_matches_the_closed_form_on_a_random_vector():
    rng = np.random.default_rng(3)
    x = torch.from_numpy(rng.standard_normal((5, 32))).double()
    sigma = torch.from_numpy(rng.uniform(1.0, 3.0, 4)).double()
    got = CS.phi(x, sigma)
    for row in range(5):
        for k in range(4):
            block = x[row, k * 8:(k + 1) * 8]
            radius = float(block.norm())
            scaled = radius / float(sigma[k])
            want = (math.asinh(scaled) / scaled) * block / float(sigma[k])
            assert torch.allclose(got[row, k * 8:(k + 1) * 8].float(), want.float(), atol=1e-6)


def test_zero_curvature_alignment_is_the_elementwise_huber():
    rng = np.random.default_rng(4)
    coords = rng.standard_normal((32, 32))
    edges = (np.arange(31), np.arange(1, 32))
    head = CS.CurvSpecHead(coords, np.ones(32, dtype=bool), edges=edges, pairs=64)
    head.alpha.data.zero_()
    with torch.no_grad():
        head.head.weight.copy_(torch.eye(32))
        head.head.bias.zero_()
    target = torch.from_numpy(coords[:8]).float()
    codes = target + torch.randn(8, 32) * 1e-4
    valid = torch.ones(8, dtype=torch.bool)
    target_phi = CS.phi(target, head.sigma)
    terms = head.band_losses(codes, target_phi, valid)
    got = terms.mean()
    want = graph_coordinate_loss(head.head, codes, target, valid)
    assert abs(float(got) - float(want)) < 1e-5
    prefix = codes.clone()
    align = head.alignment_loss(codes, prefix, target_phi, valid)
    expected = 0.25 * ((0.75 * terms[:, 0] + 0.25 * terms[:, 0]).mean()
                       + terms[:, 1:].mean(dim=0).sum())
    assert abs(float(align) - float(expected)) < 1e-6


def test_curvature_calibration_learns_all_three_signs():
    sphere = _fit_curvature(*_circle())
    tree = _fit_curvature(*_tree())
    grid = _fit_curvature(*_grid())
    assert bool((sphere[0] > 0.10).all()), sphere
    assert bool((tree[0] < -0.10).all()), tree
    assert bool((grid[0].abs() < 0.05).all()), grid


def test_curvature_loss_is_isolated_from_the_encoder_and_head():
    rng = np.random.default_rng(5)
    coords = rng.standard_normal((48, 32))
    edges = (np.arange(47), np.arange(1, 48))
    head = CS.CurvSpecHead(coords, np.ones(48, dtype=bool), edges=edges, pairs=64)
    loss = head.edge_curvature_loss()
    loss.backward()
    assert head.alpha.grad is not None and float(head.alpha.grad.abs().sum()) > 0
    assert head.head.weight.grad is None and head.head.bias.grad is None


def test_prefix_only_reaches_block_zero():
    rng = np.random.default_rng(6)
    coords = rng.standard_normal((16, 32))
    edges = (np.arange(15), np.arange(1, 16))
    head = CS.CurvSpecHead(coords, np.ones(16, dtype=bool), edges=edges, pairs=32)
    prefix = torch.randn(8, 32, requires_grad=True)
    target = torch.randn(8, 32)
    valid = torch.ones(8, dtype=torch.bool)
    target_phi = CS.phi(target, head.sigma)
    head.band_losses(prefix, target_phi, valid)[:, 0].mean().backward()
    assert head.head.weight.grad is not None and head.head.bias.grad is not None
    assert float(head.head.weight.grad[8:].abs().sum()) == 0.0
    assert float(head.head.bias.grad[8:].abs().sum()) == 0.0
    assert float(head.head.weight.grad[:8].abs().sum()) > 0.0


def test_alignment_loss_updates_the_shared_head():
    rng = np.random.default_rng(9)
    coords = rng.standard_normal((24, 32))
    edges = (np.arange(23), np.arange(1, 24))
    head = CS.CurvSpecHead(coords, np.ones(24, dtype=bool), edges=edges, pairs=32)
    codes = torch.randn(8, 32)
    target = torch.randn(8, 32)
    valid = torch.ones(8, dtype=torch.bool)
    target_phi = CS.phi(target, head.sigma)
    head.alignment_loss(codes, codes, target_phi, valid).backward()
    assert head.head.weight.grad is not None and head.head.bias.grad is not None
    assert float(head.head.weight.grad.abs().sum()) > 0.0
    assert float(head.head.bias.grad.abs().sum()) > 0.0


def test_edge_geodesic_reports_euclidean_and_curved_lengths():
    rng = np.random.default_rng(10)
    coords = rng.standard_normal((24, 32))
    edges = (np.arange(23), np.arange(1, 24))
    head = CS.CurvSpecHead(coords, np.ones(24, dtype=bool), edges=edges, pairs=32)
    with torch.no_grad():
        head.alpha.fill_(0.5)
    report = head.edge_geodesic_sq()
    assert set(report) == {"euc", "curv", "ratio"}
    assert bool(torch.isfinite(report["ratio"]).all())
    assert not torch.allclose(report["curv"], report["euc"])


def test_return_parts_is_bit_identical_to_the_default_path():
    torch.manual_seed(7)
    raw = RQVAE(_config(), in_dim=32)
    x = torch.randn(12, 32)
    a = raw(x, return_quantized=True)
    b = raw(x, return_parts=True)
    assert torch.equal(a[0], b[0])
    assert torch.equal(a[1], b[1])
    assert a[2] == b[2]
    assert torch.equal(a[3], b[3])
    assert torch.equal(a[4], b[4])
    assert torch.equal(b[6], raw.encoder(x))


def test_trainer_audit_uses_the_curvspec_head_attributes():
    source = (TREE / "train_rqvae.py").read_text()
    assert "geohead.tau" not in source
    assert "geohead.sigma" in source
    assert "geohead.edge_geodesic_sq()" in source
    assert "edge_geodesic_sq_curv" in source


def test_motif_edges_can_be_sampled_from_an_explicit_repo_root():
    coords = np.zeros((9922, 32))
    valid = np.ones(9922, dtype=bool)
    edge_u, edge_v = CS.sample_motif_edges(coords, valid, samples=32, repo_root=ROOT)
    assert edge_u.shape == edge_v.shape == (32,)
    assert edge_u.min() >= 0 and edge_v.max() < 9922
    assert np.all(edge_u != edge_v)
