"""Issue #545: adaptive constant-curvature product-manifold diffusion target."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import sparse

torch.set_num_threads(1)

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import curvdiff as CV  # noqa: E402
import curvdiff_reference as REF  # noqa: E402
import graphcoord as GC  # noqa: E402
import graphm3 as GM3  # noqa: E402


def _undirected(edges, n):
    rows = [u for u, v in edges] + [v for u, v in edges]
    cols = [v for u, v in edges] + [u for u, v in edges]
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def _y(rng, n=32, scale=0.4):
    return rng.normal(size=(n, 32)) * scale


def test_zero_curvature_is_exactly_euclidean():
    rng = np.random.default_rng(3)
    a = _y(rng, 40)
    b = a + rng.normal(size=a.shape) * 0.1
    scales = torch.tensor([1.0, 0.7, 1.3, 0.9], dtype=torch.float64)
    c = torch.zeros(4, dtype=torch.float64)
    produced = CV.manifold_distance(torch.tensor(a), torch.tensor(b), c, scales).numpy()
    diff = a - b
    expected = np.sqrt(sum(
        (np.linalg.norm(diff[:, k * 8:(k + 1) * 8], axis=1) / float(scales[k])) ** 2
        for k in range(4)))
    assert np.allclose(produced, expected, rtol=0.0, atol=1e-10)
    assert np.allclose(CV.exp_map(torch.tensor(a), torch.tensor(0.0)).numpy(), a, atol=0.0)


def test_negative_curvature_preserves_the_origin_distance():
    rng = np.random.default_rng(4)
    v = rng.normal(size=(20, 8))
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    v *= np.linspace(0.01, 0.2, 20)[:, None]
    for curvature in (-0.7, -0.2):
        p = CV.exp_map(torch.tensor(v), torch.tensor(curvature)).numpy()
        got = REF.distance(p, np.zeros_like(p), curvature)
        assert np.allclose(got, np.linalg.norm(v, axis=1), rtol=1e-8, atol=1e-10)


def test_positive_curvature_origin_distance_and_guard():
    rng = np.random.default_rng(5)
    v = rng.normal(size=(20, 8))
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    v *= np.linspace(0.001, 0.01, 20)[:, None]
    p = CV.exp_map(torch.tensor(v), torch.tensor(0.5)).numpy()
    got = REF.distance(p, np.zeros_like(p), 0.5)
    assert np.allclose(got, np.linalg.norm(v, axis=1), rtol=1e-6, atol=1e-8)
    # the guard bounds the ball radius and keeps every value finite
    big = torch.tensor(rng.normal(size=(8, 8)) * 1e3)
    pb = CV.exp_map(big, torch.tensor(0.9))
    assert bool(torch.isfinite(pb).all())
    assert float(pb.norm(dim=-1).max()) < math.tan(CV.BETA) / math.sqrt(0.9) + 1e-6


def test_branches_are_c1_at_the_zero_band():
    rng = np.random.default_rng(6)
    a = _y(rng, 8, 0.3)
    b = _y(rng, 8, 0.3)
    scales = torch.ones(4, dtype=torch.float64)
    center = CV.manifold_distance(torch.tensor(a), torch.tensor(b), torch.zeros(4, dtype=torch.float64), scales)
    for value in (1e-5 - 1e-9, 1e-5, 1e-5 + 1e-9, -1e-5 - 1e-9, -1e-5 + 1e-9):
        got = CV.manifold_distance(torch.tensor(a), torch.tensor(b), torch.full((4,), value, dtype=torch.float64), scales)
        assert torch.allclose(got, center, rtol=1e-4, atol=1e-8), value
    # derivative continuity at c = 0 (the three branches are C1 there)
    h = 1e-6
    def d_at(value):
        return CV.manifold_distance(torch.tensor(a), torch.tensor(b),
                                    torch.full((4,), value, dtype=torch.float64), scales)
    left = (d_at(0.0) - d_at(-h)) / h
    right = (d_at(h) - d_at(0.0)) / h
    assert torch.allclose(left, right, rtol=1e-3, atol=1e-6)


def test_symmetry_triangle_and_extremes():
    rng = np.random.default_rng(7)
    a = _y(rng, 24, 0.3)
    b = _y(rng, 24, 0.3)
    c = _y(rng, 24, 0.3)
    scales = torch.tensor([1.0, 0.8, 1.1, 0.95], dtype=torch.float64)
    for curvature in ([-0.5] * 4, [0.0] * 4, [0.3] * 4, [-0.2, 0.1, 0.0, 0.4]):
        cv = torch.tensor(curvature)
        dab = CV.manifold_distance(torch.tensor(a), torch.tensor(b), cv, scales)
        dba = CV.manifold_distance(torch.tensor(b), torch.tensor(a), cv, scales)
        assert torch.allclose(dab, dba, rtol=1e-12, atol=1e-12)
        dac = CV.manifold_distance(torch.tensor(a), torch.tensor(c), cv, scales)
        dbc = CV.manifold_distance(torch.tensor(b), torch.tensor(c), cv, scales)
        assert bool((dac <= dab + dbc + 1e-9).all())
        assert bool(torch.isfinite(dab).all()) and bool((dab >= 0).all())


def test_production_matches_the_independent_law_of_cosines():
    rng = np.random.default_rng(8)
    a = _y(rng, 48, 0.25)
    b = _y(rng, 48, 0.25)
    scales = np.array([1.0, 0.7, 1.4, 0.9])
    for curvature in ([-0.6] * 4, [-0.2, -0.05, -0.4, -0.1], [0.0] * 4,
                      [0.2, 0.05, 0.4, 0.1], [-0.3, 0.2, -0.1, 0.05]):
        produced = CV.manifold_distance(torch.tensor(a), torch.tensor(b),
                                        torch.tensor(curvature), torch.tensor(scales)).numpy()
        reference = REF.manifold_distance(a, b, curvature, scales)
        assert np.allclose(produced, reference, rtol=1e-6, atol=1e-9), curvature


def test_scale_invariance_and_zero_anchor():
    rng = np.random.default_rng(9)
    d = rng.uniform(0.01, 1.0, 256)
    D = torch.tensor(rng.uniform(0.01, 1.0, 256), dtype=torch.float64)
    log_gamma = torch.tensor(0.3, dtype=torch.float64)
    base = CV.distortion(D, torch.tensor(d, dtype=torch.float64), log_gamma)
    shifted = CV.distortion(D, torch.tensor(d * 3.0, dtype=torch.float64), log_gamma + math.log(3.0))
    assert float(base) == pytest.approx(float(shifted), rel=1e-9, abs=1e-12)
    # 0 steps and 0 anchor is exactly the frozen SVD target
    Y0 = _y(rng, 16)
    u = np.array([0, 1, 2, 3]); v = np.array([4, 5, 6, 7])
    dd = np.linalg.norm(Y0[u] - Y0[v], axis=1) + 1e-3
    fit = CV.fit_embedding(Y0, u, v, dd, np.ones(16, bool), steps=0, anchor=0.0, device="cpu")
    assert np.allclose(fit["Y"], Y0, atol=1e-12)
    assert np.allclose(fit["c"], 0.0)


def test_gradients_reach_curvature_and_coordinates():
    rng = np.random.default_rng(10)
    Y0 = _y(rng, 24)
    u = np.array([0, 1, 2, 3, 4]); v = np.array([5, 6, 7, 8, 9])
    dd = np.array([0.9, 0.7, 0.5, 1.1, 0.6])
    Y = torch.tensor(Y0, requires_grad=True)
    alpha = torch.zeros(4, dtype=torch.float64, requires_grad=True)
    scales = torch.ones(4, dtype=torch.float64)
    D = CV.manifold_distance(Y[u], Y[v], CV.curvatures(alpha), scales)
    loss = CV.distortion(D, torch.tensor(dd), torch.tensor(math.log(0.2)))
    loss.backward()
    assert alpha.grad is not None and float(alpha.grad.abs().max()) > 0.0
    assert Y.grad is not None and float(Y.grad.abs().max()) > 0.0


def test_fit_reduces_a_synthetic_heldout_distortion():
    rng = np.random.default_rng(11)
    truth = _y(rng, 40)
    idx = rng.integers(0, 40, 400)
    jdx = rng.integers(0, 40, 400)
    keep = idx != jdx
    u, v = idx[keep], jdx[keep]
    dd = np.linalg.norm(truth[u] - truth[v], axis=1) + 1e-3
    Y0 = _y(rng, 40)
    fit = CV.fit_embedding(Y0, u[:300], v[:300], dd[:300], np.ones(40, bool),
                           steps=300, device="cpu", learn_curvature=False)
    Y = torch.tensor(fit["Y"])
    scales = torch.tensor(fit["scales"])
    zero = torch.zeros(4, dtype=torch.float64)
    before = CV.distortion(CV.manifold_distance(torch.tensor(Y0)[u[300:]], torch.tensor(Y0)[v[300:]],
                                                zero, scales),
                           torch.tensor(dd[300:]), torch.tensor(fit["log_gamma"]))
    after = CV.distortion(CV.manifold_distance(Y[u[300:]], Y[v[300:]], zero, scales),
                          torch.tensor(dd[300:]), torch.tensor(fit["log_gamma"]))
    assert float(after) < float(before)


def test_same_degree_topology_control():
    a = _undirected([(0, 1), (0, 2), (0, 3), (3, 4), (3, 5), (4, 5)], 6)
    b = _undirected([(0, 3), (0, 4), (0, 5), (1, 2), (3, 5), (4, 5)], 6)
    assert sorted(np.asarray(a.sum(axis=1)).ravel().astype(int).tolist()) == \
           sorted(np.asarray(b.sum(axis=1)).ravel().astype(int).tolist())
    tri_a = GM3.triangle_adjacency(a).toarray()
    tri_b = GM3.triangle_adjacency(b).toarray()
    assert not np.array_equal(tri_a, tri_b)
    coords_a = GM3.build_arrays(a, np.arange(6), seed=3, rank=3)["coords"]
    coords_b = GM3.build_arrays(b, np.arange(6), seed=3, rank=3)["coords"]
    assert not np.allclose(coords_a, coords_b)
