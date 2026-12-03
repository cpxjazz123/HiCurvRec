"""Stationary-mode deflation: a synthetic graph with many trivial components."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import deflation as D  # noqa: E402
import graphcoord as GC  # noqa: E402


def _synthetic():
    # One 60-node ring community plus 40 disconnected triangles.
    n_big = 60
    rows, cols = [], []
    for i in range(n_big):
        j = (i + 1) % n_big
        rows.extend((i, j)); cols.extend((j, i))
    blocks = [sparse.coo_matrix((np.ones(len(rows)), (rows, cols)),
                                shape=(n_big, n_big)).tocsr()]
    for k in range(40):
        blocks.append(sparse.coo_matrix(
            (np.ones(6), ([0, 1, 1, 2, 2, 0], [1, 0, 2, 1, 0, 2])),
            shape=(3, 3)).tocsr())
    return sparse.block_diag(blocks, format="csr")


def test_stationary_vectors_are_in_the_deflated_nullspace():
    a = _synthetic()
    _, g, degree = GC.diffusion_matrix(a)
    labels, phi, ncomp, _ = D.stationary_components(a)
    op = D.deflated_operator(g, labels, phi, ncomp)
    for component in range(ncomp):
        vector = np.zeros(a.shape[0], dtype=np.float64)
        mask = labels == component
        if not np.any(degree[mask] > 0):
            continue
        vector[mask] = phi[mask]
        assert np.linalg.norm(op @ vector) < 1e-12


def test_deflated_operator_is_symmetric():
    a = _synthetic()
    _, g, _, = GC.diffusion_matrix(a)
    labels, phi, ncomp, _ = D.stationary_components(a)
    op = D.deflated_operator(g, labels, phi, ncomp)
    rng = np.random.default_rng(42)
    x, y = rng.normal(size=(2, a.shape[0]))
    assert abs(float(x @ (op @ y)) - float(y @ (op @ x))) < 1e-12


def test_deflation_removes_all_trivial_modes():
    a = _synthetic()
    _, g, _ = GC.diffusion_matrix(a)
    labels, phi, ncomp, _ = D.stationary_components(a)
    plain = svds(g.astype(np.float64), k=8, which="LM",
                 v0=np.random.default_rng(42).standard_normal(a.shape[0]),
                 tol=1e-10, maxiter=10000)[1]
    # With the baseline's setdiag(0), an isolated triangle has eigenvalue 1.25
    # (not 1.5); the point is that all eight leading directions are the same
    # trivial component mode.
    assert np.all(np.abs(np.sort(plain) - 1.25) < 1e-6)
    _, singular, orthogonality = D.deflated_svd(
        g, labels, phi, ncomp, rank=8, seed=42)
    assert orthogonality < 1e-8
    assert np.all(singular < 1.25 - 1e-6)


def test_deflated_arrays_are_standardized_and_hashable():
    a = _synthetic()
    ids = np.arange(a.shape[0], dtype=np.int64)
    arrays, diagnostics = D.build_arrays(a, ids, rank=8)
    assert arrays["raw"].shape == (a.shape[0], 8)
    assert arrays["coords"].shape == (a.shape[0], 8)
    assert np.all(arrays["coords"][~arrays["valid"].astype(bool)] == 0.0)
    assert diagnostics["stationary_modes"] == 41
    assert "content_digest" in arrays
