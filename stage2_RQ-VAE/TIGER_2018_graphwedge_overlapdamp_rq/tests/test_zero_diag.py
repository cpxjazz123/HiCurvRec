"""Explicit zero-diagonal diffusion regression for the SciPy 1.13.1 defect."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import zero_diag as Z  # noqa: E402
import graphcoord as GC  # noqa: E402


def test_isolated_triangle_has_zero_diagonal_and_1_25_top():
    a = sparse.csr_matrix((np.ones(6), ([0, 1, 1, 2, 2, 0], [1, 0, 2, 1, 0, 2])), shape=(3, 3))
    _, g, _ = Z.zero_diag_diffusion_matrix(a)
    assert np.max(np.abs(g.diagonal())) == 0.0
    singular = svds(g.astype(np.float64), k=2, which="LM",
                    v0=np.ones(3), tol=1e-12, maxiter=10000)[1]
    assert abs(float(singular.max()) - 1.25) < 1e-12


def test_real_graphm3_diagonal_is_zero_and_matches_the_fixed_spectrum():
    graph = GC.load_adjacency(GC.repo_root().joinpath(*GC.GRAPH_REL))
    import pytest
    GM3 = pytest.importorskip("graphm3")
    a = GM3.triangle_adjacency(graph)
    _, g, _ = Z.zero_diag_diffusion_matrix(a)
    assert np.max(np.abs(g.diagonal())) == 0.0
    singular = np.sort(svds(g.astype(np.float64), k=5, which="LM",
                            v0=np.random.default_rng(42).standard_normal(a.shape[0]),
                            tol=1e-10, maxiter=10000)[1])[::-1]
    expected = np.asarray([1.4822496821, 1.2560145214, 1.2500000000,
                           1.2499999999, 1.2499999999])
    assert np.allclose(singular, expected, atol=1e-5, rtol=0.0)
