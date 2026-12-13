"""Independent dense reference agreement for issue #378."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphcoord as G  # noqa: E402
import graphcoord_reference as R  # noqa: E402


def _graph():
    edges = [(0, 1, 2.0), (1, 2, 1.0), (2, 3, 1.0), (0, 3, 3.0)]
    rows, cols, data = [], [], []
    for left, right, weight in edges:
        rows.extend((left, right))
        cols.extend((right, left))
        data.extend((weight, weight))
    return sparse.csr_matrix((np.asarray(data), (rows, cols)), shape=(4, 4))


def test_dense_and_sparse_diffusion_agree():
    a = _graph()
    s_prod, g_prod, _ = G.diffusion_matrix(a)
    s_ref, g_ref = R.diffusion_dense(a.toarray())
    assert np.allclose(s_prod.toarray(), s_ref, atol=1e-12)
    assert np.allclose(g_prod.toarray(), g_ref, atol=1e-12)


def test_truncated_svd_subspace_matches_dense_svd():
    a = _graph()
    _, g, _ = G.diffusion_matrix(a)
    raw_prod = G.truncated_svd(g, rank=2, seed=42)
    u_ref = R.svd_dense(g.toarray(), 2)
    # Individual columns can rotate in a degenerate subspace; compare the projector
    # and the row-distance geometry instead.
    p_prod = R.projector(raw_prod)
    p_ref = R.projector(u_ref)
    assert np.allclose(p_prod, p_ref, atol=1e-7)
    dist_prod = np.linalg.norm(raw_prod[:, None, :] - raw_prod[None, :, :], axis=-1)
    dist_ref = np.linalg.norm(u_ref[:, None, :] - u_ref[None, :, :], axis=-1)
    assert np.allclose(dist_prod, dist_ref, atol=1e-7)


def test_repeated_roots_are_compared_as_subspaces():
    matrix = np.diag([4.0, 4.0, 2.0])
    raw = G.truncated_svd(matrix, rank=2, seed=42)
    ref = R.svd_dense(matrix, 2)
    assert np.allclose(R.projector(raw), R.projector(ref), atol=1e-9)


def test_standardization_matches_reference():
    raw = np.asarray([[1.0, 2.0], [3.0, 6.0], [5.0, 10.0]])
    valid = np.asarray([True, True, False])
    coords, mu, sd = G.standardize(raw, valid)
    ref_coords, ref_mu, ref_sd = R.standardize_dense(raw, valid)
    assert np.allclose(coords, ref_coords)
    assert np.allclose(mu, ref_mu)
    assert np.allclose(sd, ref_sd)


def test_huber_matches_reference():
    diff = np.linspace(-2.5, 2.5, 101)
    assert np.allclose(G.huber_values(diff, 1.0), R.huber_dense(diff, 1.0))
