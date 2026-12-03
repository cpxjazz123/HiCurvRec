"""Dense equivalence for the Bonnet-Myers heat operator."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
from scipy import sparse
TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import heat  # noqa: E402


def _graph():
    # Two K4 blocks joined by one weak edge, plus isolated K3 components.
    blocks = []
    for _ in range(2):
        blocks.append(sparse.coo_matrix((np.ones(12), ([0,1,1,2,2,3,3,0,0,2,1,3], [1,0,2,1,3,2,0,3,2,0,3,1])), shape=(4,4)).tocsr())
    for _ in range(3):
        blocks.append(sparse.coo_matrix((np.ones(6), ([0,1,1,2,2,0], [1,0,2,1,0,2])), shape=(3,3)).tocsr())
    a = sparse.block_diag(blocks, format="csr")
    a[3, 4] = 0.05; a[4, 3] = 0.05
    return a


def test_heat_operator_matches_dense_matrix():
    a = _graph()
    s, _, _ = GC.diffusion_matrix(a)
    kappa = 0.4
    s2 = s @ s; s3 = s2 @ s; s4 = s3 @ s
    dense = s.toarray() + 0.5 * s2.toarray() + kappa * (0.5 * s3.toarray() + 0.25 * s4.toarray())
    np.fill_diagonal(dense, 0.0)
    op = heat.heat_operator(s, kappa)
    rng = np.random.default_rng(42)
    for _ in range(3):
        v = rng.normal(size=a.shape[0])
        assert np.allclose(op @ v, dense @ v, atol=1e-12, rtol=0.0)


def test_heat_operator_is_symmetric_and_diagonal_free():
    a = _graph()
    s, _, _ = GC.diffusion_matrix(a)
    op = heat.heat_operator(s, 0.4)
    rng = np.random.default_rng(7)
    x, y = rng.normal(size=(2, a.shape[0]))
    assert abs(float(x @ (op @ y)) - float(y @ (op @ x))) < 1e-12
    assert np.max(np.abs(np.diag(op.matmat(np.eye(a.shape[0]))))) < 1e-12


def test_zero_kappa_matches_zero_diagonal_target():
    a = _graph()
    ids = np.arange(a.shape[0], dtype=np.int64)
    got, diag = heat.build_arrays(a, ids, kappa=0.0)
    ref, _ = __import__("zero_diag").build_arrays(a, ids)
    assert diag["kappa_conf"] == 0.0
    assert np.array_equal(np.asarray(got["raw"]), np.asarray(ref["raw"]))
