"""Rank-to-distortion efficiency gate."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import riccikernel_m3 as CK  # noqa: E402


def _ring(n=32):
    rows, cols = [], []
    for i in range(n):
        j = (i + 1) % n
        rows.extend((i, j)); cols.extend((j, i))
    return coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()


def test_zero_rank_gain_collapses_to_motif():
    c = np.asarray([0.2, 0.3, 0.4, 0.5])
    gates = CK.kernel_gates(c, 0.4, 0.0)
    assert gates["eta_rank"] == 0.0
    assert np.all(gates["curvatures_effective"] == 0.0)
    a = CK.motif_matrix(_ring()).copy()
    restored = CK.kernel_adjacency(a, c, np.zeros((32, 32)), np.ones(4),
                                   gain=0.4, rank_gain=0.0)
    assert (restored != a).nnz == 0


def test_rank_gain_at_least_distortion_is_full_strength():
    c = np.asarray([0.2, 0.3, 0.4, 0.5])
    gates = CK.kernel_gates(c, 0.4, 0.5)
    assert gates["eta_rank"] == 1.0
    assert np.allclose(gates["curvatures_effective"], c)


def test_efficiency_is_continuous_between_the_two_limits():
    c = np.asarray([0.2, 0.3, 0.4, 0.5])
    for rank_gain in (0.05, 0.1, 0.2, 0.3, 0.4):
        gates = CK.kernel_gates(c, 0.4, rank_gain)
        assert abs(gates["eta_rank"] - rank_gain / 0.4) < 1e-9
        assert np.allclose(gates["curvatures_effective"], gates["eta_rank"] * c)
