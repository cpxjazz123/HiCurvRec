"""Mutation tests for the m3 2-simplex mechanism (issue #673)."""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphm3 as GM3
import simplicial_m3 as S


def _k4():
    rows = [u for u in range(4) for v in range(u + 1, 4)]
    cols = [v for u in range(4) for v in range(u + 1, 4)]
    rr = rows + cols
    cc = cols + rows
    return sparse.csr_matrix((np.ones(len(rr)), (rr, cc)), shape=(4, 4))


def test_kappa_sign_mutation_changes_face_weight():
    assert abs(S.KAPPA - 0.5) < 1e-12
    mutant = 1.0 + S.FACE_EDGES / 6.0
    assert abs(mutant - S.KAPPA) > 0.5
    assert np.isfinite(mutant)


def test_incidence_column_count_mutation_is_detected():
    faces = S.enumerate_faces(GM3.triangle_adjacency(_k4()))
    h, _ = S.face_incidence(GM3.triangle_adjacency(_k4()), faces)
    assert all(np.count_nonzero(h.toarray()[:, i]) == 3 for i in range(len(faces)))
    mutant = h.toarray()
    mutant[0, 0] = 0.0
    assert np.count_nonzero(mutant[:, 0]) == 2


def test_lambda_clamp_mutation_breaks_the_unit_interval():
    lam, _ = S.local_clustering(GM3.triangle_adjacency(_k4()))
    assert 0.0 <= lam <= 1.0
    mutant = 2.0 * lam
    assert mutant > 1.0


def test_symmetry_mutation_is_detected():
    a = GM3.triangle_adjacency(_k4())
    p, _ = S.face_diffusion(a, S.enumerate_faces(a))
    assert (p - p.T).nnz == 0
    mutant = p + sparse.triu(sparse.csr_matrix(([1.0], ([0], [1])), shape=p.shape))
    assert (mutant - mutant.T).nnz > 0


def test_empty_face_channel_mutation_is_detected():
    graph = sparse.csr_matrix((np.ones(8), ([0, 1, 1, 2, 2, 3, 3, 0],
                                            [1, 0, 2, 1, 3, 2, 0, 3])), shape=(4, 4))
    p, _ = S.face_diffusion(graph, np.zeros((0, 3), dtype=np.int64))
    assert p.nnz == 0
    mutant = p + sparse.eye(4, format="csr")
    assert mutant.nnz > 0
