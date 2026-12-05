"""Issue #673: 2-simplex face channel and lambda=0 regression tests."""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphm3 as GM3
import simplicial_m3 as S


def _undirected(edges, n):
    rows = [u for u, v in edges] + [v for u, v in edges]
    cols = [v for u, v in edges] + [u for u, v in edges]
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def _k4():
    return _undirected([(u, v) for u in range(4) for v in range(u + 1, 4)], 4)


def _prism():
    return _undirected([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3),
                        (0, 3), (1, 4), (2, 5)], 6)


def _k33():
    return _undirected([(u, v) for u in range(3) for v in range(3, 6)], 6)


def test_zero_lambda_is_bitwise_the_frozen_m3_target():
    graph = _k4()
    ids = np.arange(4, dtype=np.int64)
    got, identity = S.build_target(graph, ids, rank=3, lambda_override=0.0)
    base = GM3.build_arrays(graph, ids, rank=3)
    for key in ("raw", "coords", "mu", "sd", "valid", "item_ids", "content_digest"):
        assert np.array_equal(np.asarray(got[key]), np.asarray(base[key])), key
    assert identity["zero_curve_exact"] is True


def test_face_channel_is_symmetric_nonnegative_and_loop_free():
    graph = _k4()
    motif = GM3.triangle_adjacency(graph)
    faces = S.enumerate_faces(motif)
    assert len(faces) == 4
    p, stats = S.face_diffusion(motif, faces)
    assert p.shape == (4, 4)
    assert (p - p.T).nnz == 0
    assert np.all(p.data >= 0.0)
    assert np.all(p.diagonal() == 0.0)
    assert stats["faces"] == 4 and stats["face_edges"] > 0


def test_face_incidence_matches_the_triangle_enumeration():
    graph = _k4()
    motif = GM3.triangle_adjacency(graph)
    faces = S.enumerate_faces(motif)
    h, kappa = S.face_incidence(motif, faces)
    assert h.shape == (4, 4)
    assert np.all(kappa > 0.0)
    dense = h.toarray()
    assert np.all((dense > 0) == (dense != 0))
    for col in range(4):
        assert np.count_nonzero(dense[:, col]) == 3


def test_edge_weights_and_curvature_are_bounded():
    graph = _k4()
    motif = GM3.triangle_adjacency(graph)
    ew = S.edge_weights(motif)
    assert ew["max_count"] > 0
    assert np.all(ew["weights"] >= 0.0) and np.all(ew["weights"] <= 1.0)
    assert np.isfinite(S.KAPPA) and 0.0 < S.KAPPA <= 1.0


def test_empty_faces_make_the_face_channel_zero():
    graph = _undirected([(0, 1), (1, 2), (2, 3), (3, 0)], 4)
    motif = GM3.triangle_adjacency(graph)
    assert S.enumerate_faces(motif).shape == (0, 3)
    p, stats = S.face_diffusion(motif, S.enumerate_faces(motif))
    assert p.nnz == 0 and p.shape == (4, 4)
    assert stats["faces"] == 0
    lam, nodes = S.local_clustering(motif)
    assert lam == 0.0 and nodes == 0


def test_same_degree_topology_changes_the_face_channel():
    prism, k33 = _prism(), _k33()
    dp = np.asarray(prism.sum(axis=1)).ravel()
    dk = np.asarray(k33.sum(axis=1)).ravel()
    assert np.array_equal(dp, dk)
    fp = S.enumerate_faces(GM3.triangle_adjacency(prism))
    fk = S.enumerate_faces(GM3.triangle_adjacency(k33))
    assert len(fp) > 0 and len(fk) == 0
    lp, _ = S.local_clustering(GM3.triangle_adjacency(prism))
    lk, _ = S.local_clustering(GM3.triangle_adjacency(k33))
    assert lp > lk == 0.0


def test_real_target_is_hash_bound_and_finite():
    root = TREE.parents[1]
    identity = S.load_identity(root / "results/research/issue673/graphm3_simplicialcurv_identity.json")
    assert 0.0 < identity["lambda"] <= 1.0
    assert identity["faces"] > 0
    target = S.GC.GraphTarget(identity["target_path"])
    assert np.all(np.isfinite(target.raw))
    assert np.all(np.isfinite(target.coords))
    assert identity["spectral_diff"] > 0.0
