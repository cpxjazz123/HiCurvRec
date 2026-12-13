"""Focused tests for the v63 hypothesis prototype and zero-flow gate.

The dense ``expm`` accuracy check is run on the largest component of a small
connected fixture.  The real visible graph's largest component has 9,913 nodes;
a dense 9,913 x 9,913 ``expm`` is infeasible, so the real graph is checked with
the spectral bound and a sparse ``expm_multiply`` cross-check instead.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.linalg import expm
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import expm_multiply

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import v63_operator as V  # noqa: E402

PHASE1_TARGET = ROOT / "results/research/issue956/graphrecip_k64_base_coords.npz"
PHASE1_SID = ROOT / ("results/stage2_RQ-VAE/_runs/"
                     "stage2_e470cad7baa2487290563e27dc69d40d/"
                     "TIGER_2018_graphrecip_k64_base_rq/result/item_sids.json")
GRAPH = ROOT / "assets/behavior_graph_2018/forward.npz"

pytestmark = pytest.mark.skipif(
    not GRAPH.is_file() or not PHASE1_TARGET.is_file() or not PHASE1_SID.is_file(),
    reason="host v63 graph/Phase-1 assets are not available",
)


def _graph():
    """Canonical reciprocal-forward adjacency: A = B .* B^T (v62 curvature graph)."""
    with np.load(GRAPH, allow_pickle=False) as z:
        b = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    b = b.astype(np.float64)
    b.data = np.ones_like(b.data)
    b.setdiag(0.0)
    b.eliminate_zeros()
    a = b.multiply(b.T).tocsr()
    a.setdiag(0.0)
    a.eliminate_zeros()
    return a


def _phase1():
    with np.load(PHASE1_TARGET, allow_pickle=False) as z:
        t0 = np.asarray(z["coords"], dtype=np.float64)
        valid = np.asarray(z["valid"], dtype=bool)
    payload = json.loads(PHASE1_SID.read_text())
    sid = np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)
    return t0, valid, sid


def _rows(a):
    return sorted(tuple(np.asarray(row, dtype=float)) for row in a)


def _simple_graph(n, edges):
    rows = [u for u, v in edges]
    cols = [v for u, v in edges]
    return sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()


def test_zero_flow_is_bitwise_target_and_sid():
    t0, valid, sid = _phase1()
    g = _graph()
    fr = V.forman_orth(g)
    for kappa in (np.zeros(fr["u"].size), np.full(fr["u"].size, 0.7)):
        t_kappa, meta = V.curvature_diffused_target(g, t0, kappa_override=kappa)
        assert meta["zero_flow"] and np.array_equal(t_kappa, t0)
        t63, pmeta = V.prefix_cell_permutation(t0, t_kappa, sid[:, :2], valid)
        locked = V.cell_locked_sid(sid, t0, t_kappa, sid[:, :2], valid)
        assert pmeta["identity"] and np.array_equal(t63, t0)
        assert np.array_equal(locked, sid)
    t_kappa, meta = V.curvature_diffused_target(g, t0, eta=0.0)
    assert meta["zero_flow"] and np.array_equal(t_kappa, t0)
    t63, pmeta = V.prefix_cell_permutation(t0, t_kappa, sid[:, :2], valid)
    locked = V.cell_locked_sid(sid, t0, t_kappa, sid[:, :2], valid)
    assert pmeta["identity"] and np.array_equal(t63, t0)
    assert np.array_equal(locked, sid)
    assert np.array_equal(V.off_target(t0), t0)
    assert np.array_equal(V.off_sid(sid), sid)


def test_permutation_preserves_each_prefix_cell_multiset():
    rng = np.random.default_rng(42)
    n = 12
    t0 = rng.normal(size=(n, 5))
    t_diff = rng.normal(size=(n, 5))
    prefix = np.asarray([[0, 0], [0, 0], [0, 0], [0, 1], [0, 1],
                         [1, 0], [1, 0], [1, 0], [1, 0], [1, 1], [1, 1], [1, 1]])
    out, meta = V.prefix_cell_permutation(t0, t_diff, prefix)
    assert not meta["identity"]
    for cell in np.unique(prefix, axis=0):
        idx = np.flatnonzero(np.all(prefix == cell, axis=1))
        assert _rows(out[idx]) == _rows(t0[idx])
    assert not np.array_equal(out, t0)
    sid = np.column_stack([prefix, np.arange(n), np.arange(n) + 100])
    locked = V.cell_locked_sid(sid, t0, t_diff, prefix)
    assert np.array_equal(locked[:, :2], sid[:, :2])
    for cell in np.unique(prefix, axis=0):
        idx = np.flatnonzero(np.all(prefix == cell, axis=1))
        assert _rows(locked[idx, 2:]) == _rows(sid[idx, 2:])
    assert len({tuple(row) for row in locked.tolist()}) == len(locked)


def test_degenerate_and_rank_deficient_cells_are_identity():
    # Equal top singular values: no arbitrary direction may be selected.
    t0 = np.asarray([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    t_diff = np.asarray([[0.4, 0.2], [-0.3, 0.1], [0.2, -0.5], [-0.1, 0.3]])
    prefix = np.zeros((4, 2), dtype=np.int64)
    out, meta = V.prefix_cell_permutation(t0, t_diff, prefix)
    assert meta["identity"] and np.array_equal(out, t0)
    # Rank-deficient and singleton cells are no-ops too.
    t0 = np.ones((3, 2))
    out, meta = V.prefix_cell_permutation(t0, t_diff[:3], prefix[:3])
    assert meta["identity"] and np.array_equal(out, t0)
    out, meta = V.prefix_cell_permutation(t0[:1], t_diff[:1], prefix[:1])
    assert meta["identity"] and np.array_equal(out, t0[:1])


def test_constant_or_zero_curvature_enters_identity():
    t0 = np.arange(24, dtype=np.float64).reshape(8, 3)
    rows = np.array([0, 1, 2, 3, 4, 5, 6])
    g = _simple_graph(8, list(zip(rows.tolist(), (rows + 1).tolist())))
    g = (g + g.T).tocsr()
    for kappa in (np.zeros(rows.size), np.full(rows.size, -1.3)):
        out, meta = V.curvature_diffused_target(g, t0, kappa_override=kappa)
        assert meta["zero_flow"] and np.array_equal(out, t0)


def test_real_nonzero_kappa_produces_finite_target():
    rng = np.random.default_rng(7)
    n = 10
    rows = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8])
    g = _simple_graph(n, list(zip(rows.tolist(), (rows + 1).tolist())))
    g = (g + g.T).tocsr()
    t0 = rng.normal(size=(n, 4))
    kappa = rng.normal(size=rows.size)
    out, meta = V.curvature_diffused_target(g, t0, kappa_override=kappa)
    assert not meta["zero_flow"]
    assert np.all(np.isfinite(out))
    assert not np.array_equal(out, t0)
    assert meta["lambda_max_curvature"] <= meta["lambda_max_upper"] + 1e-10
    assert meta["lambda_max_zero"] <= meta["lambda_max_upper"] + 1e-10
    assert meta["lambda_max_upper"] == 2.0


def test_spectral_overflow_is_rejected(monkeypatch):
    # Force the independent spectral estimate over the certified bound; the
    # operator must fail closed instead of accepting an invalid Chebyshev scale.
    n = 4
    g = _simple_graph(n, [(0, 1), (1, 2), (2, 3)])
    g = (g + g.T).tocsr()
    t0 = np.arange(8, dtype=np.float64).reshape(4, 2)
    calls = {"n": 0}

    def fake_spectral_max(laplacian):
        calls["n"] += 1
        return 1.0 if calls["n"] == 1 else 2.5

    monkeypatch.setattr(V, "spectral_max", fake_spectral_max)
    with pytest.raises(ValueError, match="certified upper bound"):
        V.curvature_diffused_target(g, t0, kappa_override=np.asarray([0.1, -0.2, 0.3]))


def test_projection_sign_and_projection_tie(monkeypatch):
    # Sign convention: the largest-|.| coordinate is positive.
    t0 = np.asarray([[-2.0, 0.0], [2.0, 0.0]])
    direction = V._projection(t0)
    assert direction is not None
    assert direction[int(np.argmax(np.abs(direction)))] > 0.0
    # Force a known projection to exercise equal-score tie-breaking by item id.
    monkeypatch.setattr(V, "_projection", lambda cell: np.asarray([1.0, 0.0]))
    t0 = np.asarray([[0.0, 9.0], [0.0, 8.0], [1.0, 7.0]])
    t_diff = np.asarray([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    out, _ = V.prefix_cell_permutation(t0, t_diff, np.zeros((3, 2), dtype=np.int64))
    assert np.array_equal(out[0], t0[1])
    assert np.array_equal(out[1], t0[2])
    assert np.array_equal(out[2], t0[0])


def test_forman_orth_known_small_graph_truth_table():
    graphs = {
        "dyad": _simple_graph(2, [(0, 1)]),
        "triangle": _simple_graph(3, [(0, 1), (1, 2), (2, 0)]),
        "4cycle": _simple_graph(4, [(0, 1), (1, 2), (2, 3), (3, 0)]),
        "K4": _simple_graph(4, [(i, j) for i in range(4) for j in range(i + 1, 4)]),
        "star": _simple_graph(4, [(0, 1), (0, 2), (0, 3)]),
        "P4": _simple_graph(4, [(0, 1), (1, 2), (2, 3)]),
        "K2_3": _simple_graph(5, [(i, j) for i in range(2) for j in range(2, 5)]),
        "K3_3": _simple_graph(6, [(i, j) for i in range(3) for j in range(3, 6)]),
    }
    expected = {
        "dyad": ([0.0], [2.0]),
        "triangle": ([0.0] * 3, [3.0] * 3),
        "4cycle": ([0.0] * 4, [0.0] * 4),
        "K4": ([0.0] * 6, [4.0] * 6),
        "star": ([0.0] * 3, [0.0] * 3),
        "P4": ([0.0] * 3, [1.0, 0.0, 1.0]),
        "K2_3": ([0.0] * 6, [-1.0] * 6),
        "K3_3": ([0.0] * 9, [-2.0] * 9),
    }
    for name, graph in graphs.items():
        fr = V.forman_orth((graph + graph.T).tocsr())
        orth_expected, raw_expected = expected[name]
        assert np.array_equal(fr["F_orth"], np.asarray(orth_expected)), name
        assert np.array_equal(fr["F"], np.asarray(raw_expected)), name
    a = np.zeros((10, 10), dtype=float)
    for i in range(4):
        for j in range(i + 1, 4):
            a[i, j] = a[j, i] = 1
    for i in range(4, 7):
        for j in range(7, 10):
            a[i, j] = a[j, i] = 1
    fr = V.forman_orth(sp.csr_matrix(a))
    assert np.allclose(np.sort(np.unique(np.round(fr["F_orth"], 8))), [-2.4, 3.6])


def test_heat_apply_matches_dense_expm_on_largest_component():
    # Largest component of the small, connected truth-table fixture.  The real
    # graph's largest component is 9,913 nodes; dense expm there is infeasible.
    n = 10
    edges = [(i, (i + 1) % n) for i in range(n)] + [(0, 5), (2, 7)]
    g = _simple_graph(n, edges)
    g = (g + g.T).tocsr()
    _, labels = connected_components(g, directed=False)
    assert len(set(labels.tolist())) == 1
    fr = V.forman_orth(g)
    kappa = np.linspace(-0.2, 0.3, fr["u"].size)
    weights, _ = V.curvature_weights(kappa)
    l0 = V.normalized_laplacian(n, fr["u"], fr["v"], np.ones_like(kappa))
    lk = V.normalized_laplacian(n, fr["u"], fr["v"], weights)
    lam0 = V.spectral_max(l0)
    lamk = V.spectral_max(lk)
    upper = 2.0
    assert lam0 <= upper + 1e-10 and lamk <= upper + 1e-10
    t = 1.0 / lam0
    x = np.random.default_rng(1173).normal(size=(n, 2))
    for lap in (l0, lk):
        got = V.heat_apply(lap, x, t, lambda_max=upper)
        expected = expm(-t * lap.toarray()) @ x
        assert np.max(np.abs(got - expected)) <= 1e-10


def test_real_graph_precheck_nonidle_and_degree_confound():
    t0, valid, sid = _phase1()
    g = _graph()
    out, meta = V.curvature_diffused_target(g, t0)
    assert not meta["zero_flow"]
    assert int(np.any(np.abs(out - t0) > 1e-12, axis=1).sum()) > 0
    assert meta["lambda_max_curvature"] <= meta["lambda_max_zero"] + 1e-10
    fr = V.forman_orth(g)
    weights, _ = V.curvature_weights(fr["F_orth"])
    conf = V.degree_confound(fr["u"], fr["v"], weights, fr["degree"])
    assert conf["pearson"] <= 0.3 and conf["spearman"] <= 0.3
    t63, pmeta = V.prefix_cell_permutation(t0, out, sid[:, :2], valid)
    moved = int(np.any(t63 != t0, axis=1).sum())
    rel_norm = float(np.linalg.norm(t63 - t0) / max(float(np.linalg.norm(t0)), 1e-30))
    assert moved == 72
    assert abs(rel_norm - 0.06066315648260001) <= 1e-12
    assert pmeta["moved_rows"] == moved


def test_real_graph_sparse_expm_cross_check():
    # Sparse reference on the real largest component; this is the feasible
    # analogue of the dense check for the 9,913-node graph.
    t0, _, _ = _phase1()
    g = _graph()
    fr = V.forman_orth(g)
    weights, _ = V.curvature_weights(fr["F_orth"])
    lk = V.normalized_laplacian(g.shape[0], fr["u"], fr["v"], weights)
    l0 = V.normalized_laplacian(g.shape[0], fr["u"], fr["v"], np.ones_like(fr["F_orth"]))
    lam0 = V.spectral_max(l0)
    lamk = V.spectral_max(lk)
    t = 1.0 / lam0
    upper = max(lam0, lamk)
    x = t0[:, :2]
    got = V.heat_apply(lk, x, t, lambda_max=upper)
    expected = np.column_stack([
        expm_multiply(-t * lk, x[:, j]) for j in range(x.shape[1])
    ])
    assert np.max(np.abs(got - expected)) <= 1e-10
