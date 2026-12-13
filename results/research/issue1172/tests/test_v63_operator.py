"""Focused tests for the v63 hypothesis prototype and zero-flow gate."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import v63_operator as V  # noqa: E402

PHASE1_TARGET = ROOT / "results/research/issue956/graphrecip_k64_base_coords.npz"
PHASE1_SID = ROOT / ("results/stage2_RQ-VAE/_runs/"
                     "stage2_e470cad7baa2487290563e27dc69d40d/"
                     "TIGER_2018_graphrecip_k64_base_rq/result/item_sids.json")
GRAPH = ROOT / "assets/behavior_graph_2018/undirected.npz"


def _graph():
    with np.load(GRAPH, allow_pickle=False) as z:
        return sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))


def _phase1():
    with np.load(PHASE1_TARGET, allow_pickle=False) as z:
        t0 = np.asarray(z["coords"], dtype=np.float64)
        valid = np.asarray(z["valid"], dtype=bool)
    payload = json.loads(PHASE1_SID.read_text())
    sid = np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)
    return t0, valid, sid


def test_zero_flow_is_bitwise_target_and_sid():
    t0, valid, sid = _phase1()
    g = _graph()
    fr = V.forman_orth(g)
    for kappa in (np.zeros(fr["u"].size), np.full(fr["u"].size, 0.7)):
        out, meta = V.curvature_diffused_target(g, t0, kappa_override=kappa)
        assert meta["zero_flow"]
        assert np.array_equal(out, t0)
    out, meta = V.curvature_diffused_target(g, t0, eta=0.0)
    assert meta["zero_flow"] and np.array_equal(out, t0)
    permuted, pmeta = V.prefix_cell_permutation(t0, t0, sid[:, :2], valid)
    assert pmeta["identity"] and np.array_equal(permuted, t0)
    assert np.array_equal(V.off_target(t0), t0)
    assert np.array_equal(V.off_sid(sid), sid)
    assert np.array_equal(V.cell_locked_sid(sid, t0, t0, sid[:, :2]), sid)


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
        assert np.array_equal(np.sort(out[idx], axis=0), np.sort(t0[idx], axis=0))
    assert np.array_equal(out, t0) is False
    sid = np.column_stack([prefix, np.arange(n), np.arange(n) + 100])
    locked = V.cell_locked_sid(sid, t0, t_diff, prefix)
    assert np.array_equal(locked[:, :2], sid[:, :2])
    for cell in np.unique(prefix, axis=0):
        idx = np.flatnonzero(np.all(prefix == cell, axis=1))
        assert np.array_equal(np.sort(locked[idx, 2:], axis=0),
                              np.sort(sid[idx, 2:], axis=0))
    assert len({tuple(row) for row in locked.tolist()}) == len(locked)


def test_constant_or_zero_curvature_enters_identity():
    t0 = np.arange(24, dtype=np.float64).reshape(8, 3)
    # A simple undirected path; constant and zero kappa must both short-circuit.
    rows = np.array([0, 1, 2, 3, 4, 5, 6])
    cols = rows + 1
    g = sp.coo_matrix((np.ones(rows.size), (rows, cols)), shape=(8, 8)).tocsr()
    g = (g + g.T).tocsr()
    for kappa in (np.zeros(rows.size), np.full(rows.size, -1.3)):
        out, meta = V.curvature_diffused_target(g, t0, kappa_override=kappa)
        assert meta["zero_flow"] and np.array_equal(out, t0)


def test_real_nonzero_kappa_produces_finite_target():
    rng = np.random.default_rng(7)
    n = 10
    rows = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8])
    cols = rows + 1
    g = sp.coo_matrix((np.ones(rows.size), (rows, cols)), shape=(n, n)).tocsr()
    g = (g + g.T).tocsr()
    t0 = rng.normal(size=(n, 4))
    kappa = rng.normal(size=rows.size)
    out, meta = V.curvature_diffused_target(g, t0, kappa_override=kappa)
    assert not meta["zero_flow"]
    assert np.all(np.isfinite(out))
    assert not np.array_equal(out, t0)
