"""Issue #1167: anchor selection, tail non-idleness, and four-code uniqueness."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))

import v62_l3diff as L3  # noqa: E402
import v62_prefanchor as A  # noqa: E402
import v62_target as T  # noqa: E402
import v62_export as X  # noqa: E402

TARGET_PRESENT = Path(T.ROOT.joinpath(*T.TARGET_REL)).is_file()


def _cycle(n: int) -> sp.csr_matrix:
    rows = []
    cols = []
    for i in range(n):
        j = (i + 1) % n
        rows += [i, j]
        cols += [j, i]
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def test_anchor_is_minimal_80_percent_with_descending_id_tie_break():
    degree = np.array([1.0, 2.0, 2.0, 0.0])
    mask, report = A.select_anchor(degree)
    # total=5, target=4: id 2 (degree 2), id 1 (degree 2) reach 4; id 0 is not needed.
    assert mask.tolist() == [False, True, True, False]
    assert report["anchor_count"] == 2
    assert report["minimal_prefix"] is True
    assert report["anchor_mass_fraction"] >= 0.80


def test_anchor_target_is_bitwise_t0_on_anchors_and_moves_tail():
    graph = _cycle(10)
    t0 = np.random.default_rng(17).normal(size=(10, 4))
    edges = L3.forman_orth(graph)["u"].size
    kappa = np.linspace(-0.5, 0.5, edges)
    result = L3.build_target(graph, t0, kappa_override=kappa)
    assert result["anchor_count"] > 0
    assert result["tail_count"] > 0
    assert np.array_equal(result["T_v62"][result["anchor_mask"]],
                          t0[result["anchor_mask"]])
    assert result["tail_moved_count"] > 0


def test_zero_flow_v62_is_bitwise_t0():
    graph = _cycle(8)
    t0 = np.random.default_rng(23).normal(size=(8, 4))
    edges = L3.forman_orth(graph)["u"].size
    for kappa in (np.zeros(edges), np.full(edges, 0.7)):
        result = L3.build_target(graph, t0, kappa_override=kappa)
        assert result["zero_flow"] is True
        assert np.array_equal(result["T_v62"], t0)
    result = L3.build_target(graph, t0, eta=0.0)
    assert np.array_equal(result["T_v62"], t0)


def test_anchor_aware_extension_is_globally_unique_and_preserves_anchor_rows():
    phase1 = np.array([
        [0, 0, 0, 768],
        [0, 0, 1, 769],
        [1, 1, 1, 770],
        [1, 1, 2, 771],
        [2, 2, 2, 772],
    ], dtype=np.int64)
    raw = phase1[:, :3].copy()
    # Tail item 1 is reassigned to an already-used L3 token; collision extension
    # must still produce a unique full tuple without changing the anchor rows.
    raw[1, 2] = 0
    anchor = np.array([True, False, False, False, True])
    sid = X.extend_anchor_collisions(raw, phase1, anchor, [256, 256, 256])
    assert np.array_equal(sid[anchor], phase1[anchor])
    assert np.array_equal(sid[~anchor, :2], phase1[~anchor, :2])
    assert len(np.unique(sid, axis=0)) == len(sid)
    audit = X.assert_anchor_freeze(sid, phase1, anchor)
    assert audit["anchor_mismatches"] == 0
    assert audit["tail_col1_mismatches"] == 0
    assert audit["tail_col2_mismatches"] == 0


def test_anchor_aware_extension_rejects_tail_prefix_drift():
    phase1 = np.array([[0, 0, 0, 768], [1, 1, 1, 769]], dtype=np.int64)
    raw = phase1[:, :3].copy()
    raw[1, 0] = 2
    with pytest.raises(RuntimeError, match="tail L1/L2"):
        X.extend_anchor_collisions(raw, phase1, np.array([True, False]), [256, 256, 256])


@pytest.mark.skipif(not TARGET_PRESENT, reason="v62 target artifact is absent")
def test_real_target_has_nonempty_v61_tail_intersection():
    target = T.V62Target()
    assert target.anchor_count > 0
    assert target.tail_moved_count > 0
    assert target.v61_moved_count == 1580
    assert target.v61_tail_intersection > 0
    assert target.tail_moved_count > 0
