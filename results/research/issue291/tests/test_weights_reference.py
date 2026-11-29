"""Issue #291: independent verification of the curvature weight table.

Checks the npz against first principles: the common-neighbour counts recomputed by set
intersection, the per-cell percentile formula recomputed by sorting, the coverage and the
direction monotonicity. No import of build_weights.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parents[1]
N_ITEMS = 24587


def _load():
    table = np.load(OUT / "weights_291.npz")
    order = np.argsort(table["key"], kind="stable")
    keys = table["key"][order]
    weight = table["weight"][order]
    cell = table["cell"][order]
    cn = table["cn"][order]
    kappa = np.load(REPO / "results/research/issue290/pair_kappa.npz")
    order_k = np.argsort(kappa["key"], kind="stable")
    return keys, weight, cell, cn, kappa["key"][order_k], kappa["mean_curvature"][order_k]


def _und_graph():
    z = np.load(REPO / "assets/train/visible_undirected.npz")
    return z["indices"], z["indptr"]


def test_common_neighbour_counts_are_recomputed_correctly():
    keys, weight, cell, cn, _, _ = _load()
    indices, indptr = _und_graph()
    rng = np.random.default_rng(42)
    sample = rng.choice(len(keys), size=25, replace=False)
    mismatches = 0
    for row in sample:
        s, t = int(keys[row] // N_ITEMS), int(keys[row] % N_ITEMS)
        left = set(indices[indptr[s]:indptr[s + 1]].tolist())
        right = set(indices[indptr[t]:indptr[t + 1]].tolist())
        if len(left & right) != int(cn[row]):
            mismatches += 1
    assert mismatches == 0, f"{mismatches}/25 common-neighbour counts disagree"


def test_percentile_and_weight_formula_per_cell():
    keys, weight, cell, cn, kkey, kcurv = _load()
    pos = np.searchsorted(kkey, keys)
    inside = (pos < len(kkey)) & (kkey[np.minimum(pos, len(kkey) - 1)] == keys)
    assert inside.sum() == 134633
    curvature = np.full(len(keys), np.nan)
    curvature[inside] = kcurv[pos[inside]]
    cell_ids, counts = np.unique(cell[inside], axis=0, return_counts=True)
    checked = 0
    for cell_id, count in zip(cell_ids, counts):
        members = np.flatnonzero(inside & np.all(cell == cell_id, axis=1))
        if count < 2:
            continue
        values = curvature[members]
        order = np.argsort(values, kind="stable")
        expected = np.empty(len(values))
        ranks = np.empty(len(values))
        ranks[order] = np.arange(len(values))
        expected = 0.75 + 0.5 * ranks / (len(values) - 1)
        assert np.allclose(weight[members], expected), f"cell {cell_id} violates the formula"
        checked += 1
        if checked >= 10:
            break
    assert checked >= 1


def test_coverage_range_and_fallback():
    keys, weight, cell, cn, _, _ = _load()
    defined = ~np.isnan(weight)
    assert int(defined.sum()) == 134633
    assert float(np.nanmin(weight)) >= 0.75 - 1e-9
    assert float(np.nanmax(weight)) <= 1.25 + 1e-9
    assert float(np.nanmean(weight)) > 0.99 and float(np.nanmean(weight)) < 1.01


def test_direction_is_monotone_in_curvature_within_cells():
    keys, weight, cell, cn, kkey, kcurv = _load()
    pos = np.searchsorted(kkey, keys)
    inside = (pos < len(kkey)) & (kkey[np.minimum(pos, len(kkey) - 1)] == keys)
    curvature = np.full(len(keys), np.nan)
    curvature[inside] = kcurv[pos[inside]]
    cell_ids, counts = np.unique(cell[inside], axis=0, return_counts=True)
    tested = 0
    for cell_id, count in zip(cell_ids, counts):
        members = np.flatnonzero(inside & np.all(cell == cell_id, axis=1))
        if count < 3:
            continue
        order = np.argsort(curvature[members])
        assert np.all(np.diff(weight[members][order]) >= -1e-12), "higher curvature must not get a lower weight"
        tested += 1
        if tested >= 5:
            break
    assert tested >= 1


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
