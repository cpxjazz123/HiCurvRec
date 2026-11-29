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
# the two weight tables: the 2023 table joins the #290 pair curvature; the 2018 table stores its
# own BFS curvature in the npz
TABLES = [
    {"path": OUT / "weights_291.npz", "n": 24587,
     "curvature": REPO / "results/research/issue290/pair_kappa.npz"},
    {"path": OUT / "weights_2018.npz", "n": 9922, "curvature": None},
]


def _load(table_spec=None):
    spec = table_spec or TABLES[0]
    table = np.load(spec["path"])
    order = np.argsort(table["key"], kind="stable")
    keys = table["key"][order]
    weight = table["weight"][order]
    cell = table["cell"][order]
    cn = table["cn"][order]
    kappa = np.load(spec["curvature"]) if spec["curvature"] is not None else table
    order_k = np.argsort(kappa["key"], kind="stable")
    curvature = kappa["curvature"] if "curvature" in kappa else kappa["mean_curvature"]
    return keys, weight, cell, cn, kappa["key"][order_k], curvature[order_k]


def _und_graph(spec):
    if spec["n"] == 24587:
        z = np.load(REPO / "assets/train/visible_undirected.npz")
        return z["indices"], z["indptr"]
    # the 2018 graph: the undirected closure of the unique training pair stream (the builder's
    # documented construction; the check itself is the independent set-intersection path)
    import pandas as pd
    import scipy.sparse as sp
    frame = pd.read_parquet(REPO / "results/stage0_build_parquet_2018/train.parquet",
                            columns=["seen_history", "target"])
    rows = []
    for history, target in zip(frame["seen_history"].to_numpy(), frame["target"].to_numpy()):
        if history is None or len(history) == 0 or target is None:
            continue
        rows.append((int(history[-1]), int(target)))
    pairs = np.asarray(rows, dtype=np.int64)
    forward = sp.csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                            shape=(spec["n"], spec["n"]))
    forward.data[:] = 1.0
    und = (forward + forward.T)
    und.data[:] = 1.0
    und = und.tocsr()
    return und.indices, und.indptr


def _run_for_all(fn):
    for spec in TABLES:
        fn(spec)


def test_common_neighbour_counts_are_recomputed_correctly():
    for spec in TABLES:
        _common_neighbours(spec)


def _common_neighbours(spec):
    keys, weight, cell, cn, _, _ = _load(spec)
    indices, indptr = _und_graph(spec)
    n_items = spec["n"]
    rng = np.random.default_rng(42)
    sample = rng.choice(len(keys), size=25, replace=False)
    mismatches = 0
    for row in sample:
        s, t = int(keys[row] // n_items), int(keys[row] % n_items)
        left = set(indices[indptr[s]:indptr[s + 1]].tolist())
        right = set(indices[indptr[t]:indptr[t + 1]].tolist())
        if len(left & right) != int(cn[row]):
            mismatches += 1
    assert mismatches == 0, f"{mismatches}/25 common-neighbour counts disagree"


def test_percentile_and_weight_formula_per_cell():
    for spec in TABLES:
        _percentile(spec)


def _percentile(spec):
    keys, weight, cell, cn, kkey, kcurv = _load(spec)
    pos = np.searchsorted(kkey, keys)
    inside = (pos < len(kkey)) & (kkey[np.minimum(pos, len(kkey) - 1)] == keys)
    assert inside.sum() >= 0.4 * len(keys)
    curvature = np.full(len(keys), np.nan)
    curvature[inside] = kcurv[pos[inside]]
    cell_ids, counts = np.unique(cell[inside], axis=0, return_counts=True)
    checked = 0
    for cell_id, count in zip(cell_ids, counts):
        members = np.flatnonzero(inside & np.all(cell == cell_id, axis=1) & np.isfinite(curvature))
        if len(members) < 2:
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
    for spec in TABLES:
        _coverage(spec)


def _coverage(spec):
    keys, weight, cell, cn, _, _ = _load(spec)
    defined = ~np.isnan(weight)
    assert int(defined.sum()) == int(np.isfinite(weight).sum()) and int(defined.sum()) > 0.4 * len(keys)
    assert float(np.nanmin(weight)) >= 0.75 - 1e-9
    assert float(np.nanmax(weight)) <= 1.25 + 1e-9
    assert float(np.nanmean(weight)) > 0.99 and float(np.nanmean(weight)) < 1.01


def test_direction_is_monotone_in_curvature_within_cells():
    for spec in TABLES:
        _monotone(spec)


def _monotone(spec):
    keys, weight, cell, cn, kkey, kcurv = _load(spec)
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
        ordered_curvature = curvature[members][order]
        ordered_weight = weight[members][order]
        strict = np.diff(ordered_curvature) > 0          # within exact ties the rank tie-break is free
        assert np.all(np.diff(ordered_weight)[strict] >= -1e-12), "higher curvature must not get a lower weight"
        tested += 1
        if tested >= 5:
            break
    assert tested >= 1


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
