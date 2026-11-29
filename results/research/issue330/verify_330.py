"""Issue #330: the identity/restoration/intervention checks before training."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
N_ITEMS = 9922


def main() -> int:
    t304 = np.load(REPO / "results/research/issue304/branch_table304.npz")
    t330 = np.load(OUT / "branch_table330.npz")
    report = {"schema": "genrec.issue330.verify/1"}
    assert np.array_equal(t304["anchors"], t330["anchors"]), "anchor identity differs"
    assert np.array_equal(t304["negatives"], t330["negatives"]), "negative identity differs"
    changed = (t304["pos_curv"] != t330["pos_curv"]).sum()
    slots = int(t330["pos_curv"].size)
    report["intervention"] = {"slots": slots, "changed_by_signal": int(changed),
                              "changed_share": float(changed / slots),
                              "anchors": int(len(t330["anchors"]))}
    # equal-edge restoration: all lengths 1 must reproduce the unweighted BFS curvature table
    frame = pd.read_parquet(REPO / "results/stage0_build_parquet_2018/train.parquet",
                            columns=["seen_history", "target"])
    pairs = np.asarray([(int(h[-1]), int(t)) for h, t in zip(frame["seen_history"].to_numpy(),
                                                             frame["target"].to_numpy(dtype=np.int64))
                        if h is not None and len(h) and t is not None], dtype=np.int64)
    forward = sp.csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(N_ITEMS, N_ITEMS))
    und = (forward + forward.T); und.data[:] = 1.0
    bfs = dijkstra(und, directed=False, unweighted=True)
    w = np.load(OUT / "weights_2018_w.npz")
    equal = sp.csr_matrix((np.ones(2 * len(w["edge_rows"])),
                           (np.concatenate([w["edge_rows"], w["edge_cols"]]),
                            np.concatenate([w["edge_cols"], w["edge_rows"]]))), shape=(N_ITEMS, N_ITEMS))
    equal_d = dijkstra(equal, directed=False)
    finite = np.isfinite(bfs) & np.isfinite(equal_d)
    report["equal_edge_restoration"] = {
        "pairs": int(finite.sum()),
        "max_abs_diff": float(np.max(np.abs(bfs[finite] - equal_d[finite]))),
        "identical": bool(np.allclose(bfs[finite], equal_d[finite], atol=1e-9))}
    # the weighted vs unweighted distance drift (the change itself)
    weighted = np.load(OUT / "weights_2018_w.npz")
    drift = np.abs(weighted["curvature"][np.isfinite(weighted["curvature"])])
    old = np.load(REPO / "results/research/issue291/weights_2018.npz")
    old_curv = old["curvature"][np.isfinite(old["curvature"])]
    report["curvature_stats"] = {
        "weighted_cells_used": int(len(np.unique(weighted["cell"][np.isfinite(weighted["weight"])], axis=0))),
        "unweighted_cells_used": int(len(np.unique(old["cell"][np.isfinite(old["weight"])], axis=0))),
        "weighted_coverage": float(np.isfinite(weighted["weight"]).mean()),
        "unweighted_coverage": float(np.isfinite(old["weight"]).mean())}
    report["pass"] = bool(report["equal_edge_restoration"]["identical"]
                          and report["intervention"]["changed_by_signal"] > 0)
    (OUT / "VERIFY_330.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
