"""Issue #291 (2018 data): the curvature weight table using the study's own estimator.

The pair curvature is the training-graph sectional proxy of the pre-registered #290/#291 study:
for pair (s,c) with common centres m,

    curv(s,c) = mean_m [ mean_x d(m,x)^2 + d(s,c)^2/4 - (mean_x d(s,x)^2 + mean_x d(c,x)^2)/2 ]

computed from the unweighted BFS distance matrix of the full 2018 training graph (vectorised
through per-node row means of the squared distance matrix). Pairs without a common centre or
without a finite distance fall back to NaN (weight 1 at train time).

Cells: (undirected-degree quartile, min(common neighbours,3), directed pattern) on the full graph.
Weight: w = 0.75 + 0.5 * percentile(curvature | cell), direction HIGHER (STUDY_2018_BFS.json
AUC 0.6962, CI [0.6828, 0.7093]).

Writes weights_2018.npz + WEIGHTS_2018.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

REPO = Path("/fs04/ar57/wenyu/GeneRec")
OUT = Path(__file__).resolve().parent
N_ITEMS = 9922
CAP = 3


def main() -> dict:
    frame = pd.read_parquet(REPO / "results/stage0_build_parquet_2018/train.parquet",
                            columns=["seen_history", "target"])
    pairs = []
    for history, target in zip(frame["seen_history"].to_numpy(), frame["target"].to_numpy()):
        if history is None or len(history) == 0 or target is None:
            continue
        pairs.append((int(history[-1]), int(target)))
    pairs = np.asarray(pairs, dtype=np.int64)
    assert len(pairs) and not np.any(pairs[:, 0] == pairs[:, 1])
    keys = np.unique(np.minimum(pairs[:, 0], pairs[:, 1]) * N_ITEMS
                     + np.maximum(pairs[:, 0], pairs[:, 1]))
    src = (keys // N_ITEMS).astype(np.int64)
    dst = (keys % N_ITEMS).astype(np.int64)

    forward = sp.csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(N_ITEMS, N_ITEMS))
    forward.data[:] = 1.0
    undirected = (forward + forward.T)
    undirected.data[:] = 1.0
    degree = np.asarray(undirected.sum(axis=1)).ravel()
    positive = degree[degree > 0]
    quantiles = np.quantile(positive, [0.25, 0.5, 0.75])
    deg_bucket = np.digitize(degree, quantiles)

    print("bfs over", N_ITEMS, "nodes ...", flush=True)
    dist = dijkstra(undirected, directed=False, unweighted=True)  # [N, N] float64
    dist = np.where(np.isfinite(dist), dist, np.nan)
    dist2 = dist ** 2
    with np.errstate(invalid="ignore"):
        rowmean = np.nanmean(dist2, axis=1)
    print("distances done", flush=True)

    common = np.zeros(len(keys), dtype=np.int64)
    curvature = np.full(len(keys), np.nan)
    for row, (s, c) in enumerate(zip(src, dst)):
        s, c = int(s), int(c)
        left = undirected.indptr[s], undirected.indptr[s + 1]
        right = undirected.indptr[c], undirected.indptr[c + 1]
        centres = np.intersect1d(undirected.indices[left[0]:left[1]],
                                 undirected.indices[right[0]:right[1]])
        common[row] = len(centres)
        if len(centres) == 0:
            continue
        d_sc2 = dist2[s, c]
        if not np.isfinite(d_sc2):
            continue
        centre_mean = float(np.nanmean(rowmean[centres]))
        value = centre_mean + d_sc2 / 4.0 - (rowmean[s] + rowmean[c]) / 2.0
        if np.isfinite(value):
            curvature[row] = value
    print("curvature done", flush=True)

    cn_bucket = np.minimum(common, CAP)
    fwd = np.asarray([int(forward[int(s), int(c)] > 0) for s, c in zip(src, dst)])
    rev = np.asarray([int(forward[int(c), int(s)] > 0) for s, c in zip(src, dst)])
    cell = np.stack([deg_bucket[src], cn_bucket, fwd * 2 + rev], axis=1).astype(np.int64)

    weight = np.full(len(keys), np.nan)
    cell_keys = cell[:, 0] * 1000 + cell[:, 1] * 10 + cell[:, 2]
    defined = np.isfinite(curvature)
    cells_stats = {}
    for cell_key in np.unique(cell_keys[defined]):
        members = np.flatnonzero(defined & (cell_keys == cell_key))
        values = curvature[members]
        order = np.argsort(values, kind="stable")
        ranks = np.empty(len(values))
        ranks[order] = np.arange(len(values))
        percentile = ranks / max(1.0, len(values) - 1.0)
        weight[members] = 0.75 + 0.5 * percentile
        cells_stats[str(int(cell_key))] = {"pairs": int(len(members)),
                                           "curvature_min": float(values.min()),
                                           "curvature_max": float(values.max())}

    defined_w = np.isfinite(weight)
    stats = {
        "schema": "genrec.issue291.weights2018/1",
        "pairs_total": int(len(keys)),
        "pairs_defined": int(defined_w.sum()),
        "coverage": float(defined_w.mean()),
        "fallback": int((~defined_w).sum()),
        "weight_min": float(np.nanmin(weight)),
        "weight_max": float(np.nanmax(weight)),
        "weight_mean": float(np.nanmean(weight)),
        "weight_quantiles": {str(q): float(np.nanquantile(weight, q))
                             for q in (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)},
        "cells": cells_stats,
        "cells_used": len(cells_stats),
        "source": "2018 train pair stream; BFS sectional proxy (study estimator); kappa not used",
        "direction": "HIGHER (STUDY_2018_BFS.json AUC 0.6962, CI [0.6828, 0.7093])",
        "formula": "w = 0.75 + 0.5 * percentile(curvature | cell)",
        "deg_quantiles": [float(v) for v in quantiles],
    }
    np.savez_compressed(OUT / "weights_2018.npz", key=keys.astype(np.int64),
                        weight=weight.astype(np.float64), cell=cell.astype(np.int64),
                        cn=common.astype(np.int64), curvature=curvature.astype(np.float64))
    (OUT / "WEIGHTS_2018.json").write_text(json.dumps(stats, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: stats[k] for k in ("pairs_total", "pairs_defined", "coverage",
                                            "weight_min", "weight_max", "cells_used")}, indent=1))
    return stats


if __name__ == "__main__":
    main()
