"""Issue #330: the co-occurrence-weighted graph-distance curvature weights.

Same study estimator / cells / weight rule as #291, but the distance matrix comes from the
weighted shortest paths: edge length = 1/(1+log(1+cooc)), scaled by the training graph's median
edge length, frozen before evaluation. The edge weights use only the training co-occurrence counts.
"""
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
CAP = 3


def main() -> int:
    frame = pd.read_parquet(REPO / "results/stage0_build_parquet_2018/train.parquet",
                            columns=["seen_history", "target"])
    pairs = []
    for history, target in zip(frame["seen_history"].to_numpy(), frame["target"].to_numpy()):
        if history is None or len(history) == 0 or target is None:
            continue
        pairs.append((int(history[-1]), int(target)))
    pairs = np.asarray(pairs, dtype=np.int64)
    keys = np.unique(np.minimum(pairs[:, 0], pairs[:, 1]) * N_ITEMS
                     + np.maximum(pairs[:, 0], pairs[:, 1]))
    src = (keys // N_ITEMS).astype(np.int64)
    dst = (keys % N_ITEMS).astype(np.int64)

    # co-occurrence counts per undirected edge (both transition directions)
    count_map = {}
    for a, t in pairs:
        lo, hi = (int(a), int(t)) if a < t else (int(t), int(a))
        count_map[(lo, hi)] = count_map.get((lo, hi), 0) + 1
    rows = np.array([k[0] for k in count_map], dtype=np.int64)
    cols = np.array([k[1] for k in count_map], dtype=np.int64)
    counts = np.array([count_map[k] for k in count_map], dtype=np.float64)
    lengths = 1.0 / (1.0 + np.log1p(counts))
    median_length = float(np.median(lengths))
    lengths = lengths / median_length  # the median edge length is 1 (frozen scale)
    weighted = sp.csr_matrix((np.concatenate([lengths, lengths]),
                              (np.concatenate([rows, cols]), np.concatenate([cols, rows]))),
                             shape=(N_ITEMS, N_ITEMS))
    forward = sp.csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(N_ITEMS, N_ITEMS))
    forward.data[:] = 1.0
    undirected = (forward + forward.T)
    undirected.data[:] = 1.0
    degree = np.asarray(undirected.sum(axis=1)).ravel()
    positive = degree[degree > 0]
    quantiles = np.quantile(positive, [0.25, 0.5, 0.75])
    deg_bucket = np.digitize(degree, quantiles)

    print("weighted dijkstra over", N_ITEMS, "nodes ...", flush=True)
    dist = dijkstra(weighted, directed=False)
    dist = np.where(np.isfinite(dist), dist, np.nan)
    dist2 = dist ** 2
    with np.errstate(invalid="ignore"):
        rowmean = np.nanmean(dist2, axis=1)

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
        cells_stats[str(int(cell_key))] = {"pairs": int(len(members))}
    defined_w = np.isfinite(weight)
    stats = {"schema": "genrec.issue330.weights/1", "pairs_total": int(len(keys)),
             "pairs_defined": int(defined_w.sum()), "coverage": float(defined_w.mean()),
             "fallback": int((~defined_w).sum()),
             "weight_min": float(np.nanmin(weight)), "weight_max": float(np.nanmax(weight)),
             "median_edge_length": median_length,
             "edge_length_rule": "1/(1+log1p(cooc)) / median",
             "formula": "same study estimator as #291, weighted dijkstra distances",
             "cells_used": len(cells_stats)}
    np.savez_compressed(OUT / "weights_2018_w.npz", key=keys.astype(np.int64),
                        weight=weight.astype(np.float64), cell=cell.astype(np.int64),
                        cn=common.astype(np.int64), curvature=curvature.astype(np.float64),
                        edge_rows=rows, edge_cols=cols, edge_lengths=lengths)
    (OUT / "WEIGHTS_330.json").write_text(json.dumps(stats, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: stats[k] for k in ("pairs_total", "pairs_defined", "coverage",
                                           "fallback", "median_edge_length", "cells_used")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
