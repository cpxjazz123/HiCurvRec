"""Issue #291: the pre-registered curvature weight table for the native positive pairs.

For every distinct undirected pair drawn from the native ``(seen_history[-1] -> target)`` stream
the table stores one weight in [0.75, 1.25] (NaN = fallback, the pair has no defined curvature):

  * cell = (undirected-degree quartile bucket of the source, min(common neighbours, 3),
            directed pattern of (source, target) in the visible forward graph) — exactly the
            matched cell of the pre-registered #290 curvature study (CURVATURE_STUDY.md);
  * inside a cell the pair's percentile ``p`` of the mean sectional curvature (the
    ``issue290/pair_kappa.npz`` artifact built from the frozen assets shards) is mapped
    linearly: ``w = 0.75 + 0.5 * p`` — the HIGHER direction the study fixed
    (AUC 0.6921, CI [0.6766, 0.7049]);
  * a pair without a defined section has no percentile and its weight is NaN (fallback 1 at
    train time, never renormalised).

Writes ``weights_291.npz`` (sorted undirected keys + weights + cells) and ``WEIGHTS_291.json``
(distribution, coverage, per-cell counts). The runtime never recomputes anything: the candidate
trainer reads the npz and multiplies the positive terms by the looked-up weight.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
N_ITEMS = 24587
DEPTH_CAP = 3
SEED = 42


def _load_index_module():
    tree = REPO / "stage2_RQ-VAE" / "TIGER_k291_wt_rq"
    spec = importlib.util.spec_from_file_location("k291_pairs", tree / "curvature_pairs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> dict:
    module = _load_index_module()
    index = module.CurvatureIndex(REPO)
    frame = pd.read_parquet(REPO / "results" / "stage0_build_parquet" / "train.parquet",
                            columns=["seen_history", "target"])
    pairs = []
    for history, target in zip(frame["seen_history"].to_numpy(), frame["target"].to_numpy()):
        if history is None or len(history) == 0 or target is None:
            continue
        pairs.append((int(history[-1]), int(target)))
    pairs = np.asarray(pairs, dtype=np.int64)
    assert len(pairs) and not np.any(pairs[:, 0] == pairs[:, 1])
    lo = np.minimum(pairs[:, 0], pairs[:, 1])
    hi = np.maximum(pairs[:, 0], pairs[:, 1])
    keys = np.unique(lo * N_ITEMS + hi)
    src = keys // N_ITEMS
    dst = keys % N_ITEMS

    und = index.undirected
    degree = np.asarray(und.sum(axis=1)).ravel()
    positive = degree[degree > 0]
    quantiles = np.quantile(positive, [0.25, 0.5, 0.75])
    deg_bucket = np.digitize(degree, quantiles)

    common = np.zeros(len(keys), dtype=np.int64)
    for row, (s, c) in enumerate(zip(src, dst)):
        common[row] = int(und.getrow(int(s)).multiply(und.getrow(int(c))).nnz)
    cn_bucket = np.minimum(common, DEPTH_CAP)
    forward = index.forward
    fwd = np.asarray([int(forward[int(s), int(c)] > 0) for s, c in zip(src, dst)])
    rev = np.asarray([int(forward[int(c), int(s)] > 0) for s, c in zip(src, dst)])
    cell = np.stack([deg_bucket[src], cn_bucket, fwd * 2 + rev], axis=1).astype(np.int64)

    pos = np.searchsorted(index.key, keys)
    inside = (pos < len(index.key)) & (index.key[np.minimum(pos, len(index.key) - 1)] == keys)
    curvature = np.full(len(keys), np.nan)
    curvature[inside] = index.mean_curvature[pos[inside]]

    weight = np.full(len(keys), np.nan)
    cell_keys = cell[:, 0] * 1000 + cell[:, 1] * 10 + cell[:, 2]
    cells: dict[str, dict] = {}
    for cell_key in np.unique(cell_keys[inside]):
        members = np.flatnonzero(inside & (cell_keys == cell_key))
        values = curvature[members]
        order = np.argsort(values, kind="stable")
        ranks = np.empty(len(values), dtype=np.float64)
        ranks[order] = np.arange(len(values), dtype=np.float64)
        percentile = ranks / max(1.0, len(values) - 1.0)
        weight[members] = 0.75 + 0.5 * percentile
        cells[str(int(cell_key))] = {"pairs": int(len(members)),
                                     "curvature_min": float(values.min()),
                                     "curvature_max": float(values.max())}

    defined = ~np.isnan(weight)
    stats = {
        "schema": "genrec.issue291.weights/1",
        "pairs_total": int(len(keys)),
        "pairs_defined": int(defined.sum()),
        "coverage": float(defined.mean()),
        "fallback": int((~defined).sum()),
        "weight_min": float(np.nanmin(weight)),
        "weight_max": float(np.nanmax(weight)),
        "weight_mean": float(np.nanmean(weight)),
        "weight_quantiles": {str(q): float(np.nanquantile(weight, q))
                             for q in (0.0, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0)},
        "cells": cells,
        "cells_used": len(cells),
        "source": "results/research/issue290/pair_kappa.npz + assets/train/visible_{undirected,forward}.npz",
        "direction": "HIGHER (CURVATURE_STUDY.json AUC 0.6921, CI [0.6766, 0.7049])",
        "formula": "w = 0.75 + 0.5 * percentile(curvature | cell)",
        "deg_quartiles": [float(v) for v in quantiles],
        "seed": SEED,
    }
    np.savez_compressed(OUT / "weights_291.npz", key=keys.astype(np.int64),
                        weight=weight.astype(np.float64), cell=cell.astype(np.int64),
                        deg_bucket=deg_bucket.astype(np.int64), cn=common.astype(np.int64))
    (OUT / "WEIGHTS_291.json").write_text(json.dumps(stats, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: stats[k] for k in ("pairs_total", "pairs_defined", "coverage",
                                            "weight_min", "weight_max", "weight_mean",
                                            "cells_used")}, indent=1))
    return stats


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
