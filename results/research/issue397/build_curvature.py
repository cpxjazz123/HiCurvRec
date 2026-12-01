"""Build truncated Ollivier-Ricci edge curvature and per-item signatures."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq"))
import graphcoord  # noqa: E402

TOP_K = 8
OUT = REPO / "results/research/issue397/curvature_targets.npz"
META = REPO / "results/research/issue397/curvature_targets.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_supports(adjacency):
    supports = []
    for node, weights in enumerate(adjacency):
        neighbours = sorted(weights, key=lambda j: (-weights[j], j))[:TOP_K]
        total = sum(weights[j] for j in neighbours)
        masses = [0.5] + ([0.5 * weights[j] / total for j in neighbours] if neighbours else [])
        supports.append((np.asarray([node] + neighbours, dtype=np.int64),
                         np.asarray(masses, dtype=np.float64)))
    return supports


def truncated_distance(a, b, adjacency):
    if a == b:
        return 0
    if b in adjacency[a]:
        return 1
    if set(adjacency[a]).intersection(adjacency[b]):
        return 2
    return 3


def wasserstein(left, right, adjacency):
    nodes_l, mass_l = left
    nodes_r, mass_r = right
    cost = np.asarray([[truncated_distance(int(a), int(b), adjacency) for b in nodes_r]
                       for a in nodes_l], dtype=np.float64)
    n, m = cost.shape
    a_eq = np.zeros((n + m, n * m), dtype=np.float64)
    for i in range(n):
        a_eq[i, i * m:(i + 1) * m] = 1.0
    for j in range(m):
        a_eq[n + j, j::m] = 1.0
    result = linprog(cost.ravel(), A_eq=a_eq, b_eq=np.concatenate([mass_l, mass_r]),
                     bounds=(0, None), method="highs")
    if not result.success:
        raise RuntimeError("W1 solver failed: " + str(result.message))
    return float(result.fun)


def main():
    started = time.time()
    graph = graphcoord.load_adjacency()
    coo = graph.tocoo()
    adjacency = [dict() for _ in range(graph.shape[0])]
    edges = []
    for i, j, w in zip(coo.row, coo.col, coo.data):
        i, j, w = int(i), int(j), float(w)
        if i >= j or w <= 0:
            continue
        adjacency[i][j] = w
        adjacency[j][i] = w
        edges.append((i, j, w))
    degree = np.asarray([len(a) for a in adjacency], dtype=np.int64)
    supports = build_supports(adjacency)
    curv = np.zeros(len(edges), dtype=np.float64)
    for index, (i, j, _) in enumerate(edges):
        curv[index] = 1.0 - wasserstein(supports[i], supports[j], adjacency)
        if index % 10000 == 0:
            print(f"edge {index}/{len(edges)} curvature={curv[index]:.6f}", flush=True)
    if np.any(curv < -2 - 1e-8) or np.any(curv > 1 + 1e-8):
        raise RuntimeError("curvature outside [-2,1]")
    edge_w = np.asarray([w for _, _, w in edges], dtype=np.float64)
    edge_i = np.asarray([i for i, _, _ in edges], dtype=np.int64)
    edge_j = np.asarray([j for _, j, _ in edges], dtype=np.int64)
    n = graph.shape[0]
    sum_w = np.zeros(n); sum_c = np.zeros(n); sum_c2 = np.zeros(n)
    for i, j, w, c in zip(edge_i, edge_j, edge_w, curv):
        for node in (i, j):
            sum_w[node] += w; sum_c[node] += w * c; sum_c2[node] += w * c * c
    mean = np.zeros(n); std = np.zeros(n)
    positive = sum_w > 0
    mean[positive] = sum_c[positive] / sum_w[positive]
    var = np.maximum(sum_c2[positive] / sum_w[positive] - mean[positive] ** 2, 0.0)
    std[positive] = np.sqrt(var)
    raw = np.stack([mean, std], axis=1)
    bucket = np.full(n, -1, dtype=np.int64)
    bucket[positive] = np.floor(np.log2(degree[positive])).astype(np.int64)
    features = np.zeros_like(raw); valid = positive; low_variance = 0
    for value in np.unique(bucket[valid]):
        rows = valid & (bucket == value)
        for column in range(2):
            values = raw[rows, column]
            sd = float(values.std())
            if sd <= 1e-12:
                low_variance += 1
            else:
                features[rows, column] = (values - float(values.mean())) / sd
    np.savez(OUT, raw=raw.astype(np.float32), features=features.astype(np.float32),
             degree=degree, bucket=bucket, valid=valid.astype(np.uint8),
             edge_i=edge_i, edge_j=edge_j, edge_w=edge_w.astype(np.float32),
             edge_curvature=curv.astype(np.float32))
    meta = {
        "schema": "genrec.issue397.curvature/1",
        "graph_sha256": graphcoord.GRAPH_SHA256,
        "graphcoord_target_sha256": sha256(REPO / "results/research/issue378/graph_coords.npz"),
        "top_k": TOP_K, "support_mass": 0.5,
        "support_rule": "self 1/2; selected top-8 neighbours share 1/2 proportional to frozen edge weight",
        "edge_count": len(edges),
        "isolated": int((~valid).sum()), "support_points_max": 9,
        "curvature_min": float(curv.min()), "curvature_max": float(curv.max()),
        "curvature_mean": float(curv.mean()), "low_variance_columns": int(low_variance),
        "truncated": True, "distance_cap": 3, "valid_items": int(valid.sum()),
        "seconds": round(time.time() - started, 2), "target_sha256": sha256(OUT),
    }
    META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
