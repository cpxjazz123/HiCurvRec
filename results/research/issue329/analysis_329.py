"""Issue #329: does the 2018 training graph support a stable product geometry?"""
from __future__ import annotations

import json
from collections import Counter, deque
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import scipy.sparse as sp

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
N_ITEMS = 9922
SAMPLES = 200_000
SEED = 42
DIM = 128
CONTROL_SWAPS = 200_000


def curvature_estimate(d_vu: float, d_vw: float, d_uw: float) -> float:
    """The triangle curvature estimate (cosine-law form), normalized to [−1, 1]."""
    if d_vu <= 0 or d_vw <= 0:
        return 0.0
    numerator = d_vu * d_vu + d_vw * d_vw - d_uw * d_uw
    return numerator / (2.0 * d_vu * d_vw)


def two_hop_distances(adj: dict[int, set[int]], nodes: np.ndarray, limit: int = 3):
    """Local BFS distances up to `limit` hops from each node in `nodes`."""
    out = {}
    for node in nodes:
        dist = {int(node): 0}
        queue = deque([int(node)])
        while queue:
            current = queue.popleft()
            if dist[current] >= limit:
                continue
            for neighbour in adj.get(current, ()):
                if neighbour not in dist:
                    dist[neighbour] = dist[current] + 1
                    queue.append(neighbour)
        out[int(node)] = dist
    return out


def sample_triples(adj: dict[int, set[int]], nodes: np.ndarray, rng, samples: int):
    """Sample (v,u,w): u,w distinct neighbours of v."""
    triples = []
    attempts = 0
    while len(triples) < samples and attempts < samples * 20:
        attempts += 1
        v = int(nodes[rng.integers(0, len(nodes))])
        neighbours = list(adj.get(v, ()))
        if len(neighbours) < 2:
            continue
        u, w = rng.choice(neighbours, size=2, replace=False)
        triples.append((v, int(u), int(w)))
    return triples


def main() -> int:
    frame = pq.read_table(REPO / "results/stage0_build_parquet_2018/train.parquet",
                          columns=["seen_history", "target"]).to_pylist()
    rows = [(int(row["seen_history"][-1]), int(row["target"]))
            for row in frame if row["seen_history"] and row["target"] is not None]
    n = len(rows)
    half = n // 2
    report = {"schema": "genrec.issue329.analysis/1", "rows": n, "dimension": DIM,
              "samples": SAMPLES, "seed": SEED}
    rng = np.random.default_rng(SEED)
    windows = {"window1": rows[:half], "window2": rows[half:]}
    results = {}
    for name, pairs in windows.items():
        forward = sp.csr_matrix((np.ones(len(pairs)), ([a for a, _ in pairs], [t for _, t in pairs])),
                                shape=(N_ITEMS, N_ITEMS))
        und = (forward + forward.T)
        und.data[:] = 1.0
        und = und.tocsr()
        adj = {i: set(und.indices[und.indptr[i]:und.indptr[i + 1]].tolist())
               for i in range(N_ITEMS) if und.indptr[i + 1] > und.indptr[i]}
        nodes = np.array(sorted(adj.keys()))
        triples = sample_triples(adj, nodes, rng, min(SAMPLES, len(nodes) * 200))
        distances = two_hop_distances(adj, np.unique(np.array(triples).ravel()))
        values = []
        skipped = 0
        for v, u, w in triples:
            dv = distances.get(v, {})
            du = distances.get(u, {})
            d_vu = dv.get(u); d_vw = dv.get(w); d_uw = du.get(w)
            if d_vu is None or d_vw is None or d_uw is None:
                skipped += 1
                continue
            values.append(curvature_estimate(d_vu, d_vw, d_uw))
        values = np.array(values)
        positive = float((values > 0.02).mean())
        negative = float((values < -0.02).mean())
        near_zero = float((np.abs(values) <= 0.02).mean())
        results[name] = {"edges": int(und.nnz // 2), "triples": len(values),
                         "skipped_unreached": skipped,
                         "positive_share": positive, "negative_share": negative,
                         "near_zero_share": near_zero,
                         "mean": float(values.mean()), "std": float(values.std()),
                         "quantiles": {q: float(np.quantile(values, q))
                                       for q in (0.05, 0.25, 0.5, 0.75, 0.95)}}
    report["windows"] = results
    # scale fit on window1, frozen on window2 (the hyperbolic radius from the negative tail)
    neg_scale = abs(float(np.quantile([v for v in results["window1"]["quantiles"].values()], 0.05)))
    report["scale"] = {"fit_on": "window1", "negative_curvature_scale": neg_scale,
                       "hyperbolic_curvature": -(neg_scale ** -2) if neg_scale else None}
    # degree-preserving randomisation on window1 (double-edge swaps)
    pairs = windows["window1"]
    und = sp.csr_matrix((np.ones(len(pairs)), ([a for a, _ in pairs], [t for _, t in pairs])),
                        shape=(N_ITEMS, N_ITEMS))
    und = (und + und.T); und.data[:] = 1.0
    edges = und.tocoo()
    edge_list = [(int(edges.row[i]), int(edges.col[i])) for i in range(edges.nnz)
                 if edges.row[i] < edges.col[i]]
    edge_set = set(edge_list)
    swapped = 0
    while swapped < CONTROL_SWAPS:
        i, j = rng.integers(0, len(edge_list), 2)
        (a, b), (c, d) = edge_list[i], edge_list[j]
        if len({a, b, c, d}) < 4:
            continue
        new_edges = [(a, c), (b, d)] if rng.random() < 0.5 else [(a, d), (b, c)]
        if any((min(u, v), max(u, v)) in edge_set for u, v in new_edges):
            continue
        edge_set.discard(edge_list[i]); edge_set.discard(edge_list[j])
        edge_set.update((min(u, v), max(u, v)) for u, v in new_edges)
        edge_list[i], edge_list[j] = new_edges[0], new_edges[1]
        swapped += 1
    adj_ctrl = {}
    for u, v in edge_set:
        adj_ctrl.setdefault(u, set()).add(v)
        adj_ctrl.setdefault(v, set()).add(u)
    nodes_ctrl = np.array(sorted(adj_ctrl.keys()))
    triples_ctrl = sample_triples(adj_ctrl, nodes_ctrl, rng, len(values))
    distances_ctrl = two_hop_distances(adj_ctrl, np.unique(np.array(triples_ctrl).ravel()))
    values_ctrl = []
    for v, u, w in triples_ctrl:
        dv = distances_ctrl.get(v, {}); du = distances_ctrl.get(u, {})
        d_vu = dv.get(u); d_vw = dv.get(w); d_uw = du.get(w)
        if d_vu is None or d_vw is None or d_uw is None:
            continue
        values_ctrl.append(curvature_estimate(d_vu, d_vw, d_uw))
    values_ctrl = np.array(values_ctrl)
    report["control_degree_preserving"] = {
        "swaps": swapped, "triples": len(values_ctrl),
        "positive_share": float((values_ctrl > 0.02).mean()),
        "negative_share": float((values_ctrl < -0.02).mean()),
        "mean": float(values_ctrl.mean()), "std": float(values_ctrl.std())}
    # candidate geometries (random-plane curvature statistics)
    mix = results["window1"]["positive_share"]
    report["candidates"] = {
        "euclidean": {"curvature": 0.0, "positive_share": 0.0, "negative_share": 0.0},
        "hyperbolic": {"curvature": report["scale"]["hyperbolic_curvature"],
                       "positive_share": 0.0, "negative_share": 1.0},
        "hyperbolic_x_spherical": {"mixture_positive": mix,
                                   "curvatures": [report["scale"]["hyperbolic_curvature"], -report["scale"]["hyperbolic_curvature"]],
                                   "positive_share": mix, "negative_share": 1.0 - mix}}
    (OUT / "ANALYSIS_329.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
