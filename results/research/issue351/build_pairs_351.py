"""Issue #351: stratified Jaccard pair table on the frozen 2018 undirected training graph."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from tools.graph_infra.behavior_graph_2018 import load as load_graph  # noqa: E402

SEED = 42
PER_BIN = 3333
BINS = [(0.0, 0.0), (1e-12, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 1.0)]


def main() -> int:
    und = load_graph().undirected.tocsr()
    n = und.shape[0]
    sets = [set(und.indices[und.indptr[i]:und.indptr[i + 1]].tolist()) for i in range(n)]
    rng = np.random.default_rng(SEED)
    buckets = [[] for _ in BINS]
    edges = list(zip(und.indices.tolist(), np.repeat(
        np.arange(n), np.diff(und.indptr)).tolist()))
    attempts = 0
    target = PER_BIN * len(BINS)

    def candidate():
        kind = rng.integers(0, 3)
        if kind == 0:  # random pair (mostly zero/low J)
            return int(rng.integers(0, n)), int(rng.integers(0, n))
        if kind == 1:  # a direct edge
            u, v = edges[int(rng.integers(0, len(edges)))]
            return (u, v) if rng.random() < 0.5 else (v, u)
        # a 2-hop pair: two neighbours of one node (positive J by construction)
        w = int(rng.integers(0, n))
        neigh = list(sets[w])
        if len(neigh) < 2:
            return int(rng.integers(0, n)), int(rng.integers(0, n))
        u, v = rng.choice(np.array(neigh), size=2, replace=False).tolist()
        return int(u), int(v)

    while sum(len(b) for b in buckets) < target and attempts < 400 * target:
        attempts += 1
        a, b = candidate()
        if a == b:
            continue
        union = sets[a] | sets[b]
        if not union:
            continue
        j = len(sets[a] & sets[b]) / len(union)
        for k, (lo, hi) in enumerate(BINS):
            if lo <= j <= hi:
                if len(buckets[k]) < PER_BIN:
                    buckets[k].append((a, b, j))
                break
    pairs = [row for b in buckets for row in b]
    arr = np.array(pairs, dtype=np.float64)
    np.savez_compressed(OUT / "pairs_351.npz", pair=arr[:, :2].astype(np.int32),
                        jaccard=arr[:, 2].astype(np.float32),
                        bins=np.array([f"{lo},{hi}" for lo, hi in BINS]),
                        per_bin=np.array([len(b) for b in buckets]))
    summary = {"schema": "genrec.issue351.pairs/1", "pairs": int(len(arr)),
               "per_bin": [len(b) for b in buckets],
               "jaccard_mean": float(arr[:, 2].mean()),
               "jaccard_zero_share": float((arr[:, 2] == 0).mean()),
               "direct_edge_share": float(np.mean([b in sets[a] for a, b, _ in pairs])),
               "graph_sha256": __import__("hashlib").sha256(
                   (REPO / "assets/behavior_graph_2018/undirected.npz").read_bytes()).hexdigest()}
    (OUT / "PAIRS_351.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
