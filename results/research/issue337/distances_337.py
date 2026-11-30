"""Issue #337: the pre-quantization encoder distances on the identical pairs (read-only)."""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import sys

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from tools.graph_infra.behavior_graph_2018 import load as load_graph

RNG = np.random.default_rng(42)
NEG_PER_ANCHOR = 5
valid = pq.read_table(REPO / "results/stage0_build_parquet_2018/valid.parquet",
                      columns=["seen_history", "target"]).to_pylist()
examples = [r for r in valid if r["seen_history"]]
anchors = np.asarray([int(r["seen_history"][-1]) for r in examples], dtype=np.int64)
targets = np.asarray([int(r["target"]) for r in examples], dtype=np.int64)
graph = load_graph()
und = graph.undirected
neg_sets = []
for anchor, target in zip(anchors, targets):
    neighbours = set(und.indices[und.indptr[anchor]:und.indptr[anchor + 1]].tolist())
    pool = [x for x in range(9922) if x not in neighbours and x != anchor and x != target]
    neg_sets.append(RNG.choice(pool, size=min(NEG_PER_ANCHOR, len(pool)), replace=False))
neg_anchor = np.repeat(anchors, NEG_PER_ANCHOR)
neg_item = np.asarray(neg_sets).reshape(-1)
rows_edges = []
for i in range(9922):
    for j in und.indices[und.indptr[i]:und.indptr[i + 1]]:
        if i < j:
            rows_edges.append((i, int(j)))
edges = np.asarray(rows_edges, dtype=np.int64)
order = RNG.permutation(len(edges))
hold = edges[order[:int(len(edges) * 0.2)]]
lat_dcb = np.load(OUT / "latent_dcb.npy")
lat_base = np.load(OUT / "latent_base.npy")

def dist(lat, a, b):
    return np.sqrt(((lat[a] - lat[b]) ** 2).sum(axis=1))

def report(name, a, b):
    d_dcb = dist(lat_dcb, a, b); d_base = dist(lat_base, a, b)
    diff = d_dcb - d_base
    rng = np.random.default_rng(42)
    means = np.asarray([float(diff[rng.integers(0, len(diff), len(diff))].mean()) for _ in range(2000)])
    return {"pairs": int(len(a)), "dcb_mean": float(d_dcb.mean()), "base_mean": float(d_base.mean()),
            "delta": float(diff.mean()),
            "delta_ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
            "dcb_median": float(np.median(d_dcb)), "base_median": float(np.median(d_base))}

result = {"positive_pairs": report("positive", anchors, targets),
          "negative_pairs": report("negative", neg_anchor, neg_item),
          "behavior_holdout_edges": report("edges", hold[:, 0], hold[:, 1])}
(OUT / "DISTANCES_337.json").write_text(json.dumps(result, indent=1))
print(json.dumps(result, indent=1))
