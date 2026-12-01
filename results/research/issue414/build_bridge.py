"""Build radius-2 local bridge load for training items (Issue #414)."""
from __future__ import annotations
import hashlib, json, sys
from collections import deque
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq"))
import graphcoord as G

OUT = REPO / "results/research/issue414/bridge_load.npz"
META = REPO / "results/research/issue414/bridge_load.json"


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def neighborhood(adj, center, radius=2):
    seen = {center}
    queue = deque([(center, 0)])
    while queue:
        node, depth = queue.popleft()
        if depth == radius:
            continue
        for nxt in adj[node]:
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, depth + 1))
    return seen


def bridge_load(adj, train_ids):
    import sys
    sys.setrecursionlimit(100000)
    loads = np.zeros(len(adj), dtype=np.float64)
    for index, center in enumerate(train_ids):
        nodes = list(neighborhood(adj, center))
        local = {node: position for position, node in enumerate(nodes)}
        graph = [[local[nxt] for nxt in adj[node] if nxt in local] for node in nodes]
        discovery = [-1] * len(nodes); low = [0] * len(nodes)
        time = [0]; incident = [0]
        c = local[center]

        def dfs(u, parent):
            discovery[u] = low[u] = time[0]; time[0] += 1
            for v in graph[u]:
                if v == parent:
                    continue
                if discovery[v] < 0:
                    dfs(v, u)
                    low[u] = min(low[u], low[v])
                    if low[v] > discovery[u] and (u == c or v == c):
                        incident[0] += 1
                else:
                    low[u] = min(low[u], discovery[v])

        dfs(c, -1)
        degree = len(graph[c])
        loads[center] = incident[0] / max(degree, 1)
        if index % 1000 == 0:
            print(f"item {index}/{len(train_ids)} load={loads[center]:.4f}", flush=True)
    return loads


def main():
    graph = G.load_adjacency()
    adjacency = [set() for _ in range(graph.shape[0])]
    coo = graph.tocoo()
    for i, j in zip(coo.row, coo.col):
        if i != j:
            adjacency[int(i)].add(int(j)); adjacency[int(j)].add(int(i))
    train = pd.read_parquet(REPO / "results/stage0_build_parquet_2018/train.parquet")
    train_ids = np.unique(train["target"].to_numpy(dtype=np.int64))
    loads = bridge_load(adjacency, train_ids)
    np.savez(OUT, bridge_load=loads.astype(np.float32), train_ids=train_ids,
             graph_sha256=np.asarray(G.GRAPH_SHA256),
             train_sha256=np.asarray(G.TRAIN_SHA256),
             items_sha256=np.asarray(G.ITEMS_SHA256),
             metadata_sha256=np.asarray(G.METADATA_SHA256))
    meta = {"schema": "genrec.issue414.bridge/1", "graph_sha256": G.GRAPH_SHA256,
            "train_sha256": G.TRAIN_SHA256, "items_sha256": G.ITEMS_SHA256,
            "metadata_sha256": G.METADATA_SHA256, "train_items": int(len(train_ids)),
            "nonzero_train": int((loads[train_ids] > 0).sum()),
            "mean_train": float(loads[train_ids].mean()),
            "max": float(loads.max()), "target_sha256": sha(OUT)}
    META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))

if __name__ == "__main__": main()
