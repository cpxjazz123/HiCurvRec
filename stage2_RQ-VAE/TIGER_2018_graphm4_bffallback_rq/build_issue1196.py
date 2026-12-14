"""Build issue #1196 group graphs/targets and offline held-out recovery; no training."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import balanced_fallback as B
import graphcoord as GC
from sklearn.neighbors import NearestNeighbors

def excluded_slice_edges(support, evaluation):
    """The construction graph must exclude both held-out slices."""
    support, evaluation = set(support), set(evaluation)
    if support & evaluation:
        raise RuntimeError("support/evaluation slices overlap")
    return support | evaluation


def recovery(coords, valid, pairs, k=10):
    index = np.flatnonzero(valid); inv = {int(v): i for i, v in enumerate(index)}
    x = np.asarray(coords, dtype=np.float64)[index]
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(index)), metric="euclidean").fit(x)
    sources=[]; targets=[]
    for u, v in pairs:
        u, v = int(u), int(v)
        if u in inv and v in inv:
            sources.append(inv[u]); targets.append(v)
    if not sources:
        return {"pairs": 0, "recall_at_10": None, "mean_rank": None}
    _, ind = nn.kneighbors(x[np.asarray(sources)], n_neighbors=min(k + 1, len(index)), return_distance=True)
    hits = 0; ranks = []
    for row, src, target in zip(ind, sources, targets):
        order = [int(index[i]) for i in row if int(index[i]) != int(index[src])]
        if target in order:
            rank = order.index(target) + 1
            hits += int(rank <= k); ranks.append(rank)
    return {"pairs": len(sources), "recall_at_10": hits / len(sources),
            "mean_rank": float(np.mean(ranks)) if ranks else None}

def main():
    root = GC.repo_root(); items = np.load(root/'assets/behavior_graph_2018/item_ids.npy')
    train = pd.read_parquet(root/'results/stage0_build_parquet_2018/train.parquet', columns=['user','history','target'])
    support, evaluation = B.temporal_splits(train)
    excluded = excluded_slice_edges(support, evaluation)
    evaluation_excluded = len(set(evaluation))
    adj = B.construction_graph(train, len(items), excluded_edges=excluded)
    construction_edges = B.edge_set(adj)
    support_overlap = set(support) & construction_edges
    evaluation_overlap = set(evaluation) & construction_edges
    if support_overlap or evaluation_overlap:
        raise RuntimeError("held-out edges leaked into construction graph")
    evaluation = {edge: count for edge, count in evaluation.items()
                  if edge not in construction_edges}
    curv = B.balanced_forman_curvature(adj)
    groups, meta = B.build_groups(adj, curv, support)
    out = root/'results/research/issue1196'; out.mkdir(parents=True, exist_ok=True)
    pairs = sorted(evaluation)
    result = {"schema":"genrec.issue1196.groups/1","k":meta["k"],
              "support_pairs":len(support),"evaluation_pairs":len(evaluation),
              "evaluation_raw_pairs":len(evaluation),
              "split":"train-penultimate-vs-final-disjoint",
              "graph_source":"train.parquet rows before each user's last two rows",
              "holdout_source":"train.parquet",
              "used_validation":False,"used_test":False,
              "construction_edges":len(construction_edges),
              "support_edges_in_construction":len(support_overlap),
              "evaluation_edges_in_construction":len(evaluation_overlap),
              "evaluation_edges_excluded_from_construction":evaluation_excluded,
              "base_edges":len(meta["base_edges"]),"filtered_edges":len(meta["filtered_edges"]),
              "low_curvature_edges":len(meta["low_curvature"]),
              "group2_backfill":len(meta["group2_edges"]),"group3_backfill":len(meta["group3_edges"]),
              "same_backfill_count":len(meta["group2_edges"])==len(meta["group3_edges"])==meta["k"],
              "same_weight_distribution":meta["weights_group2"]==meta["weights_group3"],
              "groups":{}}
    for name, graph in groups.items():
        gsha = B.save_graph(graph, out/f'{name}_graph.npz')
        arrays = B.build_target(graph, items)
        tsha = B.save_target(arrays, out/f'{name}_coords.npz')
        target = GC.GraphTarget(out/f'{name}_coords.npz')
        result["groups"][name] = {"graph_sha256":gsha,"graph":B.graph_stats(graph),
            "target_sha256":tsha,"target_digest":target.digest,"valid_nodes":int(target.valid.sum()),
            "recovery":recovery(target.coords,target.valid,pairs)}
    payload = {}
    for name, graph in groups.items():
        payload[f"{name}_data"] = graph.data
        payload[f"{name}_indices"] = graph.indices
        payload[f"{name}_indptr"] = graph.indptr
        payload[f"{name}_shape"] = np.asarray(graph.shape, dtype=np.int64)
    np.savez(out/'groups.npz', **payload)
    text=json.dumps(result,indent=2)+'\n'
    (out/'groups_stats.json').write_text(text)
    (out/'groups.json').write_text(text)
    print(text)
    return 0
if __name__ == '__main__': raise SystemExit(main())
