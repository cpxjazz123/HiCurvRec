"""Issue #1196: Balanced-Forman bottleneck detection and train-only backfill."""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
from scipy import sparse
import graphcoord as GC
import graphm4 as GM4

SEED = 42
RANK = 32
BACKFILL_EDGES = 256
LOW_QUANTILE = 0.25
TARGET_SCHEMA = "genrec.issue1196.group_coords/1"


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def binary_adjacency(adjacency) -> sparse.csr_matrix:
    a = sparse.csr_matrix(adjacency, dtype=np.float64).copy()
    a.sum_duplicates()
    if a.shape[0] != a.shape[1] or (a - a.T).nnz:
        raise ValueError("graph must be square and symmetric")
    a.data = np.ones_like(a.data); a.setdiag(0.0); a.eliminate_zeros()
    return a.tocsr()


def balanced_forman_curvature(adjacency) -> dict[tuple[int, int], float]:
    """Balanced Forman curvature for every original undirected edge."""
    a = binary_adjacency(adjacency)
    degrees = np.asarray(a.sum(axis=1)).ravel().astype(np.float64)
    nbr = [set(a.indices[a.indptr[i]:a.indptr[i + 1]].tolist()) for i in range(a.shape[0])]
    four = GM4.four_cycle_edge_weights(a)
    out = {}
    upper = sparse.triu(a, k=1).tocoo()
    for u, v in zip(upper.row.tolist(), upper.col.tolist()):
        du, dv = float(degrees[u]), float(degrees[v])
        if min(du, dv) <= 1.0:
            out[(u, v)] = 0.0
            continue
        triangles = len(nbr[u] & nbr[v])
        four_cycles = float(four[u, v])
        pdeg, qdeg = min(du, dv), max(du, dv)
        out[(u, v)] = (2.0 / du + 2.0 / dv - 2.0
                       + (2.0 / qdeg) * (triangles + four_cycles - 1.0)
                       + (1.0 / pdeg) * triangles)
    return out


def low_curvature_edges(curvatures: dict, filtered_edges: set, *, quantile: float = LOW_QUANTILE) -> set:
    """Select the lowest-quantile curvature edges among supported candidates."""
    vals = np.asarray([curvatures[e] for e in filtered_edges if e in curvatures], dtype=np.float64)
    if vals.size == 0:
        return set()
    threshold = float(np.quantile(vals, quantile))
    return {e for e in filtered_edges if curvatures.get(e, np.inf) <= threshold}


def _transition(row):
    history = row["history"]
    if len(history) == 0:
        return None
    a, b = int(history[-1]), int(row["target"])
    return None if a == b else (min(a, b), max(a, b))


def temporal_splits(train_frame) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], int]]:
    """Disjoint train-only support and recovery slices.

    Rows are in the frozen per-user order.  For each user with at least two
    training rows, the penultimate row supplies edge-selection support and the
    final row supplies offline recovery pairs.  Any pair appearing in both
    slices is removed from evaluation, so the two global key sets are disjoint.
    No validation or test data is read.
    """
    support: dict[tuple[int, int], int] = {}
    evaluation: dict[tuple[int, int], int] = {}
    if train_frame is None or len(train_frame) == 0:
        return support, evaluation
    indexed = train_frame.reset_index(drop=True)
    indexed["_row_order"] = np.arange(len(indexed), dtype=np.int64)
    for _, rows in indexed.groupby("user", sort=False):
        if len(rows) < 2:
            continue
        rows = rows.sort_values("_row_order", kind="mergesort")
        last_two = rows.iloc[-2:]
        support_key = _transition(last_two.iloc[0])
        evaluation_key = _transition(last_two.iloc[1])
        if support_key is not None:
            support[support_key] = support.get(support_key, 0) + 1
        if evaluation_key is not None:
            evaluation[evaluation_key] = evaluation.get(evaluation_key, 0) + 1
    evaluation = {edge: count for edge, count in evaluation.items()
                  if edge not in support}
    if set(support) & set(evaluation):
        raise RuntimeError("support and evaluation slices overlap after filtering")
    return support, evaluation


def construction_graph(train_frame, n_items: int, *, excluded_edges=()):
    """Train-only graph built from rows before each user's last two rows.

    The last two rows are reserved for support and offline recovery, so none of
    their edges enter the graph.  Any supplied excluded edge is removed again
    as a fail-closed guard.
    """
    if train_frame is None or "user" not in train_frame.columns:
        raise ValueError("construction_graph needs the train user column")
    n_items = int(n_items)
    rows, cols = [], []
    for _, group in train_frame.groupby("user", sort=False):
        for _, row in group.iloc[:-2].iterrows():
            history = [int(value) for value in row["history"]]
            if not history:
                continue
            for a, b in zip(history[:-1], history[1:]):
                if a != b:
                    rows.append(a); cols.append(b)
            a, b = history[-1], int(row["target"])
            if a != b:
                rows.append(a); cols.append(b)
    if not rows:
        return sparse.csr_matrix((n_items, n_items), dtype=np.float64)
    directed = sparse.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)),
                                 shape=(n_items, n_items))
    directed.sum_duplicates(); directed.data[:] = 1.0
    graph = (directed + directed.T).tocsr()
    graph.setdiag(0.0); graph.eliminate_zeros()
    excluded = set(excluded_edges)
    if excluded:
        upper = sparse.triu(graph, k=1).tocoo()
        keep = [(int(u), int(v)) for u, v in zip(upper.row, upper.col)
                if (int(u), int(v)) not in excluded]
        if len(keep) != len(upper.row):
            rows2 = [u for u, v in keep]
            cols2 = [v for u, v in keep]
            graph = sparse.csr_matrix((np.ones(len(keep), dtype=np.float64),
                                       (rows2, cols2)), shape=(n_items, n_items))
            graph = (graph + graph.T).tocsr()
            graph.setdiag(0.0); graph.eliminate_zeros()
    return graph


def heldout_support(train_frame) -> dict[tuple[int, int], int]:
    """Backward-compatible name for the disjoint support slice."""
    return temporal_splits(train_frame)[0]


def _edge_set(graph) -> set[tuple[int, int]]:
    upper = sparse.triu(binary_adjacency(graph), k=1).tocoo()
    return {(int(u), int(v)) for u, v in zip(upper.row, upper.col)}


def edge_set(graph) -> set[tuple[int, int]]:
    return _edge_set(graph)


def remove_edges(graph, edges) -> sparse.csr_matrix:
    """Remove undirected edges from a symmetric graph."""
    drop = set(edges)
    if not drop:
        return binary_adjacency(graph)
    upper = sparse.triu(binary_adjacency(graph), k=1).tocoo()
    keep = [(int(u), int(v)) for u, v in zip(upper.row, upper.col)
            if (int(u), int(v)) not in drop]
    rows = [u for u, _ in keep]; cols = [v for _, v in keep]
    out = sparse.csr_matrix((np.ones(len(keep)), (rows, cols)), shape=graph.shape)
    out = (out + out.T).tocsr(); out.setdiag(0.0); out.eliminate_zeros()
    return out


def _add_edges(base, edges: set[tuple[int, int]], n: int):
    if not edges:
        return base.copy()
    rows = np.asarray([u for u, v in sorted(edges)], dtype=np.int64)
    cols = np.asarray([v for u, v in sorted(edges)], dtype=np.int64)
    vals = np.ones(len(edges), dtype=np.float64)
    add = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))
    out = (base + add + add.T).tocsr(); out.setdiag(0.0); out.eliminate_zeros()
    return out


def build_groups(adjacency, curvatures: dict, support: dict, *, backfill_edges: int = BACKFILL_EDGES):
    """Return group1/2/3; groups 2/3 have identical edge count and uniform weight."""
    original = binary_adjacency(adjacency)
    base = GM4.four_cycle_edge_weights(original)
    base_edges = _edge_set(base)
    filtered = _edge_set(original) - base_edges
    low = low_curvature_edges(curvatures, filtered)
    def rank(edges):
        return sorted(edges, key=lambda e: (-int(support.get(e, 0)), e))
    behavior = rank({e for e in filtered if support.get(e, 0) > 0})
    curv = rank({e for e in low & filtered if support.get(e, 0) > 0})
    k = min(int(backfill_edges), len(behavior), len(curv))
    g2_edges = set(behavior[:k]); g3_edges = set(curv[:k])
    g2 = _add_edges(base, g2_edges, original.shape[0])
    g3 = _add_edges(base, g3_edges, original.shape[0])
    return {"group1": base, "group2": g2, "group3": g3}, {
        "base_edges": base_edges, "filtered_edges": filtered,
        "low_curvature": low, "group2_edges": g2_edges, "group3_edges": g3_edges,
        "k": k, "weights_group2": [1.0] * k, "weights_group3": [1.0] * k,
        "weight_each": 1.0,
    }


def graph_stats(graph) -> dict:
    a = binary_adjacency(graph); deg = np.asarray(a.sum(axis=1)).ravel()
    upper = sparse.triu(graph, k=1).tocoo(); w = np.asarray(upper.data, dtype=np.float64)
    return {"nodes": int(a.shape[0]), "edges_undirected": int(graph.nnz // 2),
            "nonzero_nodes": int((deg > 0).sum()), "weight_min": float(w.min()) if w.size else 0.0,
            "weight_max": float(w.max()) if w.size else 0.0,
            "weight_mean": float(w.mean()) if w.size else 0.0}


def build_target(graph, item_ids, *, seed: int = SEED, rank: int = RANK) -> dict:
    item_ids = np.asarray(item_ids, dtype=np.int64); n = int(graph.shape[0])
    if item_ids.shape != (n,) or not np.array_equal(np.sort(item_ids), np.arange(n, dtype=np.int64)):
        raise ValueError("item ids must be contiguous 0..N-1")
    _, g, degree = GC.diffusion_matrix(graph); valid = degree > 0
    raw = GC.truncated_svd(g, rank=rank, seed=seed).astype(np.float64)
    coords, mu, sd = GC.standardize(raw, valid)
    arrays = {"raw": raw.astype(np.float32), "coords": coords.astype(np.float32),
              "mu": mu.astype(np.float32), "sd": sd.astype(np.float32),
              "valid": valid.astype(np.uint8), "item_ids": item_ids.astype(np.int64)}
    scalars = {"seed": int(seed), "rank": int(rank), "second_order": 0.5,
               "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
               "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256}
    arrays["content_digest"] = np.asarray(GC._digest_arrays(arrays, scalars))
    return {**arrays, **scalars}


def save_target(arrays, path) -> str:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays); return _sha(path)


def save_graph(graph, path) -> str:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, data=graph.data, indices=graph.indices, indptr=graph.indptr,
                        shape=np.asarray(graph.shape, dtype=np.int64)); return _sha(path)
