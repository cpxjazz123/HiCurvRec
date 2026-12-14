"""Issue #1195: 4-cycle participation weighted square motif.

The original square-motif code connected non-adjacent opposite corners.  This
candidate instead keeps the original undirected edges that participate in at
least one 4-cycle and uses the participation count as the edge weight.  The
normalization and rank-32 spectral readout stay identical to the frozen m4
pipeline, so the only changed mechanism is the motif graph construction.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy import sparse

import graphcoord as GC

SECOND_ORDER = 0.5
RANK = 32
SEED = 42
TARGET_REL = ("results", "research", "issue1195", "cycle_motif_coords.npz")
TARGET_SCHEMA = "genrec.issue1195.cycle_motif_coords/1"
# Filled by the deterministic builder after the NPZ is written; the trainer
# refuses to load any target whose bytes do not match this constant.
TARGET_SHA256 = "ae5eafa3d90fa8daa8cf98233b684a72ac56aec219c58d56c1a650bfea5121c0"


def binary_adjacency(adjacency) -> sparse.csr_matrix:
    a = sparse.csr_matrix(adjacency).astype(np.float64)
    a.sum_duplicates()
    if a.shape[0] != a.shape[1]:
        raise ValueError("adjacency must be square")
    if (a - a.T).nnz != 0:
        raise ValueError("adjacency must be symmetric")
    a.data = np.ones_like(a.data)
    a.setdiag(0.0)
    a.eliminate_zeros()
    return a.tocsr()


def four_cycle_edge_weights(adjacency) -> sparse.csr_matrix:
    """Return symmetric edges weighted by their number of containing 4-cycles.

    For an edge ``u--v`` the count is the number of edges between the
    neighbourhood of ``u`` (minus ``v``) and the neighbourhood of ``v``
    (minus ``u``).  Every count is therefore non-negative and symmetric.
    """
    a = binary_adjacency(adjacency)
    n = int(a.shape[0])
    indptr, indices = a.indptr, a.indices
    neighbours = [set(indices[indptr[u]:indptr[u + 1]].tolist()) for u in range(n)]
    rows, cols, vals = [], [], []
    upper = sparse.triu(a, k=1).tocoo()
    for u, v in zip(upper.row.tolist(), upper.col.tolist()):
        nu = neighbours[u] - {v}
        nv = neighbours[v] - {u}
        # Count edges x--y with x in N(v), y in N(u).  Iterate the smaller side
        # to keep the builder cheap on hub-heavy graphs.
        outer, inner = (nv, nu) if len(nv) <= len(nu) else (nu, nv)
        pairs = set()
        for x in outer:
            for y in neighbours[x] & inner:
                if x != y:
                    pairs.add((min(x, y), max(x, y)))
        count = len(pairs)
        if count > 0:
            rows.append(int(u)); cols.append(int(v)); vals.append(float(count))
    if not rows:
        return sparse.csr_matrix((n, n), dtype=np.float64)
    data = np.asarray(vals, dtype=np.float64)
    matrix = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
    matrix = matrix.maximum(matrix.T).tocsr()
    matrix.setdiag(0.0)
    matrix.eliminate_zeros()
    return matrix


def motif_matrix(adjacency) -> tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray]:
    motif = four_cycle_edge_weights(adjacency)
    degree = np.asarray(motif.sum(axis=1)).ravel()
    if np.any(degree < 0):
        raise ValueError("negative motif degree")
    inv = np.zeros_like(degree)
    positive = degree > 0
    inv[positive] = 1.0 / np.sqrt(degree[positive])
    scale = sparse.diags(inv, format="csr")
    s = (scale @ motif @ scale).tocsr()
    g = (s + SECOND_ORDER * (s @ s)).tocsr()
    g.setdiag(0.0)
    g.eliminate_zeros()
    return s, g, degree


def build_arrays(adjacency, item_ids, *, seed: int = SEED, rank: int = RANK) -> dict:
    item_ids = np.asarray(item_ids, dtype=np.int64)
    n = int(adjacency.shape[0])
    if item_ids.shape != (n,) or not np.array_equal(np.sort(item_ids), np.arange(n, dtype=np.int64)):
        raise ValueError("item ids must be the frozen contiguous 0..N-1 mapping")
    _, g, degree = motif_matrix(adjacency)
    valid = degree > 0
    raw = GC.truncated_svd(g, rank=rank, seed=seed).astype(np.float64)
    coords, mu, sd = GC.standardize(raw, valid)
    arrays = {
        "raw": raw.astype(np.float32),
        "coords": coords.astype(np.float32),
        "mu": mu.astype(np.float32),
        "sd": sd.astype(np.float32),
        "valid": valid.astype(np.uint8),
        "item_ids": item_ids.astype(np.int64),
    }
    scalars = {
        "seed": int(seed), "rank": int(rank), "second_order": float(SECOND_ORDER),
        "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
        "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256,
    }
    arrays["content_digest"] = np.asarray(GC._digest_arrays(arrays, scalars))
    return {**arrays, **scalars}


def histogram(adjacency) -> dict:
    a = binary_adjacency(adjacency)
    motif = four_cycle_edge_weights(adjacency)
    degree = np.asarray(a.sum(axis=1)).ravel()
    motif_degree = np.asarray(motif.sum(axis=1)).ravel()
    weights = motif.data
    return {
        "nodes": int(a.shape[0]),
        "edges_original_undirected": int(a.nnz // 2),
        "edges_cycle_undirected": int(motif.nnz // 2),
        "cycle_weight_sum": float(motif.sum() / 2.0),
        "cycle_weight_min": float(weights.min()) if weights.size else 0.0,
        "cycle_weight_max": float(weights.max()) if weights.size else 0.0,
        "cycle_weight_mean": float(weights.mean()) if weights.size else 0.0,
        "isolated_original": int((degree == 0).sum()),
        "isolated_cycle": int((motif_degree == 0).sum()),
        "valid_cycle": int((motif_degree > 0).sum()),
    }
