"""Issue #495: de-chorded 4-ring parallel-replacement motif spectral coordinates.

``A_square`` keeps the two-hop pairs that are *not* direct edges, at most the 50
strongest per row, with ``C >= 2`` common neighbours (at least one chordless
4-ring).  The frozen graph is lifted to this motif, normalized as
``S + 0.5 S^2`` and reduced to a deterministic rank-32 spectral coordinate with
the same schema as issue #488's ``motif_tri_coords.npz``.

The training path only loads the hash-bound target; the SVD never runs during
training.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

import graphcoord as GC

SECOND_ORDER = 0.5
RANK = 32
SEED = 42
TOPK = 50
MIN_COMMON = 2
TARGET_REL = ("results", "research", "issue495", "motif_sq_coords.npz")
TARGET_SCHEMA = "genrec.issue495.motif_sq_coords/1"
TARGET_SHA256 = "adda84ae5a0f52efb3d79d4c8c55a54e70e4a587d4bd98b6be14ac382834d007"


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
    return a


def square_motif_adjacency(adjacency, *, topk: int = TOPK,
                           min_common: int = MIN_COMMON) -> sparse.csr_matrix:
    """De-chorded 4-ring parallel-replacement motif adjacency."""
    a = binary_adjacency(adjacency)
    common = (a @ a).tocsr()
    common = common - common.multiply(a)
    common.setdiag(0.0)
    common.eliminate_zeros()
    n = a.shape[0]
    rows, cols, vals = [], [], []
    for u in range(n):
        start, end = common.indptr[u], common.indptr[u + 1]
        index = common.indices[start:end]
        value = common.data[start:end]
        keep = value >= float(min_common)
        index, value = index[keep], value[keep]
        if value.size > topk:
            order = np.lexsort((index, -value))[:topk]
            index, value = index[order], value[order]
        rows.append(np.full(index.size, u, dtype=np.int64))
        cols.append(index.astype(np.int64))
        vals.append(value.astype(np.float64))
    rows = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
    cols = np.concatenate(cols) if cols else np.zeros(0, dtype=np.int64)
    vals = np.concatenate(vals) if vals else np.zeros(0, dtype=np.float64)
    motif = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))
    motif = motif.maximum(motif.T).tocsr()
    motif.setdiag(0.0)
    motif.eliminate_zeros()
    return motif


def motif_matrix(adjacency) -> tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray]:
    tri = square_motif_adjacency(adjacency)
    degree = np.asarray(tri.sum(axis=1)).ravel()
    if np.any(degree < 0):
        raise ValueError("negative motif degree")
    inv = np.zeros_like(degree)
    positive = degree > 0
    inv[positive] = 1.0 / np.sqrt(degree[positive])
    scale = sparse.diags(inv, format="csr")
    s = (scale @ tri @ scale).tocsr()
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
    motif = square_motif_adjacency(adjacency)
    degree = np.asarray(a.sum(axis=1)).ravel()
    motif_degree = np.asarray(motif.sum(axis=1)).ravel()
    return {
        "nodes": int(a.shape[0]),
        "edges_undirected": int(a.nnz // 2),
        "motif_edges_undirected": int(motif.nnz // 2),
        "motif_weight_sum": float(motif.sum()),
        "isolated": int((degree == 0).sum()),
        "degree_one": int((degree == 1).sum()),
        "motif_masked": int((motif_degree == 0).sum()),
        "motif_valid": int((motif_degree > 0).sum()),
    }
