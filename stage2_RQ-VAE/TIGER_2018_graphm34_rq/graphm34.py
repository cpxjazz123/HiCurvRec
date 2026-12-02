"""Issue #496: joint triangle + de-chorded 4-ring motif diffusion coordinates.

Both motif operators are normalized **separately** and then linearly fused so the
denser 4-ring motif cannot drown the triangle signal:

    S_comb = 0.7 * S_triangle + 0.3 * S_square
    G_comb = S_comb + 0.5 * S_comb^2        (diagonal removed)

A node is valid when at least one of its motif degrees is non-zero.  The
rank-32 truncated SVD coordinate keeps the issue #488/#495 target schema so
``graphcoord.GraphTarget`` verifies the file.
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
W_TRIANGLE = 0.7
W_SQUARE = 0.3
TARGET_REL = ("results", "research", "issue496", "motif_tri_sq_coords.npz")
TARGET_SCHEMA = "genrec.issue496.motif_tri_sq_coords/1"
TARGET_SHA256 = "c7e5f122e7fbc75d0c07eef110491db03ca0f7cdcda53c79a958bd1a51cbf689"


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


def triangle_adjacency(adjacency) -> sparse.csr_matrix:
    a = binary_adjacency(adjacency)
    tri = ((a @ a).multiply(a)).tocsr()
    tri.setdiag(0.0)
    tri.eliminate_zeros()
    return tri


def square_motif_adjacency(adjacency, *, topk: int = TOPK,
                           min_common: int = MIN_COMMON) -> sparse.csr_matrix:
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


def normalized(motif: sparse.csr_matrix) -> tuple[sparse.csr_matrix, np.ndarray]:
    degree = np.asarray(motif.sum(axis=1)).ravel()
    if np.any(degree < 0):
        raise ValueError("negative motif degree")
    inv = np.zeros_like(degree)
    positive = degree > 0
    inv[positive] = 1.0 / np.sqrt(degree[positive])
    scale = sparse.diags(inv, format="csr")
    return (scale @ motif @ scale).tocsr(), degree


def motif_matrix(adjacency):
    tri = triangle_adjacency(adjacency)
    sq = square_motif_adjacency(adjacency)
    s_tri, d_tri = normalized(tri)
    s_sq, d_sq = normalized(sq)
    s_comb = (W_TRIANGLE * s_tri + W_SQUARE * s_sq).tocsr()
    g = (s_comb + SECOND_ORDER * (s_comb @ s_comb)).tocsr()
    g.setdiag(0.0)
    g.eliminate_zeros()
    return s_tri, s_sq, s_comb, g, d_tri, d_sq


def build_arrays(adjacency, item_ids, *, seed: int = SEED, rank: int = RANK) -> dict:
    item_ids = np.asarray(item_ids, dtype=np.int64)
    n = int(adjacency.shape[0])
    if item_ids.shape != (n,) or not np.array_equal(np.sort(item_ids), np.arange(n, dtype=np.int64)):
        raise ValueError("item ids must be the frozen contiguous 0..N-1 mapping")
    _, _, _, g, d_tri, d_sq = motif_matrix(adjacency)
    valid = (d_tri > 0) | (d_sq > 0)
    raw = GC.truncated_svd(g, rank=rank, seed=seed).astype(np.float64)
    coords, mu, sd = GC.standardize(raw, valid)
    arrays = {
        "raw": raw.astype(np.float32),
        "coords": coords.astype(np.float32),
        "mu": mu.astype(np.float32),
        "sd": sd.astype(np.float32),
        "valid": valid.astype(np.uint8),
        "item_ids": item_ids.astype(np.int64),
        "d_triangle": d_tri.astype(np.int64),
        "d_square": d_sq.astype(np.int64),
    }
    scalars = {
        "seed": int(seed), "rank": int(rank), "second_order": float(SECOND_ORDER),
        "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
        "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256,
    }
    digest_arrays = {key: arrays[key] for key in
                     ("raw", "coords", "mu", "sd", "valid", "item_ids")}
    arrays["content_digest"] = np.asarray(GC._digest_arrays(digest_arrays, scalars))
    return {**arrays, **scalars}
