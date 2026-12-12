"""Issue #955: k=64 degenerate-subspace-canonicalised diffusion coordinates.

The frozen graphcoord truncates at k=32 with a sign rule.  The v23 reciprocal
target was built from a k=64 SVD whose near-degenerate singular subspaces were
rotated to a canonical basis before truncation to rank 32.  This module keeps
``graphcoord.py`` frozen and implements that target construction separately.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

import graphcoord as GC
import graphrecip as GR
import zero_diag

RANK = 32
SEED = 42
SECOND_ORDER = 0.5
DEGENERATE_RTOL = 0.01


def truncated_svd_k64(matrix, rank: int = RANK, seed: int = SEED) -> np.ndarray:
    from scipy.sparse.linalg import svds

    dense_or_sparse = matrix if sparse.issparse(matrix) else sparse.csr_matrix(np.asarray(matrix))
    n = dense_or_sparse.shape[0]
    if dense_or_sparse.shape[0] != dense_or_sparse.shape[1]:
        raise ValueError("SVD input must be square")
    rank = int(rank)
    if rank <= 0 or rank >= n:
        raise ValueError("rank must be positive and smaller than the matrix")
    k = min(n - 1, max(rank + 8, 2 * rank))
    rng = np.random.default_rng(int(seed))
    v0 = rng.standard_normal(n)
    u, s, _ = svds(dense_or_sparse.astype(np.float64), k=k, which="LM",
                   v0=v0, return_singular_vectors="u", solver="propack", random_state=seed)
    order = np.argsort(s)[::-1]
    u = u[:, order]
    s = s[order]
    groups = []
    begin = 0
    for index in range(1, len(s)):
        if s[index - 1] - s[index] <= DEGENERATE_RTOL * max(s[index - 1], 1e-12):
            continue
        groups.append((begin, index))
        begin = index
    groups.append((begin, len(s)))
    index = np.arange(n, dtype=np.float64)
    projection = 1.0 + 0.5 * np.sin(2.0 * np.pi * index / max(n, 1))
    for lo, hi in groups:
        block = u[:, lo:hi]
        if hi - lo > 1:
            gram = block.T @ (projection[:, None] * block)
            gram = 0.5 * (gram + gram.T)
            values, vectors = np.linalg.eigh(gram)
            block = block @ vectors[:, np.argsort(values)[::-1]]
        for column in range(block.shape[1]):
            pivot = int(np.argmax(np.abs(block[:, column])))
            if block[pivot, column] < 0.0:
                block[:, column] *= -1.0
        u[:, lo:hi] = block
    return (u * s[None, :])[:, :rank]


def build_arrays(adjacency, item_ids, *, seed: int = SEED, rank: int = RANK):
    item_ids = np.asarray(item_ids, dtype=np.int64)
    n = int(adjacency.shape[0])
    if item_ids.shape != (n,) or not np.array_equal(np.sort(item_ids), np.arange(n, dtype=np.int64)):
        raise ValueError("item ids must be the frozen contiguous 0..N-1 mapping")
    _, g, degree = zero_diag.zero_diag_diffusion_matrix(adjacency)
    valid = degree > 0
    raw = truncated_svd_k64(g, rank=rank, seed=seed).astype(np.float64)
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
    diagnostics = {
        "diagonal_max_abs": float(np.max(np.abs(g.diagonal()))),
        "diagonal_nonzero": int(np.count_nonzero(g.diagonal())),
        "valid_nodes": int(valid.sum()),
        "motif_edges": int(sparse.csr_matrix(adjacency).nnz),
        "svd_k": int(min(n - 1, max(int(rank) + 8, 2 * int(rank)))),
        "degenerate_rtol": DEGENERATE_RTOL,
        "raw_top10": [float(x) for x in np.linalg.norm(raw, axis=0)[:10]],
    }
    return {**arrays, **scalars}, diagnostics


def build_recip_arrays(graph, item_ids, *, seed: int = SEED, rank: int = RANK):
    """k=64 Euclidean reciprocal baseline target: frozen motif_matrix + k64 SVD."""
    item_ids = np.asarray(item_ids, dtype=np.int64)
    n = int(graph.shape[0])
    if item_ids.shape != (n,) or not np.array_equal(np.sort(item_ids), np.arange(n, dtype=np.int64)):
        raise ValueError("item ids must be the frozen contiguous 0..N-1 mapping")
    _, _, _, g, degree = GR.motif_matrix(graph)
    valid = degree > 0
    raw = truncated_svd_k64(g, rank=rank, seed=seed).astype(np.float64)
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
    return {**arrays, **scalars}, {"valid_nodes": int(valid.sum()), "svd_k": int(min(n - 1, max(int(rank) + 8, 2 * int(rank))))}
