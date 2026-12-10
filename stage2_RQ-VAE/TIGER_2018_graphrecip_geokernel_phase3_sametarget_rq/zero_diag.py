"""Explicit zero-diagonal diffusion for SciPy 1.13.1.

``GC.diffusion_matrix`` builds a CSR matrix with duplicate entries and then
calls ``g.setdiag(0.0)``.  SciPy 1.13.1 silently leaves non-zero diagonal
entries when the CSR matrix is not canonical; the real graphm3 matrix retains
7,841 diagonal entries with max 0.25.  This module subtracts the diagonal
explicitly and verifies the result.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

import graphcoord as GC

RANK = 32
SEED = 42
SECOND_ORDER = 0.5


def zero_diag_diffusion_matrix(adjacency):
    s, g, degree = GC.diffusion_matrix(adjacency)
    diag = np.asarray(g.diagonal())
    if np.any(diag != 0.0):
        g = (g - sparse.diags(diag, format="csr")).tocsr()
        g.eliminate_zeros()
    maximum = float(np.max(np.abs(g.diagonal()))) if g.shape[0] else 0.0
    if maximum != 0.0:
        raise RuntimeError("diffusion matrix diagonal failed to zero")
    return s, g, degree


def build_arrays(adjacency, item_ids, *, seed: int = SEED, rank: int = RANK):
    item_ids = np.asarray(item_ids, dtype=np.int64)
    n = int(adjacency.shape[0])
    if item_ids.shape != (n,) or not np.array_equal(np.sort(item_ids), np.arange(n, dtype=np.int64)):
        raise ValueError("item ids must be the frozen contiguous 0..N-1 mapping")
    _, g, degree = zero_diag_diffusion_matrix(adjacency)
    valid = degree > 0
    raw, svd_solver = GC.truncated_svd_with_solver(g, rank=rank, seed=seed, valid=valid)
    raw = raw.astype(np.float64)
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
        "svd_solver": str(svd_solver),
        "motif_edges": int(sparse.csr_matrix(adjacency).nnz),
        "raw_top10": [float(x) for x in np.linalg.norm(raw, axis=0)[:10]],
    }
    return {**arrays, **scalars}, diagnostics
