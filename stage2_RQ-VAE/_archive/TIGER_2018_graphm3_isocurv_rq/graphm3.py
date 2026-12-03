"""Issue #488: triangle-motif adjacency spectral coordinates.

The frozen 2018 training graph is lifted to its triangle-motif adjacency

    A_triangle(u, v) = (A^2 . A)(u, v) = |N(u) & N(v)| * 1[(u, v) in E],

i.e. every edge keeps only its locally closed (triangle) weight.  Nodes that
carry no triangle edge are masked.  The training path only loads the hash-bound
target; the SVD never runs during training.

The array schema and the frozen input hashes are identical to issue #378's
``graph_coords.npz`` so that ``graphcoord.GraphTarget`` can verify the file and
the coordinate readout stays the public STE path ``q1 + q2 + q3``.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

import graphcoord as GC

SECOND_ORDER = 0.5
RANK = 32
SEED = 42
TARGET_REL = ("results", "research", "issue488", "motif_tri_coords.npz")
TARGET_SCHEMA = "genrec.issue488.motif_tri_coords/1"
TARGET_SHA256 = "25cc820cd78e42cf8bedb408d5f6ffae6a440909a0653927a18f1c93e19c5ca1"


def binary_adjacency(adjacency) -> sparse.csr_matrix:
    """Unit-weight, zero-diagonal symmetric adjacency."""
    a = sparse.csr_matrix(adjacency).astype(np.float64)
    a.sum_duplicates()
    a = a.tocsr()
    if a.shape[0] != a.shape[1]:
        raise ValueError("adjacency must be square")
    if (a - a.T).nnz != 0:
        raise ValueError("adjacency must be symmetric")
    a.data = np.ones_like(a.data)
    a.setdiag(0.0)
    a.eliminate_zeros()
    return a


def triangle_adjacency(adjacency) -> sparse.csr_matrix:
    """``(A^2) . A`` with a unit-weight, self-loop-free ``A``."""
    a = binary_adjacency(adjacency)
    two = (a @ a).tocsr()
    tri = two.multiply(a).tocsr()
    tri.setdiag(0.0)
    tri.eliminate_zeros()
    if (tri - tri.T).nnz != 0:
        raise ValueError("triangle adjacency is not symmetric")
    return tri


def motif_matrix(adjacency) -> tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray]:
    """Return ``(S, G, d_triangle)`` with the diagonal of ``G`` removed."""
    tri = triangle_adjacency(adjacency)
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
    """Build the target arrays from a (small or real) symmetric adjacency."""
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
    """Diagnostics used by ``graphm3_stats.json`` and the unit tests."""
    a = binary_adjacency(adjacency)
    tri = triangle_adjacency(adjacency)
    degree = np.asarray(a.sum(axis=1)).ravel()
    motif_degree = np.asarray(tri.sum(axis=1)).ravel()
    return {
        "nodes": int(a.shape[0]),
        "edges_undirected": int(a.nnz // 2),
        "motif_edges_undirected": int(tri.nnz // 2),
        "triangles": int(round(float(tri.sum()) / 6.0)),
        "isolated": int((degree == 0).sum()),
        "degree_one": int((degree == 1).sum()),
        "motif_masked": int((motif_degree == 0).sum()),
        "motif_valid": int((motif_degree > 0).sum()),
    }
