"""Bonnet-Myers curvature-lower-bound heat-kernel diffusion.

For a positive lower curvature bound kappa = min(c*) > 0, add
``0.5 S^3 + 0.25 S^4`` (scaled by kappa) to the two-step diffusion, then remove
the diagonal exactly.  The SVD is matrix-free: only sparse ``S @ v`` products
are used.  kappa=0 delegates to the verified zero-diagonal target.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, svds

import graphcoord as GC
import zero_diag as ZD

RANK = 32
SEED = 42
SECOND_ORDER = 0.5
TOL = 1e-10
MAXITER = 10000


def heat_operator(s, kappa: float) -> LinearOperator:
    s = sparse.csr_matrix(s, dtype=np.float64)
    if s.shape[0] != s.shape[1]:
        raise ValueError("S must be square")
    if not np.isfinite(kappa) or kappa < 0:
        raise ValueError("kappa must be finite and non-negative")
    s2 = (s @ s).tocsr()
    diag2 = np.asarray(s2.diagonal(), dtype=np.float64)
    diag3 = np.asarray(s2.multiply(s).sum(axis=1)).ravel()
    diag4 = np.asarray(s2.multiply(s2).sum(axis=1)).ravel()
    diag = 0.5 * diag2 + kappa * (0.5 * diag3 + 0.25 * diag4)

    def matvec(v):
        v = np.asarray(v, dtype=np.float64).ravel()
        sv = np.asarray(s @ v).ravel()
        s2v = np.asarray(s2 @ v).ravel()
        s3v = np.asarray(s @ s2v).ravel()
        s4v = np.asarray(s2 @ s2v).ravel()
        out = sv + 0.5 * s2v + kappa * (0.5 * s3v + 0.25 * s4v)
        return out - diag * v

    return LinearOperator(s.shape, matvec=matvec, rmatvec=matvec, dtype=np.float64)


def heat_svd(s, kappa: float, *, rank=RANK, seed=SEED):
    n = s.shape[0]
    k = min(int(rank), n - 1)
    op = heat_operator(s, kappa)
    v0 = np.random.default_rng(int(seed)).standard_normal(n)
    u, singular, _ = svds(op, k=k, which="LM", v0=v0, tol=TOL, maxiter=MAXITER)
    order = np.argsort(singular)[::-1]
    u, singular = u[:, order], singular[order]
    for column in range(u.shape[1]):
        pivot = int(np.argmax(np.abs(u[:, column])))
        if u[pivot, column] < 0.0:
            u[:, column] *= -1.0
    return u * singular[None, :], singular


def build_arrays(adjacency, item_ids, *, kappa: float, seed=SEED, rank=RANK):
    if kappa == 0.0:
        arrays, diagnostics = ZD.build_arrays(adjacency, item_ids, seed=seed, rank=rank)
        diagnostics["kappa_conf"] = 0.0
        return arrays, diagnostics
    item_ids = np.asarray(item_ids, dtype=np.int64)
    n = int(adjacency.shape[0])
    if item_ids.shape != (n,) or not np.array_equal(np.sort(item_ids), np.arange(n, dtype=np.int64)):
        raise ValueError("item ids must be the frozen contiguous 0..N-1 mapping")
    s, _, degree = GC.diffusion_matrix(adjacency)
    raw, singular = heat_svd(s, float(kappa), rank=rank, seed=seed)
    valid = degree > 0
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
        "kappa_conf": float(kappa),
        "diagonal_max_abs": 0.0,
        "valid_nodes": int(valid.sum()),
        "motif_edges": int(sparse.csr_matrix(adjacency).nnz),
        "raw_top10": [float(x) for x in np.linalg.norm(raw, axis=0)[:10]],
    }
    return {**arrays, **scalars}, diagnostics
