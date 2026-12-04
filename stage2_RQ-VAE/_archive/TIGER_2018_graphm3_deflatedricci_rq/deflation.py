"""Stationary-mode deflation for the signed Ricci diffusion target.

Every connected component of a symmetric non-negative motif graph carries the
trivial stationary mode ``phi_m(i) = sqrt(d_i / sum_{j in C_m} d_j)``.  In the
degree-normalised diffusion operator ``G = S + 0.5 S^2`` this mode has
eigenvalue ``1.5`` and can occupy several leading singular directions when the
motif graph has many small components.  The operator used for the semantic SVD
is ``(I - P0) G (I - P0)`` with ``P0 v = sum_m phi_m (phi_m^T v)``.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, svds

import graphcoord as GC

RANK = 32
SEED = 42
SECOND_ORDER = 0.5
TOL = 1e-10
MAXITER = 10000


def stationary_components(adjacency) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """Return component labels, the stacked stationary vector and degrees.

    ``phi`` is zero on components with no weighted edge, so isolated rows do not
    contribute to the projector.
    """
    a = sparse.csr_matrix(adjacency, dtype=np.float64)
    if a.shape[0] != a.shape[1]:
        raise ValueError("adjacency must be square")
    a.sum_duplicates()
    if (a - a.T).nnz != 0:
        raise ValueError("adjacency must be symmetric")
    ncomp, labels = connected_components(a, directed=False)
    degree = np.asarray(a.sum(axis=1)).ravel()
    mass = np.bincount(labels, weights=degree, minlength=ncomp)
    phi = np.zeros(a.shape[0], dtype=np.float64)
    live = mass[labels] > 0
    phi[live] = np.sqrt(degree[live] / mass[labels[live]])
    return labels, phi, int(ncomp), degree


def _project(v: np.ndarray, labels: np.ndarray, phi: np.ndarray, ncomp: int) -> np.ndarray:
    coefficients = np.bincount(labels, weights=phi * v, minlength=ncomp)
    return phi * coefficients[labels]


def deflated_operator(g, labels, phi, ncomp) -> LinearOperator:
    """Symmetric ``(I - P0) G (I - P0)`` as a matrix-free linear operator."""
    g = sparse.csr_matrix(g, dtype=np.float64)
    if g.shape[0] != g.shape[1]:
        raise ValueError("diffusion matrix must be square")

    def matvec(v):
        v = np.asarray(v, dtype=np.float64).ravel()
        residual = v - _project(v, labels, phi, ncomp)
        out = np.asarray(g @ residual).ravel()
        return out - _project(out, labels, phi, ncomp)

    return LinearOperator(g.shape, matvec=matvec, rmatvec=matvec, dtype=np.float64)


def deflated_svd(g, labels, phi, ncomp, *, rank: int = RANK,
                 seed: int = SEED) -> tuple[np.ndarray, np.ndarray, float]:
    """Deterministic SVD of the deflated diffusion operator."""
    g = sparse.csr_matrix(g, dtype=np.float64)
    n = g.shape[0]
    k = min(int(rank), n - 1)
    if k <= 0:
        raise ValueError("rank must be positive and smaller than the matrix")
    op = deflated_operator(g, labels, phi, ncomp)
    v0 = np.random.default_rng(int(seed)).standard_normal(n)
    u, singular, _ = svds(op, k=k, which="LM", v0=v0, tol=TOL, maxiter=MAXITER)
    order = np.argsort(singular)[::-1]
    u = u[:, order]
    singular = singular[order]
    for column in range(u.shape[1]):
        pivot = int(np.argmax(np.abs(u[:, column])))
        if u[pivot, column] < 0.0:
            u[:, column] *= -1.0
    raw = u * singular[None, :]
    orthogonality = float(np.max(np.abs(phi @ u))) if u.shape[1] else 0.0
    return raw, singular, orthogonality


def build_arrays(adjacency, item_ids, *, seed: int = SEED,
                 rank: int = RANK) -> tuple[dict, dict]:
    """Build the hash-bound target arrays after stationary-mode deflation."""
    item_ids = np.asarray(item_ids, dtype=np.int64)
    n = int(adjacency.shape[0])
    if item_ids.shape != (n,) or not np.array_equal(np.sort(item_ids), np.arange(n, dtype=np.int64)):
        raise ValueError("item ids must be the frozen contiguous 0..N-1 mapping")
    _, g, degree = GC.diffusion_matrix(adjacency)
    labels, phi, ncomp, component_degree = stationary_components(adjacency)
    if not np.allclose(degree, component_degree, rtol=0.0, atol=1e-9):
        raise ValueError("degree mismatch between diffusion and deflation")
    raw, singular, orthogonality = deflated_svd(
        g, labels, phi, ncomp, rank=rank, seed=seed)
    plain = svds(g.astype(np.float64), k=min(int(rank), n - 1), which="LM",
                 v0=np.random.default_rng(int(seed)).standard_normal(n),
                 tol=TOL, maxiter=MAXITER)[1]
    plain = np.sort(plain)[::-1]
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
    sizes = np.bincount(labels, minlength=ncomp)
    mass = np.bincount(labels, weights=degree, minlength=ncomp)
    diagnostics = {
        "components": int(ncomp),
        "components_with_edges": int((mass > 0).sum()),
        "stationary_modes": int((mass > 0).sum()),
        "largest_component": int(sizes.max()),
        "component_size_histogram": {str(int(k)): int(v) for k, v in zip(*np.unique(sizes, return_counts=True))},
        "valid_nodes": int(valid.sum()),
        "motif_edges": int(sparse.csr_matrix(adjacency).nnz),
        "plain_top": [float(x) for x in plain],
        "deflated_top": [float(x) for x in singular],
        "orthogonality_max": float(orthogonality),
        "removed_top": [float(x) for x in plain[:min(int(rank), int((mass > 0).sum()))]],
    }
    return {**arrays, **scalars}, diagnostics


def save_identity_diagnostics(identity: dict, diagnostics: dict) -> dict:
    """Attach the deflation audit to a target identity without mutating inputs."""
    out = dict(identity)
    out["deflation"] = diagnostics
    return out
