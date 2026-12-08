"""Issue #705: magnetic Laplacian complex-phase embedding.

For the frozen directed forward graph ``B`` (unit weights, zero diagonal):

    P = D_out^{-1} B                    (row-normalised transitions)
    S = (P - P^T) / 2                   (antisymmetric phase source)
    A = 1[B + B^T > 0]                  (symmetric support)
    theta_ij = 2*pi*q*S_ij               (q fixed integer flux)
    H = A * exp(i*theta)                 (Hermitian connection)
    L = diag(A 1) - H                    (magnetic Laplacian)

The coordinates are the real and imaginary parts of the 16 eigenvectors with
smallest eigenvalue magnitude, giving 32 real dimensions.  A directed edge with
no reverse edge has ``S = 1/2`` and therefore a half-turn phase at ``q = 1``;
when the flux parameter is zero the construction collapses to the ordinary
symmetric graph Laplacian, so the phase path is the mechanism.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

import graphffl as GFFL

RANK = 32
NEIG = RANK // 2
FLUX_Q = 1
EPS = 1e-8


def transition_asymmetry(graph) -> tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray]:
    """Return (A, S, degree) for the magnetic connection."""
    b = GFFL.binary_forward(graph).astype(np.float64)
    out_degree = np.asarray(b.sum(axis=1)).ravel()
    inv = np.zeros_like(out_degree)
    positive = out_degree > 0
    inv[positive] = 1.0 / out_degree[positive]
    p = (sparse.diags(inv, format="csr") @ b).tocsr()
    p.sum_duplicates()
    p.sort_indices()
    s = (0.25 * (p - p.T)).tocsr()
    s.sum_duplicates()
    s.sort_indices()
    s.eliminate_zeros()
    a = ((b + b.T) > 0).astype(np.float64)
    a.setdiag(0.0)
    a.eliminate_zeros()
    degree = np.asarray(a.sum(axis=1)).ravel()
    return a, s, degree


def magnetic_laplacian(graph, *, q: int = FLUX_Q) -> sparse.csr_matrix:
    a, s, degree = transition_asymmetry(graph)
    if not isinstance(q, (int, np.integer)) or q < 0:
        raise ValueError("the flux parameter must be a non-negative integer")
    delta = s.copy().astype(np.complex128)
    delta.data = np.exp(1j * (2.0 * np.pi * float(q) * s.data)) - 1.0
    h = (a + a.multiply(delta)).tocsr()
    # The phase source is antisymmetric, so H must be Hermitian to numerical
    # precision; verify instead of silently drifting.
    asymmetry = h - h.getH()
    if asymmetry.nnz and abs(asymmetry).max() > 1e-10:
        raise ValueError("magnetic connection is not Hermitian")
    lap = (sparse.diags(degree, format="csr") - h).tocsr()
    return lap


def _dense_eigh(lap: sparse.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    vals, vecs = np.linalg.eigh(lap.toarray())
    return np.asarray(vals, dtype=np.float64), np.asarray(vecs, dtype=np.complex128)


def _sparse_eigh(lap: sparse.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    n = lap.shape[0]
    k = min(NEIG, n - 1)
    v0 = np.ones(n, dtype=np.complex128)
    vals, vecs = eigsh(lap, k=k, which="SM", v0=v0, tol=1e-8, maxiter=20000)
    order = np.argsort(vals)
    return np.asarray(vals[order], dtype=np.float64), np.asarray(vecs[:, order], dtype=np.complex128)


def _fix_phase(vecs: np.ndarray) -> np.ndarray:
    """Rotate each eigenvector so its largest-magnitude entry is real positive."""
    fixed = np.array(vecs, copy=True)
    for column in range(fixed.shape[1]):
        vector = fixed[:, column]
        idx = int(np.argmax(np.abs(vector)))
        pivot = vector[idx]
        if abs(pivot) <= EPS:
            raise ValueError("an eigenvector is numerically zero")
        fixed[:, column] = vector * (abs(pivot) / pivot)
    return fixed


def magnetic_embedding(graph, *, rank: int = RANK, q: int = FLUX_Q) -> np.ndarray:
    if rank != RANK:
        raise ValueError("the frozen contract requires rank 32")
    lap = magnetic_laplacian(graph, q=q)
    vals, vecs = _dense_eigh(lap) if lap.shape[0] <= 512 else _sparse_eigh(lap)
    vecs = _fix_phase(vecs[:, :min(NEIG, vecs.shape[1])])
    raw = np.concatenate([vecs.real, vecs.imag], axis=1).astype(np.float32)
    if raw.shape[1] < RANK:
        raw = np.pad(raw, ((0, 0), (0, RANK - raw.shape[1])))
    if raw.shape[1] != RANK:
        raise ValueError("the embedding does not have the frozen rank")
    if not np.isfinite(raw).all():
        raise ValueError("magnetic embedding contains non-finite values")
    return np.ascontiguousarray(raw, dtype=np.float32)


def standardize(raw: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = np.asarray(valid, dtype=bool)
    if not valid.any():
        raise ValueError("no valid rows for standardisation")
    mu = raw[valid].mean(axis=0)
    sd = raw[valid].std(axis=0)
    sd = np.where(sd > EPS, sd, 1.0)
    coords = np.zeros_like(raw)
    coords[valid] = (raw[valid] - mu) / sd
    return coords.astype(np.float32), mu.astype(np.float32), sd.astype(np.float32)
