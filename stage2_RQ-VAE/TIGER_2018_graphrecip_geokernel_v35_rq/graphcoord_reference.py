"""Independent dense NumPy reference for issue #378.

This module deliberately imports neither the production ``graphcoord`` module nor
PyTorch.  It computes the same mathematical objects by a different path: dense
matrix products and a full dense SVD, versus the production sparse CSR / truncated
ARPACK SVD.  It is used only by small-graph and tiny-matrix tests.
"""
from __future__ import annotations

import numpy as np


def diffusion_dense(adjacency: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(S, G)`` for a dense symmetric count adjacency."""
    a = np.asarray(adjacency, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("adjacency must be square")
    if not np.allclose(a, a.T, atol=0.0, rtol=0.0):
        raise ValueError("adjacency must be symmetric")
    degree = a.sum(axis=1)
    inv = np.zeros_like(degree)
    positive = degree > 0
    inv[positive] = 1.0 / np.sqrt(degree[positive])
    s = (inv[:, None] * a) * inv[None, :]
    g = s + 0.5 * (s @ s)
    np.fill_diagonal(g, 0.0)
    return s, g


def svd_dense(g: np.ndarray, rank: int) -> np.ndarray:
    """Full dense SVD, first ``rank`` left singular vectors scaled by Sigma."""
    g = np.asarray(g, dtype=np.float64)
    u, s, _ = np.linalg.svd(g, full_matrices=False)
    keep = min(int(rank), u.shape[1])
    return u[:, :keep] * s[:keep]


def standardize_dense(raw: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Column-centre/standardise the valid rows; isolated rows become zero."""
    raw = np.asarray(raw, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if valid.sum() == 0:
        raise ValueError("no valid rows to standardise")
    mu = raw[valid].mean(axis=0)
    sd = raw[valid].std(axis=0, ddof=0)
    if np.any(sd <= 0):
        raise ValueError("a coordinate column has zero standard deviation")
    out = np.zeros_like(raw)
    out[valid] = (raw[valid] - mu) / sd
    return out, mu, sd


def huber_dense(diff: np.ndarray, delta: float = 1.0) -> np.ndarray:
    """Elementwise Huber loss, the formula frozen in the contract."""
    diff = np.asarray(diff, dtype=np.float64)
    absolute = np.abs(diff)
    return np.where(absolute <= delta, 0.5 * diff * diff, absolute - 0.5 * delta)


def projector(u: np.ndarray) -> np.ndarray:
    """Orthogonal projector of the columns of ``u`` (basis/sign invariant)."""
    u = np.asarray(u, dtype=np.float64)
    return u @ u.T
