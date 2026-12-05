"""Dense independent reference for the magnetic Laplacian (issue #705)."""
from __future__ import annotations

import numpy as np


def dense_laplacian(adjacency: np.ndarray, *, q: int = 1) -> np.ndarray:
    b = np.asarray(adjacency, dtype=np.complex128)
    if b.ndim != 2 or b.shape[0] != b.shape[1]:
        raise ValueError("adjacency must be square")
    b = (np.real(b) != 0).astype(np.float64)
    np.fill_diagonal(b, 0.0)
    out = b.sum(axis=1)
    p = np.zeros_like(b)
    positive = out > 0
    p[positive] = b[positive] / out[positive, None]
    s = 0.25 * (p - p.T)
    a = ((b + b.T) > 0).astype(np.float64)
    np.fill_diagonal(a, 0.0)
    h = a * np.exp(2j * np.pi * q * s)
    return np.diag(a.sum(axis=1)) - h


def dense_eigh(adjacency: np.ndarray, *, q: int = 1):
    return np.linalg.eigh(dense_laplacian(adjacency, q=q))
