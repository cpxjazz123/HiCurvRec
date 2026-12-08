"""Dense independent reference for the MagneticCurvRQ Laplacian (issue #706)."""
from __future__ import annotations

import numpy as np


def dense_laplacian(w: np.ndarray, *, q: float = 0.25) -> np.ndarray:
    w = np.asarray(w, dtype=np.float64)
    if w.ndim != 2 or w.shape[0] != w.shape[1]:
        raise ValueError("forward graph must be square")
    w = w.copy()
    np.fill_diagonal(w, 0.0)
    a_s = w + w.T
    s = np.sign(w - w.T)
    h = a_s * np.exp(2j * np.pi * q * s)
    return np.diag(a_s.sum(axis=1)) - h


def dense_eigh(w: np.ndarray, *, q: float = 0.25):
    return np.linalg.eigh(dense_laplacian(w, q=q))
