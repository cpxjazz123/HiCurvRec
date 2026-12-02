"""Independent dense reference for the issue #471 normalized-cut partition."""
from __future__ import annotations

import numpy as np


def normalized_laplacian_dense(adjacency) -> np.ndarray:
    a = np.asarray(adjacency, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("adjacency must be square")
    if not np.allclose(a, a.T, atol=0.0, rtol=0.0):
        raise ValueError("adjacency must be symmetric")
    degree = a.sum(axis=1)
    inv = np.zeros_like(degree)
    positive = degree > 0
    inv[positive] = 1.0 / np.sqrt(degree[positive])
    return np.eye(len(a), dtype=np.float64) - inv[:, None] * a * inv[None, :]


def fiedler_dense(adjacency) -> np.ndarray:
    values, vectors = np.linalg.eigh(normalized_laplacian_dense(adjacency))
    vector = np.asarray(vectors[:, 1], dtype=np.float64)
    pivot = int(np.argmax(np.abs(vector)))
    return vector if vector[pivot] >= 0 else -vector


def cut_dense(adjacency, side_a, side_b) -> dict:
    a = np.asarray(adjacency, dtype=np.float64)
    a_nodes = np.asarray(side_a, dtype=np.int64)
    b_nodes = np.asarray(side_b, dtype=np.int64)
    cross = float(a[np.ix_(a_nodes, b_nodes)].sum())
    vol_a = float(a[np.ix_(a_nodes, a_nodes)].sum() + cross)
    vol_b = float(a[np.ix_(b_nodes, b_nodes)].sum() + cross)
    ncut = cross / vol_a + cross / vol_b if vol_a > 0 and vol_b > 0 else float("inf")
    return {
        "cross_edges": int(round(cross / 2.0)) if False else int(round(cross)),
        "vol_a": vol_a,
        "vol_b": vol_b,
        "ncut": ncut,
    }
