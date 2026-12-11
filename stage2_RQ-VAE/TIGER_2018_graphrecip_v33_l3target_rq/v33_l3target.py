"""Issue #1075: L3-only curvature target residual.

The Phase-1 target arrays stay bitwise frozen.  A pure graph curvature scalar
(mean Forman-Ricci over incident edges) builds a symmetric, zero-diagonal
32x32 operator in the target space; multiplying it by the Phase-1 coordinates
gives a per-item 32-d residual used **only by a separate L3 codebook target**.
The existing cumulative graph-coordinate loss (L1/L2) keeps the frozen target.

`gain=0` returns zero residual and the exact Phase-1 digest.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import scipy.sparse as sparse

SCHEMA = "genrec.issue1075.v33_l3target/1"
RULE_ID = "target.v33.forman_curvature_l3_residual"
DEFAULT_GAIN = 0.1


def forman_node_curvature(adjacency) -> np.ndarray:
    """Mean Forman-Ricci curvature over incident unweighted edges."""
    a = adjacency.tocsr() if sparse.issparse(adjacency) else sparse.csr_matrix(np.asarray(adjacency))
    a = a.astype(np.float64)
    if a.shape[0] != a.shape[1]:
        raise ValueError("adjacency must be square")
    if (a - a.T).nnz != 0:
        raise ValueError("adjacency must be symmetric")
    degree = np.asarray(a.sum(axis=1)).ravel()
    coo = a.tocoo()
    if coo.nnz == 0:
        return np.zeros(a.shape[0], dtype=np.float64)
    edge_curvature = 2.0 - degree[coo.row] - degree[coo.col]
    sums = np.bincount(coo.row, weights=edge_curvature, minlength=a.shape[0])
    counts = np.bincount(coo.row, minlength=a.shape[0])
    node = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    # Standardise once; this is a fixed graph-only transform.
    std = float(node.std())
    if std > 0:
        node = (node - float(node.mean())) / std
    return np.clip(node, -3.0, 3.0)


def build_residual(coords, valid, adjacency, *, gain: float = DEFAULT_GAIN) -> dict:
    """Return the ON target pair: frozen Phase-1 arrays + an L3 residual."""
    if gain < 0:
        raise ValueError("gain must be non-negative")
    X = np.asarray(coords, dtype=np.float64)
    mask = np.asarray(valid, dtype=bool)
    if X.ndim != 2 or X.shape[1] != 32:
        raise ValueError("Phase-1 coords must be [items, 32]")
    if mask.shape != (X.shape[0],):
        raise ValueError("valid mask shape mismatch")
    curvature = forman_node_curvature(adjacency)
    residual = np.zeros_like(X, dtype=np.float64)
    matrix = np.zeros((32, 32), dtype=np.float64)
    if gain > 0.0 and mask.any():
        rows = X[mask]
        weights = curvature[mask]
        centered = rows - rows.mean(axis=0, keepdims=True)
        matrix = (centered.T * weights) @ centered / float(mask.sum())
        matrix = 0.5 * (matrix + matrix.T)
        np.fill_diagonal(matrix, 0.0)
        scale = float(np.abs(matrix).max())
        if scale > 0:
            matrix /= scale
        residual[mask] = gain * (X[mask] @ matrix.T)
        peak = float(np.abs(residual[mask]).max())
        if peak > 1.0:
            residual /= peak
    # Combined identity: residual + frozen target digest; gain=0 reproduces Phase 1.
    frozen_digest = hashlib.sha256(np.ascontiguousarray(X).tobytes()).hexdigest()
    combined = hashlib.sha256(
        frozen_digest.encode() + hashlib.sha256(np.ascontiguousarray(residual).tobytes()).digest()
    ).hexdigest() if gain > 0.0 else frozen_digest
    return {
        "schema": SCHEMA, "rule_id": RULE_ID, "gain": float(gain),
        "items": int(X.shape[0]), "valid": int(mask.sum()),
        "frozen_digest": frozen_digest, "target_digest": combined,
        "l1_l2_bitwise_phase1": True,
        "curvature": curvature.astype(np.float32),
        "residual": residual.astype(np.float32),
        "residual_matrix": matrix.astype(np.float32),
        "residual_norm": float(np.linalg.norm(residual)),
        "residual_max_abs": float(np.abs(residual).max()) if residual.size else 0.0,
        "matrix_symmetric": bool(np.allclose(matrix, matrix.T, atol=1e-12)),
        "matrix_zero_diagonal": bool(np.allclose(np.diag(matrix), 0.0, atol=1e-12)),
        "matrix_max_abs": float(np.abs(matrix).max()) if matrix.size else 0.0,
        "matrix_rank": int(np.linalg.matrix_rank(matrix)),
        "matrix_eigen_min": float(np.linalg.eigvalsh(matrix).min()) if matrix.size else 0.0,
        "matrix_eigen_max": float(np.linalg.eigvalsh(matrix).max()) if matrix.size else 0.0,
    }


def l3_target_loss(predicted, target, valid, *, strength: float = 1.0):
    """MSE on valid items; no gradient path to L1/L2 (target is a constant)."""
    import torch

    mask = valid.to(dtype=torch.bool)
    if mask.sum() == 0:
        return predicted.sum() * 0.0
    return float(strength) * torch.nn.functional.mse_loss(predicted[mask], target[mask])
