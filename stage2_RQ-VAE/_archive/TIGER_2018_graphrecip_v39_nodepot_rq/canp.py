"""Issue #1035 scalar curvature score, trimmed for Issue #1096.

Only the signed per-node scalar is used; no operator, potential, SVD, or
training component from the original CANP implementation remains.
"""
from __future__ import annotations

import numpy as np

BLOCKS = 4
BLOCK_WIDTH = 8
EPS = 1e-12


def block_norms(raw: np.ndarray, block_scales: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw, dtype=np.float64)
    scales = np.asarray(block_scales, dtype=np.float64).reshape(-1)
    if raw.ndim != 2 or raw.shape[1] != BLOCKS * BLOCK_WIDTH:
        raise ValueError("raw must have 4*8 columns")
    if scales.shape != (BLOCKS,) or np.any(scales <= 0):
        raise ValueError("block_scales must be four positive values")
    blocks = raw.reshape(raw.shape[0], BLOCKS, BLOCK_WIDTH)
    return np.linalg.norm(blocks, axis=2) / scales[None, :]


def curvature_direction(curvatures: np.ndarray) -> np.ndarray:
    c = np.asarray(curvatures, dtype=np.float64).reshape(-1)
    if c.shape != (BLOCKS,) or not np.isfinite(c).all():
        raise ValueError("curvatures must be four finite values")
    return c / (float(np.linalg.norm(c)) + EPS)


def curvature_score(raw: np.ndarray, curvatures: np.ndarray,
                    block_scales: np.ndarray) -> np.ndarray:
    return block_norms(raw, block_scales) @ curvature_direction(curvatures)
