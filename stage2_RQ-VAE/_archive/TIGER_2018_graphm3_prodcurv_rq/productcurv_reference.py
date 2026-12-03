"""Independent numpy reference for the issue #509 product-manifold loss.

Different path from the production module: explicit per-row loops in float64
instead of batched torch broadcasting.  Test-only.
"""
from __future__ import annotations

import numpy as np

CMAX = 0.25
RMAX = 2.0
DIM_H = 10
DIM_E = 12
DIM_S = 10
PAIR_OFFSETS = 32
TINY = 1e-24
DELTA_POLE = 1e-4
ZERO_EPS = 1e-6


def _safe_norm(x: np.ndarray) -> np.ndarray:
    if x.ndim == 1:
        return np.array(np.sqrt(max(float(np.dot(x, x)), TINY)))
    return np.sqrt(np.maximum((x * x).sum(axis=-1), TINY))


def radial_compress(u: np.ndarray, rmax: float = RMAX) -> np.ndarray:
    norm = float(_safe_norm(u))
    scale = rmax * np.tanh(norm / rmax) / (norm + ZERO_EPS)
    return scale * u


def _sqrt_abs(c: float) -> float:
    return float(np.sqrt(max(abs(c), 1e-30)))


def _tan_c(radius: float, c: float) -> float:
    s = _sqrt_abs(c)
    if abs(c) < 1e-6:
        return radius + c * radius ** 3 / 3.0
    if c < 0.0:
        return float(np.tanh(s * radius) / s)
    return float(np.tan(min(s * radius, np.pi / 2 - DELTA_POLE)) / s)


def _arctan_c(radius: float, c: float) -> float:
    s = _sqrt_abs(c)
    if abs(c) < 1e-6:
        return radius - c * radius ** 3 / 3.0
    if c < 0.0:
        return float(np.arctanh(min(max(s * radius, -0.999999), 0.999999)) / s)
    return float(np.arctan(s * radius) / s)


def exp0(vector: np.ndarray, c: float) -> np.ndarray:
    v = np.asarray(vector, dtype=np.float64).copy()
    norm = float(_safe_norm(v))
    if c > 0.0:
        limit = (np.pi / 2 - DELTA_POLE) / _sqrt_abs(c)
        if norm > limit:
            v = v * (limit / norm)
            norm = float(_safe_norm(v))
    return (_tan_c(norm, c) / max(norm, 1e-12)) * v


def add_c(x: np.ndarray, y: np.ndarray, c: float) -> np.ndarray:
    xy = float(np.dot(x, y))
    x2 = float(np.dot(x, x))
    y2 = float(np.dot(y, y))
    den = 1.0 - 2.0 * c * xy + c * c * x2 * y2
    if abs(den) < 1e-12:
        den = 1e-12
    num = (1.0 - 2.0 * c * xy - c * y2) * x + (1.0 + c * x2) * y
    return num / den


def dist_c(x: np.ndarray, y: np.ndarray, c: float) -> float:
    return _arctan_c(float(_safe_norm(add_c(-np.asarray(x), np.asarray(y), c))), c)


def pairs(rows: int):
    """Offset-major order, identical to ``productcurv.pair_indices``."""
    left, right = [], []
    for k in range(1, PAIR_OFFSETS + 1):
        for i in range(rows):
            j = (i + k) % rows
            if j != i:
                left.append(i)
                right.append(j)
    return np.asarray(left, dtype=np.int64), np.asarray(right, dtype=np.int64)


def _rms(distance: np.ndarray) -> np.ndarray:
    return distance / np.sqrt(max(float((distance * distance).mean()), TINY))


def log_radial_compress(y: np.ndarray) -> np.ndarray:
    norm = float(_safe_norm(y))
    return (np.log1p(norm) / (norm + ZERO_EPS)) * y


def _huber(diff: np.ndarray, delta: float) -> np.ndarray:
    absolute = np.abs(diff)
    return np.where(absolute <= delta, 0.5 * diff * diff, absolute - 0.5 * delta)


def product_reference_terms(prediction: np.ndarray, target: np.ndarray, valid: np.ndarray,
                            gate: np.ndarray, alpha_h: float, alpha_s: float,
                            delta: float = 1.0) -> tuple[float, float]:
    """Return ``(pointwise_huber, relational_huber)`` in float64."""
    rows = np.asarray(prediction, dtype=np.float64)[valid]
    observed = np.asarray(target, dtype=np.float64)[valid]
    diff = rows - observed
    point = float(_huber(diff, delta).mean())
    left, right = pairs(rows.shape[0])
    c_minus = CMAX / (1.0 + np.exp(-alpha_h))
    c_plus = CMAX / (1.0 + np.exp(-alpha_s))
    p_h = [exp0(radial_compress(row[:DIM_H]), -c_minus) for row in rows]
    p_e = [row[DIM_H:DIM_H + DIM_E] for row in rows]
    p_s = [exp0(radial_compress(row[DIM_H + DIM_E:]), c_plus) for row in rows]
    d_h = _rms(np.asarray([dist_c(p_h[i], p_h[j], -c_minus) for i, j in zip(left, right)]))
    d_e = _rms(np.asarray([float(_safe_norm(p_e[i] - p_e[j])) for i, j in zip(left, right)]))
    d_s = _rms(np.asarray([dist_c(p_s[i], p_s[j], c_plus) for i, j in zip(left, right)]))
    gate = np.asarray(gate, dtype=np.float64)
    d2 = gate[0] * d_h * d_h + gate[1] * d_e * d_e + gate[2] * d_s * d_s
    distance = np.sqrt(np.maximum(d2, 0.0) + TINY)
    compressed = [log_radial_compress(row) for row in observed]
    reference = _rms(np.asarray([float(_safe_norm(compressed[i] - compressed[j]))
                                 for i, j in zip(left, right)]))
    relation = float(_huber(distance - reference, delta).mean())
    return point, relation
