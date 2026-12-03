"""Independent numpy reference for the issue #511 Moebius recurrence (test-only).

Scalar loops instead of batched torch broadcasting.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-4
SCALE = 1.2
CMAX = 0.25
PARTS = 4
SUB = 8
DELTA = 1e-4
TINY = 1e-24


def _safe_norm(x: np.ndarray) -> float:
    return float(np.sqrt(max(float(np.dot(x, x)), TINY)))


def compress(v: np.ndarray, c: float) -> np.ndarray:
    a = float(np.sqrt(c * c + EPS * EPS) - EPS)
    return v / float(np.sqrt(1.0 + SCALE * a * float(np.dot(v, v))))


def _sqrt_abs(c: float) -> float:
    return float(np.sqrt(max(abs(c), 1e-30)))


def _tan_c(r: float, c: float) -> float:
    s = _sqrt_abs(c)
    if abs(c) < 1e-6:
        return r + c * r ** 3 / 3.0
    if c < 0.0:
        return float(np.tanh(s * r) / s)
    return float(np.tan(min(s * r, np.pi / 2 - DELTA)) / s)


def _arctan_c(r: float, c: float) -> float:
    s = _sqrt_abs(c)
    if abs(c) < 1e-6:
        return r - c * r ** 3 / 3.0
    if c < 0.0:
        return float(np.arctanh(min(max(s * r, -0.999999), 0.999999)) / s)
    return float(np.arctan(s * r) / s)


def exp0(v: np.ndarray, c: float) -> np.ndarray:
    u = np.asarray(v, dtype=np.float64).copy()
    norm = _safe_norm(u)
    if c > 0.0:
        limit = (np.pi / 2 - DELTA) / _sqrt_abs(c)
        if norm > limit:
            u = u * (limit / norm)
            norm = _safe_norm(u)
    return (_tan_c(norm, c) / max(norm, 1e-12)) * u


def log0(x: np.ndarray, c: float) -> np.ndarray:
    v = np.asarray(x, dtype=np.float64)
    norm = _safe_norm(v)
    return (_arctan_c(norm, c) / max(norm, 1e-12)) * v


def add_c(x: np.ndarray, y: np.ndarray, c: float) -> np.ndarray:
    xy = float(np.dot(x, y))
    x2 = float(np.dot(x, x))
    y2 = float(np.dot(y, y))
    den = 1.0 - 2.0 * c * xy + c * c * x2 * y2
    if abs(den) < 1e-12:
        den = 1e-12
    num = (1.0 - 2.0 * c * xy - c * y2) * x + (1.0 + c * x2) * y
    return num / den


def stack(z: np.ndarray, codes: list[np.ndarray], c: np.ndarray) -> np.ndarray:
    """One 32-dim row with the three supplied code vectors ``e_1..e_3``."""
    zparts = [np.asarray(z[d * SUB:(d + 1) * SUB], dtype=np.float64) for d in range(PARTS)]
    eparts = [[np.asarray(codes[level][d * SUB:(d + 1) * SUB], dtype=np.float64)
               for d in range(PARTS)] for level in range(3)]
    first = [compress(zparts[d], float(c[d])) for d in range(PARTS)]
    points = [exp0(first[d], float(c[d])) for d in range(PARTS)]
    previous = None
    for level in range(3):
        if level == 0:
            u = first
        else:
            u = [log0(add_c(-previous[d], points[d], float(c[d])), float(c[d]))
                 for d in range(PARTS)]
        q = [u[d] + (eparts[level][d] - u[d]) for d in range(PARTS)]
        step = [exp0(compress(q[d], float(c[d])), float(c[d])) for d in range(PARTS)]
        if level == 0:
            previous = step
        else:
            previous = [add_c(previous[d], step[d], float(c[d])) for d in range(PARTS)]
    return np.concatenate([log0(previous[d], float(c[d])) for d in range(PARTS)])
