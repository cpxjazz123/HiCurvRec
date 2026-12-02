"""Independent numpy reference for the issue #513 Gyro-Linear distance (test-only)."""
from __future__ import annotations

import numpy as np

CMAX = 0.5
TAU = 0.2
EPS = 1e-4
COMPRESS = 0.8
EPS0 = 1e-5
MU_EPS = 1e-6
TINY = 1e-24


def smooth_a(c: float) -> float:
    return c * c / float(np.sqrt(c * c + EPS * EPS))


def effective_radius(r: float, c: float) -> float:
    a = smooth_a(c)
    return r / float(np.sqrt(1.0 + COMPRESS * a * r * r))


def signed_geodesic(z_bar: np.ndarray, w_unit: np.ndarray, c: float) -> float:
    r = float(np.sqrt(max(float(np.dot(z_bar, z_bar)), TINY)))
    wn = float(np.sqrt(max(float(np.dot(w_unit, w_unit)), TINY)))
    denom = max(r * wn, TINY)
    mu = float(np.dot(z_bar, w_unit)) / denom if r > 1e-12 else 0.0
    mu = min(max(mu, -1.0 + MU_EPS), 1.0 - MU_EPS)
    re = effective_radius(r, c)
    s = float(np.sqrt(max(abs(c), TINY)))
    if c < -EPS0:
        return float(np.arcsinh(np.sinh(s * re) * mu) / s)
    if c > EPS0:
        return float(np.arcsin(np.sin(s * re) * mu) / s)
    return re * mu - (c / 6.0) * re ** 3 * mu * (1.0 - mu * mu)


def gyro_linear(z: np.ndarray, weight: np.ndarray, bias: np.ndarray, curvature: np.ndarray) -> np.ndarray:
    out = np.zeros(weight.shape[0])
    sub = z.shape[0] // 4
    for part in range(4):
        w = weight[:, part * sub:(part + 1) * sub]
        wn = np.sqrt(np.maximum((w * w).sum(axis=-1), TINY))
        w_unit = w / np.maximum(wn, TINY)[:, None]
        z_bar = z[part * sub:(part + 1) * sub] / TAU
        distance = np.asarray([signed_geodesic(z_bar, row, float(curvature[part]))
                               for row in w_unit])
        out += TAU * wn * distance
    return out + bias
