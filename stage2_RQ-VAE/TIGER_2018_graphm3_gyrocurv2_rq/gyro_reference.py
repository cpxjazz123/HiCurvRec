"""Independent numpy reference for the issue #517 Gyro-Linear distance (test-only)."""
from __future__ import annotations

import numpy as np

CMAX = 0.5
TAU = 0.2
EPS0 = 1e-5
MU_EPS = 1e-6
BETA = 1.35
TINY = 1e-24
SPLIT_U = 15.0


def spherical_radius(radius: float, s: float) -> float:
    return radius / (1.0 + (s * radius / BETA) ** 4) ** 0.25


def signed_geodesic(z_bar: np.ndarray, w_unit: np.ndarray, c: float) -> float:
    r = float(np.sqrt(max(float(np.dot(z_bar, z_bar)), TINY)))
    wn = float(np.sqrt(max(float(np.dot(w_unit, w_unit)), TINY)))
    mu = float(np.dot(z_bar, w_unit)) / max(r * wn, TINY) if r > 1e-12 else 0.0
    mu = min(max(mu, -1.0 + MU_EPS), 1.0 - MU_EPS)
    s = float(np.sqrt(max(abs(c), TINY)))
    u = s * r
    if c < -EPS0:
        if u <= SPLIT_U:
            return float(np.arcsinh(np.sinh(u) * mu) / s)
        t = float(np.exp(-2.0 * u))
        root = float(np.sqrt(mu * mu * (1 - t) ** 2 + 4 * t))
        return float(np.sign(mu) * (u + np.log((abs(mu) * (1 - t) + root) / 2.0)) / s)
    if c > EPS0:
        re = spherical_radius(r, s)
        return float(np.arcsin(np.sin(s * re) * mu) / s)
    return r * mu - (c / 6.0) * r ** 3 * mu * (1.0 - mu * mu)


def gyro_linear(z: np.ndarray, weight: np.ndarray, bias: np.ndarray,
                curvature: np.ndarray) -> np.ndarray:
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
