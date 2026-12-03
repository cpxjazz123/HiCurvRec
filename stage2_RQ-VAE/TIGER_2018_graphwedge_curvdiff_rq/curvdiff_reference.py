"""Independent NumPy reference for the issue #545 manifold distances.

The production path composes Möbius additions; this reference never does.  It
uses only the radial distance of each point and the angle between them (the
hyperbolic/spherical law of cosines), and it never imports ``curvdiff``.
"""
from __future__ import annotations

import math

import numpy as np

BETA = 0.70
EPS = 1e-5


def exp_map(v, c):
    """Radial exponential map, matching the contract for one block."""
    v = np.asarray(v, dtype=np.float64)
    r = np.linalg.norm(v, axis=-1, keepdims=True)
    safe = np.maximum(r, 1e-300)
    if c > EPS:
        s = math.sqrt(c)
        r_eff = r / (1.0 + (s * r / BETA) ** 4) ** 0.25
        factor = np.tan(s * r_eff) / (s * safe)
    elif c < -EPS:
        s = math.sqrt(-c)
        factor = np.tanh(s * r) / (s * safe)
    else:
        factor = 1.0 + c * r * r / 3.0
    return np.where(r > 0, factor, 1.0) * v


def _cos_angle(p, q):
    rp = np.linalg.norm(p, axis=-1)
    rq = np.linalg.norm(q, axis=-1)
    dot = (p * q).sum(-1)
    denom = rp * rq
    out = np.ones_like(dot)
    good = denom > 0
    out[good] = np.clip(dot[good] / denom[good], -1.0, 1.0)
    return out


def distance(p, q, c):
    """Geodesic distance between points ``p,q`` by the law of cosines."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if abs(float(c)) <= EPS:
        return np.linalg.norm(p - q, axis=-1)
    rp = np.linalg.norm(p, axis=-1)
    rq = np.linalg.norm(q, axis=-1)
    cos_theta = _cos_angle(p, q)
    if c < -EPS:
        radius = 1.0 / math.sqrt(-c)
        a = np.arctanh(np.clip(rp / radius, None, 1.0 - 1e-15))
        b = np.arctanh(np.clip(rq / radius, None, 1.0 - 1e-15))
        cosh = np.cosh(2.0 * a) * np.cosh(2.0 * b) - np.sinh(2.0 * a) * np.sinh(2.0 * b) * cos_theta
        return 0.5 * radius * np.arccosh(np.maximum(cosh, 1.0))
    radius = 1.0 / math.sqrt(c)
    a = np.arctan(rp / radius)
    b = np.arctan(rq / radius)
    cosang = (np.cos(2.0 * a) * np.cos(2.0 * b)
              + np.sin(2.0 * a) * np.sin(2.0 * b) * cos_theta)
    return 0.5 * radius * np.arccos(np.clip(cosang, -1.0, 1.0))


def block_distance(yu, yv, c, scale):
    """Distance after the block RMS normalization."""
    pu = exp_map(np.asarray(yu) / scale, c)
    pv = exp_map(np.asarray(yv) / scale, c)
    return distance(pu, pv, c)


def manifold_distance(yu, yv, curvatures, scales):
    """Total product-manifold distance for ``(P, 32)`` blocks."""
    yu = np.asarray(yu, dtype=np.float64)
    yv = np.asarray(yv, dtype=np.float64)
    total = np.zeros(len(yu), dtype=np.float64)
    for k in range(4):
        sl = slice(k * 8, (k + 1) * 8)
        total += block_distance(yu[:, sl], yv[:, sl], float(curvatures[k]), float(scales[k])) ** 2
    return np.sqrt(total + 1e-12)
