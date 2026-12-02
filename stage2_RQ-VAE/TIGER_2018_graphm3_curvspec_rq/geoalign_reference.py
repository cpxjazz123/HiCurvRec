"""Scalar reference for ``geoalign.geodesic_distance`` (issue #528).

Deliberately slow and branch-explicit: one pair, one part at a time, Python
``math`` in float64.  The tests compare it against the vectorised implementation
so a shape/broadcast or branch-ordering mistake cannot hide.
"""
from __future__ import annotations

import math

PARTS = 4
SUB_DIM = 8
C_MAX = 0.5
C_EPS = 1e-6
BETA = 1.35
EPS = 1e-12


def distance(u: list[float], v: list[float], c: float) -> float:
    ru = math.sqrt(sum(x * x for x in u))
    rv = math.sqrt(sum(x * x for x in v))
    dot = sum(x * y for x, y in zip(u, v))
    cos = max(-1.0, min(1.0, dot / max(ru * rv, EPS)))
    sin2 = max(0.0, min(1.0, 0.5 * (1.0 - cos)))
    e2 = sum((x - y) ** 2 for x, y in zip(u, v))
    w2 = max(0.0, ru * ru * rv * rv - dot * dot)
    if c < -C_EPS:
        s = math.sqrt(-c)
        a, b = s * ru, s * rv
        small = abs(a - b) / 2.0
        big = (a + b) / 2.0
        q = math.sqrt(
            math.exp(-2.0 * (big - small)) * (1.0 - math.exp(-2.0 * small)) ** 2
            + (1.0 - math.exp(-2.0 * a)) * (1.0 - math.exp(-2.0 * b)) * sin2
            + EPS ** 2
        )
        inside = (q + math.sqrt(q * q + 4.0 * math.exp(-2.0 * big))) / 2.0
        return (2.0 / s) * (big + math.log(inside))
    if c > C_EPS:
        s = math.sqrt(c)
        rtu = ru / (1.0 + (s * ru / BETA) ** 4) ** 0.25
        rtv = rv / (1.0 + (s * rv / BETA) ** 4) ** 0.25
        inside = math.sqrt(
            math.sin(0.5 * s * (rtu - rtv)) ** 2
            + math.sin(s * rtu) * math.sin(s * rtv) * sin2
            + EPS ** 2
        )
        return (2.0 / s) * math.asin(min(1.0 - 1e-7, inside))
    return math.sqrt(max(e2 - c * w2 / 3.0, EPS ** 2))


def parts(vector: list[float]) -> list[list[float]]:
    return [vector[index * SUB_DIM:(index + 1) * SUB_DIM] for index in range(PARTS)]


def vector_distance(u: list[float], v: list[float], c: list[float]) -> list[float]:
    return [distance(a, b, float(ck)) for a, b, ck in zip(parts(u), parts(v), c)]
