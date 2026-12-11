"""Independent v25 reference: pure Python adjacency and rank loops.

This file intentionally does not import the production module, NumPy or SciPy.
It computes the same local/long-range partition with a different data path:
dictionary adjacency, explicit sorting and the scalar kernel.
"""
from __future__ import annotations

import math


def local_pairs(edges, k):
    """Return symmetric mutual-top-k pairs from ``(left, right, weight)`` edges."""
    neighbours = {}
    for left, right, weight in edges:
        neighbours.setdefault(left, []).append((right, float(weight)))
        neighbours.setdefault(right, []).append((left, float(weight)))
    selected = set()
    for node, rows in neighbours.items():
        rows = sorted(rows, key=lambda row: (-row[1], row[0]))[:k]
        selected.update((node, other) for other, _ in rows)
    return {(left, right) for left, right, _ in edges
            if (left, right) in selected and (right, left) in selected}


def weights(edges, curvature, gain, k):
    """Return ``[(left, right, w')]`` for the reference rule."""
    local = local_pairs(edges, k)
    result = []
    for left, right, weight in edges:
        if (left, right) in local:
            factor = 1.0
        else:
            factor = math.exp(gain * math.tanh(curvature[left] * curvature[right]))
        result.append((left, right, float(weight) * factor))
    return result
