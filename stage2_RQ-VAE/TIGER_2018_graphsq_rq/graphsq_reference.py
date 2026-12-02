"""Independent set-based reference for the issue #485 square clustering.

This file deliberately does not import :mod:`graphsq` and does not use the
production CSR-vectorised path.  It is the small, readable definition used by the
known-answer and mutation tests.
"""
from __future__ import annotations


def c4_reference(neighbours: dict[int, set[int]], node: int) -> float:
    """Lind-Gonzalez-Herrmann C4 for one node from an adjacency set map."""
    ns = set(neighbours.get(int(node), set()))
    ns.discard(int(node))
    degree = len(ns)
    if degree < 2:
        return 0.0
    nodes = sorted(ns)
    numerator = 0.0
    denominator = 0.0
    for i, u in enumerate(nodes):
        for w in nodes[i + 1:]:
            common = (neighbours[u] & neighbours[w]) - {int(node)}
            q = len(common)
            a = 1.0 if w in neighbours[u] else 0.0
            du = len(neighbours[u] - {u})
            dw = len(neighbours[w] - {w})
            numerator += q
            denominator += q + max(du - 1.0 - a - q, 0.0) + max(dw - 1.0 - a - q, 0.0)
    return 0.0 if denominator == 0.0 else numerator / denominator
