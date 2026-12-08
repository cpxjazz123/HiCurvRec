"""Independent brute-force reference for the issue #488 motif quantities.

Deliberately different mathematical path from the production module: the
production code forms ``A^2 . A`` with sparse algebra, while this reference
enumerates neighbour sets in Python from an edge list.  Used by the tests only.
"""
from __future__ import annotations


def neighbour_sets(edges, n: int) -> list[set[int]]:
    out = [set() for _ in range(n)]
    for u, v in edges:
        if u == v:
            raise ValueError("self loop")
        out[u].add(v)
        out[v].add(u)
    return out


def triangle_weight(edges, n: int, u: int, v: int) -> int:
    """``|N(u) & N(v)|`` if ``(u, v)`` is an edge, else 0."""
    neighbours = neighbour_sets(edges, n)
    if v not in neighbours[u]:
        return 0
    return len(neighbours[u] & neighbours[v])


def triangle_adjacency(edges, n: int) -> list[list[int]]:
    matrix = [[0] * n for _ in range(n)]
    for u, v in edges:
        weight = triangle_weight(edges, n, u, v)
        matrix[u][v] = weight
        matrix[v][u] = weight
    return matrix


def motif_degree(edges, n: int) -> list[int]:
    matrix = triangle_adjacency(edges, n)
    return [sum(row) for row in matrix]


def triangle_count(edges, n: int) -> int:
    """Explicit enumeration of all 3-cliques, counted once by u < v < w."""
    neighbours = neighbour_sets(edges, n)
    count = 0
    for u in range(n):
        for v in neighbours[u]:
            if v <= u:
                continue
            for w in neighbours[u]:
                if w <= v:
                    continue
                if w in neighbours[v]:
                    count += 1
    return count
