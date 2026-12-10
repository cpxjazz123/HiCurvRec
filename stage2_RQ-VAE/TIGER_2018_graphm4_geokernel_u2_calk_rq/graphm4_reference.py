"""Independent brute-force reference for the issue #495 square motif."""
from __future__ import annotations


def neighbour_sets(edges, n: int) -> list[set[int]]:
    out = [set() for _ in range(n)]
    for u, v in edges:
        if u == v:
            raise ValueError("self loop")
        out[u].add(v)
        out[v].add(u)
    return out


def square_motif(edges, n: int, *, topk: int = 50, min_common: int = 2) -> list[list[int]]:
    """``C_uv`` for non-adjacent pairs, top-k per row, symmetrised by max."""
    neighbours = neighbour_sets(edges, n)
    rows: list[dict[int, int]] = [dict() for _ in range(n)]
    for u in range(n):
        for v in range(n):
            if u == v or v in neighbours[u]:
                continue
            count = len(neighbours[u] & neighbours[v])
            if count >= min_common:
                rows[u][v] = count
        if len(rows[u]) > topk:
            keep = sorted(rows[u].items(), key=lambda kv: (-kv[1], kv[0]))[:topk]
            rows[u] = dict(keep)
    matrix = [[0] * n for _ in range(n)]
    for u in range(n):
        for v, count in rows[u].items():
            matrix[u][v] = max(count, rows[v].get(u, 0))
            matrix[v][u] = matrix[u][v]
    return matrix


def motif_degree(edges, n: int) -> list[int]:
    matrix = square_motif(edges, n)
    return [sum(row) for row in matrix]
