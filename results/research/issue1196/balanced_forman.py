"""Issue #1196: Balanced Forman bottleneck screening plus three matched groups.

Only the frozen 2018 training split is read for held-out behaviour.  Validation
and test files are never opened.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

STAGE2_TREE = Path(__file__).resolve().parents[3] / "stage2_RQ-VAE" / "TIGER_2018_graphm4_cycleweight_rq"
if str(STAGE2_TREE) not in sys.path:
    sys.path.insert(0, str(STAGE2_TREE))
import graphm4 as GM4  # noqa: E402

BACKFILL_WEIGHT = 0.25
HOLDOUT_MODULUS = 5


def binary_adjacency(adjacency) -> sparse.csr_matrix:
    return GM4.binary_adjacency(adjacency)


def _edge_key(u: int, v: int) -> tuple[int, int]:
    return (int(u), int(v)) if u < v else (int(v), int(u))


def balanced_forman_curvature(adjacency, *, cycle_weights=None) -> dict[tuple[int, int], float]:
    """Balanced Forman curvature for every original undirected edge.

    ``s1`` is the triangle count and ``s2`` the unique 4-cycle count containing
    the edge.  The formula is the standard Balanced Forman edge formula with the
    minimum endpoint degree capped by one.
    """
    a = binary_adjacency(adjacency)
    n = int(a.shape[0])
    if cycle_weights is None:
        cycle_weights = GM4.four_cycle_edge_weights(adjacency)
    cycle_weights = sparse.csr_matrix(cycle_weights)
    degree = np.asarray(a.sum(axis=1)).ravel()
    indptr, indices = a.indptr, a.indices
    neighbours = [set(indices[indptr[u]:indptr[u + 1]].tolist()) for u in range(n)]
    values = {}
    for u, v in zip(*sparse.triu(a, k=1).nonzero()):
        u, v = int(u), int(v)
        du, dv = float(degree[u]), float(degree[v])
        if min(du, dv) <= 1.0:
            values[(u, v)] = 0.0
            continue
        s1 = len(neighbours[u] & neighbours[v])
        s2 = float(cycle_weights[u, v])
        p, q = min(du, dv), max(du, dv)
        values[(u, v)] = (2.0 / du + 2.0 / dv - 2.0
                          + (2.0 / q) * (s1 + s2 - 1.0)
                          + (1.0 / p) * s1)
    return values


def candidate_bottlenecks(curvature: dict[tuple[int, int], float], *,
                          threshold: float = 0.0) -> set[tuple[int, int]]:
    """Original edges with low Balanced Forman curvature (negative by default)."""
    return {edge for edge, value in curvature.items() if value < float(threshold)}


def holdout_transitions(train_path: str | Path, *, modulus: int = HOLDOUT_MODULUS) -> list[tuple[int, int]]:
    """Deterministic train-only held-out next-purchase transitions.

    Every ``modulus``-th row of ``train.parquet`` is held out; the last visible
    history item and the next target form one directed transition.  The file
    name is checked so validation/test interactions cannot enter this function.
    """
    path = Path(train_path)
    if path.name != "train.parquet":
        raise ValueError("only train.parquet may provide held-out transitions")
    frame = pd.read_parquet(path, columns=["history", "target"])
    transitions: list[tuple[int, int]] = []
    for row, (history, target) in enumerate(zip(frame["history"], frame["target"])):
        if row % int(modulus) != 0:
            continue
        if history is None or len(history) == 0:
            continue
        source = int(history[-1])
        destination = int(target)
        if source != destination:
            transitions.append((source, destination))
    return transitions


def behavior_support(transitions) -> dict[tuple[int, int], int]:
    counts: dict[tuple[int, int], int] = {}
    for source, destination in transitions:
        edge = _edge_key(int(source), int(destination))
        counts[edge] = counts.get(edge, 0) + 1
    return counts


def _add_backfill(matrix: sparse.csr_matrix, edges, weight: float) -> sparse.csr_matrix:
    rows, cols, data = [], [], []
    for u, v in edges:
        rows.extend((u, v)); cols.extend((v, u)); data.extend((weight, weight))
    extra = sparse.csr_matrix((data, (rows, cols)), shape=matrix.shape)
    out = (matrix + extra).tocsr()
    out.setdiag(0.0)
    out.eliminate_zeros()
    return out


def _stats(matrix: sparse.csr_matrix, backfill: list[tuple[int, int]], weight: float) -> dict:
    upper = sparse.triu(matrix, k=1)
    return {
        "nodes": int(matrix.shape[0]),
        "edges_undirected": int(upper.nnz),
        "weight_sum": float(upper.sum()),
        "backfill_edges": [[int(u), int(v)] for u, v in backfill],
        "backfill_edge_count": int(len(backfill)),
        "backfill_weight_each": float(weight),
        "backfill_weight_histogram": ({str(float(weight)): int(len(backfill))}
                                      if backfill else {}),
    }


def build_groups_from_support(adjacency, support: dict[tuple[int, int], int], *,
                              curvature: dict[tuple[int, int], float] | None = None,
                              weight: float = BACKFILL_WEIGHT,
                              threshold: float = 0.0) -> dict:
    """Build group 1 (hard), group 2 (behaviour-only), group 3 (curvature+behaviour).

    Groups 2 and 3 always backfill exactly the same number of edges with the same
    constant weight; only the selected edge identities differ.
    """
    hard = GM4.four_cycle_edge_weights(adjacency)
    hard_set = {(int(u), int(v)) for u, v in zip(*sparse.triu(hard, k=1).nonzero())}
    if curvature is None:
        curvature = balanced_forman_curvature(adjacency, cycle_weights=hard)
    original = binary_adjacency(adjacency)
    removed = sorted({_edge_key(int(u), int(v)) for u, v in zip(*sparse.triu(original, k=1).nonzero())
                      if _edge_key(int(u), int(v)) not in hard_set})
    supported = [edge for edge in removed if int(support.get(edge, 0)) > 0]
    low = [edge for edge in supported if curvature.get(edge, 0.0) < float(threshold)]
    k = min(len(supported), len(low))
    behavior_edges = sorted(supported, key=lambda e: (-int(support[e]), e[0], e[1]))[:k]
    curvature_edges = sorted(low, key=lambda e: (float(curvature[e]), -int(support[e]), e[0], e[1]))[:k]
    if k and len(behavior_edges) != len(curvature_edges):
        raise RuntimeError("matched groups disagree on backfill count")
    groups = {
        "group1": (hard.copy(), []),
        "group2": (_add_backfill(hard, behavior_edges, weight), behavior_edges),
        "group3": (_add_backfill(hard, curvature_edges, weight), curvature_edges),
    }
    return {
        "matrices": {name: item[0] for name, item in groups.items()},
        "backfill": {name: item[1] for name, item in groups.items()},
        "stats": {name: _stats(matrix, backfill, weight)
                  for name, (matrix, backfill) in groups.items()},
        "curvature": curvature,
        "removed_edges": removed,
        "supported_removed_edges": supported,
        "matched_backfill_edge_count": int(k),
        "backfill_weight_each": float(weight),
        "holdout_source": "train.parquet",
        "used_validation": False,
        "used_test": False,
    }


def build_groups(adjacency, train_path, *, weight: float = BACKFILL_WEIGHT) -> dict:
    support = behavior_support(holdout_transitions(train_path))
    return build_groups_from_support(adjacency, support, weight=weight)
