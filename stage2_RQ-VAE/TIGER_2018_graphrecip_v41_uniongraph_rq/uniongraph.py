"""Issue #1104: directed-edge union graph construction for recip.

B is the binary forward graph.  The union graph is

    A_union = B + B^T

(binary, symmetric, zero diagonal).  T_union is the same k64 diffusion target
builder as Phase 1, applied to A_union; no edge weights, curvature, thresholds
or capacity changes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import sparse

import graphcoord as GC
import graphrecip as GM3
import k64_coords as K64

SCHEMA = "genrec.issue1104.uniongraph/1"


def union_adjacency(graph):
    b = GM3.binary_forward(graph)
    a = (b + b.T).tocsr()
    a.setdiag(0.0)
    a.eliminate_zeros()
    a.data = np.ones_like(a.data)
    a = ((a + a.T) * 0.5).tocsr()
    a.setdiag(0.0)
    a.eliminate_zeros()
    if (a - a.T).nnz or np.any(a.data != 1.0) or np.any(a.diagonal() != 0.0):
        raise ValueError("union adjacency must be binary, symmetric and zero-diagonal")
    return a


def build_target(graph, item_ids, *, seed: int = 42, rank: int = 32):
    a = union_adjacency(graph)
    arrays, diag = K64.build_arrays(a, item_ids, seed=seed, rank=rank)
    identity = {
        "schema": SCHEMA,
        "rule_id": "uniongraph.v1.directed_edge_union",
        "forward_relation": "A_union = B + B^T",
        "edges": int(a.nnz),
        "forward_edges": int(GM3.binary_forward(graph).nnz),
        "reciprocal_edges": int(GM3.reciprocal_adjacency(graph).nnz),
        "seed": int(seed), "rank": int(rank), "svd_k": int(diag.get("svd_k", 0)),
        "valid": int(np.asarray(arrays["valid"]).sum()),
        "target_digest": str(arrays["content_digest"]),
    }
    return arrays, identity


def save_target(arrays, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    GC.save_arrays(path, arrays)
    return path
