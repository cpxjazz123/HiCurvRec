"""Issue #1096: node-curvature-potential edge weights on recip.

The only node scalar is the CANP curvature score from the frozen issue729
calibration (raw diffusion coordinates projected onto the curvature direction).
For an edge (i,j):

    K_ij = exp(-(|c_i| + |c_j|))       # off-diagonal
    W' = W o K; sym/zero-diagonal/max-normalised
    T_on = diffusion_coordinates(W', rank=32, seed=42)

At gate=0 the frozen Phase-1 target is loaded bitwise; no normalization or
post-processing is applied.  No L1 prior, L3 bias, L3 residual, two-hop, token,
usage, trigram, post-hoc, or per-motif branch.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy import sparse

import canp
import geokernel_v36_recip as GK
import graphcoord as GC
import graphrecip as GM3
import k64_coords as K64

SCHEMA = "genrec.issue1096.v39_nodepot/1"
GATE = 1.0


def load_calibration(path=None):
    return GK.load_calibration(path)


def gate_value(g, curvatures) -> float:
    c = np.asarray(curvatures, dtype=np.float64)
    if not np.isfinite(g) or g < 0.0:
        raise ValueError("gate must be finite and non-negative")
    return 0.0 if float(g) == 0.0 or np.all(c == 0.0) else 1.0


def node_curvature(calibration: dict) -> np.ndarray:
    """Signed scalar curvature score from the issue729 calibration."""
    return canp.curvature_score(
        calibration["raw"], calibration["curvatures"], calibration["block_scales"]
    )


def edge_kernel(c: np.ndarray, rows, cols) -> np.ndarray:
    c = np.asarray(c, dtype=np.float64)
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    if c.ndim != 1 or rows.shape != cols.shape:
        raise ValueError("node curvature / edge shape mismatch")
    k = np.exp(-(np.abs(c[rows]) + np.abs(c[cols])))
    diagonal = rows == cols
    k = np.asarray(k, dtype=np.float64)
    k[diagonal] = 0.0
    if not np.isfinite(k).all() or np.any(k[~diagonal] <= 0.0) or np.any(k > 1.0):
        raise ValueError("node-potential kernel must be finite in (0,1] off-diagonal")
    return k


def build_targets(graph, item_ids, calibration: dict, *, phase1_path, g: float = GATE,
                  seed: int = 42, rank: int = 32) -> dict:
    item_ids = np.asarray(item_ids, dtype=np.int64)
    c = node_curvature(calibration)
    gate = gate_value(g, c)
    if gate == 0.0:
        with np.load(phase1_path, allow_pickle=False) as data:
            arrays = {key: np.asarray(data[key]) for key in data.files}
        base = GM3.reciprocal_adjacency(graph)
        base = _sym_zero_diag(base)
        return {
            "schema": SCHEMA, "gate": 0.0, "arrays": arrays,
            "identity": {"schema": SCHEMA, "rule_id": "nodepot.v1.zero_gate",
                         "gate": 0.0, "target_digest": str(arrays["content_digest"])},
            "W": base, "K_min": 1.0, "K_max": 1.0, "W_max": 1.0,
            "node_curvature": c,
        }
    base = GM3.reciprocal_adjacency(graph)
    rows = np.repeat(np.arange(base.shape[0], dtype=np.int64), np.diff(base.indptr))
    cols = np.asarray(base.indices, dtype=np.int64)
    k = edge_kernel(c, rows, cols)
    w = base.copy()
    w.data = np.asarray(w.data, dtype=np.float64) * k
    w = _sym_zero_diag(w)
    peak = float(w.max()) if w.nnz else 0.0
    if peak <= 0.0 or not np.isfinite(peak):
        raise ValueError("empty or non-finite node-potential graph")
    w = w.multiply(1.0 / peak).tocsr()
    arrays, diag = K64.build_arrays(w, item_ids, seed=seed, rank=rank)
    scalars = {"seed": int(seed), "rank": int(rank), "second_order": float(K64.SECOND_ORDER),
               "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
               "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256}
    arrays["content_digest"] = np.asarray(GC._digest_arrays(arrays, scalars))
    arrays.update(scalars)
    identity = {
        "schema": SCHEMA, "rule_id": "nodepot.v1.node_curvature_potential",
        "gate": 1.0, "g": float(g), "kernel_rule": "exp(-(|c_i|+|c_j|))",
        "node_curvature_min": float(c.min()), "node_curvature_max": float(c.max()),
        "K_min": float(k.min()), "K_max": float(k.max()),
        "W_max": 1.0, "W_edges": int(w.nnz), "valid": int(np.asarray(arrays["valid"]).sum()),
        "calibration_path": str(calibration["path"]),
        "calibration_sha256": str(calibration["sha256"]),
        "target_digest": str(arrays["content_digest"]), "zero_diag": diag,
    }
    return {"schema": SCHEMA, "gate": 1.0, "arrays": arrays, "identity": identity,
            "W": w, "K_min": float(k.min()), "K_max": float(k.max()),
            "W_max": 1.0, "node_curvature": c}


def _sym_zero_diag(matrix):
    matrix = sparse.csr_matrix(matrix, dtype=np.float64)
    matrix.setdiag(0.0)
    matrix.eliminate_zeros()
    matrix = ((matrix + matrix.T) * 0.5).tocsr()
    matrix.eliminate_zeros()
    if (matrix - matrix.T).nnz or np.any(matrix.data <= 0.0):
        raise ValueError("invalid node-potential adjacency")
    return matrix


def torch_kernel(ci, cj):
    import torch
    return torch.exp(-(torch.abs(ci) + torch.abs(cj)))


def save_target(arrays, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    GC.save_arrays(path, arrays)
    return path
