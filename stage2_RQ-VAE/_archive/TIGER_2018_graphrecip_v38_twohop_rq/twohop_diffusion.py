"""Issue #1093: curvature-gated two-hop diffusion graph.

W1 = W o K_geo; W2 = sym(W1 @ W1), zero diagonal;
W' = W1 + gamma * gate * W2, sym/zero-diagonal/max-normalised;
T_on = rank-32 diffusion coordinates of W'.

The gate is 1 only for positive gain and non-zero curvatures.  At gate=0 the
Phase-1 target is returned bitwise and the two-hop term is absent.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import sparse

import geokernel_v36_recip as GK
import graphcoord as GC
import graphrecip as GM3
import zero_diag as ZD

GAMMA = 0.5
DEFAULT_GAIN = 0.1


def load_calibration(path=None):
    return GK.load_calibration(path)


def gate_value(gain: float, curvatures) -> float:
    c = np.asarray(curvatures, dtype=np.float64)
    if not np.isfinite(gain) or gain < 0.0:
        raise ValueError("gain must be finite and non-negative")
    return 0.0 if float(gain) == 0.0 or np.all(c == 0.0) else 1.0


def _sym_zero_diag(matrix):
    matrix = sparse.csr_matrix(matrix, dtype=np.float64)
    matrix.setdiag(0.0)
    matrix.eliminate_zeros()
    matrix = ((matrix + matrix.T) * 0.5).tocsr()
    matrix.eliminate_zeros()
    if (matrix - matrix.T).nnz:
        raise ValueError("graph is not symmetric")
    if np.any(matrix.data <= 0.0):
        raise ValueError("graph has non-positive weights")
    return matrix


def build_graphs(graph, calibration: dict, *, gain: float = DEFAULT_GAIN):
    gate = gate_value(gain, calibration["curvatures"])
    base = GM3.reciprocal_adjacency(graph)
    if gate == 0.0:
        w1 = _sym_zero_diag(base)
        empty = sparse.csr_matrix(w1.shape, dtype=np.float64)
        return {
            "gate": 0.0, "W1": w1, "W2": empty, "W": w1,
            "W2_added_edges": 0, "W1_edges": int(w1.nnz),
            "W_edges": int(w1.nnz), "kernel_min": 1.0, "kernel_max": 1.0,
        }
    rows, cols, blocks = GK._edge_block_distances(base, calibration)
    sigmas = tuple(float(np.quantile(blocks[:, k], 0.5)) for k in range(blocks.shape[1]))
    w1, weights = GK.weighted_adjacency(base, blocks, sigmas, calibration["curvatures"], gain)
    w2 = (w1 @ w1).tocsr()
    w2 = _sym_zero_diag(w2)
    w = (w1 + float(GAMMA) * gate * w2).tocsr()
    w = _sym_zero_diag(w)
    peak = float(w.max()) if w.nnz else 0.0
    if peak <= 0.0 or not np.isfinite(peak):
        raise ValueError("empty or non-finite two-hop graph")
    w = w.multiply(1.0 / peak).tocsr()
    w1_keys = set(zip(w1.nonzero()[0].tolist(), w1.nonzero()[1].tolist()))
    w_keys = set(zip(w.nonzero()[0].tolist(), w.nonzero()[1].tolist()))
    added = len(w_keys - w1_keys)
    return {
        "gate": float(gate), "W1": w1, "W2": w2, "W": w,
        "W2_added_edges": int(added), "W1_edges": int(w1.nnz),
        "W_edges": int(w.nnz),
        "kernel_min": float(weights.min()), "kernel_max": float(weights.max()),
    }


def build_target(graph, item_ids, *, calibration: dict, seed: int = 42, rank: int = 32,
                 gain: float = DEFAULT_GAIN):
    item_ids = np.asarray(item_ids, dtype=np.int64)
    gate = gate_value(gain, calibration["curvatures"])
    if gate == 0.0:
        # Never recompute the SVD on the zero-curvature path: load the frozen
        # Phase-1 arrays so g=0 is bitwise, including degenerate SVD signs.
        target_path = GK.ROOT.joinpath(*GK.TARGET_REL)
        with np.load(target_path, allow_pickle=False) as data:
            arrays = {key: np.asarray(data[key]) for key in data.files}
        identity = {
            "schema": "genrec.issue1093.twohop_target/1",
            "rule_id": "twohop_diffusion.curvature_gated.v1.zero_gate",
            "target_path": str(target_path),
            "target_digest": str(arrays["content_digest"]),
            "gain": 0.0, "gamma": float(GAMMA), "gate": 0.0,
        }
        W = _sym_zero_diag(GM3.reciprocal_adjacency(graph))
        return {
            "arrays": arrays, "identity": identity, "gate": 0.0,
            "W1": W, "W2": sparse.csr_matrix(W.shape, dtype=np.float64), "W": W,
            "W2_added_edges": 0, "W1_edges": int(W.nnz), "W_edges": int(W.nnz),
            "kernel_min": 1.0, "kernel_max": 1.0,
        }
    built = build_graphs(graph, calibration, gain=gain)
    arrays, diag = ZD.build_arrays(built["W"], item_ids, seed=seed, rank=rank)
    scalars = {
        "seed": int(seed), "rank": int(rank), "second_order": float(ZD.SECOND_ORDER),
        "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
        "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256,
    }
    arrays["content_digest"] = np.asarray(GC._digest_arrays(arrays, scalars))
    arrays.update(scalars)
    identity = {
        "schema": "genrec.issue1093.twohop_target/1",
        "rule_id": "twohop_diffusion.curvature_gated.v1",
        "calibration_path": str(calibration["path"]),
        "calibration_sha256": str(calibration["sha256"]),
        "gain": float(gain), "gamma": float(GAMMA), "gate": float(built["gate"]),
        "W1_edges": built["W1_edges"], "W2_added_edges": built["W2_added_edges"],
        "W_edges": built["W_edges"], "kernel_min": built["kernel_min"],
        "kernel_max": built["kernel_max"], "valid": int(np.asarray(arrays["valid"]).sum()),
        "seed": int(seed), "rank": int(rank), "zero_diag": diag,
        "target_digest": str(arrays["content_digest"]),
    }
    return {**built, "arrays": arrays, "identity": identity}


def save_target(arrays, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    GC.save_arrays(path, arrays)
    return path
