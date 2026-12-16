"""Issue #1114: node-level curvature-adaptive diffusion time.

The reciprocal graph A is never changed.  Ollivier-Ricci edge curvatures define
a node curvature, which sets a lazy random-walk row.  The resulting operator is
symmetrised and passed to the frozen k64 diffusion target builder.

All-zero curvature is a direct Phase 1 target gate (bitwise identity).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from scipy.sparse.csgraph import shortest_path

import graphcoord as GC
import graphrecip as GR
import k64_coords as K64

RANK = 32
SEED = 42
SECOND_ORDER = 0.5
PHASE1_REL = ("results", "research", "issue956", "graphrecip_k64_base_coords.npz")
TARGET_REL = ("results", "research", "issue1114", "target", "motif_recip_curvtime_coords.npz")
IDENTITY_REL = ("results", "research", "issue1114", "target", "target_identity.json")
SCHEMA = "genrec.issue1114.curvtime/1"
RULE_ID = "curvtime.v1.node_lazy_diffusion"
EPS = 1e-12


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "stage2_RQ-VAE").is_dir() and (candidate / "results").is_dir():
            return candidate
    raise FileNotFoundError("repo root not found")


ROOT = _repo_root()


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _w1_uniform(cost: np.ndarray) -> float:
    """Exact W1 between uniform distributions over the two supports."""
    p, q = cost.shape
    if p == 1 and q == 1:
        return float(cost[0, 0])
    n = p * q
    rows = np.repeat(np.arange(p), q)
    cols = np.arange(n)
    row_eq = sparse.coo_matrix((np.ones(n), (rows, cols)), shape=(p, n))
    col_rows = np.arange(n) % q
    col_eq = sparse.coo_matrix((np.ones(n), (col_rows, cols)), shape=(q, n))
    a_eq = sparse.vstack([row_eq, col_eq], format="csr")
    b_eq = np.concatenate([np.full(p, 1.0 / p), np.full(q, 1.0 / q)])
    result = linprog(
        np.asarray(cost, dtype=np.float64).ravel(),
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=(0.0, None),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"exact OT failed: {result.message}")
    return float(result.fun)


def edge_curvatures(graph, *, edge_chunk: int = 4096) -> dict:
    """Exact Ollivier-Ricci curvatures for the reciprocal binary graph."""
    a = GR.reciprocal_adjacency(graph).astype(np.float64)
    a.sum_duplicates()
    a.data = np.ones_like(a.data)
    a.setdiag(0.0)
    a.eliminate_zeros()
    a = a.tocsr()
    n = int(a.shape[0])
    degree = np.asarray(a.sum(axis=1)).ravel().astype(np.int64)
    valid = degree > 0
    vidx = np.flatnonzero(valid)
    if vidx.size == 0:
        raise ValueError("reciprocal graph has no valid node")
    # Distances only from valid rows; all neighbours of a valid node are valid.
    dist = shortest_path(a, unweighted=True, indices=vidx)
    row_of = {int(node): row for row, node in enumerate(vidx)}
    upper = sparse.triu(a, k=1, format="coo")
    edges = np.stack([np.asarray(upper.row), np.asarray(upper.col)], axis=1).astype(np.int64)
    kappa = np.empty(len(edges), dtype=np.float64)
    for pos in range(0, len(edges), int(edge_chunk)):
        block = edges[pos:pos + int(edge_chunk)]
        for off, (i, j) in enumerate(block):
            ni = a.indices[a.indptr[i]:a.indptr[i + 1]]
            nj = a.indices[a.indptr[j]:a.indptr[j + 1]]
            support_rows = np.asarray([row_of[int(u)] for u in ni], dtype=np.int64)
            cost = dist[support_rows][:, nj]
            kappa[pos + off] = 1.0 - _w1_uniform(np.asarray(cost, dtype=np.float64))
    node_sum = np.zeros(n, dtype=np.float64)
    node_count = np.zeros(n, dtype=np.int64)
    np.add.at(node_sum, edges[:, 0], kappa)
    np.add.at(node_sum, edges[:, 1], kappa)
    np.add.at(node_count, edges[:, 0], 1)
    np.add.at(node_count, edges[:, 1], 1)
    node_curv = np.zeros(n, dtype=np.float64)
    node_curv[valid] = node_sum[valid] / np.maximum(node_count[valid], 1)
    return {
        "adjacency": a,
        "edges": edges,
        "edge_curvatures": kappa,
        "node_curvatures": node_curv,
        "degree": degree,
        "valid": valid,
        "mean_abs_edge_curvature": float(np.mean(np.abs(kappa))) if len(kappa) else 0.0,
        "distance_shape": list(dist.shape),
    }


def lazy_operator(a: sparse.csr_matrix, node_curvatures: np.ndarray, mean_abs: float) -> dict:
    """Row-stochastic lazy operator, then symmetric zero-diagonal diffusion input."""
    a = sparse.csr_matrix(a, dtype=np.float64)
    n = int(a.shape[0])
    degree = np.asarray(a.sum(axis=1)).ravel()
    inv = np.zeros(n, dtype=np.float64)
    inv[degree > 0] = 1.0 / degree[degree > 0]
    p = sparse.diags(inv) @ a
    alpha = np.ones(n, dtype=np.float64)
    if mean_abs > EPS:
        r = np.zeros(n, dtype=np.float64)
        r[degree > 0] = node_curvatures[degree > 0] / mean_abs
        alpha[degree > 0] = np.exp(-np.abs(r[degree > 0]))
    pk = sparse.diags(alpha) @ p + sparse.diags(1.0 - alpha)
    ak = 0.5 * (pk + pk.transpose())
    ak.setdiag(0.0)
    ak.eliminate_zeros()
    ak.sort_indices()
    if (ak - ak.transpose()).nnz != 0:
        raise ValueError("curvature operator is not symmetric")
    if np.any(ak.diagonal() != 0.0):
        raise ValueError("curvature operator has a nonzero diagonal")
    return {"P_kappa": pk.tocsr(), "A_kappa": ak.tocsr(), "alpha": alpha}


def build_target(graph, item_ids, *, kappa_edge: np.ndarray | None = None,
                 zero_gate: bool = False) -> tuple[dict, dict]:
    item_ids = np.asarray(item_ids, dtype=np.int64)
    a = GR.reciprocal_adjacency(graph).astype(np.float64)
    a.sum_duplicates()
    a.data = np.ones_like(a.data)
    a.setdiag(0.0)
    a.eliminate_zeros()
    a = a.tocsr()
    if zero_gate:
        path = ROOT.joinpath(*PHASE1_REL)
        with np.load(path, allow_pickle=False) as data:
            arrays = {key: np.asarray(data[key]) for key in data.files}
        identity = {
            "schema": SCHEMA,
            "rule_id": RULE_ID,
            "gate": "zero_curvature_phase1",
            "graph_sha256": GC.GRAPH_SHA256,
            "train_sha256": GC.TRAIN_SHA256,
            "items_sha256": GC.ITEMS_SHA256,
            "metadata_sha256": GC.METADATA_SHA256,
            "valid": int(np.asarray(arrays["valid"]).sum()),
            "seed": SEED,
            "rank": RANK,
            "second_order": SECOND_ORDER,
            "curvatures": [0.0, 0.0, 0.0, 0.0],
            "content_digest": str(np.asarray(arrays["content_digest"]).item()),
            "phase1_target_sha256": _sha256(path),
        }
        return arrays, identity
    if kappa_edge is not None:
        edge = np.asarray(kappa_edge, dtype=np.float64)
        # Build the same edge ordering as edge_curvatures.
        upper = sparse.triu(a, k=1, format="coo")
        edges = np.stack([np.asarray(upper.row), np.asarray(upper.col)], axis=1).astype(np.int64)
        if edge.shape != (len(edges),):
            raise ValueError("kappa_edge shape does not match reciprocal upper edges")
        node_sum = np.zeros(a.shape[0], dtype=np.float64)
        node_count = np.zeros(a.shape[0], dtype=np.int64)
        np.add.at(node_sum, edges[:, 0], edge)
        np.add.at(node_sum, edges[:, 1], edge)
        np.add.at(node_count, edges[:, 0], 1)
        np.add.at(node_count, edges[:, 1], 1)
        valid = node_count > 0
        node_curv = np.zeros(a.shape[0], dtype=np.float64)
        node_curv[valid] = node_sum[valid] / np.maximum(node_count[valid], 1)
        mean_abs = float(np.mean(np.abs(edge))) if len(edge) else 0.0
    else:
        cal = edge_curvatures(graph)
        edges = cal["edges"]
        edge = cal["edge_curvatures"]
        node_curv = cal["node_curvatures"]
        mean_abs = cal["mean_abs_edge_curvature"]
        valid = cal["valid"]
    if mean_abs <= EPS or float(np.max(np.abs(edge))) == 0.0:
        arrays, identity = build_target(graph, item_ids, zero_gate=True)
        identity = dict(identity)
        identity["gate"] = "zero_curvature_phase1"
        return arrays, identity
    op = lazy_operator(a, node_curv, mean_abs)
    arrays, diagnostics = K64.build_arrays(op["A_kappa"], item_ids, seed=SEED, rank=RANK)
    arrays = dict(arrays)
    arrays["curvatures"] = np.asarray(node_curv, dtype=np.float32)
    arrays["alpha"] = np.asarray(op["alpha"], dtype=np.float32)
    arrays["edge_curvatures"] = np.asarray(edge, dtype=np.float32)
    identity = {
        "schema": SCHEMA,
        "rule_id": RULE_ID,
        "gate": "curvature_lazy_operator",
        "graph_sha256": GC.GRAPH_SHA256,
        "train_sha256": GC.TRAIN_SHA256,
        "items_sha256": GC.ITEMS_SHA256,
        "metadata_sha256": GC.METADATA_SHA256,
        "valid": int(np.asarray(arrays["valid"]).sum()),
        "seed": SEED,
        "rank": RANK,
        "second_order": SECOND_ORDER,
        "edges": int(len(edge)),
        "mean_abs_edge_curvature": float(mean_abs),
        "alpha_min": float(np.min(op["alpha"][valid])) if valid.any() else 1.0,
        "alpha_max": float(np.max(op["alpha"][valid])) if valid.any() else 1.0,
        "curvatures": np.asarray(node_curv, dtype=np.float64).round(8).tolist(),
        "content_digest": str(np.asarray(arrays["content_digest"]).item()),
        "diagnostics": diagnostics,
    }
    return arrays, identity


def save_target(arrays: dict, identity: dict, target_path=None, identity_path=None) -> tuple[Path, Path]:
    target = Path(target_path) if target_path is not None else ROOT.joinpath(*TARGET_REL)
    ident = Path(identity_path) if identity_path is not None else ROOT.joinpath(*IDENTITY_REL)
    target.parent.mkdir(parents=True, exist_ok=True); ident.parent.mkdir(parents=True, exist_ok=True)
    GC.save_arrays(target, arrays)
    identity = dict(identity)
    identity["target_path"] = str(target)
    identity["target_sha256"] = _sha256(target)
    identity["target_digest"] = str(np.asarray(arrays["content_digest"]).item())
    ident.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
    return target, ident


def load_identity(path=None) -> dict:
    path = Path(path) if path is not None else ROOT.joinpath(*IDENTITY_REL)
    identity = json.loads(path.read_text())
    if _sha256(Path(identity["target_path"])) != identity["target_sha256"]:
        raise ValueError("curvtime target sha mismatch")
    return identity
