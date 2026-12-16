"""Issue #1121: nonzero-mode curvature heat kernel on a fixed Laplacian.

A is the frozen reciprocal graph.  S is its symmetric normalised adjacency and
L = I - S.  Zero modes (the 235 component indicators) keep weight 1; nonzero
modes are filtered by H_t = exp(-t L) with t = exp(-kappa_mean).  The target
uses the top 64 *nonzero* heat modes (rank 32), so the v49 zero-mode
degeneracy cannot recur.  Zero curvature loads the Phase 1 target bitwise.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from scipy.sparse.csgraph import shortest_path
from scipy.linalg import eigh

import graphcoord as GC
import graphrecip as GR

RANK = 32
SEED = 42
SECOND_ORDER = 0.5
TOPK = 64
PHASE1_REL = ("results", "research", "issue956", "graphrecip_k64_base_coords.npz")
TARGET_REL = ("results", "research", "issue1121", "target", "motif_recip_nonzeroheat_coords.npz")
IDENTITY_REL = ("results", "research", "issue1121", "target", "target_identity.json")
SCHEMA = "genrec.issue1121.nonzeroheat/1"
RULE_ID = "nonzeroheat.v1.curvature_scaled_fixed_laplacian"
EPS = 1e-12
ZERO_TOL = 1e-8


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
    p, q = cost.shape
    if p == 1 and q == 1:
        return float(cost[0, 0])
    n = p * q
    rows = np.repeat(np.arange(p), q)
    cols = np.arange(n)
    row_eq = sparse.coo_matrix((np.ones(n), (rows, cols)), shape=(p, n))
    col_eq = sparse.coo_matrix((np.ones(n), (np.arange(n) % q, cols)), shape=(q, n))
    a_eq = sparse.vstack([row_eq, col_eq], format="csr")
    b_eq = np.concatenate([np.full(p, 1.0 / p), np.full(q, 1.0 / q)])
    result = linprog(np.asarray(cost, dtype=np.float64).ravel(), A_eq=a_eq, b_eq=b_eq,
                     bounds=(0.0, None), method="highs")
    if not result.success:
        raise RuntimeError("exact OT failed: " + str(result.message))
    return float(result.fun)


def edge_curvatures(graph) -> dict:
    a = GR.reciprocal_adjacency(graph).astype(np.float64)
    a.sum_duplicates(); a.data = np.ones_like(a.data); a.setdiag(0.0); a.eliminate_zeros(); a = a.tocsr()
    n = int(a.shape[0]); degree = np.asarray(a.sum(axis=1)).ravel().astype(np.int64)
    valid = degree > 0; vidx = np.flatnonzero(valid)
    if vidx.size == 0:
        raise ValueError("reciprocal graph has no valid node")
    dist = shortest_path(a, unweighted=True, indices=vidx)
    row_of = {int(node): row for row, node in enumerate(vidx)}
    upper = sparse.triu(a, k=1, format="coo")
    edges = np.stack([np.asarray(upper.row), np.asarray(upper.col)], axis=1).astype(np.int64)
    kappa = np.empty(len(edges), dtype=np.float64)
    for idx, (i, j) in enumerate(edges):
        ni = a.indices[a.indptr[i]:a.indptr[i + 1]]
        nj = a.indices[a.indptr[j]:a.indptr[j + 1]]
        support_rows = np.asarray([row_of[int(u)] for u in ni], dtype=np.int64)
        kappa[idx] = 1.0 - _w1_uniform(dist[support_rows][:, nj])
    return {"adjacency": a, "edges": edges, "edge_curvatures": kappa,
            "valid": valid, "degree": degree,
            "mean_abs_edge_curvature": float(np.mean(np.abs(kappa))) if len(kappa) else 0.0}


def symmetric_normalized_laplacian(a: sparse.csr_matrix) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    a = sparse.csr_matrix(a, dtype=np.float64)
    degree = np.asarray(a.sum(axis=1)).ravel().astype(np.float64)
    inv_sqrt = np.zeros_like(degree)
    inv_sqrt[degree > 0] = 1.0 / np.sqrt(degree[degree > 0])
    s = sparse.diags(inv_sqrt) @ a @ sparse.diags(inv_sqrt)
    s = s.tocsr()
    n = int(a.shape[0])
    l = sparse.eye(n, format="csr", dtype=np.float64) - s
    l = l.tocsr(); l.sum_duplicates(); l.sort_indices()
    return l, s, degree.astype(np.int64)


def spectrum(l: sparse.csr_matrix, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the full Laplacian spectrum, heat weights and the zero mask.

    Zero modes are separated explicitly: they retain weight exactly 1 and are
    never selected as the source of the 64 active modes.  Nonzero modes use
    g(lambda) = exp(-t lambda).
    """
    if t <= 0 or not np.isfinite(t):
        raise ValueError("heat time must be positive and finite")
    dense = np.asarray(l.toarray(), dtype=np.float64)
    dense = 0.5 * (dense + dense.T)
    values, vectors = eigh(dense, driver="evr")
    values = np.asarray(values, dtype=np.float64)
    vectors = np.asarray(vectors, dtype=np.float64)
    if not np.isfinite(values).all() or not np.isfinite(vectors).all():
        raise ValueError("Laplacian spectrum is not finite")
    if values.min() < -1e-8:
        raise ValueError("Laplacian has a materially negative eigenvalue")
    zero = np.abs(values) <= ZERO_TOL
    if not zero.any():
        raise ValueError("expected at least one zero mode from disconnected components")
    if np.any(values[~zero] <= 0):
        raise ValueError("nonzero Laplacian eigenvalue is not positive")
    weights = np.ones_like(values)
    weights[~zero] = np.exp(-float(t) * values[~zero])
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("heat weights must be positive and finite")
    # Canonicalise signs for deterministic targets.
    for column in range(vectors.shape[1]):
        pivot = int(np.argmax(np.abs(vectors[:, column])))
        if vectors[pivot, column] < 0:
            vectors[:, column] *= -1.0
    return values, vectors, weights, zero


def build_target(graph, item_ids, *, zero_gate: bool = False) -> tuple[dict, dict]:
    item_ids = np.asarray(item_ids, dtype=np.int64)
    a = GR.reciprocal_adjacency(graph).astype(np.float64)
    a.sum_duplicates(); a.data = np.ones_like(a.data); a.setdiag(0.0); a.eliminate_zeros(); a = a.tocsr()
    if zero_gate:
        path = ROOT.joinpath(*PHASE1_REL)
        with np.load(path, allow_pickle=False) as data:
            arrays = {key: np.asarray(data[key]) for key in data.files}
        identity = {"schema": SCHEMA, "rule_id": RULE_ID, "gate": "zero_curvature_phase1",
                    "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
                    "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256,
                    "valid": int(np.asarray(arrays["valid"]).sum()), "seed": SEED, "rank": RANK,
                    "second_order": SECOND_ORDER, "curvatures": [0.0, 0.0, 0.0, 0.0],
                    "content_digest": str(np.asarray(arrays["content_digest"]).item()),
                    "phase1_target_sha256": _sha256(path)}
        return arrays, identity
    cal = edge_curvatures(graph)
    kappa_mean = float(cal["mean_abs_edge_curvature"])
    if kappa_mean <= EPS:
        return build_target(graph, item_ids, zero_gate=True)
    degree = np.asarray(cal["degree"], dtype=np.int64)
    valid = degree > 0
    # Isolated nodes make L singular; the heat operator is defined on the
    # induced valid subgraph and scattered back to the full row space.
    a_valid = cal["adjacency"][valid][:, valid]
    l, s, _ = symmetric_normalized_laplacian(a_valid)
    t = float(np.exp(-kappa_mean))
    values, vectors, weights, zero = spectrum(l, t)
    nz = np.flatnonzero(~zero)
    nz_order = nz[np.argsort(values[nz])]
    active = nz_order[:TOPK]
    if active.size < TOPK:
        raise ValueError("not enough nonzero heat modes")
    raw_valid = (vectors[:, active] * weights[active][None, :])[:, :RANK].astype(np.float64)
    raw = np.zeros((a.shape[0], RANK), dtype=np.float64)
    raw[valid] = raw_valid
    coords, mu, sd = GC.standardize(raw, valid)
    arrays = {"raw": raw.astype(np.float32), "coords": coords.astype(np.float32),
              "mu": mu.astype(np.float32), "sd": sd.astype(np.float32),
              "valid": valid.astype(np.uint8), "item_ids": item_ids.astype(np.int64)}
    scalars = {"seed": SEED, "rank": RANK, "second_order": SECOND_ORDER,
               "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
               "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256}
    arrays["content_digest"] = np.asarray(GC._digest_arrays(arrays, scalars)); arrays.update(scalars)
    identity = {"schema": SCHEMA, "rule_id": RULE_ID, "gate": "curvature_nonzero_heatkernel",
                "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
                "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256,
                "valid": int(valid.sum()), "seed": SEED, "rank": RANK, "second_order": SECOND_ORDER,
                "edges": int(len(cal["edges"])), "mean_abs_edge_curvature": kappa_mean,
                "heat_time": t, "topk": TOPK, "zero_tol": ZERO_TOL,
                "zero_modes": int(zero.sum()), "nonzero_modes": int((~zero).sum()),
                "selected_nonzero": int(active.size),
                "zero_weight_min": float(weights[zero].min()), "zero_weight_max": float(weights[zero].max()),
                "lambda_zero_max": float(np.abs(values[zero]).max()),
                "lambda_nonzero_min": float(values[~zero].min()), "lambda_nonzero_max": float(values[~zero].max()),
                "weight_nonzero_min": float(weights[~zero].min()), "weight_nonzero_max": float(weights[~zero].max()),
                "content_digest": str(np.asarray(arrays["content_digest"]).item())}
    return arrays, identity


def save_target(arrays: dict, identity: dict, target_path=None, identity_path=None) -> tuple[Path, Path]:
    target = Path(target_path) if target_path is not None else ROOT.joinpath(*TARGET_REL)
    ident = Path(identity_path) if identity_path is not None else ROOT.joinpath(*IDENTITY_REL)
    target.parent.mkdir(parents=True, exist_ok=True); ident.parent.mkdir(parents=True, exist_ok=True)
    GC.save_arrays(target, arrays)
    identity = dict(identity); identity["target_path"] = str(target)
    identity["target_sha256"] = _sha256(target)
    identity["target_digest"] = str(np.asarray(arrays["content_digest"]).item())
    ident.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
    return target, ident


def load_identity(path=None) -> dict:
    path = Path(path) if path is not None else ROOT.joinpath(*IDENTITY_REL)
    identity = json.loads(path.read_text())
    if _sha256(Path(identity["target_path"])) != identity["target_sha256"]:
        raise ValueError("heatkernel target sha mismatch")
    return identity
