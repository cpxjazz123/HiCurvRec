"""Issue #1118: signed per-mode curvature spectral filtering.

The reciprocal graph A and G = S + 0.5 S^2 stay fixed.  Exact Ollivier-Ricci
edge curvatures are averaged per singular mode using |U_ik U_jk| weights; the
mode gain is exp(-kappa_k / mean|kappa|).  All-zero curvature loads Phase 1.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from scipy.sparse.csgraph import shortest_path
from scipy.sparse.linalg import svds

import graphcoord as GC
import graphrecip as GR
import k64_coords as K64
import zero_diag as ZD

RANK = 32
SEED = 42
SECOND_ORDER = 0.5
DEGENERATE_RTOL = 0.01
PHASE1_REL = ("results", "research", "issue956", "graphrecip_k64_base_coords.npz")
TARGET_REL = ("results", "research", "issue1118", "target", "motif_recip_modesigned_coords.npz")
IDENTITY_REL = ("results", "research", "issue1118", "target", "target_identity.json")
SCHEMA = "genrec.issue1118.modesigned/1"
RULE_ID = "modesigned.v1.signed_per_mode_spectral_filter"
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
            "valid": valid, "mean_abs_edge_curvature": float(np.mean(np.abs(kappa))) if len(kappa) else 0.0}


def mode_curvatures(u: np.ndarray, edges: np.ndarray, edge_kappa: np.ndarray) -> np.ndarray:
    """Signed curvature per singular mode, |U_i U_j| weighted over edges."""
    u = np.asarray(u, dtype=np.float64); edges = np.asarray(edges, dtype=np.int64); edge_kappa = np.asarray(edge_kappa, dtype=np.float64)
    if edges.ndim != 2 or edges.shape[1] != 2 or edge_kappa.shape != (len(edges),):
        raise ValueError("edge arrays do not agree")
    if edges.size and (edges.min() < 0 or edges.max() >= u.shape[0]):
        raise ValueError("edge endpoint outside U rows")
    w = np.abs(u[edges[:, 0], :] * u[edges[:, 1], :])
    denom = w.sum(axis=0)
    numer = w.T @ edge_kappa
    out = np.zeros(u.shape[1], dtype=np.float64)
    good = denom > EPS
    out[good] = numer[good] / denom[good]
    return out


def mode_gain(kappa_k: np.ndarray, kappa_mean: float) -> np.ndarray:
    if not np.isfinite(kappa_k).all() or kappa_mean <= EPS:
        raise ValueError("mode curvature or mean is invalid")
    g = np.exp(-np.asarray(kappa_k, dtype=np.float64) / float(kappa_mean))
    if not np.isfinite(g).all() or np.any(g <= 0):
        raise ValueError("mode gain must be finite and positive")
    return g


def _svd_parts(matrix, rank: int = RANK, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    dense_or_sparse = matrix if sparse.issparse(matrix) else sparse.csr_matrix(np.asarray(matrix))
    n = dense_or_sparse.shape[0]
    if dense_or_sparse.shape[0] != dense_or_sparse.shape[1]:
        raise ValueError("SVD input must be square")
    k = min(n - 1, max(int(rank) + 8, 2 * int(rank)))
    rng = np.random.default_rng(int(seed)); v0 = rng.standard_normal(n)
    u, s, _ = svds(dense_or_sparse.astype(np.float64), k=k, which="LM", v0=v0, return_singular_vectors="u")
    order = np.argsort(s)[::-1]; u = u[:, order]; s = s[order]
    groups = []; begin = 0
    for index in range(1, len(s)):
        if s[index - 1] - s[index] <= DEGENERATE_RTOL * max(s[index - 1], 1e-12):
            continue
        groups.append((begin, index)); begin = index
    groups.append((begin, len(s)))
    index = np.arange(n, dtype=np.float64)
    projection = 1.0 + 0.5 * np.sin(2.0 * np.pi * index / max(n, 1))
    for lo, hi in groups:
        block = u[:, lo:hi]
        if hi - lo > 1:
            gram = block.T @ (projection[:, None] * block); gram = 0.5 * (gram + gram.T)
            values, vectors = np.linalg.eigh(gram); block = block @ vectors[:, np.argsort(values)[::-1]]
        for column in range(block.shape[1]):
            pivot = int(np.argmax(np.abs(block[:, column])))
            if block[pivot, column] < 0.0:
                block[:, column] *= -1.0
        u[:, lo:hi] = block
    return u, s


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
    _, gmat, degree = ZD.zero_diag_diffusion_matrix(a)
    valid = degree > 0
    u, s = _svd_parts(gmat, rank=RANK, seed=SEED)
    kappa_k = mode_curvatures(u, cal["edges"], cal["edge_curvatures"])
    gamma = mode_gain(kappa_k, kappa_mean)
    raw = (u * (s * gamma)[None, :])[:, :RANK].astype(np.float64)
    coords, mu, sd = GC.standardize(raw, valid)
    arrays = {"raw": raw.astype(np.float32), "coords": coords.astype(np.float32),
              "mu": mu.astype(np.float32), "sd": sd.astype(np.float32),
              "valid": valid.astype(np.uint8), "item_ids": item_ids.astype(np.int64)}
    scalars = {"seed": SEED, "rank": RANK, "second_order": SECOND_ORDER,
               "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
               "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256}
    arrays["content_digest"] = np.asarray(GC._digest_arrays(arrays, scalars)); arrays.update(scalars)
    identity = {"schema": SCHEMA, "rule_id": RULE_ID, "gate": "signed_per_mode_spectral_filter",
                "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
                "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256,
                "valid": int(valid.sum()), "seed": SEED, "rank": RANK, "second_order": SECOND_ORDER,
                "edges": int(len(cal["edges"])), "mean_abs_edge_curvature": kappa_mean,
                "kappa_k": np.asarray(kappa_k, dtype=np.float64).tolist(),
                "gain_min": float(gamma.min()), "gain_max": float(gamma.max()),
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
        raise ValueError("modesigned target sha mismatch")
    return identity
