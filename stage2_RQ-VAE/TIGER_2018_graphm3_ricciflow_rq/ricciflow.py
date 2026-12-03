"""Issue #536: adaptive discrete Ricci-flow motif diffusion coordinates.

The frozen #488 coordinates diffuse the *raw* triangle adjacency.  This module
keeps the same diffusion/SVD/standardisation protocol but first reweights every
motif edge by a parameter-free discrete Forman-Ricci flow:

    kappa_M(u, v) = 2/d_u + 2/d_v - 2 + 2 T_uv / max(d_u, d_v)
                    + T_uv / min(d_u, d_v)

    gamma_raw     = Cov(log A_M(e), kappa_M(e)) / Var(kappa_M(e))
    gamma*        = GAMMA_MAX * tanh(gamma_raw / GAMMA_MAX)
    W_M(gamma*)   = A_M .* exp(-gamma* kappa_M)

The scale is solved from the current motif, so no curvature sign, step size or
per-motif constant is hand-set.  A curvature-uniform or unbiased graph solves
``gamma* == 0`` and reduces bit-for-bit to the Euclidean motif pipeline.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

import graphcoord as GC

SECOND_ORDER = 0.5
RANK = 32
SEED = 42
GAMMA_MAX = 1.5
BOUND = 3.0

TARGET_REL = ("results", "research", "issue536", "motif_tri_ricciflow_coords.npz")
TARGET_SCHEMA = "genrec.issue536.ricciflow_coords/1"
TARGET_RULE_ID = "curvature_gain.discrete_ricci_flow.v1"
# The single declaration lives in graphcoord.py; these aliases keep the trainer and
# the audit reading the same literals.
TARGET_SHA256 = GC.TARGET_SHA256
TARGET_DIGEST = GC.TARGET_DIGEST


def binary_adjacency(adjacency) -> sparse.csr_matrix:
    """Unit-weight, zero-diagonal, symmetric support of ``adjacency``."""
    a = sparse.csr_matrix(adjacency).astype(np.float64)
    a.sum_duplicates()
    a = a.tocsr()
    if a.shape[0] != a.shape[1]:
        raise ValueError("adjacency must be square")
    if (a - a.T).nnz != 0:
        raise ValueError("adjacency must be symmetric")
    a.data = np.ones_like(a.data)
    a.setdiag(0.0)
    a.eliminate_zeros()
    return a


def triangle_support(adjacency):
    """``(A^2) . A`` on the binary support: closed-triangle count per edge."""
    b = binary_adjacency(adjacency)
    two = (b @ b).tocsr()
    tri = two.multiply(b).tocsr()
    tri.setdiag(0.0)
    tri.eliminate_zeros()
    if (tri - tri.T).nnz != 0:
        raise ValueError("triangle support is not symmetric")
    return tri


def _upper_edges(matrix) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    upper = sparse.triu(matrix, k=1).tocoo()
    return upper.row.astype(np.int64), upper.col.astype(np.int64), upper.data.astype(np.float64)


def forman_curvature(adjacency) -> dict:
    """Per-edge parameter-free Forman-Ricci curvature on the upper triangle."""
    support = binary_adjacency(adjacency)
    tri = triangle_support(adjacency)
    degree = np.asarray(support.sum(axis=1)).ravel()
    rows, cols, weights = _upper_edges(adjacency if sparse.issparse(adjacency)
                                       else sparse.csr_matrix(np.asarray(adjacency)))
    if rows.size == 0:
        raise ValueError("the motif graph has no undirected edge")
    tri_values = np.asarray(tri[rows, cols]).ravel()
    d_u = degree[rows]
    d_v = degree[cols]
    if np.any(d_u <= 0) or np.any(d_v <= 0):
        raise ValueError("a motif edge touches a zero-degree node")
    if np.any(weights <= 0):
        raise ValueError("the motif graph carries a non-positive edge weight")
    kappa = (2.0 / d_u + 2.0 / d_v - 2.0
             + 2.0 * tri_values / np.maximum(d_u, d_v)
             + tri_values / np.minimum(d_u, d_v))
    return {"rows": rows, "cols": cols, "weights": weights, "kappa": kappa,
            "support": support, "triangles": tri, "degree": degree}


def adaptive_gamma(weights, kappa) -> float:
    """Closed-form zero-bias curvature-flow scale with a bounded cap."""
    weights = np.asarray(weights, dtype=np.float64)
    kappa = np.asarray(kappa, dtype=np.float64)
    if weights.shape != kappa.shape or weights.ndim != 1 or weights.size < 2:
        raise ValueError("weights/kappa must be equal one-dimensional arrays")
    log_weight = np.log(weights)
    centered_kappa = kappa - kappa.mean()
    variance = float(np.mean(centered_kappa * centered_kappa))
    covariance = float(np.mean((log_weight - log_weight.mean()) * centered_kappa))
    if variance <= 0.0:
        return 0.0
    raw = covariance / (variance + 1e-12)
    return float(GAMMA_MAX * np.tanh(raw / GAMMA_MAX))


def flow_adjacency(adjacency):
    """Return ``(W, gamma, kappa, edges)``; ``gamma == 0`` restores ``adjacency``."""
    edges = forman_curvature(adjacency)
    gamma = adaptive_gamma(edges["weights"], edges["kappa"])
    multiplier = np.exp(-gamma * edges["kappa"])
    if np.any(multiplier < np.exp(-BOUND) - 1e-12) or np.any(multiplier > np.exp(BOUND) + 1e-12):
        raise ValueError("curvature-flow multiplier left the bound")
    base = sparse.csr_matrix(adjacency).astype(np.float64).tocsr()
    rows, cols, weights = edges["rows"], edges["cols"], edges["weights"]
    flow = sparse.coo_matrix(
        (np.concatenate([weights * multiplier, weights * multiplier]),
         (np.concatenate([rows, cols]), np.concatenate([cols, rows]))),
        shape=base.shape,
    ).tocsr()
    flow.setdiag(0.0)
    flow.eliminate_zeros()
    if (flow - flow.T).nnz != 0:
        raise ValueError("curvature-flow adjacency is not symmetric")
    if sparse.triu(flow, k=1).nnz != rows.size:
        raise ValueError("curvature flow changed the motif edge support")
    return flow, gamma, edges


def build_arrays(adjacency, item_ids, *, seed: int = SEED, rank: int = RANK) -> dict:
    """Same array schema as #488, diffusing the curvature-flow adjacency."""
    item_ids = np.asarray(item_ids, dtype=np.int64)
    n = int(adjacency.shape[0])
    if item_ids.shape != (n,) or not np.array_equal(np.sort(item_ids), np.arange(n, dtype=np.int64)):
        raise ValueError("item ids must be the frozen contiguous 0..N-1 mapping")
    flow, gamma, edges = flow_adjacency(adjacency)
    _, g, degree = GC.diffusion_matrix(flow)
    valid = degree > 0
    raw = GC.truncated_svd(g, rank=rank, seed=seed).astype(np.float64)
    coords, mu, sd = GC.standardize(raw, valid)
    arrays = {
        "raw": raw.astype(np.float32),
        "coords": coords.astype(np.float32),
        "mu": mu.astype(np.float32),
        "sd": sd.astype(np.float32),
        "valid": valid.astype(np.uint8),
        "item_ids": item_ids.astype(np.int64),
    }
    scalars = {
        "seed": int(seed), "rank": int(rank), "second_order": float(SECOND_ORDER),
        "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
        "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256,
    }
    arrays["content_digest"] = np.asarray(GC._digest_arrays(arrays, scalars))
    return {**arrays, **scalars, "gamma": np.asarray(gamma, dtype=np.float64),
            "kappa": edges["kappa"].astype(np.float64),
            "edge_weights": edges["weights"].astype(np.float64)}


def _heavy_tail_ratio(raw: np.ndarray, valid: np.ndarray) -> list[dict]:
    ratios = []
    width = raw.shape[1] // 4
    for block in range(4):
        values = np.abs(raw[valid, block * width:(block + 1) * width].astype(np.float64))
        median = float(np.median(values))
        rms = float(np.sqrt(np.mean(values * values)))
        ratios.append({"block": block, "median": median, "rms": rms,
                       "rms_over_median": (rms / median) if median > 0 else float("inf")})
    return ratios


def _effective_rank(matrix, rank: int = RANK) -> float:
    from scipy.sparse.linalg import svds

    n = matrix.shape[0]
    k = min(int(rank), n - 1)
    rng = np.random.default_rng(SEED)
    singular = svds(matrix.astype(np.float64), k=k, which="LM",
                    v0=rng.standard_normal(n), tol=1e-10, maxiter=10000)[1]
    power = singular.astype(np.float64) ** 2
    return float(power.sum() ** 2 / (power * power).sum())


def _subspace_cosine(left: np.ndarray, right: np.ndarray, valid: np.ndarray) -> dict:
    left = left[valid].astype(np.float64)
    right = right[valid].astype(np.float64)
    q_left, _ = np.linalg.qr(left)
    q_right, _ = np.linalg.qr(right)
    cosines = np.linalg.svd(q_left.T @ q_right, compute_uv=False)
    cosines = np.clip(cosines, -1.0, 1.0)
    return {"min": float(cosines.min()), "median": float(np.median(cosines)),
            "max": float(cosines.max()), "mean": float(cosines.mean())}


def stats(adjacency, payload: dict, reference) -> dict:
    """Diagnostics required by the issue contract."""
    edges = forman_curvature(adjacency)
    kappa = edges["kappa"]
    flow, gamma, _ = flow_adjacency(adjacency)
    valid = np.asarray(payload["valid"], dtype=bool)
    raw = np.asarray(payload["raw"], dtype=np.float64)
    _, g_flow, _ = GC.diffusion_matrix(flow)
    _, g_ref, _ = GC.diffusion_matrix(adjacency)
    reference_raw = None
    if reference is not None:
        reference_raw = np.asarray(reference["raw"], dtype=np.float64)
    return {
        "schema": TARGET_SCHEMA,
        "gamma_raw": float(np.mean((np.log(edges["weights"])
                                    - np.log(edges["weights"]).mean())
                                   * (kappa - kappa.mean()))
                           / (float(np.var(kappa)) + 1e-12)),
        "gamma": float(gamma),
        "gamma_max": GAMMA_MAX,
        "edges_undirected": int(kappa.size),
        "kappa_quantiles": {str(q): float(np.quantile(kappa, q))
                            for q in (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)},
        "positive_curvature_share": float((kappa > 0).mean()),
        "negative_curvature_share": float((kappa < 0).mean()),
        "zero_curvature_share": float((kappa == 0).mean()),
        "multiplier_min": float(np.exp(-gamma * kappa).min()),
        "multiplier_max": float(np.exp(-gamma * kappa).max()),
        "multipler_bound": [float(np.exp(-BOUND)), float(np.exp(BOUND))],
        "heavy_tail_before": _heavy_tail_ratio(reference_raw if reference_raw is not None else raw, valid),
        "heavy_tail_after": _heavy_tail_ratio(raw, valid),
        "effective_rank_before": _effective_rank(g_ref),
        "effective_rank_after": _effective_rank(g_flow),
        "subspace_cosine_vs_issue488": (
            _subspace_cosine(np.asarray(payload["coords"]), reference["coords"], valid)
            if reference is not None else None),
        "valid_nodes": int(valid.sum()),
        "masked_nodes": int(len(valid) - valid.sum()),
        "coverage": float(valid.mean()),
    }
