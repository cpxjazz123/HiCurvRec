"""Issue #1138: degree-orthogonalized Forman-Ricci curvature heat target.

F(e)      = 4 - d_i - d_j + 3*T(e)
stratum   = (min(d_i,d_j), max(d_i,d_j))
F_orth(e) = F(e) - mean{F(e') : stratum(e')=stratum(e)}
          = 3 * (T(e) - mean{T(e') : same stratum})
s         = mean_e |F_orth(e)|
Fhat      = F_orth / s
r_C       = clip(mean_{e in C} Fhat, -1, 1)
t_C       = exp(-1) * exp(-r_C)
beta_C    = |mean_{e in C} Fhat| / (1 + |mean|)
L_C       = D_C - A_C, P0_C = 11^T/n_C
Z'_C      = (1-beta_C) Z_C + beta_C exp(-t_C L_C) Z_C

The degree term is constant inside a degree stratum, so the residual is exactly
the within-stratum triangle deviation. The uniform zero mode is exact; beta_C=0
is Phase 1 bitwise; s=0 or all-zero residual loads Phase 1 bitwise.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.csgraph import connected_components
from scipy.stats import pearsonr, spearmanr

import graphcoord as GC
import graphrecip as GR

RANK = 32
SEED = 42
SECOND_ORDER = 0.5
PHASE1_REL = ("results", "research", "issue956", "graphrecip_k64_base_coords.npz")
HOST_INPUTS = (
    (("assets", "behavior_graph_2018", "forward.npz"),
     "775f99b72897e3b3045d81b31fc0432f5e936da2aec3b1eb67524ba6267ba0fc"),
    (PHASE1_REL, "e0bb9189e6db2dfa755770a63efec0e61ee915ad0f1a6cf2cc0b015994cf6f23"),
)
TARGET_REL = ("results", "research", "issue1138", "target", "motif_recip_formanorth_coords.npz")
IDENTITY_REL = ("results", "research", "issue1138", "target", "target_identity.json")
SCHEMA = "genrec.issue1138.formanorth/1"
RULE_ID = "formanorth.v1.degree_orthogonalized_forman"
EPS = 1e-12
HEAT_BASE = float(np.exp(-1.0))


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "stage2_RQ-VAE").is_dir() and (candidate / "results").is_dir():
            return candidate
    raise FileNotFoundError("repo root not found")


ROOT = _repo_root()


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _host_inputs() -> list[dict]:
    inputs = []
    for parts, expected in HOST_INPUTS:
        path = ROOT.joinpath(*parts)
        actual = _sha256(path)
        if actual != expected:
            raise ValueError(f"host input sha mismatch: {path}")
        inputs.append({"path": "/".join(parts), "sha256": actual, "host_local": True})
    return inputs


def edge_curvatures(graph) -> dict:
    """F=4-d_i-d_j+3T, residualized within unordered degree-pair strata."""
    a = GR.reciprocal_adjacency(graph).astype(np.float64)
    a.sum_duplicates(); a.data = np.ones_like(a.data); a.setdiag(0.0); a.eliminate_zeros(); a = a.tocsr()
    n = int(a.shape[0]); degree = np.asarray(a.sum(axis=1)).ravel().astype(np.int64)
    valid = degree > 0
    if not np.any(valid):
        raise ValueError("reciprocal graph has no valid node")
    upper = sparse.triu(a, k=1, format="coo")
    edges = np.stack([np.asarray(upper.row), np.asarray(upper.col)], axis=1).astype(np.int64)
    if edges.size:
        common = np.asarray(a[edges[:, 0]].multiply(a[edges[:, 1]]).sum(axis=1)).ravel()
        triangles = common.astype(np.float64)
        di = degree[edges[:, 0]].astype(np.float64)
        dj = degree[edges[:, 1]].astype(np.float64)
        forman = 4.0 - di - dj + 3.0 * triangles
        strata = np.stack([np.minimum(di, dj), np.maximum(di, dj)], axis=1).astype(np.int64)
        unique_strata, stratum_ids = np.unique(strata, axis=0, return_inverse=True)
        counts = np.bincount(stratum_ids, minlength=len(unique_strata)).astype(np.int64)
        sums = np.bincount(stratum_ids, weights=forman, minlength=len(unique_strata))
        means = sums / counts
        orth = forman - means[stratum_ids]
    else:
        triangles = np.zeros(0, dtype=np.float64)
        forman = np.zeros(0, dtype=np.float64)
        strata = np.zeros((0, 2), dtype=np.int64)
        unique_strata = np.zeros((0, 2), dtype=np.int64)
        stratum_ids = np.zeros(0, dtype=np.int64)
        counts = np.zeros(0, dtype=np.int64)
        means = np.zeros(0, dtype=np.float64)
        orth = np.zeros(0, dtype=np.float64)
    scale = float(np.mean(np.abs(orth))) if len(orth) else 0.0
    normalized = orth / scale if scale > EPS else np.zeros_like(orth)
    raw_scale = float(np.mean(np.abs(forman))) if len(forman) else 0.0
    raw_normalized = forman / raw_scale if raw_scale > EPS else np.zeros_like(forman)
    return {"adjacency": a, "edges": edges, "edge_curvatures": normalized,
            "raw_edge_curvatures": raw_normalized,
            "forman": forman, "forman_orth": orth,
            "forman_scale": scale, "forman_scale_raw": raw_scale,
            "triangles": triangles, "valid": valid, "degree": degree,
            "strata": strata, "unique_strata": unique_strata,
            "stratum_ids": stratum_ids, "stratum_counts": counts,
            "stratum_means": means,
            "mean_abs_edge_curvature": 1.0 if scale > EPS else 0.0}

def combinatorial_laplacian(a: sparse.csr_matrix) -> tuple[sparse.csr_matrix, np.ndarray]:
    a = sparse.csr_matrix(a, dtype=np.float64)
    degree = np.asarray(a.sum(axis=1)).ravel().astype(np.float64)
    l = sparse.diags(degree) - a
    l = ((l + l.T) * 0.5).tocsr()
    l.sum_duplicates(); l.sort_indices()
    return l, degree.astype(np.int64)


def component_heat(l: sparse.csr_matrix, z: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return H_t Z, the heat matrix, and the Laplacian spectrum.

    Weights may underflow to zero; only non-negativity and finiteness are required.
    """
    if t <= 0 or not np.isfinite(t):
        raise ValueError("heat time must be positive and finite")
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != RANK:
        raise ValueError("component coordinates must be rank-32")
    dense = np.asarray(l.toarray(), dtype=np.float64)
    dense = 0.5 * (dense + dense.T)
    values, vectors = eigh(dense, driver="evr")
    values = np.asarray(values, dtype=np.float64)
    values = np.maximum(values, 0.0)
    vectors = np.asarray(vectors, dtype=np.float64)
    weights = np.exp(-float(t) * values)
    if not np.isfinite(values).all() or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("component heat spectrum is not finite/non-negative")
    h = (vectors * weights[None, :]) @ vectors.T
    if not np.allclose(h, h.T, atol=1e-10):
        raise ValueError("component heat matrix is not symmetric")
    transformed = h @ z
    return transformed, h, values


def component_statistics(cal: dict, labels: np.ndarray, full_labels: np.ndarray,
                         ncomp: int) -> dict:
    sums = np.zeros(ncomp, dtype=np.float64)
    counts = np.zeros(ncomp, dtype=np.int64)
    edges, kappa = cal["edges"], cal["edge_curvatures"]
    for (i, j), value in zip(edges, kappa):
        li, lj = int(full_labels[int(i)]), int(full_labels[int(j)])
        if li >= 0 and li == lj:
            sums[li] += float(value); counts[li] += 1
    means = np.zeros(ncomp, dtype=np.float64)
    means[counts > 0] = sums[counts > 0] / counts[counts > 0]
    r = np.clip(means, -1.0, 1.0)
    t = HEAT_BASE * np.exp(-r)
    beta = np.abs(means) / (1.0 + np.abs(means))
    if np.any(~np.isfinite(beta)) or np.any(beta < 0.0) or np.any(beta >= 1.0):
        raise ValueError("component beta must be finite and in [0,1)")
    if np.any(~np.isfinite(t)) or np.any(t <= 0.0):
        raise ValueError("component heat time must be finite and positive")
    if int(labels.max()) + 1 != ncomp:
        raise ValueError("component labels are not contiguous")
    return {"mean_signed": means, "t": t, "beta": beta,
            "counts": counts}


def _zero_mode_matrix(a: sparse.csr_matrix) -> np.ndarray:
    n = int(a.shape[0])
    if n <= 0:
        raise ValueError("empty component")
    v = np.ones(n, dtype=np.float64) / np.sqrt(float(n))
    return np.outer(v, v)


def _zero_projection_error(labels: np.ndarray, z: np.ndarray, a: sparse.csr_matrix,
                           coords: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> float:
    err = 0.0
    for c in range(int(labels.max()) + 1):
        idx = np.flatnonzero(labels == c)
        p0 = _zero_mode_matrix(a[idx][:, idx])
        err = max(err, float(np.max(np.abs(p0 @ coords[idx] - p0 @ ((z[idx] - mu) / sd)))))
    return err


def compose_target(labels: np.ndarray, z: np.ndarray, a: sparse.csr_matrix,
                   l: sparse.csr_matrix, t: np.ndarray,
                   betas: np.ndarray) -> tuple[np.ndarray, dict]:
    z = np.asarray(z, dtype=np.float64)
    ncomp = int(labels.max()) + 1
    if z.shape != (labels.size, RANK) or betas.shape != (ncomp,) or t.shape != (ncomp,):
        raise ValueError("component target shape mismatch")
    out = np.empty_like(z)
    h_all = np.empty_like(z)
    p0_error = 0.0
    for c in range(ncomp):
        idx = np.flatnonzero(labels == c)
        if idx.size == 0:
            raise ValueError("empty component")
        p0 = _zero_mode_matrix(a[idx][:, idx])
        lc = l[idx][:, idx]
        hc, _, _ = component_heat(lc, z[idx], float(t[c]))
        h_all[idx] = hc
        out[idx] = (1.0 - float(betas[c])) * z[idx] + float(betas[c]) * hc
        p0_error = max(p0_error, float(np.max(np.abs(p0 @ (out[idx] - z[idx])))))
    if not np.isfinite(out).all():
        raise ValueError("component target is not finite")
    if p0_error > 1e-10:
        raise ValueError("zero-mode projection is not preserved")
    return out, {"hz": h_all, "zero_mode_projection_error": p0_error}


def _safe_spearman(x, y) -> float:
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    if x.size < 2 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return 0.0
    rho = float(spearmanr(x, y).correlation)
    return 0.0 if not np.isfinite(rho) else rho


def _safe_pearson(x, y) -> float:
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    if x.size < 2 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return 0.0
    rho = float(pearsonr(x, y)[0])
    return 0.0 if not np.isfinite(rho) else rho


def _component_diagnostics(labels: np.ndarray, a: sparse.csr_matrix, l: sparse.csr_matrix,
                           z: np.ndarray, t: np.ndarray, beta: np.ndarray,
                           hz: np.ndarray) -> dict:
    sizes = np.bincount(labels)
    t_lambda2 = np.zeros_like(t); t_lambda_max = np.zeros_like(t)
    heat_rank = np.zeros(labels.max() + 1, dtype=np.int64)
    for c in range(int(labels.max()) + 1):
        values = np.linalg.eigvalsh(np.asarray(l[np.flatnonzero(labels == c)][:, np.flatnonzero(labels == c)].toarray()))
        values = np.maximum(np.asarray(values, dtype=np.float64), 0.0)
        t_lambda2[c] = float(t[c]) * (float(values[1]) if values.size > 1 else 0.0)
        t_lambda_max[c] = float(t[c]) * (float(values[-1]) if values.size else 0.0)
        hzc = hz[labels == c]
        heat_rank[c] = int(np.linalg.matrix_rank(hzc, tol=1e-10))
    # rank >=8 is only meaningful where the component has at least 8 nodes.
    rank_scope = (sizes >= 8)
    rank_excluded = ~rank_scope
    rank_violation = rank_scope & (heat_rank < 8)
    rank_bad_coverage = float(sizes[rank_violation].sum()) / float(sizes.sum())
    excluded_rank_coverage = float(sizes[rank_excluded].sum()) / float(sizes.sum())
    rank_scope_min = int(heat_rank[rank_scope].min()) if np.any(rank_scope) else 0
    beta_violation = beta > 0.9
    beta_bad_coverage = float(sizes[beta_violation].sum()) / float(sizes.sum())
    beta_nonzero = beta > 1e-3
    beta_nonzero_items = int(sizes[beta_nonzero].sum())
    beta_nonzero_coverage = float(beta_nonzero_items) / float(sizes.sum())
    tl_violation = t_lambda2 > 20.0
    tl_bad_coverage = float(sizes[tl_violation].sum()) / float(sizes.sum())
    # per-component mean displacement norms (for reporting)
    disp = np.zeros_like(t)
    for c in range(int(labels.max()) + 1):
        idx = np.flatnonzero(labels == c)
        disp[c] = float(np.mean(np.linalg.norm(hz[idx] - z[idx], axis=1)))
    return {"sizes": sizes, "t_lambda2": t_lambda2, "t_lambda_max": t_lambda_max,
            "heat_rank": heat_rank, "displacement_norm": disp,
            "rank_scope_components": int(rank_scope.sum()),
            "rank_scope_min": rank_scope_min,
            "excluded_rank_coverage": excluded_rank_coverage,
            "rank_bad_coverage": rank_bad_coverage,
            "beta_bad_coverage": beta_bad_coverage,
            "beta_nonzero_items": beta_nonzero_items,
            "beta_nonzero_coverage": beta_nonzero_coverage,
            "beta_nonzero_components": int(beta_nonzero.sum()),
            "tl_bad_coverage": tl_bad_coverage}


def build_target(graph, item_ids, *, zero_gate: bool = False) -> tuple[dict, dict]:
    item_ids = np.asarray(item_ids, dtype=np.int64)
    cal = edge_curvatures(graph)
    scale = float(cal["forman_scale"])
    if zero_gate or scale <= EPS:
        path = ROOT.joinpath(*PHASE1_REL)
        with np.load(path, allow_pickle=False) as data:
            arrays = {key: np.asarray(data[key]) for key in data.files}
        identity = {"schema": SCHEMA, "rule_id": RULE_ID, "gate": "zero_curvature_phase1",
                    "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
                    "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256,
                    "valid": int(np.asarray(arrays["valid"]).sum()), "seed": SEED, "rank": RANK,
                    "second_order": SECOND_ORDER, "components": 0, "beta_min": 0.0, "beta_max": 0.0,
                    "zero_mode_projection_error": 0.0,
                    "zero_mode_projection_error_after_standardize": 0.0,
                    "zero_mode_anchor": "P0=11^T/n; beta=0 is Phase1 bitwise; F_orth=F-E[F|degree-pair]; Fhat=F_orth/mean|F_orth|; t_C=exp(-1)exp(-r_C)",
                    "host_inputs": _host_inputs(),
                    "host_local": True,
                    "git_reproducible": False,
                    "moved_threshold": 1e-8,
                    "mean_displacement_norm": 0.0,
                    "rank_scope": "components with size>=8",
                    "rank_scope_components": 0,
                    "rank_scope_component_ranks": [],
                    "rank_scope_component_sizes": [],
                    "rank_by_component": [],
                    "rank_scope_min": 0,
                    "rank_bad_coverage": 0.0,
                    "excluded_rank_coverage": 0.0,
                    "beta_nonzero_components": 0,
                    "beta_nonzero_items": 0,
                    "beta_nonzero_coverage_items": 0,
                    "beta_nonzero_coverage_fraction": 0.0,
                    "displacement_norm_per_component": [],
                    "distinct_r_values": 0,
                    "distinct_t_beta_pairs": 0,
                    "t_constant": False,
                    "r_near_constant": False,
                    "quality_gate": {"status": "PASS", "zero_gate": True, "rank_scope": "components with size>=8"},
                    "content_digest": str(np.asarray(arrays["content_digest"]).item()),
                    "phase1_target_sha256": _sha256(path)}
        return arrays, identity

    degree = np.asarray(cal["degree"], dtype=np.int64)
    valid = degree > 0
    a_valid = cal["adjacency"][valid][:, valid]
    ncomp, labels = connected_components(a_valid, directed=False)
    l, _ = combinatorial_laplacian(a_valid)
    with np.load(ROOT.joinpath(*PHASE1_REL), allow_pickle=False) as data:
        phase_coords = np.asarray(data["coords"], dtype=np.float64)
        phase_valid = np.asarray(data["valid"], dtype=bool)
    if not np.array_equal(phase_valid, valid):
        raise ValueError("Phase 1 valid mask differs from the frozen graph")
    z = phase_coords[valid]
    full_labels = np.full(cal["adjacency"].shape[0], -1, dtype=np.int64)
    full_labels[np.flatnonzero(valid)] = labels
    stats = component_statistics(cal, labels, full_labels, ncomp)
    t = np.asarray(stats["t"], dtype=np.float64); betas = np.asarray(stats["beta"], dtype=np.float64)
    r = np.clip(np.asarray(stats["mean_signed"], dtype=np.float64), -1.0, 1.0)
    zprime, blocks = compose_target(labels, z, a_valid, l, t, betas)
    raw = np.zeros((cal["adjacency"].shape[0], RANK), dtype=np.float64)
    raw[valid] = zprime
    coords, mu, sd = GC.standardize(raw, valid)
    p0_after = _zero_projection_error(labels, z, a_valid, coords[valid], mu, sd)
    arrays = {"raw": raw.astype(np.float32), "coords": coords.astype(np.float32),
              "mu": mu.astype(np.float32), "sd": sd.astype(np.float32),
              "valid": valid.astype(np.uint8), "item_ids": item_ids.astype(np.int64)}
    scalars = {"seed": SEED, "rank": RANK, "second_order": SECOND_ORDER,
               "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
               "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256}
    arrays["content_digest"] = np.asarray(GC._digest_arrays(arrays, scalars))
    arrays.update(scalars)

    diag = _component_diagnostics(labels, a_valid, l, z, t, betas, blocks["hz"])
    edge_degree = degree[cal["edges"][:, 0]] + degree[cal["edges"][:, 1]]
    degree_term = 4.0 - edge_degree.astype(np.float64)
    triangle_term = 3.0 * np.asarray(cal["triangles"], dtype=np.float64)
    fhat = np.asarray(cal["edge_curvatures"], dtype=np.float64)
    raw_fhat = np.asarray(cal["raw_edge_curvatures"], dtype=np.float64)
    f = np.asarray(cal["forman"], dtype=np.float64)
    rho_edge_degree = _safe_spearman(fhat, edge_degree.astype(np.float64))
    rho_raw_edge_degree = _safe_spearman(raw_fhat, edge_degree.astype(np.float64))
    rho_orth_triangle = _safe_pearson(fhat, triangle_term)
    rho_raw_triangle = _safe_pearson(raw_fhat, triangle_term)
    moved = np.linalg.norm(zprime - z, axis=1)
    moved_items = int((moved > 1e-8).sum())
    moved_fraction = float(moved_items) / float(z.shape[0])
    distinct_r = len({round(float(x), 12) for x in r})
    distinct_pairs = len({(round(float(tc), 12), round(float(bc), 12)) for tc, bc in zip(t, betas)})
    dyad_sizes = (diag["sizes"] == 2)
    dyad_coverage = int(diag["sizes"][dyad_sizes].sum())
    stratum_edge_counts = cal["stratum_counts"][cal["stratum_ids"]] if len(cal["edges"]) else np.zeros(0, dtype=np.int64)
    multi_stratum_edges = int((stratum_edge_counts >= 2).sum())
    multi_stratum_fraction = float(multi_stratum_edges) / float(len(stratum_edge_counts)) if len(stratum_edge_counts) else 0.0
    multi_strata = int((cal["stratum_counts"] >= 2).sum())
    multi_strata_fraction = float(multi_strata) / float(len(cal["stratum_counts"])) if len(cal["stratum_counts"]) else 0.0
    single_edge_mask = stratum_edge_counts == 1
    single_edge_items = np.unique(cal["edges"][single_edge_mask].reshape(-1)) if len(cal["edges"]) else np.zeros(0, dtype=np.int64)
    single_edge_item_coverage = float(single_edge_items.size) / float(valid.sum())
    quality = {
        "rank_scope": "components with size>=8",
        "max_t_lambda_2": float(diag["t_lambda2"].max()),
        "max_t_lambda_max": float(diag["t_lambda_max"].max()),
        "min_heat_rank": int(diag["heat_rank"].min()),
        "min_heat_rank_scope": int(diag["rank_scope_min"]),
        "rank_scope_component_ranks": [int(x) for x in diag["heat_rank"][diag["sizes"] >= 8]],
        "rank_bad_coverage": float(diag["rank_bad_coverage"]),
        "excluded_rank_coverage": float(diag["excluded_rank_coverage"]),
        "beta_bad_coverage": float(diag["beta_bad_coverage"]),
        "beta_nonzero_coverage": float(diag["beta_nonzero_coverage"]),
        "tl_bad_coverage": float(diag["tl_bad_coverage"]),
        "edge_degree_spearman": rho_edge_degree,
        "raw_edge_degree_spearman": rho_raw_edge_degree,
        "moved_items": moved_items,
        "moved_fraction": moved_fraction,
        "rank_degenerate": bool(diag["rank_bad_coverage"] > 0.05),
        "beta_too_high": bool(float(betas.max()) > 0.9),
        "tl_too_large": bool(float(diag["t_lambda2"].max()) > 20.0),
        "degree_equivalent": bool(abs(rho_edge_degree) > 0.3),
        "t_constant": bool(float(t.var()) == 0.0),
        "r_near_constant": bool(distinct_r < 3),
        "inert": bool(moved_fraction < 0.05),
    }
    quality["status"] = "FAIL" if any(quality[k] for k in
        ("rank_degenerate", "beta_too_high", "tl_too_large", "degree_equivalent", "t_constant", "r_near_constant", "inert")) else "PASS"
    identity = {"schema": SCHEMA, "rule_id": RULE_ID, "gate": "curvature_component_heat",
                "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
                "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256,
                "valid": int(valid.sum()), "seed": SEED, "rank": RANK, "second_order": SECOND_ORDER,
                "edges": int(len(cal["edges"])), "mean_abs_edge_curvature": 1.0,
                "forman_scale": scale, "forman_scale_raw": float(cal["forman_scale_raw"]),
                "forman_formula": "F_orth=F-E[F|(min(d_i,d_j),max(d_i,d_j))]; F=4-d_i-d_j+3T",
                "orthogonalization": "unordered degree pair; residual=3*(T-mean(T|stratum))",
                "heat_time_base": HEAT_BASE, "components": int(ncomp),
                "component_sizes": [int(x) for x in np.bincount(labels)],
                "beta_min": float(betas.min()), "beta_max": float(betas.max()),
                "beta_mean": float(betas.mean()), "beta_zero_components": int((betas == 0).sum()),
                "zero_mode_projection_error": float(blocks["zero_mode_projection_error"]),
                "zero_mode_projection_error_after_standardize": float(p0_after),
                "zero_mode_anchor": "P0=11^T/n; beta=0 is Phase1 bitwise; F=4-d_i-d_j+3T; Fhat=F/mean|F|; t_C=exp(-1)exp(-r_C)",
                "content_digest": str(np.asarray(arrays["content_digest"]).item()),
                "t_component_min": float(t.min()), "t_component_max": float(t.max()),
                "t_component_mean": float(t.mean()), "t_component_var": float(t.var()),
                "max_t_lambda_2": float(diag["t_lambda2"].max()),
                "max_t_lambda_max": float(diag["t_lambda_max"].max()),
                "min_heat_rank": int(diag["heat_rank"].min()),
                "host_inputs": _host_inputs(),
                "host_local": True,
                "git_reproducible": False,
                "moved_threshold": 1e-8,
                "mean_displacement_norm": float(moved.mean()) if moved.size else 0.0,
                "rank_scope": "components with size>=8",
                "rank_scope_components": int(diag["rank_scope_components"]),
                "rank_scope_component_ranks": [int(x) for x in diag["heat_rank"][diag["sizes"] >= 8]],
                "rank_scope_component_sizes": [int(x) for x in diag["sizes"][diag["sizes"] >= 8]],
                "rank_by_component": [int(x) for x in diag["heat_rank"]],
                "excluded_rank_coverage": float(diag["excluded_rank_coverage"]),
                "rank_scope_min": int(diag["rank_scope_min"]),
                "rank_bad_coverage": float(diag["rank_bad_coverage"]),
                "displacement_norm_per_component": [float(x) for x in diag["displacement_norm"]],
                "beta_nonzero_components": int(diag["beta_nonzero_components"]),
                "beta_nonzero_items": int(diag["beta_nonzero_items"]),
                "beta_nonzero_coverage_items": int(diag["beta_nonzero_items"]),
                "beta_nonzero_coverage_fraction": float(diag["beta_nonzero_coverage"]),
                "edge_degree_spearman": rho_edge_degree,
                "raw_edge_degree_spearman": rho_raw_edge_degree,
                "orth_triangle_pearson": rho_orth_triangle,
                "raw_triangle_pearson": rho_raw_triangle,
                "coverage_moved_items": moved_items,
                "moved_fraction": moved_fraction,
                "moved_norm_min": float(moved.min()) if moved.size else 0.0,
                "moved_norm_mean": float(moved.mean()) if moved.size else 0.0,
                "moved_norm_max": float(moved.max()) if moved.size else 0.0,
                "forman_signed_min": float(f.min()) if f.size else 0.0,
                "forman_signed_max": float(f.max()) if f.size else 0.0,
                "forman_signed_mean": float(f.mean()) if f.size else 0.0,
                "beta_degree_term_var": float(np.var(degree_term)),
                "beta_triangle_term_var": float(np.var(triangle_term)),
                "beta_triangle_term_corr": _safe_pearson(fhat, triangle_term),
                "degree_term_corr": _safe_pearson(fhat, degree_term),
                "beta_degree_component_spearman": _safe_spearman(betas, np.bincount(labels, weights=degree[valid], minlength=ncomp) / np.maximum(np.bincount(labels), 1)),
                "t_degree_component_spearman": _safe_spearman(t, np.bincount(labels, weights=degree[valid], minlength=ncomp) / np.maximum(np.bincount(labels), 1)),
                "dyad_components": int(dyad_sizes.sum()), "dyad_coverage": dyad_coverage,
                "distinct_r_values": int(distinct_r),
                "distinct_t_beta_pairs": int(distinct_pairs),
                "stratum_count": int(len(cal["stratum_counts"])),
                "multi_edge_stratum_fraction": multi_strata_fraction,
                "multi_edge_stratum_edge_fraction": multi_stratum_fraction,
                "single_edge_stratum_items": int(single_edge_items.size),
                "single_edge_stratum_item_coverage": single_edge_item_coverage,
                "t_constant": bool(float(t.var()) == 0.0),
                "quality_gate": quality}
    return arrays, identity


def save_target(arrays: dict, identity: dict, target_path=None, identity_path=None) -> tuple[Path, Path]:
    status = str(identity.get("quality_gate", {}).get("status", "FAIL"))
    if status != "PASS":
        raise RuntimeError("formanorth target quality gate is FAIL; refusing to write target")
    target = Path(target_path) if target_path is not None else ROOT.joinpath(*TARGET_REL)
    ident = Path(identity_path) if identity_path is not None else ROOT.joinpath(*IDENTITY_REL)
    target.parent.mkdir(parents=True, exist_ok=True); ident.parent.mkdir(parents=True, exist_ok=True)
    GC.save_arrays(target, arrays)
    identity = dict(identity); identity["target_path"] = str(target)
    try:
        identity["target_path_rel"] = str(target.relative_to(ROOT))
    except ValueError:
        identity["target_path_rel"] = str(target)
    identity["target_sha256"] = _sha256(target)
    identity["target_digest"] = str(np.asarray(arrays["content_digest"]).item())
    ident.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
    return target, ident


def load_identity(path=None) -> dict:
    path = Path(path) if path is not None else ROOT.joinpath(*IDENTITY_REL)
    identity = json.loads(path.read_text())
    if _sha256(Path(identity["target_path"])) != identity["target_sha256"]:
        raise ValueError("formanorth target sha mismatch")
    return identity
