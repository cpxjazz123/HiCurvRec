"""Issue #1134: dimensionless Forman-Ricci curvature with combinatorial heat target.

For each weak component C of the fixed reciprocal graph:

    d_i = sum_j A[i,j], L_C = D_C - A_C
    F_ij = 2 - triangles_ij                  (augmented unit-weight Forman)
    s = mean_{e in E}|F_e|                  (fixed graph statistic)
    Fhat_ij = F_ij / s                      (dimensionless Forman)
    P0_C = 11^T / n_C
    beta_C = mean|Fhat_C| / (1 + mean|Fhat_C|)
    t = exp(-mean|Fhat|) = exp(-1)          (fixed constant)
    Z'_C = (1-beta_C) Z_C + beta_C exp(-t L_C) Z_C

The uniform zero mode 1 is exact, so P0_C Z is preserved by the heat kernel.
beta_C=0 is Phase 1 bitwise.  A zero-Forman graph loads Phase 1 bitwise.

DEFECT NOTE (issue #1137): this module computes the custom 2-T curvature.
It is NOT standard augmented Forman-Ricci (F=4-d_i-d_j+3T); do not cite
v55/v56 results as Forman evidence.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.csgraph import connected_components

import graphcoord as GC
import graphrecip as GR

RANK = 32
SEED = 42
SECOND_ORDER = 0.5
PHASE1_REL = ("results", "research", "issue956", "graphrecip_k64_base_coords.npz")
TARGET_REL = ("results", "research", "issue1134", "target", "motif_recip_formannorm_coords.npz")
IDENTITY_REL = ("results", "research", "issue1134", "target", "target_identity.json")
SCHEMA = "genrec.issue1134.formannorm/1"
RULE_ID = "formannorm.v1.dimensionless_forman_comb_heat"
EPS = 1e-12
HEAT_TIME = float(np.exp(-1.0))


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "stage2_RQ-VAE").is_dir() and (candidate / "results").is_dir():
            return candidate
    raise FileNotFoundError("repo root not found")


ROOT = _repo_root()


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def edge_curvatures(graph) -> dict:
    """Augmented Forman curvature F(e)=2-#triangles and Fhat=F/mean|F|."""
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
        forman = 2.0 - common.astype(np.float64)
    else:
        forman = np.zeros(0, dtype=np.float64)
    scale = float(np.mean(np.abs(forman))) if len(forman) else 0.0
    normalized = forman / scale if scale > EPS else np.zeros_like(forman)
    return {"adjacency": a, "edges": edges, "edge_curvatures": normalized,
            "forman": forman, "forman_scale": scale,
            "valid": valid, "degree": degree,
            "mean_abs_edge_curvature": 1.0 if scale > EPS else 0.0}


def combinatorial_laplacian(a: sparse.csr_matrix) -> tuple[sparse.csr_matrix, np.ndarray]:
    a = sparse.csr_matrix(a, dtype=np.float64)
    degree = np.asarray(a.sum(axis=1)).ravel().astype(np.float64)
    l = sparse.diags(degree) - a
    l = ((l + l.T) * 0.5).tocsr()
    l.sum_duplicates(); l.sort_indices()
    return l, degree.astype(np.int64)


def component_heat(l: sparse.csr_matrix, z: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return H_t Z and the PSD heat matrix for one induced component."""
    if t <= 0 or not np.isfinite(t):
        raise ValueError("heat time must be positive and finite")
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != RANK:
        raise ValueError("component coordinates must be rank-32")
    dense = np.asarray(l.toarray(), dtype=np.float64)
    dense = 0.5 * (dense + dense.T)
    values, vectors = eigh(dense, driver="evr")
    values = np.asarray(values, dtype=np.float64)
    vectors = np.asarray(vectors, dtype=np.float64)
    weights = np.exp(-float(t) * values)
    if not np.isfinite(values).all() or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("component heat spectrum is not finite/positive")
    h = (vectors * weights[None, :]) @ vectors.T
    if not np.allclose(h, h.T, atol=1e-10):
        raise ValueError("component heat matrix is not symmetric")
    transformed = h @ z
    return transformed, h, values


def component_betas(cal: dict, labels: np.ndarray, full_labels: np.ndarray, ncomp: int) -> np.ndarray:
    sums = np.zeros(ncomp, dtype=np.float64)
    counts = np.zeros(ncomp, dtype=np.int64)
    edges, kappa = cal["edges"], cal["edge_curvatures"]
    for (i, j), value in zip(edges, kappa):
        li, lj = int(full_labels[int(i)]), int(full_labels[int(j)])
        if li >= 0 and li == lj:
            sums[li] += abs(float(value)); counts[li] += 1
    means = np.zeros(ncomp, dtype=np.float64)
    means[counts > 0] = sums[counts > 0] / counts[counts > 0]
    betas = means / (1.0 + means)
    if np.any(~np.isfinite(betas)) or np.any(betas < 0.0) or np.any(betas >= 1.0):
        raise ValueError("component beta must be finite and in [0,1)")
    if int(labels.max()) + 1 != ncomp:
        raise ValueError("component labels are not contiguous")
    return betas


def _zero_mode_matrix(a: sparse.csr_matrix) -> np.ndarray:
    """Uniform zero mode v = 1/sqrt(n) and P0 = 11^T/n."""
    n = int(a.shape[0])
    if n <= 0:
        raise ValueError("empty component")
    v = np.ones(n, dtype=np.float64) / np.sqrt(float(n))
    return np.outer(v, v)


def _zero_projection_error(labels: np.ndarray, z: np.ndarray, a: sparse.csr_matrix,
                           coords: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> float:
    """Max P0 error before/after the Phase 1 column affine transform."""
    err = 0.0
    for c in range(int(labels.max()) + 1):
        idx = np.flatnonzero(labels == c)
        p0 = _zero_mode_matrix(a[idx][:, idx])
        err = max(err, float(np.max(np.abs(p0 @ coords[idx] - p0 @ ((z[idx] - mu) / sd)))))
    return err


def compose_target(labels: np.ndarray, z: np.ndarray, a: sparse.csr_matrix,
                   l: sparse.csr_matrix, t: float,
                   betas: np.ndarray) -> tuple[np.ndarray, dict]:
    """Compose Z' while preserving the uniform zero-mode projection."""
    z = np.asarray(z, dtype=np.float64)
    ncomp = int(labels.max()) + 1
    if z.shape != (labels.size, RANK) or betas.shape != (ncomp,):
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
        hc, _, _ = component_heat(lc, z[idx], t)
        h_all[idx] = hc
        out[idx] = (1.0 - float(betas[c])) * z[idx] + float(betas[c]) * hc
        p0_error = max(p0_error, float(np.max(np.abs(p0 @ (out[idx] - z[idx])))))
    if not np.isfinite(out).all():
        raise ValueError("component target is not finite")
    if p0_error > 1e-10:
        raise ValueError("zero-mode projection is not preserved")
    return out, {"h": h_all, "zero_mode_projection_error": p0_error}


def build_target(graph, item_ids, *, zero_gate: bool = False) -> tuple[dict, dict]:
    item_ids = np.asarray(item_ids, dtype=np.int64)
    cal = edge_curvatures(graph)
    kappa_mean = float(cal["forman_scale"])
    if zero_gate or kappa_mean <= EPS:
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
                    "zero_mode_anchor": "P0=11^T/n; beta=0 is Phase1 bitwise; Fhat=F/mean|F|; t=exp(-1)",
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
    t = HEAT_TIME
    full_labels = np.full(cal["adjacency"].shape[0], -1, dtype=np.int64)
    full_labels[np.flatnonzero(valid)] = labels
    betas = component_betas(cal, labels, full_labels, ncomp)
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
    identity = {"schema": SCHEMA, "rule_id": RULE_ID, "gate": "curvature_component_heat",
                "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
                "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256,
                "valid": int(valid.sum()), "seed": SEED, "rank": RANK, "second_order": SECOND_ORDER,
                "edges": int(len(cal["edges"])), "mean_abs_edge_curvature": 1.0,
                "forman_scale": kappa_mean,
                "heat_time": t, "components": int(ncomp),
                "component_sizes": [int(x) for x in np.bincount(labels)],
                "beta_min": float(betas.min()), "beta_max": float(betas.max()),
                "beta_mean": float(betas.mean()), "beta_zero_components": int((betas == 0).sum()),
                "zero_mode_projection_error": float(blocks["zero_mode_projection_error"]),
                "zero_mode_projection_error_after_standardize": float(p0_after),
                "zero_mode_anchor": "P0=11^T/n; beta=0 is Phase1 bitwise; Fhat=F/mean|F|; t=exp(-1)",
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
        raise ValueError("formannorm target sha mismatch")
    return identity
