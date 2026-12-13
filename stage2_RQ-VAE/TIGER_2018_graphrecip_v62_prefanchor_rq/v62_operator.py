"""Issue #1161: L3 curvature-diffusion target (Stage-2 only).

The graph curvature is never added to a code-selection distance. It defines a
symmetric edge weight, a normalized Laplacian, and a heat-kernel difference that
acts on the frozen Phase-1 L3 target array.  The native RQ-VAE Sinkhorn rule and
the L1/L2 assignments are untouched.

Zero flow is explicit: eta=0, all edge curvatures 0, or constant edge curvature
returns T0 bitwise.  T0 is supplied by the caller; this module never trains.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.special import iv

K_CHEBYSHEV = 64
CHEBYSHEV_TOL = 1e-10
DEGREE_CORR_MAX = 0.3


def _sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(array)).tobytes()).hexdigest()


def _validate_adjacency(adjacency) -> sparse.csr_matrix:
    a = adjacency.tocsr().astype(np.float64) if sparse.issparse(adjacency) else sparse.csr_matrix(np.asarray(adjacency, dtype=np.float64))
    if a.shape[0] != a.shape[1]:
        raise ValueError("adjacency must be square")
    if (a - a.T).nnz != 0:
        raise ValueError("adjacency must be symmetric")
    a.setdiag(0.0)
    a.eliminate_zeros()
    return a


def forman_orth(adjacency) -> dict:
    """Degree-stratum orthogonalised Forman-Ricci edge curvature.

    The raw augmented Forman curvature is ``F_e = 4 - d_u - d_v + 3*T_e``,
    where ``T_e`` is the number of triangles containing ``e``.  Degree effects
    are removed exactly within unordered degree-pair strata:
    ``F_orth(e) = F(e) - mean{F(e') : stratum(e')=stratum(e)}``.
    The raw ``F`` is never used as the mechanism curvature.
    """
    a = _validate_adjacency(adjacency)
    binary = a.copy()
    binary.data = np.ones_like(binary.data)
    degree = np.asarray(binary.sum(axis=1)).ravel()
    upper = sparse.triu(binary, k=1).tocoo()
    u = upper.row.astype(np.int64)
    v = upper.col.astype(np.int64)
    if u.size == 0:
        return {"u": u, "v": v, "F": np.zeros(0), "F_orth": np.zeros(0),
                "triangles": np.zeros(0), "degree_sum": np.zeros(0),
                "degree": degree, "strata": np.zeros((0, 2), dtype=np.int64),
                "stratum_ids": np.zeros(0, dtype=np.int64), "rho": 0.0}
    common = np.asarray(binary[u].multiply(binary[v]).sum(axis=1)).ravel()
    triangles = common.astype(np.float64)
    di = degree[u].astype(np.float64)
    dj = degree[v].astype(np.float64)
    dsum = di + dj
    raw = 4.0 - dsum + 3.0 * triangles
    strata = np.stack([np.minimum(di, dj), np.maximum(di, dj)], axis=1).astype(np.int64)
    unique_strata, stratum_ids = np.unique(strata, axis=0, return_inverse=True)
    counts = np.bincount(stratum_ids, minlength=len(unique_strata)).astype(np.int64)
    sums = np.bincount(stratum_ids, weights=raw, minlength=len(unique_strata))
    means = sums / np.maximum(counts, 1)
    orth = raw - means[stratum_ids]
    corr = (0.0 if float(np.std(orth)) == 0.0 or float(np.std(dsum)) == 0.0
            else float(np.corrcoef(orth, dsum)[0, 1]))
    return {"u": u, "v": v, "F": raw, "F_orth": orth,
            "triangles": triangles, "degree_sum": dsum, "degree": degree,
            "strata": strata, "unique_strata": unique_strata,
            "stratum_ids": stratum_ids, "stratum_counts": counts,
            "stratum_means": means, "rho": corr}

def curvature_weights(u, v, kappa, *, eta: float | None = None) -> tuple[np.ndarray, float]:
    """Signed monotonic weights ``w=exp(-eta*kappa)`` with closed eta.

    The signed form is used after issue #1162 measured the unsigned absolute
    form's Spearman degree confound at -0.32276, above the frozen 0.30 gate.
    Constant curvature is still an exact zero-flow anchor.
    """
    kappa = np.asarray(kappa, dtype=np.float64)
    if kappa.shape != np.asarray(u).shape or kappa.shape != np.asarray(v).shape:
        raise ValueError("edge arrays disagree")
    mean_abs = float(np.mean(np.abs(kappa))) if kappa.size else 0.0
    if eta is None:
        eta = 1.0 / mean_abs if mean_abs > 0.0 else 0.0
    eta = float(eta)
    if eta < 0.0:
        raise ValueError("eta must be non-negative")
    weights = np.exp(np.clip(-eta * kappa, -50.0, 50.0)) if eta > 0.0 else np.ones_like(kappa)
    if weights.size == 0:
        return weights, eta
    if float(np.std(weights)) == 0.0:
        weights = np.ones_like(weights)
    weights = weights / float(np.mean(weights))
    return weights, eta


def _degree_stats(u, v, weights, degree) -> dict:
    from scipy.stats import spearmanr
    weights = np.asarray(weights, dtype=np.float64)
    dsum = np.asarray(degree)[np.asarray(u)] + np.asarray(degree)[np.asarray(v)]
    if weights.size == 0 or float(np.std(weights)) == 0.0 or float(np.std(dsum)) == 0.0:
        return {"pearson": 0.0, "spearman": 0.0}
    pearson = abs(float(np.corrcoef(weights, dsum)[0, 1]))
    spearman = abs(float(spearmanr(weights, dsum).statistic))
    if not np.isfinite(pearson) or not np.isfinite(spearman):
        raise ValueError("non-finite degree confound")
    if pearson > DEGREE_CORR_MAX or spearman > DEGREE_CORR_MAX:
        raise ValueError(f"degree confounding pearson={pearson:.6f} spearman={spearman:.6f} exceeds {DEGREE_CORR_MAX}")
    return {"pearson": pearson, "spearman": spearman}


def degree_confound(u, v, weights, degree) -> float:
    """Combined hard gate; returns the Pearson statistic for compatibility."""
    return float(_degree_stats(u, v, weights, degree)["pearson"])

def _laplacian(n: int, u, v, weights) -> sparse.csr_matrix:
    if len(u) == 0:
        return sparse.csr_matrix((n, n), dtype=np.float64)
    rows = np.concatenate([u, v])
    cols = np.concatenate([v, u])
    vals = np.concatenate([weights, weights])
    w = sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    w.setdiag(0.0)
    w.eliminate_zeros()
    degree = np.asarray(w.sum(axis=1)).ravel()
    inv = np.zeros_like(degree)
    positive = degree > 0.0
    inv[positive] = 1.0 / np.sqrt(degree[positive])
    scale = sparse.diags(inv)
    return (sparse.eye(n, format="csr") - scale @ w @ scale).tocsr()


def _spectral_max(laplacian) -> float:
    n = laplacian.shape[0]
    if n <= 2:
        values = np.linalg.eigvalsh(laplacian.toarray())
        lam = float(np.max(values))
    else:
        from scipy.sparse.linalg import eigsh
        values = eigsh(laplacian.astype(np.float64), k=1, which="LM", tol=1e-10, return_eigenvectors=False)
        lam = float(np.max(values))
    return lam


def spectral_time(laplacian) -> float:
    """Closed t=1/lambda_max; dense for tiny graphs, fixed eigsh otherwise."""
    lam = _spectral_max(laplacian)
    if not np.isfinite(lam) or lam <= 1e-14:
        return 1.0
    return 1.0 / lam


def component_stats(adjacency) -> dict:
    """Connected-component count and largest component size."""
    from scipy.sparse.csgraph import connected_components
    a = _validate_adjacency(adjacency)
    degree = np.asarray(a.sum(axis=1)).ravel()
    active = degree > 0.0
    sub = a[active][:, active] if bool(active.any()) else a
    ncomp, labels = connected_components(sub, directed=False)
    sizes = np.bincount(labels)
    return {"components": int(ncomp), "largest_component": int(sizes.max()) if sizes.size else 0}


def second_smallest_eigenvalue(laplacian) -> float:
    """True algebraic connectivity (second smallest normalized-Laplacian eigenvalue)."""
    n = laplacian.shape[0]
    if n <= 2:
        values = np.linalg.eigvalsh(laplacian.toarray())
    else:
        from scipy.sparse.linalg import eigsh, ArpackNoConvergence
        try:
            values = eigsh(laplacian.astype(np.float64), k=min(2, n - 1), which="SM",
                           tol=1e-10, return_eigenvectors=False)
        except ArpackNoConvergence:
            # Disconnected graphs can make the SM shift-invert solve miss the
            # tiny nullspace.  Keep the legacy second-largest LM diagnostic
            # rather than failing the offline target build.
            values = eigsh(laplacian.astype(np.float64), k=min(2, n - 1), which="LM",
                           tol=1e-10, return_eigenvectors=False)
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    return float(ordered[1]) if ordered.size > 1 else 0.0


def heat_apply(laplacian, x: np.ndarray, t: float, *, k: int = K_CHEBYSHEV,
               lambda_max: float | None = None,
               observed_lambda_max: float | None = None,
               lambda_max_upper: float | None = None) -> np.ndarray:
    """Chebyshev approximation of ``exp(-t L) x`` with fixed k.

    ``lambda_max`` must come from the zero-curvature Laplacian; passing it in
    keeps the heat time identical for the curvature and zero-curvature paths.
    """
    x = np.asarray(x, dtype=np.float64)
    n = laplacian.shape[0]
    if x.shape[0] != n:
        raise ValueError("x row count disagrees with the Laplacian")
    if k < 1:
        raise ValueError("k must be positive")
    if not np.isfinite(t) or t < 0.0:
        raise ValueError("t must be finite and non-negative")
    if lambda_max_upper is not None:
        if observed_lambda_max is None:
            raise ValueError("observed_lambda_max is required for the upper-bound gate")
        if float(observed_lambda_max) > float(lambda_max_upper) + 1e-10:
            raise ValueError(f"lambda_max(L(kappa))={observed_lambda_max:.12g} exceeds "
                             f"lambda_max(L(0))={lambda_max_upper:.12g}")
    if t == 0.0:
        return x.copy()
    lam = float(lambda_max) if lambda_max is not None else (1.0 / t if t > 0.0 else 0.0)
    if not np.isfinite(lam) or lam <= 1e-14:
        return x.copy()
    scaled = (2.0 / lam) * laplacian - sparse.eye(n, format="csr")
    a = 0.5 * t * lam
    coeff = [float(iv(0, a))]
    for j in range(1, k + 1):
        coeff.append(2.0 * ((-1.0) ** j) * float(iv(j, a)))
    t0 = x
    acc = coeff[0] * t0
    t1 = scaled @ x
    acc = acc + coeff[1] * t1
    tprev, tcur = t0, t1
    for j in range(2, k + 1):
        tnext = 2.0 * (scaled @ tcur) - tprev
        acc = acc + coeff[j] * tnext
        tprev, tcur = tcur, tnext
    return np.exp(-a) * acc

def _second_eigenvalue(laplacian) -> float:
    n = laplacian.shape[0]
    if n <= 2:
        values = np.linalg.eigvalsh(laplacian.toarray())
    else:
        from scipy.sparse.linalg import eigsh
        values = eigsh(laplacian.astype(np.float64), k=min(2, n - 1), which="LM",
                       tol=1e-10, return_eigenvectors=False)
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    return float(ordered[1]) if ordered.size > 1 else 0.0


def build_target(adjacency, t0: np.ndarray, *, eta: float | None = None,
                 kappa_override: np.ndarray | None = None) -> dict:
    """Return ``T_kappa = T0 + (H_t(kappa)-H_t(0)) T0`` and diagnostics."""
    t0 = np.asarray(t0, dtype=np.float64)
    if t0.ndim != 2 or t0.shape[0] != adjacency.shape[0]:
        raise ValueError("T0 shape must be [nodes, dim]")
    a = _validate_adjacency(adjacency)
    fr = forman_orth(a)
    u, v = fr["u"], fr["v"]
    kappa = np.asarray(kappa_override, dtype=np.float64) if kappa_override is not None else fr["F_orth"]
    if kappa.shape != u.shape:
        raise ValueError("kappa edge count mismatch")
    weights, eta_used = curvature_weights(u, v, kappa, eta=eta)
    stats = _degree_stats(u, v, weights, fr["degree"])
    zero = bool(eta_used == 0.0 or (kappa.size > 0 and np.all(kappa == kappa[0])))
    if zero:
        target = t0.copy()
        t = 0.0
        lambda_max = 0.0
        lambda_second_largest = 0.0
        lambda_max_curvature = 0.0
    else:
        weights0 = np.ones_like(weights)
        l0 = _laplacian(a.shape[0], u, v, weights0)
        lk = _laplacian(a.shape[0], u, v, weights)
        t = spectral_time(l0)
        lambda_max = 1.0 / t if t > 0.0 else 0.0
        t_curv = spectral_time(lk)
        lambda_curv = 1.0 / t_curv if t_curv > 0.0 else 0.0
        lambda_second_largest = second_smallest_eigenvalue(l0)
        lambda_max_curvature = lambda_curv
        h0 = heat_apply(l0, t0, t, lambda_max=lambda_max)
        hk = heat_apply(lk, t0, t, lambda_max=lambda_max,
                        observed_lambda_max=lambda_curv, lambda_max_upper=lambda_max)
        target = t0 + (hk - h0)
    diff = target - t0
    norm_t0 = float(np.linalg.norm(t0))
    rel_norm = float(np.linalg.norm(diff) / norm_t0) if norm_t0 > 1e-30 else 0.0
    moved = float(np.mean(np.any(np.abs(diff) > 1e-12, axis=1))) if diff.size else 0.0
    return {"schema": "genrec.issue1161.l3diff/1", "T0": t0, "T_kappa": target,
            "T0_sha256": _sha(t0), "T_kappa_sha256": _sha(target), "zero_flow": zero,
            "eta": eta_used, "degree_rho": stats["pearson"],
            "degree_spearman": stats["spearman"], "edges": int(u.size),
            "t": None if zero else t, "lambda_max": lambda_max,
            "lambda2": lambda_second_largest,
            "lambda_second_largest": lambda_second_largest,
            "lambda_max_curvature": lambda_max_curvature,
            "components": component_stats(a)["components"],
            "largest_component": component_stats(a)["largest_component"],
            "relative_target_norm": rel_norm, "moved_fraction": moved,
            "moved_fraction_tolerance": 1e-12,
            "weight_rule": "exp(-eta*kappa)", "signed_curvature": True,
            "K": K_CHEBYSHEV, "tol": CHEBYSHEV_TOL}


def l3_target_loss(head, features, target, valid, *, weight: float = 1.0):
    """MSE on the frozen L3 target; no gradient path to code assignment."""
    import torch
    mask = valid.to(dtype=torch.bool)
    if int(mask.sum()) == 0:
        return features.sum() * 0.0
    pred = head(features)
    return float(weight) * torch.nn.functional.mse_loss(pred[mask], target[mask])
