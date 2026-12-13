"""v63 Stage-2 hypothesis prototype: cell-locked curvature target transport.

This module is an evidence prototype, not a production trainer.  It implements
the operator frozen in ``CONTRACT.md``:

    T_kappa = T0 + (H_t(W(kappa)) - H_t(W(1))) T0
    T63     = P_c(T0), with one order-preserving permutation per (L1,L2) cell

The permutation is built from curvature-diffused coordinates and preserves the
multiset of Phase-1 target rows inside every frozen prefix cell.  The zero-flow
path is a hard bitwise copy of T0 (eta=0, all kappa=0, or constant kappa).
"""
from __future__ import annotations

import hashlib

import numpy as np
from scipy import sparse
from scipy.special import iv


def sha256(array) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(array)).tobytes()).hexdigest()


def _validate_adjacency(adjacency) -> sparse.csr_matrix:
    a = (adjacency.tocsr() if sparse.issparse(adjacency)
         else sparse.csr_matrix(np.asarray(adjacency, dtype=np.float64)))
    a = a.astype(np.float64)
    if a.shape[0] != a.shape[1]:
        raise ValueError("adjacency must be square")
    if (a - a.T).nnz != 0:
        raise ValueError("adjacency must be symmetric")
    a = a.copy()
    a.setdiag(0.0)
    a.eliminate_zeros()
    return a


def forman_orth(adjacency) -> dict:
    """Degree-stratified orthogonal Forman-Ricci curvature."""
    a = _validate_adjacency(adjacency)
    binary = a.copy()
    binary.data = np.ones_like(binary.data)
    degree = np.asarray(binary.sum(axis=1)).ravel()
    upper = sparse.triu(binary, k=1).tocoo()
    u = upper.row.astype(np.int64)
    v = upper.col.astype(np.int64)
    if u.size == 0:
        return {"u": u, "v": v, "F": np.zeros(0), "F_orth": np.zeros(0), "degree": degree}
    common = np.asarray(binary[u].multiply(binary[v]).sum(axis=1)).ravel()
    raw = 4.0 - (degree[u] + degree[v]).astype(np.float64) + 3.0 * common
    strata = np.stack([np.minimum(degree[u], degree[v]),
                       np.maximum(degree[u], degree[v])], axis=1).astype(np.int64)
    _, stratum_ids = np.unique(strata, axis=0, return_inverse=True)
    counts = np.bincount(stratum_ids, minlength=int(stratum_ids.max()) + 1).astype(np.float64)
    sums = np.bincount(stratum_ids, weights=raw, minlength=counts.size)
    orth = raw - (sums / np.maximum(counts, 1.0))[stratum_ids]
    return {"u": u, "v": v, "F": raw, "F_orth": orth, "degree": degree}


def curvature_weights(kappa, *, eta=None) -> tuple[np.ndarray, float]:
    kappa = np.asarray(kappa, dtype=np.float64)
    if kappa.ndim != 1:
        raise ValueError("kappa must be one-dimensional")
    if kappa.size == 0:
        return np.zeros(0, dtype=np.float64), 0.0
    mean_abs = float(np.mean(np.abs(kappa)))
    eta = (1.0 / mean_abs) if (eta is None and mean_abs > 0.0) else (0.0 if eta is None else float(eta))
    if eta < 0.0:
        raise ValueError("eta must be non-negative")
    if eta == 0.0 or mean_abs == 0.0:
        return np.ones_like(kappa), eta
    w = np.exp(np.clip(-eta * kappa, -50.0, 50.0))
    if float(np.std(w)) == 0.0:
        return np.ones_like(kappa), eta
    return w / float(np.mean(w)), eta


def degree_confound(u, v, weights, degree) -> dict:
    """Pearson and Spearman absolute degree confounding of edge weights."""
    from scipy.stats import spearmanr
    w = np.asarray(weights, dtype=np.float64)
    d = np.asarray(degree, dtype=np.float64)
    dsum = d[np.asarray(u, dtype=np.int64)] + d[np.asarray(v, dtype=np.int64)]
    if w.size == 0 or float(np.std(w)) == 0.0 or float(np.std(dsum)) == 0.0:
        return {"pearson": 0.0, "spearman": 0.0}
    pearson = abs(float(np.corrcoef(w, dsum)[0, 1]))
    spearman = abs(float(spearmanr(w, dsum).statistic))
    if not np.isfinite(pearson) or not np.isfinite(spearman):
        raise ValueError("non-finite degree confound")
    return {"pearson": pearson, "spearman": spearman}


def normalized_laplacian(n: int, u, v, weights) -> sparse.csr_matrix:
    u = np.asarray(u, dtype=np.int64)
    v = np.asarray(v, dtype=np.int64)
    w = np.asarray(weights, dtype=np.float64)
    if w.size == 0:
        return sparse.csr_matrix((n, n), dtype=np.float64)
    graph = sparse.coo_matrix(
        (np.concatenate([w, w]), (np.concatenate([u, v]), np.concatenate([v, u]))),
        shape=(n, n),
    ).tocsr()
    graph.setdiag(0.0)
    graph.eliminate_zeros()
    degree = np.asarray(graph.sum(axis=1)).ravel()
    inv = np.zeros_like(degree)
    positive = degree > 0.0
    inv[positive] = 1.0 / np.sqrt(degree[positive])
    return (sparse.eye(n, format="csr") - sparse.diags(inv) @ graph @ sparse.diags(inv)).tocsr()


def spectral_max(laplacian) -> float:
    n = laplacian.shape[0]
    if n <= 2:
        return float(np.max(np.linalg.eigvalsh(laplacian.toarray()))) if n else 0.0
    from scipy.sparse.linalg import eigsh
    values = eigsh(laplacian.astype(np.float64), k=1, which="LM", tol=1e-10,
                   return_eigenvectors=False)
    return float(np.max(values))


def heat_apply(laplacian, x: np.ndarray, t: float, *, k: int = 64,
               lambda_max: float | None = None) -> np.ndarray:
    """Chebyshev approximation of exp(-t L) x; fixed k, no tuning."""
    x = np.asarray(x, dtype=np.float64)
    if x.shape[0] != laplacian.shape[0]:
        raise ValueError("x and Laplacian disagree")
    if t == 0.0:
        return x.copy()
    lam = float(lambda_max) if lambda_max is not None else spectral_max(laplacian)
    if not np.isfinite(lam) or lam <= 1e-14:
        return x.copy()
    scaled = (2.0 / lam) * laplacian - sparse.eye(laplacian.shape[0], format="csr")
    a = 0.5 * t * lam
    coeff = [float(iv(0, a))]
    for j in range(1, k + 1):
        coeff.append(2.0 * ((-1.0) ** j) * float(iv(j, a)))
    t0 = x
    t1 = scaled @ x
    acc = coeff[0] * t0 + coeff[1] * t1
    prev, cur = t0, t1
    for j in range(2, k + 1):
        nxt = 2.0 * (scaled @ cur) - prev
        acc = acc + coeff[j] * nxt
        prev, cur = cur, nxt
    return np.exp(-a) * acc


def curvature_diffused_target(adjacency, t0, *, kappa_override=None,
                              eta=None) -> tuple[np.ndarray, dict]:
    """Return T_kappa and its identity; zero flow is an exact T0 copy."""
    t0 = np.asarray(t0, dtype=np.float64)
    a = _validate_adjacency(adjacency)
    if t0.ndim != 2 or t0.shape[0] != a.shape[0]:
        raise ValueError("T0 must be [nodes, dim]")
    fr = forman_orth(a)
    kappa = (fr["F_orth"] if kappa_override is None
             else np.asarray(kappa_override, dtype=np.float64))
    if kappa.shape != fr["u"].shape:
        raise ValueError("kappa shape mismatch")
    # Closed eta; zero and constant curvature are hard zero-flow identities.
    if kappa.size == 0 or float(np.ptp(kappa)) == 0.0:
        return t0.copy(), {"eta": 0.0, "zero_flow": True, "kappa_sha256": sha256(kappa)}
    weights, eta = curvature_weights(kappa, eta=eta)
    if eta == 0.0:
        return t0.copy(), {"eta": 0.0, "zero_flow": True, "kappa_sha256": sha256(kappa)}
    l0 = normalized_laplacian(a.shape[0], fr["u"], fr["v"], np.ones_like(kappa))
    lk = normalized_laplacian(a.shape[0], fr["u"], fr["v"], weights)
    lam0 = spectral_max(l0)
    if not np.isfinite(lam0) or lam0 <= 1e-14:
        return t0.copy(), {"eta": eta, "zero_flow": True, "kappa_sha256": sha256(kappa)}
    lamk = spectral_max(lk)
    if not np.isfinite(lamk):
        raise ValueError("non-finite lambda_max(L(kappa))")
    # Certified global spectral bound of the normalized Laplacian.  This is
    # an independent bound, not max(lam0, lamk), so the assertion below is
    # falsifiable; the canonical reciprocal graph additionally satisfies
    # lamk <= lam0 + 1e-10 and the tests check that inequality directly.
    lam_upper = 2.0
    if lamk > lam_upper + 1e-10:
        raise ValueError(
            f"lambda_max(L(kappa))={lamk:.12g} exceeds certified upper bound {lam_upper}")
    t = 1.0 / lam0
    h0 = heat_apply(l0, t0, t, lambda_max=lam_upper)
    hk = heat_apply(lk, t0, t, lambda_max=lam_upper)
    out = t0 + (hk - h0)
    return out, {
        "eta": eta, "zero_flow": False, "t": t, "lambda_max": lam_upper,
        "lambda_max_upper": lam_upper,
        "lambda_max_zero": lam0, "lambda_max_curvature": lamk,
        "kappa_sha256": sha256(kappa), "weight_sha256": sha256(weights),
        "target_delta_sha256": sha256(out - t0),
    }


def _projection(t0_cell: np.ndarray) -> np.ndarray | None:
    centered = np.asarray(t0_cell, dtype=np.float64)
    centered = centered - centered.mean(axis=0, keepdims=True)
    if centered.shape[0] < 2:
        return None
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    if singular.size == 0 or float(singular[0]) <= 1e-12:
        return None
    # Degenerate top direction: do not pick an arbitrary basis vector.
    if singular.size > 1 and float(singular[0] - singular[1]) <= 1e-12:
        return None
    vector = np.asarray(vt[0], dtype=np.float64)
    pivot = int(np.argmax(np.abs(vector)))
    if vector[pivot] < 0.0:
        vector = -vector
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0.0 else None


def prefix_cell_permutation(t0, t_diff, prefix_tokens, valid=None) -> tuple[np.ndarray, dict]:
    """Permute T0 rows inside each frozen (L1,L2) prefix cell.

    ``T63[source_rank_k] = T0[diffused_rank_k]``; the output is therefore a
    row permutation of T0 inside every cell.  If T_diff is bitwise T0, the
    output is a bitwise copy of T0.
    """
    t0 = np.asarray(t0, dtype=np.float64)
    t_diff = np.asarray(t_diff, dtype=np.float64)
    prefix = np.asarray(prefix_tokens, dtype=np.int64)
    if t0.ndim != 2 or t0.shape != t_diff.shape or prefix.shape != (t0.shape[0], 2):
        raise ValueError("target/prefix shape mismatch")
    if valid is None:
        valid = np.ones(t0.shape[0], dtype=bool)
    valid = np.asarray(valid, dtype=bool)
    if valid.shape != (t0.shape[0],):
        raise ValueError("valid mask shape mismatch")
    if np.array_equal(t_diff, t0):
        return t0.copy(), {"identity": True, "cells": 0, "moved_rows": 0}
    out = t0.copy()
    cells = np.unique(prefix[valid], axis=0)
    moved = 0
    for cell in cells:
        idx = np.flatnonzero(valid & np.all(prefix == cell, axis=1))
        if idx.size < 2:
            continue
        direction = _projection(t0[idx])
        if direction is None:
            continue
        source = t0[idx] @ direction
        diffused = t_diff[idx] @ direction
        source_order = np.lexsort((idx, source))
        diffused_order = np.lexsort((idx, diffused))
        target_rows = idx[diffused_order]
        out[idx[source_order]] = t0[target_rows]
        moved += int(np.any(out[idx] != t0[idx], axis=1).sum())
    return out, {"identity": moved == 0, "cells": int(cells.shape[0]), "moved_rows": moved}


def cell_locked_sid(sid, t0, t_diff, prefix_tokens, valid=None) -> np.ndarray:
    """Apply the same per-cell rank transport to the complete suffix.

    L1/L2 columns are copied; the (L3,L4,...) suffix multiset in each prefix
    cell is preserved.  If ``t_diff`` is bitwise ``t0``, the result is a
    bitwise copy of the Phase-1 SID.
    """
    sid = np.asarray(sid, dtype=np.int64)
    t0 = np.asarray(t0, dtype=np.float64)
    t_diff = np.asarray(t_diff, dtype=np.float64)
    prefix = np.asarray(prefix_tokens, dtype=np.int64)
    if sid.ndim != 2 or sid.shape[1] < 3 or sid.shape[0] != t0.shape[0]:
        raise ValueError("SID/target shape mismatch")
    if t0.shape != t_diff.shape or prefix.shape != (t0.shape[0], 2):
        raise ValueError("target/prefix shape mismatch")
    if valid is None:
        valid = np.ones(t0.shape[0], dtype=bool)
    valid = np.asarray(valid, dtype=bool)
    if valid.shape != (t0.shape[0],):
        raise ValueError("valid mask shape mismatch")
    if np.array_equal(t_diff, t0):
        return sid.copy()
    out = sid.copy()
    for cell in np.unique(prefix[valid], axis=0):
        idx = np.flatnonzero(valid & np.all(prefix == cell, axis=1))
        if idx.size < 2:
            continue
        direction = _projection(t0[idx])
        if direction is None:
            continue
        source_order = np.lexsort((idx, t0[idx] @ direction))
        diffused_order = np.lexsort((idx, t_diff[idx] @ direction))
        out[idx[source_order], 2:] = sid[idx[diffused_order], 2:]
    return out


def off_target(t0) -> np.ndarray:
    """The only zero-flow export path: the frozen Phase-1 target, bitwise."""
    return np.array(t0, copy=True)


def off_sid(sid) -> np.ndarray:
    """The zero-flow SID path: the frozen Phase-1 four-code SID, bitwise."""
    return np.array(sid, copy=True)


def l3_target_loss(head, features, target, valid, *, weight: float = 1.0):
    """MSE on the frozen target; used by the v63 trainer only."""
    import torch
    mask = valid.to(dtype=torch.bool)
    if int(mask.sum()) == 0:
        return features.sum() * 0.0
    pred = head(features)
    return float(weight) * torch.nn.functional.mse_loss(pred[mask], target[mask])
