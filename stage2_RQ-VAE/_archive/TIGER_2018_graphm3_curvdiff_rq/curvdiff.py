"""Issue #545: adaptive constant-curvature product-manifold motif-diffusion embedding.

The frozen target of #488 is ``Y0 = standardize(SVD_32(G))`` where
``G = S + 0.5 S^2`` is the normalized two-hop diffusion of the triangle-motif
graph.  This module fits a 4x8 constant-curvature product-manifold embedding of
the same nodes to the *exact* full-spectrum distances ``||G_u - G_v||``:

    y_u in T_0 M = R^{4x8},   c_k = CMAX * tanh(alpha_k),
    p_u = exp_0^{c}(y_u / s),  w = (-p_u) (+) p_v,
    D_c(u,v) = sqrt(sum_k d_{c_k}(p_u,p_v)^2 + 1e-12),

minimizing the scale-invariant Huber log-ratio to ``d_diff`` plus a weak
Euclidean anchor.  ``c = 0`` reduces exactly to the Euclidean distance and
``alpha = 0`` starts at the principal-spectrum coordinates.  The optimizer
budget is fixed (seed 42, 3000 Adam steps); there is no early stopping.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

import graphcoord as GC
import graphm3 as GM3

# === Frozen mechanism constants (issue #545) ===
RANK = 32
BLOCKS = 4
BLOCK_DIM = 8
SECOND_ORDER = 0.5
CMAX = 1.0
BETA = 0.70
EPS = 1e-5
HUBER_DELTA = 0.2
ANCHOR = 1e-3
SEED = 42
PAIRS = 131072
HOLDOUT = 0.2
STEPS = 3000
LR = 1e-2
ALPHA_LR = 1e-2
ATANH_MAX = 1.0 - 1e-5

TARGET_REL = ("results", "research", "issue545", "motif_tri_curvdiff_coords.npz")
TARGET_SCHEMA = "genrec.issue545.motif_tri_curvdiff_coords/1"
TARGET_SHA256 = "d9d4183b12f0a5fec5f12310175e51e33b58591ad30db25e9dd192be126b3337"
ITEM_IDS_SHA256 = "d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d"


def _device(device=None):
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def curvatures(alpha: torch.Tensor) -> torch.Tensor:
    """Signed curvatures ``c_k = CMAX * tanh(alpha_k)`` (a 0-dim tensor stays 0-dim)."""
    return CMAX * torch.tanh(alpha)


def exp_map(v: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Unified ``C^1`` exponential map at the origin for one 8-d block.

    ``v`` has shape ``(..., 8)`` and ``c`` is a 0-dim tensor.  The positive
    branch's ``r_eff`` is the issue's anti-antipodal guard (bounded radius).
    """
    r = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    safe = torch.clamp(r, min=1e-30)
    if float(c.detach()) > EPS:
        s = math.sqrt(float(c.detach()))
        r_eff = r / (1.0 + (s * r / BETA) ** 4) ** 0.25
        factor = torch.tan(s * r_eff) / (s * safe)
        factor = torch.where(r > 0, factor, torch.ones_like(factor))
        return factor * v
    if float(c.detach()) < -EPS:
        s = math.sqrt(float(-c.detach()))
        factor = torch.tanh(s * r) / (s * safe)
        factor = torch.where(r > 0, factor, torch.ones_like(factor))
        return factor * v
    return (1.0 + c * r * r / 3.0) * v


def mobius_add(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """``x (+) y`` in the constant-curvature ball; ``c = 0`` is ``x + y``."""
    if abs(float(c.detach())) <= EPS:
        return x + y
    x2 = (x * x).sum(-1, keepdim=True)
    y2 = (y * y).sum(-1, keepdim=True)
    xy = (x * y).sum(-1, keepdim=True)
    numerator = (1.0 - 2.0 * c * xy - c * y2) * x + (1.0 + c * x2) * y
    denominator = 1.0 - 2.0 * c * xy + c * c * x2 * y2
    return numerator / denominator


def block_distance(yu: torch.Tensor, yv: torch.Tensor, c: torch.Tensor,
                   scale: torch.Tensor) -> torch.Tensor:
    """Geodesic distance between two batched 8-d tangent blocks."""
    if abs(float(c.detach())) <= EPS:
        w = (yv - yu) / scale
        nw = torch.linalg.vector_norm(w, dim=-1)
        return nw * (1.0 - c * nw * nw / 3.0)
    pu = exp_map(yu / scale, c)
    pv = exp_map(yv / scale, c)
    w = mobius_add(-pu, pv, c)
    nw = torch.linalg.vector_norm(w, dim=-1)
    if float(c.detach()) < -EPS:
        s = math.sqrt(float(-c.detach()))
        return torch.atanh(torch.clamp(s * nw, max=ATANH_MAX)) / s
    s = math.sqrt(float(c.detach()))
    return torch.atan(s * nw) / s


def manifold_distance(yu: torch.Tensor, yv: torch.Tensor, cvec: torch.Tensor,
                      scales: torch.Tensor) -> torch.Tensor:
    """Total product-manifold distance for ``(P, 32)`` tangent coordinates."""
    parts = []
    for k in range(BLOCKS):
        sl = slice(k * BLOCK_DIM, (k + 1) * BLOCK_DIM)
        parts.append(block_distance(yu[:, sl], yv[:, sl], cvec[k], scales[k]) ** 2)
    return torch.sqrt(torch.stack(parts, dim=0).sum(dim=0) + 1e-12)


def huber(x: torch.Tensor, delta: float = HUBER_DELTA) -> torch.Tensor:
    absolute = x.abs()
    return torch.where(absolute <= delta, 0.5 * x * x, delta * (absolute - 0.5 * delta))


def distortion(D: torch.Tensor, d_diff: torch.Tensor, log_gamma: torch.Tensor,
               delta: float = HUBER_DELTA) -> torch.Tensor:
    """Mean scale-invariant Huber log-ratio; invariant to ``d_diff -> k d_diff``
    together with ``log_gamma -> log_gamma - log k``."""
    return huber(torch.log(torch.exp(log_gamma) * D / d_diff), delta).mean()


def block_scales(Y: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Per-block global RMS scale over the valid nodes."""
    v = np.asarray(Y, dtype=np.float64)[np.asarray(valid, dtype=bool)]
    if v.ndim != 2 or v.shape[1] != RANK or not len(v):
        raise ValueError("Y must be (N, 32) with at least one valid row")
    return np.sqrt((v.reshape(len(v), BLOCKS, BLOCK_DIM) ** 2).mean(axis=(0, 2)))


def full_spectrum_distances(G, u: np.ndarray, v: np.ndarray,
                            chunk: int = 4096) -> np.ndarray:
    """Exact ``||G_u - G_v||`` on sparse rows (no rank truncation, no cancellation)."""
    u = np.asarray(u, dtype=np.int64)
    v = np.asarray(v, dtype=np.int64)
    if u.shape != v.shape:
        raise ValueError("pair index arrays must share a shape")
    out = np.empty(len(u), dtype=np.float64)
    for start in range(0, len(u), chunk):
        stop = min(start + chunk, len(u))
        diff = (G[u[start:stop]] - G[v[start:stop]]).tocsr()
        out[start:stop] = np.sqrt(np.asarray(diff.multiply(diff).sum(axis=1)).ravel() + 1e-12)
    return out


def sample_pairs(G, valid: np.ndarray, *, seed: int = SEED, pairs: int = PAIRS,
                 local_fraction: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic local/global pair bank and exact full-spectrum distances.

    Returns ``(u, v, d_diff, is_local)``.  ``u != v``, both endpoints valid and
    ``d_diff > 1e-9``.
    """
    from scipy import sparse

    valid = np.asarray(valid, dtype=bool)
    vidx = np.flatnonzero(valid)
    n = G.shape[0]
    local_count = int(round(pairs * local_fraction))
    global_count = int(pairs) - local_count
    rng = np.random.default_rng(int(seed))
    upper = sparse.triu(G, k=1, format="coo")
    if upper.nnz == 0:
        raise ValueError("motif diffusion has no local pair")
    take = min(local_count, upper.nnz)
    pick = rng.choice(upper.nnz, take, replace=False)
    lu = np.asarray(upper.row[pick], dtype=np.int64)
    lv = np.asarray(upper.col[pick], dtype=np.int64)
    gu = rng.choice(vidx, global_count, replace=True)
    gv = rng.choice(vidx, global_count, replace=True)
    keep = gu != gv
    gu, gv = gu[keep], gv[keep]
    u = np.concatenate([lu, gu])
    v = np.concatenate([lv, gv])
    is_local = np.concatenate([np.ones(len(lu), dtype=bool), np.zeros(len(gu), dtype=bool)])
    d_diff = full_spectrum_distances(G, u, v)
    keep = d_diff > 1e-9
    return u[keep], v[keep], d_diff[keep], is_local[keep]


def split_pairs(u, v, d_diff, is_local, *, seed: int = SEED, holdout: float = HOLDOUT):
    """Deterministic 80/20 split; returns train and held-out tuples."""
    perm = np.random.default_rng(int(seed) + 1).permutation(len(u))
    n_val = int(round(len(u) * float(holdout)))
    va, tr = perm[:n_val], perm[n_val:]
    return (u[tr], v[tr], d_diff[tr], is_local[tr]), (u[va], v[va], d_diff[va], is_local[va])


def fit_embedding(Y0: np.ndarray, u, v, d_diff, valid: np.ndarray, *,
                  steps: int = STEPS, lr: float = LR, alpha_lr: float = ALPHA_LR,
                  anchor: float = ANCHOR, seed: int = SEED, device=None,
                  init_alpha=None, init_log_gamma=None,
                  learn_curvature: bool = True) -> dict:
    """Fit ``(Y, alpha, log_gamma)`` to the given pair distances.

    ``Y0`` is (N, 32); only ``valid`` nodes receive gradients through the pair
    terms, all rows are kept for the masked output.  Deterministic full-batch
    Adam, no early stopping.
    """
    device = _device(device)
    torch.manual_seed(int(seed))
    Y0 = np.asarray(Y0, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    vidx = np.flatnonzero(valid)
    scales = block_scales(Y0, valid)
    Y = torch.tensor(Y0, dtype=torch.float64, device=device, requires_grad=True)
    alpha0 = np.zeros(BLOCKS, dtype=np.float64) if init_alpha is None else np.asarray(init_alpha, dtype=np.float64)
    alpha = torch.tensor(alpha0, dtype=torch.float64, device=device,
                         requires_grad=bool(learn_curvature))
    iu = torch.as_tensor(np.asarray(u, dtype=np.int64), device=device)
    iv = torch.as_tensor(np.asarray(v, dtype=np.int64), device=device)
    tdd = torch.as_tensor(np.asarray(d_diff, dtype=np.float64), device=device)
    vid = torch.as_tensor(vidx.astype(np.int64), device=device)
    y0v = torch.tensor(Y0[vidx], dtype=torch.float64, device=device)
    st = torch.tensor(scales, dtype=torch.float64, device=device)
    with torch.no_grad():
        d0 = manifold_distance(Y[iu], Y[iv], curvatures(alpha), st)
        if init_log_gamma is None:
            log_gamma0 = float(torch.median(torch.log(tdd / d0)))
        else:
            log_gamma0 = float(init_log_gamma)
    log_gamma = torch.tensor(log_gamma0, dtype=torch.float64, device=device, requires_grad=True)
    groups = [{"params": [Y, log_gamma], "lr": float(lr)}]
    if learn_curvature:
        groups.append({"params": [alpha], "lr": float(alpha_lr)})
    optimizer = torch.optim.Adam(groups)
    history = []
    for step in range(int(steps)):
        optimizer.zero_grad(set_to_none=True)
        cvec = curvatures(alpha)
        D = manifold_distance(Y[iu], Y[iv], cvec, st)
        loss = distortion(D, tdd, log_gamma) + float(anchor) * ((Y[vid] - y0v) ** 2).mean()
        loss.backward()
        optimizer.step()
        if step % 100 == 0 or step == int(steps) - 1:
            history.append({"step": step, "loss": float(loss.detach()),
                            "c": cvec.detach().cpu().tolist(),
                            "gamma": float(torch.exp(log_gamma).detach())})
    return {
        "Y": Y.detach().cpu().numpy(),
        "alpha": alpha.detach().cpu().numpy(),
        "c": curvatures(alpha).detach().cpu().numpy(),
        "log_gamma": float(log_gamma.detach()),
        "gamma": float(torch.exp(log_gamma).detach()),
        "scales": scales,
        "history": history,
        "steps": int(steps),
    }


def _eval_frame(Ymat, valid):
    """Return a candidate's final Euclidean frame (standardized like #488)."""
    coords, _, _ = GC.standardize(np.asarray(Ymat, dtype=np.float64), np.asarray(valid, dtype=bool))
    return coords


def audit(Ymat, cvec, gamma: float, held, scales, device, *,
          valid=None, standardize: bool = False) -> dict:
    """Held-out log distortion, relative error and local/global Spearman.

    ``standardize=True`` evaluates the final #488 coordinate frame, where the
    manifold metric no longer applies; that path uses ``c = 0`` and unit scales.
    """
    from scipy.stats import spearmanr

    Ymat = np.asarray(Ymat, dtype=np.float64)
    if standardize:
        Ymat = _eval_frame(Ymat, valid)
        cvec = np.zeros(BLOCKS, dtype=np.float64)
        scales = np.ones(BLOCKS, dtype=np.float64)
    Ym = torch.tensor(Ymat, dtype=torch.float64, device=device)
    c = torch.tensor(np.asarray(cvec, dtype=np.float64), dtype=torch.float64, device=device)
    st = torch.tensor(np.asarray(scales, dtype=np.float64), dtype=torch.float64, device=device)
    vu = torch.as_tensor(held[0].astype(np.int64), device=device)
    vv = torch.as_tensor(held[1].astype(np.int64), device=device)
    vdd = torch.as_tensor(held[2], dtype=torch.float64, device=device)
    loc = held[3]
    with torch.no_grad():
        D = manifold_distance(Ym[vu], Ym[vv], c, st)
        scale = torch.tensor(float(gamma), dtype=torch.float64, device=device)
        ratio = torch.log(scale * D / vdd)
        pred = (scale * D).cpu().numpy()
        true = vdd.cpu().numpy()
        rel = np.abs(pred - true) / true
        out = {
            "log_distortion": float(huber(ratio).mean()),
            "log_distortion_median": float(torch.median(ratio.abs())),
            "mean_abs_log_ratio": float(ratio.abs().mean()),
            "relative_error_mean": float(rel.mean()),
            "relative_error_median": float(np.median(rel)),
            "spearman": float(spearmanr(pred, true).statistic),
            "gamma": float(gamma),
            "pairs": int(len(true)),
        }
        for name, mask in (("local", loc), ("global", ~loc)):
            sel = torch.as_tensor(mask, device=device)
            if int(sel.sum()) > 2:
                sub_pred = pred[sel.cpu().numpy()]
                sub_true = true[sel.cpu().numpy()]
                out["spearman_" + name] = float(spearmanr(sub_pred, sub_true).statistic)
    return out


def build_arrays(adjacency, item_ids, *, seed: int = SEED, steps: int = STEPS,
                 pairs: int = PAIRS, anchor: float = ANCHOR, device=None,
                 Y0_init=None) -> dict:
    """Build the hash-bound target payload from a symmetric adjacency."""
    import time

    item_ids = np.asarray(item_ids, dtype=np.int64)
    n = int(adjacency.shape[0])
    if item_ids.shape != (n,) or not np.array_equal(np.sort(item_ids), np.arange(n, dtype=np.int64)):
        raise ValueError("item ids must be the frozen contiguous 0..N-1 mapping")
    _, g, degree = GM3.motif_matrix(adjacency)
    g = g.tocsr()
    valid = degree > 0
    if Y0_init is None:
        raw0 = GC.truncated_svd(g, rank=RANK, seed=int(seed))
        Y0, _, _ = GC.standardize(raw0, valid)
    else:
        Y0 = np.asarray(Y0_init, dtype=np.float64)
        if Y0.shape != (n, RANK):
            raise ValueError("Y0_init must be (N, 32)")
        if np.any(Y0[~valid] != 0.0):
            raise ValueError("Y0_init carries a nonzero masked row")

    t0 = time.time()
    u, v, d_diff, is_local = sample_pairs(g, valid, seed=seed, pairs=pairs)
    train, held = split_pairs(u, v, d_diff, is_local, seed=seed)
    device = _device(device)
    fit = fit_embedding(Y0, train[0], train[1], train[2], valid, steps=steps,
                        anchor=anchor, seed=seed, device=device)
    fit_c0 = fit_embedding(Y0, train[0], train[1], train[2], valid, steps=steps,
                           anchor=anchor, seed=seed, device=device, learn_curvature=False)
    Y = fit["Y"].astype(np.float64)
    Y[~valid] = 0.0
    Yc0 = fit_c0["Y"].astype(np.float64)
    Yc0[~valid] = 0.0
    coords, mu, sd = GC.standardize(Y, valid)

    # Held-out audits on the raw tangent frame and on the final #488 frame.
    scales = np.asarray(fit["scales"], dtype=np.float64)
    ones = np.ones(BLOCKS, dtype=np.float64)
    zero_c = np.zeros(BLOCKS, dtype=np.float64)

    def _refit_gamma(Ymat, cvec, *, standardize=False):
        Ym = _eval_frame(Ymat, valid) if standardize else np.asarray(Ymat, dtype=np.float64)
        scale_vec = ones if standardize else scales
        Ym = torch.tensor(Ym, dtype=torch.float64, device=device)
        c = torch.tensor(np.asarray(zero_c if standardize else cvec, dtype=np.float64),
                         dtype=torch.float64, device=device)
        st = torch.tensor(scale_vec, dtype=torch.float64, device=device)
        tu = torch.as_tensor(train[0].astype(np.int64), device=device)
        tv = torch.as_tensor(train[1].astype(np.int64), device=device)
        tdd_t = torch.as_tensor(train[2], dtype=torch.float64, device=device)
        with torch.no_grad():
            D = manifold_distance(Ym[tu], Ym[tv], c, st)
            grid = torch.linspace(-12.0, 6.0, 721, dtype=torch.float64, device=device)
            losses = torch.stack([distortion(D, tdd_t, lg) for lg in grid])
            return float(torch.exp(grid[int(torch.argmin(losses))]))

    audits = {}
    for name, Ymat, cvec in (("svd32", Y0, zero_c), ("zero_curvature", Yc0, zero_c),
                             ("adaptive", Y, fit["c"])):
        gamma_raw = _refit_gamma(Ymat, cvec)
        gamma_std = _refit_gamma(Ymat, cvec, standardize=True)
        audits[name] = {
            "raw": audit(Ymat, cvec, gamma_raw, held, scales, device),
            "standardized": audit(Ymat, cvec, gamma_std, held, scales, device,
                                  valid=valid, standardize=True),
        }

    max_curvature = float(np.max(np.abs(fit["c"])))
    gate = {
        "curvature_nonzero": bool(max_curvature > 0.02),
        "raw_log_below_svd": bool(audits["adaptive"]["raw"]["log_distortion"]
                                  < audits["svd32"]["raw"]["log_distortion"]),
        "raw_rel_below_svd": bool(audits["adaptive"]["raw"]["relative_error_mean"]
                                  < audits["svd32"]["raw"]["relative_error_mean"]),
        "std_log_below_svd": bool(audits["adaptive"]["standardized"]["log_distortion"]
                                  < audits["svd32"]["standardized"]["log_distortion"]),
        "std_rel_below_svd": bool(audits["adaptive"]["standardized"]["relative_error_mean"]
                                  < audits["svd32"]["standardized"]["relative_error_mean"]),
        "beats_zero_curvature_raw_log": bool(audits["adaptive"]["raw"]["log_distortion"]
                                             < audits["zero_curvature"]["raw"]["log_distortion"]),
        "beats_zero_curvature_raw_rel": bool(audits["adaptive"]["raw"]["relative_error_mean"]
                                             < audits["zero_curvature"]["raw"]["relative_error_mean"]),
        "beats_zero_curvature_std_log": bool(audits["adaptive"]["standardized"]["log_distortion"]
                                             < audits["zero_curvature"]["standardized"]["log_distortion"]),
        "beats_zero_curvature_std_rel": bool(audits["adaptive"]["standardized"]["relative_error_mean"]
                                             < audits["zero_curvature"]["standardized"]["relative_error_mean"]),
    }
    required = ("curvature_nonzero", "raw_log_below_svd", "raw_rel_below_svd",
                "std_log_below_svd", "std_rel_below_svd")
    if not all(gate[key] for key in required):
        raise RuntimeError("issue #545 geometry gate failed: " + repr(gate))

    arrays = {
        "raw": Y.astype(np.float32),
        "coords": coords.astype(np.float32),
        "mu": mu.astype(np.float32),
        "sd": sd.astype(np.float32),
        "valid": valid.astype(np.uint8),
        "item_ids": item_ids.astype(np.int64),
        "curvatures": np.asarray(fit["c"], dtype=np.float32),
        "alpha": np.asarray(fit["alpha"], dtype=np.float32),
        "log_gamma": np.float32(fit["log_gamma"]),
        "block_scales": np.asarray(fit["scales"], dtype=np.float32),
        "audit_log_distortion": np.float32(audits["adaptive"]["raw"]["log_distortion"]),
        "audit_relative_error_mean": np.float32(audits["adaptive"]["raw"]["relative_error_mean"]),
        "audit_relative_error_median": np.float32(audits["adaptive"]["raw"]["relative_error_median"]),
        "audit_spearman": np.float32(audits["adaptive"]["raw"]["spearman"]),
        "audit_spearman_local": np.float32(audits["adaptive"]["raw"].get("spearman_local", np.nan)),
        "audit_spearman_global": np.float32(audits["adaptive"]["raw"].get("spearman_global", np.nan)),
    }
    scalars = {
        "seed": int(seed), "rank": int(RANK), "second_order": float(SECOND_ORDER),
        "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
        "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256,
    }
    arrays["content_digest"] = np.asarray(GC._digest_arrays(arrays, scalars))
    payload = {**arrays, **scalars}
    payload["audit"] = {
        "audits": audits,
        "gate": gate,
        "max_curvature": max_curvature,
        "pairs": {"total": int(len(u)), "train": int(len(train[0])), "heldout": int(len(held[0])),
                  "local": int(is_local.sum()), "global": int((~is_local).sum())},
        "fit": {k: fit[k] for k in ("alpha", "c", "log_gamma", "gamma", "scales", "steps")},
        "zero_curvature_fit": {k: fit_c0[k] for k in ("alpha", "c", "log_gamma", "gamma", "steps")},
        "seconds": float(time.time() - t0),
    }
    return payload
