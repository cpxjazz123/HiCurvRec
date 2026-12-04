"""Issue #550/#565: gradient-correct constant-curvature product-manifold wedge embedding.

The #545 implementation detached ``sqrt(|c|)`` from autograd and used a
two-point near-zero shortcut that was not the general geodesic.  This module
keeps the whole chain differentiable (``torch.where`` only selects values),
runs the complete ``exp -> Mobius -> log`` path for every curvature branch,
uses dynamic block RMS scales and an isotropic global endpoint scaling.

The motif is the induced open wedge (P3) of ``graphwedge.py``; the Euclidean
SVD32 initialisation is the frozen #501 target.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

import graphcoord as GC
import graphwedge as GREC

# === Frozen mechanism constants (issue #550) ===
RANK = 32
BLOCKS = 4
BLOCK_DIM = 8
SECOND_ORDER = 0.5
CMAX = 1.0
BETA = 0.70
EPS = 1e-5
HUBER_DELTA = 0.2
ANCHOR = 1e-2
SEED = 42
PAIRS = 131072
HOLDOUT = 0.2
STEPS = 3000
LR = 1e-2
ALPHA_LR = 1e-2
ATANH_MAX = 1.0 - 1e-5

TARGET_REL = ("results", "research", "issue560", "motif_wedge_hiercurv_coords.npz")
TARGET_SCHEMA = "genrec.issue560.motif_wedge_hiercurv/1"
TARGET_SHA256 = "287502766fc879bcc6c5715c9a92f6cc6b9e214df7d6918483f5f9488b648d57"
ITEM_IDS_SHA256 = GREC.ITEMS_SHA256
RULE_ID = "genrec.issue560.motif_wedge_hiercurv/1"
PREFIX_WEIGHTS = (0.15, 0.35, 0.50)


def _device(device=None):
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def curvature(alpha: torch.Tensor) -> torch.Tensor:
    return CMAX * torch.tanh(alpha)


def _abs_curvature(c: torch.Tensor) -> torch.Tensor:
    # Full autograd: no float(c.detach()) anywhere.
    return torch.sqrt(c.abs().clamp_min(1e-24))


def exp_map(v: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Origin exponential map; all three branches stay attached to autograd."""
    r = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    safe = r.clamp_min(1e-12)
    s = _abs_curvature(c)
    r_eff = r / (1.0 + (s * r / BETA) ** 4) ** 0.25
    pos = torch.tan(s * r_eff) / (s * safe) * v
    neg = torch.tanh(s * r) / (s * safe) * v
    zero = (1.0 + c * r * r / 3.0) * v
    return torch.where(c > EPS, pos, torch.where(c < -EPS, neg, zero))


def mobius_add(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Exact formula, including ``c = 0`` and its first derivative in ``c``."""
    x2 = (x * x).sum(-1, keepdim=True)
    y2 = (y * y).sum(-1, keepdim=True)
    xy = (x * y).sum(-1, keepdim=True)
    numerator = (1.0 - 2.0 * c * xy - c * y2) * x + (1.0 + c * x2) * y
    denominator = (1.0 - 2.0 * c * xy + c * c * x2 * y2).clamp_min(1e-4)
    return numerator / denominator


def log_norm(w: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    nw = torch.linalg.vector_norm(w, dim=-1)
    s = _abs_curvature(c)
    pos = torch.atan(s * nw) / s
    neg = torch.atanh(torch.clamp(s * nw, max=ATANH_MAX)) / s
    zero = nw * (1.0 - c * nw * nw / 3.0)
    return torch.where(c > EPS, pos, torch.where(c < -EPS, neg, zero))


def block_distance(yu: torch.Tensor, yv: torch.Tensor, c: torch.Tensor,
                   scale: torch.Tensor) -> torch.Tensor:
    """Complete exp -> Mobius -> log for one 8-d block (no branch shortcut)."""
    pu = exp_map(yu / scale, c)
    pv = exp_map(yv / scale, c)
    w = mobius_add(-pu, pv, c)
    return log_norm(w, c)


def manifold_distance(yu: torch.Tensor, yv: torch.Tensor, cvec: torch.Tensor,
                      scales: torch.Tensor) -> torch.Tensor:
    parts = []
    for k in range(BLOCKS):
        sl = slice(k * BLOCK_DIM, (k + 1) * BLOCK_DIM)
        parts.append(block_distance(yu[:, sl], yv[:, sl], cvec[k], scales[k]) ** 2)
    return torch.sqrt(torch.stack(parts, dim=0).sum(dim=0) + 1e-12)


class GeoTarget:
    """Hash-bound product-manifold target carrying raw, c* and block scales."""

    REQUIRED = {"raw", "coords", "valid", "item_ids", "curvatures", "block_scales",
                "content_digest", "seed", "rank", "second_order", "graph_sha256",
                "train_sha256", "items_sha256", "metadata_sha256"}

    def __init__(self, path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError("missing CurvAlign target: " + str(self.path))
        with np.load(self.path, allow_pickle=False) as data:
            missing = self.REQUIRED.difference(data.files)
            if missing:
                raise ValueError("target lacks " + ", ".join(sorted(missing)))
            self.raw = np.asarray(data["raw"], dtype=np.float32)
            self.coords = np.asarray(data["coords"], dtype=np.float32)
            self.valid = np.asarray(data["valid"], dtype=bool)
            self.item_ids = np.asarray(data["item_ids"], dtype=np.int64)
            self.curvatures = np.asarray(data["curvatures"], dtype=np.float32)
            self.block_scales = np.asarray(data["block_scales"], dtype=np.float32)
            self.digest = str(data["content_digest"].item())
            self.seed = int(data["seed"].item())
            self.rank = int(data["rank"].item())
            self.second_order = float(data["second_order"].item())
            hashes = {key: str(data[key].item()) for key in
                      ("graph_sha256", "train_sha256", "items_sha256", "metadata_sha256")}
        if self.raw.ndim != 2 or self.coords.shape != self.raw.shape:
            raise ValueError("target coordinate shape mismatch")
        if self.raw.shape[1] != RANK or self.curvatures.shape != (BLOCKS,) or \
                self.block_scales.shape != (BLOCKS,):
            raise ValueError("target geometry shape mismatch")
        if self.valid.shape != (self.raw.shape[0],) or self.item_ids.shape != (self.raw.shape[0],):
            raise ValueError("target mask/item mapping shape mismatch")
        if not np.array_equal(np.sort(self.item_ids), np.arange(len(self.item_ids), dtype=np.int64)):
            raise ValueError("target item mapping is not the frozen contiguous index")
        if not np.isfinite(self.curvatures).all() or np.any(self.curvatures <= -1.0) or \
                np.any(self.curvatures >= 1.0) or not np.isfinite(self.block_scales).all() or \
                np.any(self.block_scales <= 0.0):
            raise ValueError("target curvature or block scale outside the frozen domain")
        expected = {"graph_sha256": GREC.GRAPH_SHA256, "train_sha256": GREC.TRAIN_SHA256,
                    "items_sha256": GREC.ITEMS_SHA256, "metadata_sha256": GREC.METADATA_SHA256}
        if hashes != expected:
            raise ValueError("target input hashes disagree with the frozen identities")
        if self.valid.any() and np.any(self.raw[~self.valid] != 0.0):
            raise ValueError("masked rows must carry zero raw coordinates")

    @property
    def coverage(self) -> float:
        return float(self.valid.mean())

    def tensors(self, device):
        return (torch.from_numpy(self.raw).to(device),
                torch.from_numpy(self.valid).to(device),
                torch.from_numpy(self.curvatures).to(device),
                torch.from_numpy(self.block_scales).to(device))


def geodesic_coordinate_loss(head, quantized: torch.Tensor, target: torch.Tensor,
                             valid: torch.Tensor, curvatures: torch.Tensor,
                             block_scales: torch.Tensor, *, weight: float = 1.0,
                             delta: float = 1.0) -> torch.Tensor:
    """Same-manifold Huber loss on the product-geodesic distance ``D_c/sqrt(32)``."""
    if float(weight) == 0.0:
        return quantized.sum() * 0.0
    prediction = head(quantized)
    valid = valid.to(dtype=torch.bool)
    if not bool(valid.any()):
        return prediction.sum() * 0.0
    distance = manifold_distance(prediction[valid], target[valid],
                                 curvatures, block_scales) / math.sqrt(RANK)
    absolute = distance.abs()
    loss = torch.where(absolute <= delta, 0.5 * distance * distance,
                       delta * (absolute - 0.5 * delta))
    return float(weight) * loss.mean()


def block_rms(values: torch.Tensor) -> torch.Tensor:
    """Differentiable per-block RMS of a ``[rows, 32]`` tensor."""
    if values.ndim != 2 or values.shape[1] != RANK:
        raise ValueError("block RMS expects [rows, 32]")
    blocks = values.reshape(-1, BLOCKS, BLOCK_DIM)
    return torch.sqrt((blocks * blocks).mean(dim=(0, 2)) + 1e-12)


def isometric_projection(values: torch.Tensor, block_scales: torch.Tensor) -> torch.Tensor:
    """Project each 8-d block onto the target block-RMS shell.

    The projection is exactly invariant to a positive rescaling of ``values``:
    ``rho = block_rms(values)`` and ``values * scale / rho`` has block RMS
    ``scale`` whenever ``values`` is nonzero, so the readout cannot buy distance
    by inflating its radial norm.
    """
    current = block_rms(values)
    scale = block_scales.to(dtype=values.dtype, device=values.device)
    projected = values.reshape(-1, BLOCKS, BLOCK_DIM) * \
        (scale / current).reshape(1, BLOCKS, 1)
    return projected.reshape_as(values)


def iso_geodesic_coordinate_loss(head, quantized: torch.Tensor, target: torch.Tensor,
                                 valid: torch.Tensor, curvatures: torch.Tensor,
                                 block_scales: torch.Tensor, *, weight: float = 1.0,
                                 delta: float = 1.0) -> torch.Tensor:
    """Block-RMS-locked Huber loss on the product-geodesic distance.

    Only valid rows determine the batch block RMS, matching the issue #558
    contract; the projection is applied before the exact same-manifold
    distance.  For ``c = 0`` and unit scales this reduces to a block-wise
    Euclidean Huber regression after the same projection.
    """
    if float(weight) == 0.0:
        return quantized.sum() * 0.0
    prediction = head(quantized)
    valid = valid.to(dtype=torch.bool)
    if not bool(valid.any()):
        return prediction.sum() * 0.0
    projected = isometric_projection(prediction[valid], block_scales)
    distance = manifold_distance(projected, target[valid],
                                 curvatures, block_scales) / math.sqrt(RANK)
    absolute = distance.abs()
    loss = torch.where(absolute <= delta, 0.5 * distance * distance,
                       delta * (absolute - 0.5 * delta))
    return float(weight) * loss.mean()


def iso_geodesic_prefix_loss(head, prefixes, target: torch.Tensor, valid: torch.Tensor,
                             curvatures: torch.Tensor, block_scales: torch.Tensor, *,
                             weight: float = 1.0, delta: float = 1.0,
                             prefix_weights=PREFIX_WEIGHTS) -> torch.Tensor:
    """Weighted same-manifold supervision of the cumulative RQ prefixes.

    ``prefixes`` must be ``(s1, s2, s3)`` with ``s_l = q_1 + ... + q_l``; the
    final prefix is the public quantized vector.  The weights are fixed, convex
    and sum to one, so the total auxiliary scale matches the single-prefix
    #558 loss.
    """
    if len(prefixes) != 3:
        raise ValueError("hierarchical loss expects three cumulative prefixes")
    weights = tuple(float(value) for value in prefix_weights)
    if len(weights) != 3 or abs(math.fsum(weights) - 1.0) > 1e-12:
        raise ValueError("prefix weights must be three values summing to one")
    total = None
    for prefix_weight, prefix in zip(weights, prefixes):
        term = iso_geodesic_coordinate_loss(
            head, prefix, target, valid, curvatures, block_scales,
            weight=1.0, delta=delta)
        total = prefix_weight * term if total is None else total + prefix_weight * term
    if total is None or float(weight) == 0.0:
        reference = prefixes[-1] if prefixes else target
        return reference.sum() * 0.0
    return float(weight) * total


def huber(x: torch.Tensor, delta: float = HUBER_DELTA) -> torch.Tensor:
    absolute = x.abs()
    return torch.where(absolute <= delta, 0.5 * x * x, delta * (absolute - 0.5 * delta))


def distortion(D: torch.Tensor, d_diff: torch.Tensor, log_gamma: torch.Tensor) -> torch.Tensor:
    return huber(torch.log(torch.exp(log_gamma) * D / d_diff)).mean()


def dynamic_scales(Y: torch.Tensor, vidx: torch.Tensor) -> torch.Tensor:
    """Differentiable 4-block RMS scales of the current valid rows."""
    v = Y[vidx].reshape(-1, BLOCKS, BLOCK_DIM)
    return torch.sqrt((v * v).mean(dim=(0, 2)) + 1e-12)


def isotropic_frame(Y: torch.Tensor, valid: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Global mean + one scalar sd (32 identical entries); masked rows zero."""
    Ym = np.asarray(Y, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    v = Ym[valid]
    if not len(v):
        raise ValueError("no valid row")
    mu = v.mean(axis=0)
    sigma = float(np.sqrt(((v - mu) ** 2).sum() / (len(v) * Ym.shape[1])))
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("invalid isotropic scale")
    coords = np.zeros_like(Ym)
    coords[valid] = (v - mu) / sigma
    return coords, mu, np.full(Ym.shape[1], sigma)


def full_spectrum_distances(G, u: np.ndarray, v: np.ndarray, chunk: int = 4096) -> np.ndarray:
    u = np.asarray(u, dtype=np.int64)
    v = np.asarray(v, dtype=np.int64)
    out = np.empty(len(u), dtype=np.float64)
    for start in range(0, len(u), chunk):
        stop = min(start + chunk, len(u))
        diff = (G[u[start:stop]] - G[v[start:stop]]).tocsr()
        out[start:stop] = np.sqrt(np.asarray(diff.multiply(diff).sum(axis=1)).ravel() + 1e-12)
    return out


def sample_pairs(G, valid: np.ndarray, *, seed: int = SEED, pairs: int = PAIRS,
                 local_fraction: float = 0.5):
    from scipy import sparse

    valid = np.asarray(valid, dtype=bool)
    vidx = np.flatnonzero(valid)
    rng = np.random.default_rng(int(seed))
    upper = sparse.triu(G, k=1, format="coo")
    if upper.nnz == 0:
        raise ValueError("wedge diffusion has no local pair")
    local_count = int(round(pairs * local_fraction))
    take = min(local_count, upper.nnz)
    pick = rng.choice(upper.nnz, take, replace=False)
    lu = np.asarray(upper.row[pick], dtype=np.int64)
    lv = np.asarray(upper.col[pick], dtype=np.int64)
    global_count = int(pairs) - local_count
    gu = rng.choice(vidx, global_count, replace=True)
    gv = rng.choice(vidx, global_count, replace=True)
    keep = gu != gv
    gu, gv = gu[keep], gv[keep]
    u = np.concatenate([lu, gu])
    v = np.concatenate([lv, gv])
    is_local = np.concatenate([np.ones(len(lu), bool), np.zeros(len(gu), bool)])
    d_diff = full_spectrum_distances(G, u, v)
    keep = d_diff > 1e-9
    return u[keep], v[keep], d_diff[keep], is_local[keep]


def split_pairs(u, v, d_diff, is_local, *, seed: int = SEED, holdout: float = HOLDOUT):
    perm = np.random.default_rng(int(seed) + 1).permutation(len(u))
    n_val = int(round(len(u) * float(holdout)))
    va, tr = perm[:n_val], perm[n_val:]
    return (u[tr], v[tr], d_diff[tr], is_local[tr]), (u[va], v[va], d_diff[va], is_local[va])


def fit_embedding(Y0: np.ndarray, u, v, d_diff, valid: np.ndarray, *,
                  steps: int = STEPS, lr: float = LR, alpha_lr: float = ALPHA_LR,
                  anchor: float = ANCHOR, seed: int = SEED, device=None,
                  learn_curvature: bool = True) -> dict:
    device = _device(device)
    torch.manual_seed(int(seed))
    Y0 = np.asarray(Y0, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    vidx_np = np.flatnonzero(valid)
    Y = torch.tensor(Y0, dtype=torch.float64, device=device, requires_grad=True)
    alpha = torch.zeros(BLOCKS, dtype=torch.float64, device=device,
                        requires_grad=bool(learn_curvature))
    iu = torch.as_tensor(np.asarray(u, dtype=np.int64), device=device)
    iv = torch.as_tensor(np.asarray(v, dtype=np.int64), device=device)
    tdd = torch.as_tensor(np.asarray(d_diff, dtype=np.float64), device=device)
    vid = torch.as_tensor(vidx_np.astype(np.int64), device=device)
    y0v = torch.tensor(Y0[vidx_np], dtype=torch.float64, device=device)
    with torch.no_grad():
        st = dynamic_scales(Y, vid)
        d0 = manifold_distance(Y[iu], Y[iv], curvature(alpha), st)
        log_gamma0 = float(torch.median(torch.log(tdd / d0)))
    log_gamma = torch.tensor(log_gamma0, dtype=torch.float64, device=device, requires_grad=True)
    groups = [{"params": [Y, log_gamma], "lr": float(lr)}]
    if learn_curvature:
        groups.append({"params": [alpha], "lr": float(alpha_lr)})
    optimizer = torch.optim.Adam(groups)
    history = []
    for step in range(int(steps)):
        optimizer.zero_grad(set_to_none=True)
        scales = dynamic_scales(Y, vid)
        cvec = curvature(alpha)
        D = manifold_distance(Y[iu], Y[iv], cvec, scales)
        loss = distortion(D, tdd, log_gamma) + float(anchor) * ((Y[vid] - y0v) ** 2).mean()
        loss.backward()
        optimizer.step()
        if step % 100 == 0 or step == int(steps) - 1:
            history.append({"step": step, "loss": float(loss.detach()),
                            "c": cvec.detach().cpu().tolist(),
                            "gamma": float(torch.exp(log_gamma).detach()),
                            "scales": scales.detach().cpu().tolist()})
    with torch.no_grad():
        final_scales = dynamic_scales(Y, vid)
    return {
        "Y": Y.detach().cpu().numpy(),
        "alpha": alpha.detach().cpu().numpy(),
        "c": curvature(alpha).detach().cpu().numpy(),
        "log_gamma": float(log_gamma.detach()),
        "gamma": float(torch.exp(log_gamma).detach()),
        "scales": final_scales.detach().cpu().numpy(),
        "history": history,
        "steps": int(steps),
    }


def _refit_gamma(Ymat, cvec, scales, train, valid, *, isotropic: bool, device) -> float:
    if isotropic:
        Ymat = isotropic_frame(Ymat, valid)[0]
        cvec = np.zeros(BLOCKS)
        scales = np.ones(BLOCKS)
    Ym = torch.tensor(np.asarray(Ymat, dtype=np.float64), dtype=torch.float64, device=device)
    c = torch.tensor(np.asarray(cvec, dtype=np.float64), dtype=torch.float64, device=device)
    st = torch.tensor(np.asarray(scales, dtype=np.float64), dtype=torch.float64, device=device)
    tu = torch.as_tensor(train[0].astype(np.int64), device=device)
    tv = torch.as_tensor(train[1].astype(np.int64), device=device)
    tdd = torch.as_tensor(np.asarray(train[2], dtype=np.float64), device=device)
    with torch.no_grad():
        D = manifold_distance(Ym[tu], Ym[tv], c, st)
        x = np.log(D.cpu().numpy() / tdd.cpu().numpy())
    from scipy.optimize import brentq
    def derivative(t):
        return float(np.clip(x + t, -HUBER_DELTA, HUBER_DELTA).mean())
    return float(np.exp(brentq(derivative, -60.0, 60.0)))


def audit(Ymat, cvec, scales, gamma, held, valid, *, isotropic: bool, device) -> dict:
    from scipy.stats import spearmanr

    if isotropic:
        Ymat = isotropic_frame(Ymat, valid)[0]
        cvec = np.zeros(BLOCKS)
        scales = np.ones(BLOCKS)
    Ym = torch.tensor(np.asarray(Ymat, dtype=np.float64), dtype=torch.float64, device=device)
    c = torch.tensor(np.asarray(cvec, dtype=np.float64), dtype=torch.float64, device=device)
    st = torch.tensor(np.asarray(scales, dtype=np.float64), dtype=torch.float64, device=device)
    vu = torch.as_tensor(held[0].astype(np.int64), device=device)
    vv = torch.as_tensor(held[1].astype(np.int64), device=device)
    vdd = torch.as_tensor(np.asarray(held[2], dtype=np.float64), device=device)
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
            sel = mask
            if int(sel.sum()) > 2:
                out["spearman_" + name] = float(
                    spearmanr(pred[sel], true[sel]).statistic)
    return out


def build_arrays(graph, item_ids, *, seed: int = SEED, steps: int = STEPS,
                 pairs: int = PAIRS, anchor: float = ANCHOR, device=None,
                 Y0_init=None) -> dict:
    import time

    item_ids = np.asarray(item_ids, dtype=np.int64)
    n = int(graph.shape[0])
    if item_ids.shape != (n,) or not np.array_equal(np.sort(item_ids), np.arange(n, dtype=np.int64)):
        raise ValueError("item ids must be the frozen contiguous 0..N-1 mapping")
    _, _, _, g, degree = GREC.motif_matrix(graph)
    g = g.tocsr()
    valid = degree > 0
    if Y0_init is None:
        raw0 = GC.truncated_svd(g, rank=RANK, seed=int(seed))
        Y0 = GC.standardize(raw0, valid)[0]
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
    fit_c0 = fit_embedding(Y0, train[0], train[1], train[2], valid, steps=steps,
                           anchor=anchor, seed=seed, device=device, learn_curvature=False)
    fit = fit_embedding(Y0, train[0], train[1], train[2], valid, steps=steps,
                        anchor=anchor, seed=seed, device=device)
    Y = fit["Y"].copy()
    Y[~valid] = 0.0
    Yc0 = fit_c0["Y"].copy()
    Yc0[~valid] = 0.0
    coords, mu, sd = isotropic_frame(Y, valid)

    audits = {}
    for name, Ymat, cvec, scales in (
            ("svd32", Y0, np.zeros(BLOCKS), fit["scales"]),
            ("zero_curvature", Yc0, np.zeros(BLOCKS), fit_c0["scales"]),
            ("adaptive", Y, fit["c"], fit["scales"])):
        for frame, isotropic in (("raw", False), ("isotropic", True)):
            gamma = _refit_gamma(Ymat, cvec, scales, train, valid,
                                 isotropic=isotropic, device=device)
            audits.setdefault(name, {})[frame] = audit(
                Ymat, cvec, scales, gamma, held, valid, isotropic=isotropic, device=device)

    max_curvature = float(np.max(np.abs(fit["c"])))
    gate = {
        "curvature_nonzero": bool(max_curvature > 0.02),
        "raw_log_below_svd": bool(audits["adaptive"]["raw"]["log_distortion"]
                                  < audits["svd32"]["raw"]["log_distortion"]),
        "raw_rel_below_svd": bool(audits["adaptive"]["raw"]["relative_error_mean"]
                                  < audits["svd32"]["raw"]["relative_error_mean"]),
        "iso_log_below_svd": bool(audits["adaptive"]["isotropic"]["log_distortion"]
                                  < audits["svd32"]["isotropic"]["log_distortion"]),
        "iso_rel_below_svd": bool(audits["adaptive"]["isotropic"]["relative_error_mean"]
                                  < audits["svd32"]["isotropic"]["relative_error_mean"]),
        "beats_c0_raw": bool(audits["adaptive"]["raw"]["log_distortion"]
                             < audits["zero_curvature"]["raw"]["log_distortion"]),
        "beats_c0_iso": bool(audits["adaptive"]["isotropic"]["log_distortion"]
                             < audits["zero_curvature"]["isotropic"]["log_distortion"]),
    }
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
    }
    scalars = {
        "seed": int(seed), "rank": int(RANK), "second_order": float(SECOND_ORDER),
        "graph_sha256": GREC.GRAPH_SHA256, "train_sha256": GREC.TRAIN_SHA256,
        "items_sha256": GREC.ITEMS_SHA256, "metadata_sha256": GREC.METADATA_SHA256,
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
        "zero_curvature_fit": {k: fit_c0[k] for k in ("alpha", "c", "log_gamma", "gamma", "scales", "steps")},
        "seconds": float(time.time() - t0),
    }
    return payload
